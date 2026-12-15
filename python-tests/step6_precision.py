import numpy as np
import librosa
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt

# --- ТОЧНІ ПАРАМЕТРИ (ФІНАЛЬНЕ НАЛАШТУВАННЯ ПІД ESP32-S3) ---
AUDIO_FILE = "drone-flying.wav"
SAMPLE_RATE = 16000
FFT_SIZE = 1024
HOP_SIZE = 512
HIGHPASS_CUTOFF = 110.0

GUARD_BINS = 2
REF_BINS = 8
MIN_F0 = 130.0
MAX_F0 = 550.0
NUM_HARMONICS = 4

# Золота середина: 3 гармоніки по 6.0+ дБ і сумарний індекс 35 дБ
HARMONIC_MIN_SNR = 6.0   # Кожна з 3 гармонік має виступати над шумом мінімум на 6 дБ
MIN_VALID_HARMONICS = 3  # Вимагаємо сітку мінімум з 3 кратних гармонік
SCORE_THRESHOLD = 35.0   # Поріг сумарної енергії (дБ)

# Жорсткий трекінг без блукання
FREQ_TOLERANCE_HZ = 18.0 # Допуск зміни частоти між сусідніми кадрами (~1 бін FFT)
CONFIDENCE_UP = 0.14     # Потрібно ~5-6 стабільних кадрів (~0.18 с) для тривоги
CONFIDENCE_DOWN = 0.08   # Швидке згасання випадкових сплесків
ALARM_TRIGGER = 0.75     # Поріг тривоги

drone_clean, sr = librosa.load(AUDIO_FILE, sr=SAMPLE_RATE, mono=True)
sos = butter(4, HIGHPASS_CUTOFF, btype="highpass", fs=sr, output="sos")

window = np.hanning(FFT_SIZE)
bin_hz = sr / FFT_SIZE

def compute_cfar_snr(spectrum_db):
    n = len(spectrum_db)
    snr = np.zeros(n)
    pad = GUARD_BINS + REF_BINS
    for i in range(pad, n - pad):
        left_noise = spectrum_db[i - pad : i - GUARD_BINS]
        right_noise = spectrum_db[i + GUARD_BINS + 1 : i + pad + 1]
        local_noise = np.mean(np.concatenate([left_noise, right_noise]))
        snr[i] = max(0.0, spectrum_db[i] - local_noise)
    return snr

def run_detector(raw_audio):
    filtered = sosfilt(sos, raw_audio)
    times, scores, f0_track, confidences, alarms = [], [], [], [], []
    
    confidence = 0.0
    locked_f0 = None
    min_bin = int(MIN_F0 / bin_hz)
    max_bin = int(MAX_F0 / bin_hz)

    for start in range(0, len(filtered) - FFT_SIZE, HOP_SIZE):
        frame = filtered[start : start + FFT_SIZE] * window
        spectrum_db = 20 * np.log10(np.abs(np.fft.rfft(frame)) + 1e-9)
        snr_spec = compute_cfar_snr(spectrum_db)

        best_score = 0.0
        best_f0 = 0.0

        for b0 in range(min_bin, max_bin + 1):
            # Захист від октавної помилки
            half_bin = b0 // 2
            if half_bin >= min_bin and np.max(snr_spec[half_bin - 1 : half_bin + 2]) > 6.5:
                continue

            score = 0.0
            valid_harmonics = 0
            for h in range(1, NUM_HARMONICS + 1):
                target_bin = b0 * h
                if target_bin + 1 >= len(snr_spec):
                    break
                h_snr = np.max(snr_spec[target_bin - 1 : target_bin + 2])
                if h_snr >= HARMONIC_MIN_SNR:
                    valid_harmonics += 1
                score += h_snr

            if valid_harmonics >= MIN_VALID_HARMONICS and score > best_score:
                best_score = score
                best_f0 = b0 * bin_hz

        # Вузький Frequency Lock без штучного підтягування
        if best_score >= SCORE_THRESHOLD:
            if locked_f0 is None:
                locked_f0 = best_f0
                confidence = CONFIDENCE_UP
            elif abs(best_f0 - locked_f0) <= FREQ_TOLERANCE_HZ:
                locked_f0 = 0.8 * locked_f0 + 0.2 * best_f0
                confidence = min(1.0, confidence + CONFIDENCE_UP)
            else:
                # Частота вийшла за вузький коридор — штраф
                confidence = max(0.0, confidence - CONFIDENCE_DOWN)
                if confidence == 0.0:
                    locked_f0 = best_f0
        else:
            confidence = max(0.0, confidence - CONFIDENCE_DOWN)
            if confidence == 0.0:
                locked_f0 = None

        is_drone = 1 if confidence >= ALARM_TRIGGER else 0

        times.append(start / sr)
        scores.append(best_score)
        f0_track.append(locked_f0 if is_drone else np.nan)
        confidences.append(confidence)
        alarms.append(is_drone)

    return np.array(times), np.array(scores), np.array(f0_track), np.array(alarms)

# Генеруємо шум
np.random.seed(42)
white = np.random.randn(len(drone_clean))
street_noise = sosfilt(butter(2, 400.0, btype="lowpass", fs=sr, output="sos"), white)
street_noise = street_noise / np.std(street_noise) * np.std(drone_clean)

# Запускаємо 3 тести
t, sc_clean, f0_clean, al_clean = run_detector(drone_clean)
_, sc_noise, _, al_noise = run_detector(street_noise * 2.0)

drone_noisy = drone_clean + street_noise * 1.0
_, sc_mix, f0_mix, al_mix = run_detector(drone_noisy)

print("=== ФІНАЛЬНІ РЕЗУЛЬТАТИ ТОЧНОСТІ ===")
print(f"1. Чистий дрон:              утримання {np.mean(al_clean)*100:5.1f}%")
print(f"2. Тільки шум (без дрона):   хибних тривог {np.mean(al_noise)*100:5.1f}% (макс. індекс: {np.max(sc_noise):.1f} дБ)")
print(f"3. Дрон у шумі (SNR 0 дБ):   утримання {np.mean(al_mix)*100:5.1f}%")

# Графіки
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

axes[0].plot(t, sc_clean, label="Чистий дрон", color="green", alpha=0.8)
axes[0].plot(t, sc_mix, label="Дрон + шум (SNR 0 дБ)", color="purple", alpha=0.8)
axes[0].plot(t, sc_noise, label="Тільки шум (без дрона)", color="gray", alpha=0.8)
axes[0].axhline(SCORE_THRESHOLD, color="red", linestyle="--", label=f"Поріг ({SCORE_THRESHOLD} дБ)")
axes[0].set_ylabel("Індекс гармонік (дБ)")
axes[0].set_title("1. Гармонійний індекс (3+ гармоніки від 6 дБ)")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

axes[1].fill_between(t, 0, al_clean, color="green", alpha=0.2, label="Тривога (Чистий дрон)")
axes[1].fill_between(t, 0, al_mix, color="purple", alpha=0.35, label="Тривога (Дрон у шумі)")
axes[1].plot(t, al_noise, color="red", linewidth=2.0, label="Хибна тривога (Тільки шум)")
axes[1].set_ylabel("Тривога (1/0)")
axes[1].set_title("2. Утримання цілі та придушення хибних тривог")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

axes[2].plot(t, f0_clean, color="teal", linewidth=2.0, label="Трек f0 (Чистий дрон)")
axes[2].plot(t, f0_mix, color="purple", linestyle="--", linewidth=1.5, label="Трек f0 (Дрон у шумі)")
axes[2].set_ylabel("Частота f0 (Гц)")
axes[2].set_xlabel("Час (с)")
axes[2].set_title("3. Стабільність трекінгу частоти f0 у вузькому коридорі")
axes[2].legend(loc="upper right")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

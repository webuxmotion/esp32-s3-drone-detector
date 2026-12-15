import numpy as np
import librosa
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt

# --- НАЛАШТУВАННЯ ---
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

# Жорсткіші критерії для захисту від випадкового шуму
HARMONIC_MIN_SNR = 8.0   # Мінімальний SNR для зарахування гармоніки (дБ)
MIN_VALID_HARMONICS = 3  # Мінімум 3 гармоніки з 4 мають бути чіткими
SCORE_THRESHOLD = 42.0   # Мінімальна сумарна енергія гармонік (дБ)

CONFIDENCE_UP = 0.15     # Накопичення впевненості при стабільній частоті
CONFIDENCE_DOWN = 0.12   # Швидке згасання, якщо частота зникла або стрибнула
ALARM_TRIGGER = 0.75     # Поріг тривоги

# 1. Завантаження та фільтрація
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
            if half_bin >= min_bin and np.max(snr_spec[half_bin - 1 : half_bin + 2]) > 8.0:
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

        # 3. Захоплення та утримання конкретної частоти (Frequency Lock)
        if best_score >= SCORE_THRESHOLD:
            if locked_f0 is None:
                locked_f0 = best_f0
                confidence = CONFIDENCE_UP
            elif abs(best_f0 - locked_f0) <= 30.0:
                # Частота стабільна — плавно оновлюємо її та піднімаємо впевненість
                locked_f0 = 0.7 * locked_f0 + 0.3 * best_f0
                confidence = min(1.0, confidence + CONFIDENCE_UP)
            else:
                # Частота хаотично стрибнула (ознака шуму) — скидаємо захват
                locked_f0 = best_f0
                confidence = max(0.0, confidence - CONFIDENCE_DOWN)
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

# 2. Генеруємо інтенсивний фоновий шум (вітер + вулиця)
np.random.seed(42)
white = np.random.randn(len(drone_clean))
street_noise = sosfilt(butter(2, 400.0, btype="lowpass", fs=sr, output="sos"), white)
street_noise = street_noise / np.std(street_noise) * np.std(drone_clean)

# 3. Запускаємо 3 тести
t, sc_clean, f0_clean, al_clean = run_detector(drone_clean)
_, sc_noise, _, al_noise = run_detector(street_noise * 2.0)

# Помірний шум (шум дорівнює гучності дрона, SNR = 0 дБ)
drone_noisy = drone_clean + street_noise * 1.0
_, sc_mix, f0_mix, al_mix = run_detector(drone_noisy)

print("=== РЕЗУЛЬТАТИ З FREQUENCY LOCK ===")
print(f"1. Чистий дрон:              утримання {np.mean(al_clean)*100:5.1f}%")
print(f"2. Тільки шум (без дрона):   хибних тривог {np.mean(al_noise)*100:5.1f}% (макс. індекс: {np.max(sc_noise):.1f} дБ)")
print(f"3. Дрон у шумі (SNR 0 дБ):   утримання {np.mean(al_mix)*100:5.1f}%")

# 4. Графіки
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

axes[0].plot(t, sc_clean, label="Чистий дрон", color="green", alpha=0.8)
axes[0].plot(t, sc_mix, label="Дрон + шум (SNR 0 дБ)", color="purple", alpha=0.8)
axes[0].plot(t, sc_noise, label="Тільки шум (без дрона)", color="gray", alpha=0.8)
axes[0].axhline(SCORE_THRESHOLD, color="red", linestyle="--", label=f"Поріг ({SCORE_THRESHOLD} дБ)")
axes[0].set_ylabel("Індекс гармонік (дБ)")
axes[0].set_title("1. Гармонійний індекс із фільтром 3+ гармонік")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

axes[1].fill_between(t, 0, al_clean, color="green", alpha=0.2, label="Тривога (Чистий дрон)")
axes[1].fill_between(t, 0, al_mix, color="purple", alpha=0.3, label="Тривога (Дрон у шумі)")
axes[1].plot(t, al_noise, color="red", linewidth=2.0, label="Хибна тривога (Тільки шум)")
axes[1].set_ylabel("Тривога (1/0)")
axes[1].set_title("2. Робота детектора (очікуємо 0% червоної лінії)")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

axes[2].plot(t, f0_clean, color="teal", linewidth=2.0, label="Згладжений трек f0 (Чистий дрон)")
axes[2].set_ylabel("Частота f0 (Гц)")
axes[2].set_xlabel("Час (с)")
axes[2].set_title("3. Безперервний трек основної частоти лопатей f0")
axes[2].legend(loc="upper right")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


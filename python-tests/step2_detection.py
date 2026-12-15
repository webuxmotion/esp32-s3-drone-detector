import numpy as np
import librosa
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt

# --- ПАРАМЕТРИ СИСТЕМИ (1-в-1 під майбутній код на ESP32-S3) ---
AUDIO_FILE = "drone-flying.wav"
SAMPLE_RATE = 16000
FFT_SIZE = 1024
HOP_SIZE = 512
HIGHPASS_CUTOFF = 110.0

# Параметри адаптивного порогу (CFAR) та гармонік
GUARD_BINS = 2       # Захисна зона навколо піку (щоб сам пік не псував оцінку шуму)
REF_BINS = 8         # Скільки сусідніх бінів зліва і справа беремо для оцінки локального фону
MIN_F0 = 130.0       # Мінімальна основна частота лопатей (Гц)
MAX_F0 = 550.0       # Максимальна основна частота лопатей (Гц)
NUM_HARMONICS = 4    # Скільки гармонік підсумовуємо (f0, 2f0, 3f0, 4f0)

# Параметри часового інтегратора (Leaky Bucket)
SCORE_THRESHOLD = 28.0   # Поріг сумарної енергії гармонік над шумом (дБ)
CONFIDENCE_UP = 0.25     # Наскільки швидко росте впевненість за кадр (32 мс)
CONFIDENCE_DOWN = 0.08   # Наскільки повільно спадає впевненість при провалі сигналу
ALARM_TRIGGER = 0.75     # Поріг спрацювання тривоги (0.0 - 1.0)

# 1. Завантаження та фільтрація від вітру
signal, sr = librosa.load(AUDIO_FILE, sr=SAMPLE_RATE, mono=True)
sos = butter(4, HIGHPASS_CUTOFF, btype="highpass", fs=sr, output="sos")
filtered_signal = sosfilt(sos, signal)

window = np.hanning(FFT_SIZE)
freqs = np.fft.rfftfreq(FFT_SIZE, d=1.0 / sr)
bin_hz = sr / FFT_SIZE  # 15.625 Гц на 1 бін

def compute_cfar_snr(spectrum_db):
    """Розрахунок перевищення над локальним фоном (1D Cell-Averaging CFAR)"""
    n = len(spectrum_db)
    snr = np.zeros(n)
    pad = GUARD_BINS + REF_BINS
    for i in range(pad, n - pad):
        left_noise = spectrum_db[i - pad : i - GUARD_BINS]
        right_noise = spectrum_db[i + GUARD_BINS + 1 : i + pad + 1]
        local_noise = np.mean(np.concatenate([left_noise, right_noise]))
        snr[i] = max(0.0, spectrum_db[i] - local_noise)
    return snr

# 2. Покадровий аналіз сигналу
times = []
harmonic_scores = []
best_f0_history = []
confidence_history = []
alarm_history = []

confidence = 0.0
min_bin = int(MIN_F0 / bin_hz)
max_bin = int(MAX_F0 / bin_hz)

for start in range(0, len(filtered_signal) - FFT_SIZE, HOP_SIZE):
    frame = filtered_signal[start : start + FFT_SIZE] * window
    spectrum_db = 20 * np.log10(np.abs(np.fft.rfft(frame)) + 1e-9)
    
    # Отримуємо локальний SNR для кожної частоти
    snr_spectrum = compute_cfar_snr(spectrum_db)
    
    # Шукаємо частоту f0 з максимальною сумою гармонік (f0, 2f0, 3f0, 4f0)
    best_score = 0.0
    best_f0 = 0.0
    
    for b0 in range(min_bin, max_bin + 1):
        score = 0.0
        valid_harmonics = 0
        for h in range(1, NUM_HARMONICS + 1):
            target_bin = b0 * h
            if target_bin + 1 >= len(snr_spectrum):
                break
            # Беремо максимум у межах +-1 бін (допуск на похибку дискретизації)
            h_snr = np.max(snr_spectrum[target_bin - 1 : target_bin + 2])
            if h_snr > 3.0:  # Гармоніка хоча б трохи виступає над локальним шумом
                valid_harmonics += 1
            score += h_snr
        
        # Вимагаємо, щоб були присутні мінімум 2 гармоніки (захист від поодинокого гулу)
        if valid_harmonics >= 2 and score > best_score:
            best_score = score
            best_f0 = b0 * bin_hz

    # 3. Часова фільтрація (Leaky Bucket)
    if best_score >= SCORE_THRESHOLD:
        confidence = min(1.0, confidence + CONFIDENCE_UP)
    else:
        confidence = max(0.0, confidence - CONFIDENCE_DOWN)
        
    is_drone = 1 if confidence >= ALARM_TRIGGER else 0

    times.append(start / sr)
    harmonic_scores.append(best_score)
    best_f0_history.append(best_f0 if is_drone else np.nan)
    confidence_history.append(confidence)
    alarm_history.append(is_drone)

# 4. Статистика роботи детектора
det_percent = (sum(alarm_history) / len(alarm_history)) * 100
first_det_time = next((t for t, a in zip(times, alarm_history) if a == 1), None)

print(f"=== РЕЗУЛЬТАТ ДЕТЕКЦІЇ (CFAR + ГАРМОНІКИ) ===")
print(f"Час першого спрацювання тривоги: {first_det_time:.2f} с" if first_det_time is not None else "Дрон не виявлено")
print(f"Утримання цілі по всьому файлу: {det_percent:.1f}% часу ({sum(alarm_history)}/{len(alarm_history)} кадрів)")

# 5. Графіки роботи алгоритму
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

axes[0].plot(times, harmonic_scores, color="purple", label="Сумарний SNR гармонік (дБ)")
axes[0].axhline(SCORE_THRESHOLD, color="red", linestyle="--", label=f"Поріг ({SCORE_THRESHOLD} дБ)")
axes[0].set_ylabel("Енергія гармонік (дБ)")
axes[0].set_title("1. Гармонійний індекс (сума перевищень над локальним шумом на f0..4f0)")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

axes[1].plot(times, confidence_history, color="darkorange", linewidth=1.8, label="Впевненість (0..1)")
axes[1].fill_between(times, 0, alarm_history, color="red", alpha=0.2, label="ТРИВОГА (Дрон виявлено)")
axes[1].axhline(ALARM_TRIGGER, color="black", linestyle=":", label="Поріг тривоги")
axes[1].set_ylabel("Впевненість")
axes[1].set_title("2. Часовий інтегратор впевненості та стан тривоги")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

axes[2].scatter(times, best_f0_history, color="teal", s=10)
axes[2].set_ylabel("Частота f0 (Гц)")
axes[2].set_xlabel("Час (с)")
axes[2].set_title("3. Відстеження основної частоти лопатей f0 (видно ефект Доплера на ~12.5 с)")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

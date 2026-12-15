import sys
from datetime import datetime
import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfilt, sosfilt_zi

# --- ФІНАЛЬНІ ПАРАМЕТРИ (ІДЕНТИЧНІ STEP 6) ---
SAMPLE_RATE = 16000
FFT_SIZE = 1024
HOP_SIZE = 512           # Оновлення кожні ~32 мс
HIGHPASS_CUTOFF = 110.0

GUARD_BINS = 2
REF_BINS = 8
MIN_F0 = 130.0
MAX_F0 = 550.0
NUM_HARMONICS = 4

HARMONIC_MIN_SNR = 6.0
MIN_VALID_HARMONICS = 3
SCORE_THRESHOLD = 35.0

FREQ_TOLERANCE_HZ = 18.0
CONFIDENCE_UP = 0.14
CONFIDENCE_DOWN = 0.08
ALARM_TRIGGER = 0.75

# Ініціалізація потокового фільтра Батерворта
sos = butter(4, HIGHPASS_CUTOFF, btype="highpass", fs=SAMPLE_RATE, output="sos")
zi = sosfilt_zi(sos) * 0.0

window = np.hanning(FFT_SIZE)
bin_hz = SAMPLE_RATE / FFT_SIZE
min_bin = int(MIN_F0 / bin_hz)
max_bin = int(MAX_F0 / bin_hz)

audio_buffer = np.zeros(FFT_SIZE, dtype=np.float32)

# Змінні стану детектора та логування
confidence = 0.0
locked_f0 = None
prev_state = "IDLE"      # Можливі стани: IDLE, TRACKING, ALARM
frame_counter = 0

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

def log_event(message):
    now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{now}] {message}", flush=True)

def audio_callback(indata, frames, time_info, status):
    global audio_buffer, zi, confidence, locked_f0, prev_state, frame_counter

    if status:
        log_event(f"⚠️ Аудіо буфер: {status}")

    new_samples = indata[:, 0]
    filtered_chunk, zi = sosfilt(sos, new_samples, zi=zi)

    audio_buffer = np.roll(audio_buffer, -HOP_SIZE)
    audio_buffer[-HOP_SIZE:] = filtered_chunk

    frame = audio_buffer * window
    spectrum_db = 20 * np.log10(np.abs(np.fft.rfft(frame)) + 1e-9)
    snr_spec = compute_cfar_snr(spectrum_db)

    best_score = 0.0
    best_f0 = 0.0

    for b0 in range(min_bin, max_bin + 1):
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

    # Frequency Lock
    if best_score >= SCORE_THRESHOLD:
        if locked_f0 is None:
            locked_f0 = best_f0
            confidence = CONFIDENCE_UP
        elif abs(best_f0 - locked_f0) <= FREQ_TOLERANCE_HZ:
            locked_f0 = 0.8 * locked_f0 + 0.2 * best_f0
            confidence = min(1.0, confidence + CONFIDENCE_UP)
        else:
            confidence = max(0.0, confidence - CONFIDENCE_DOWN)
            if confidence == 0.0:
                locked_f0 = best_f0
    else:
        confidence = max(0.0, confidence - CONFIDENCE_DOWN)
        if confidence == 0.0:
            locked_f0 = None

    # Визначаємо поточний стан
    if confidence >= ALARM_TRIGGER:
        curr_state = "ALARM"
    elif confidence > 0.20:
        curr_state = "TRACKING"
    else:
        curr_state = "IDLE"

    frame_counter += 1
    f0_str = f"{locked_f0:5.1f} Гц" if locked_f0 is not None else "  ---   "

    # 1. Логуємо кожну зміну стану миттєво
    if curr_state != prev_state:
        if curr_state == "ALARM":
            log_event(f"\033[91m🚨 ТРИВОГА: Дрон виявлено! | f0: {f0_str} | Індекс: {best_score:4.1f} дБ | Впевненість: {confidence*100:3.0f}%\033[0m")
        elif curr_state == "TRACKING" and prev_state == "IDLE":
            log_event(f"\033[93m🔍 Аналіз потенційної цілі... | f0: {f0_str} | Індекс: {best_score:4.1f} дБ\033[0m")
        elif curr_state == "TRACKING" and prev_state == "ALARM":
            log_event(f"\033[93m⚠️ Сигнал ослаб (утримання треку) | f0: {f0_str} | Впевненість: {confidence*100:3.0f}%\033[0m")
        elif curr_state == "IDLE":
            log_event(f"\033[92m✅ Ціль втрачено / Тиша (фон)\033[0m")
        prev_state = curr_state

    # 2. Під час активної тривоги виводимо телеметрію кожні ~0.5 с (кожні 15 кадрів)
    elif curr_state == "ALARM" and frame_counter % 15 == 0:
        log_event(f"\033[91m   ↳ Ведення цілі: f0 = {f0_str} | Індекс = {best_score:4.1f} дБ | Впевненість = {confidence*100:3.0f}%\033[0m")

print("=== ЖИВИЙ ЛОГ ДЕТЕКТОРА ДРОНІВ (МІКРОФОН MACBOOK) ===")
print("Слухаю ефір... Піднеси телефон зі звуком дрона до мікрофона.")
print("Для зупинки натисни Ctrl+C\n")
log_event("✅ Старт моніторингу (очікування сигналу...)")

try:
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=HOP_SIZE, callback=audio_callback):
        while True:
            sd.sleep(100)
except KeyboardInterrupt:
    print("\nЗупинено користувачем.")
except Exception as e:
    print(f"\nПомилка доступу до мікрофона: {e}")

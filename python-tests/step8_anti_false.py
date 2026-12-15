import sys
from datetime import datetime
import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfilt, sosfilt_zi

# --- ПАРАМЕТРИ ІЗ ЗАХИСТОМ ВІД ГОЛОСУ ТА ТИХИХ ШУМІВ ---
SAMPLE_RATE = 16000
FFT_SIZE = 1024
HOP_SIZE = 512           # ~32 мс на кадр
HIGHPASS_CUTOFF = 120.0  # Трохи підняли зріз низьких частот (120 Гц)

GUARD_BINS = 2
REF_BINS = 8
MIN_F0 = 135.0
MAX_F0 = 550.0
NUM_HARMONICS = 4

# 1. Поріг мінімальної гучності (Noise Gate), щоб не реагувати на гул у тиші
MIN_RMS_LEVEL = 0.0025   # Якщо тихіше — вважаємо абсолютною тишею

# 2. Жорсткіші вимоги до гармонік
HARMONIC_MIN_SNR = 7.0
MIN_VALID_HARMONICS = 3
SCORE_THRESHOLD = 38.0

# 3. Захист від голосу: вимагаємо ~0.55 с стабільної частоти (17 кадрів)
FREQ_TOLERANCE_HZ = 16.0
CONFIDENCE_UP = 0.05     # Повільніше накопичення (відсіює склади мови)
CONFIDENCE_DOWN = 0.08   # Швидке скидання при зміні тону голосу
ALARM_ON = 0.80          # Поріг увімкнення тривоги
ALARM_OFF = 0.45         # Поріг вимкнення тривоги (гістерезис)

sos = butter(4, HIGHPASS_CUTOFF, btype="highpass", fs=SAMPLE_RATE, output="sos")
zi = sosfilt_zi(sos) * 0.0

window = np.hanning(FFT_SIZE)
bin_hz = SAMPLE_RATE / FFT_SIZE
min_bin = int(MIN_F0 / bin_hz)
max_bin = int(MAX_F0 / bin_hz)

audio_buffer = np.zeros(FFT_SIZE, dtype=np.float32)

confidence = 0.0
locked_f0 = None
is_alarm_active = False
prev_state = "IDLE"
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
    global audio_buffer, zi, confidence, locked_f0, is_alarm_active, prev_state, frame_counter

    new_samples = indata[:, 0]
    filtered_chunk, zi = sosfilt(sos, new_samples, zi=zi)

    audio_buffer = np.roll(audio_buffer, -HOP_SIZE)
    audio_buffer[-HOP_SIZE:] = filtered_chunk

    # Перевірка абсолютного рівня гучності (RMS Noise Gate)
    rms = np.sqrt(np.mean(audio_buffer ** 2))
    best_score = 0.0
    best_f0 = 0.0

    if rms >= MIN_RMS_LEVEL:
        frame = audio_buffer * window
        spectrum_db = 20 * np.log10(np.abs(np.fft.rfft(frame)) + 1e-9)
        snr_spec = compute_cfar_snr(spectrum_db)

        for b0 in range(min_bin, max_bin + 1):
            half_bin = b0 // 2
            if half_bin >= min_bin and np.max(snr_spec[half_bin - 1 : half_bin + 2]) > 7.0:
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
            locked_f0 = 0.85 * locked_f0 + 0.15 * best_f0
            confidence = min(1.0, confidence + CONFIDENCE_UP)
        else:
            confidence = max(0.0, confidence - CONFIDENCE_DOWN)
            if confidence == 0.0:
                locked_f0 = best_f0
    else:
        confidence = max(0.0, confidence - CONFIDENCE_DOWN)
        if confidence == 0.0:
            locked_f0 = None

    # Гістерезис тривоги (вмикається на 80%, вимикається на 45%)
    if not is_alarm_active and confidence >= ALARM_ON:
        is_alarm_active = True
    elif is_alarm_active and confidence <= ALARM_OFF:
        is_alarm_active = False

    if is_alarm_active:
        curr_state = "ALARM"
    elif confidence >= 0.25:
        curr_state = "TRACKING"
    else:
        curr_state = "IDLE"

    frame_counter += 1
    f0_str = f"{locked_f0:5.1f} Гц" if locked_f0 is not None else "  ---   "

    if curr_state != prev_state:
        if curr_state == "ALARM":
            log_event(f"\033[91m🚨 ТРИВОГА: Дрон виявлено! | f0: {f0_str} | Індекс: {best_score:4.1f} дБ | Впевненість: {confidence*100:3.0f}%\033[0m")
        elif curr_state == "TRACKING" and prev_state == "IDLE":
            log_event(f"\033[93m🔍 Аналіз цілі... | f0: {f0_str} | Індекс: {best_score:4.1f} дБ | RMS: {rms:.4f}\033[0m")
        elif curr_state == "IDLE":
            log_event(f"\033[92m✅ Тиша / Фон\033[0m")
        prev_state = curr_state

    elif curr_state == "ALARM" and frame_counter % 15 == 0:
        log_event(f"\033[91m   ↳ Ведення цілі: f0 = {f0_str} | Індекс = {best_score:4.1f} дБ | Впевненість = {confidence*100:3.0f}%\033[0m")

print("=== ДЕТЕКТОР ІЗ ЗАХИСТОМ ВІД ГОЛОСУ ТА ТИХИХ ШУМІВ ===")
print("Перевір: 1) Тишу 2) Розмову вголос 3) Звук дрона з телефону")
print("Для зупинки натисни Ctrl+C\n")
log_event("✅ Старт моніторингу...")

try:
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=HOP_SIZE, callback=audio_callback):
        while True:
            sd.sleep(100)
except KeyboardInterrupt:
    print("\nЗупинено користувачем.")

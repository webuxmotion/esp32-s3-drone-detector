import numpy as np
import librosa
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt

# --- ПАРАМЕТРИ СИСТЕМИ (як на ESP32-S3) ---
AUDIO_FILE = "drone-flying.wav"
SAMPLE_RATE = 16000       # 16 кГц
FFT_SIZE = 1024           # ~64 мс на вікно (крок по частоті 15.625 Гц)
HOP_SIZE = 512            # 50% перекриття вікон (~32 мс)
HIGHPASS_CUTOFF = 110.0   # Зріз вітру нижче 110 Гц

# 1. Завантажуємо файл у 16 кГц моно
signal, sr = librosa.load(AUDIO_FILE, sr=SAMPLE_RATE, mono=True)
duration = len(signal) / sr

# 2. Фільтр верхніх частот (Батерворт 4-го порядку) для придушення вітру
sos = butter(4, HIGHPASS_CUTOFF, btype="highpass", fs=sr, output="sos")
filtered_signal = sosfilt(sos, signal)

# 3. Розрахунок спектрограми (STFT)
window = np.hanning(FFT_SIZE)
freqs = np.fft.rfftfreq(FFT_SIZE, d=1.0 / sr)

spec_raw = []
spec_filt = []
times = []

for start in range(0, len(signal) - FFT_SIZE, HOP_SIZE):
    frame_raw = signal[start : start + FFT_SIZE] * window
    frame_filt = filtered_signal[start : start + FFT_SIZE] * window
    
    db_raw = 20 * np.log10(np.abs(np.fft.rfft(frame_raw)) + 1e-9)
    db_filt = 20 * np.log10(np.abs(np.fft.rfft(frame_filt)) + 1e-9)
    
    spec_raw.append(db_raw)
    spec_filt.append(db_filt)
    times.append(start / sr)

spec_raw = np.array(spec_raw).T
spec_filt = np.array(spec_filt).T

# 4. Виводимо базову статистику в консоль
print(f"=== АНАЛІЗ ФАЙЛУ: {AUDIO_FILE} ===")
print(f"Тривалість: {duration:.2f} с | Всього кадрів: {len(times)}")
print(f"Макс. амплітуда сигналу: {np.max(np.abs(filtered_signal)):.3f}")

# Знаходимо топ-5 найгучніших частот у середньому спектрі (110 - 2500 Гц)
mean_filt = np.mean(spec_filt, axis=1)
mask = (freqs >= 110) & (freqs <= 2500)
top_indices = np.argsort(mean_filt[mask])[-5:][::-1]
top_freqs = freqs[mask][top_indices]
top_dbs = mean_filt[mask][top_indices]

print("\nТоп-5 найсильніших частотних піків у записі:")
for f, db in zip(top_freqs, top_dbs):
    print(f"  -> {f:6.1f} Гц  (рівень: {db:5.1f} дБ)")

# 5. Візуалізація: порівняння до/після фільтра + середній спектр
fig, axes = plt.subplots(3, 1, figsize=(12, 9))

axes[0].imshow(spec_raw, aspect="auto", origin="lower",
               extent=[0, times[-1], 0, sr / 2], cmap="inferno", vmin=-45, vmax=35)
axes[0].set_ylim(0, 3000)
axes[0].set_ylabel("Частота (Гц)")
axes[0].set_title("1. Сирий сигнал (внизу видно низькочастотний гул/вітер)")

axes[1].imshow(spec_filt, aspect="auto", origin="lower",
               extent=[0, times[-1], 0, sr / 2], cmap="inferno", vmin=-45, vmax=35)
axes[1].set_ylim(0, 3000)
axes[1].set_ylabel("Частота (Гц)")
axes[1].set_title(f"2. Після High-Pass фільтра ({HIGHPASS_CUTOFF} Гц) — очищені гармоніки дрона")

axes[2].plot(freqs, mean_filt, color="darkblue", linewidth=1.5)
axes[2].set_xlim(0, 3000)
axes[2].set_xlabel("Частота (Гц)")
axes[2].set_ylabel("Середній рівень (дБ)")
axes[2].set_title("3. Усереднений частотний портрет запису")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

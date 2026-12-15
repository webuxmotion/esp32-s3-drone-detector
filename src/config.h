#pragma once

// --- ПІНИ ПІДКЛЮЧЕННЯ I2S МІКРОФОНА (INMP441 / ICS-43434) ---
#define I2S_WS_PIN        4   // LRCL / WS
#define I2S_SCK_PIN       5   // BCLK / SCK
#define I2S_SD_PIN        6   // DOUT / SD

// --- ПАРАМЕТРИ АУДІО ТА FFT ---
#define SAMPLE_RATE       16000
#define FFT_SIZE          1024
#define HOP_SIZE          512     // ~32 мс на кадр (перекриття 50%)
#define HIGHPASS_CUTOFF   120.0   // Зріз низькочастотного шуму (вітер/гул)

// --- ПАРАМЕТРИ CFAR ТА ПОШУКУ ГАРМОНІК ---
#define GUARD_BINS        2
#define REF_BINS          8
#define MIN_F0            135.0   // Мінімальна базова частота (Гц)
#define MAX_F0            550.0   // Максимальна базова частота (Гц)
#define NUM_HARMONICS     4       // Кількість гармонік для перевірки

// --- ПОРОГИ ЧУТЛИВОСТІ ---
#define ABS_MIN_RMS       0.0012  // Мінімальний фізичний поріг мікрофона
#define RMS_MULTIPLIER    1.45    // Множник перевищення над фоновим шумом
#define HARMONIC_MIN_SNR  6.0     // Мінімальний SNR для зарахування гармоніки (дБ)
#define MIN_VALID_HARM    3       // Мінімум підтверджених гармонік
#define SCORE_THRESHOLD   35.0    // Загальний поріг індексу для захоплення цілі

// --- ТРЕКІНГ ТА ГІСТЕРЕЗИС ТРИВОГИ ---
#define FREQ_TOLERANCE_HZ 16.0    // Допуск відхилення частоти при веденні цілі
#define CONFIDENCE_UP     0.055   // Швидкість набору впевненості (~0.5 с до тривоги)
#define CONFIDENCE_DOWN   0.07    // Швидкість спаду впевненості
#define ALARM_ON          0.80    // Поріг увімкнення тривоги (80%)
#define ALARM_OFF         0.45    // Поріг вимкнення тривоги (45%)

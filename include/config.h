#pragma once

// --- Піни I2S MEMS-мікрофона (INMP441 / ICS-43434) ---
#define I2S_WS_PIN      4   // LRCL / WS
#define I2S_SCK_PIN     5   // BCLK / SCK
#define I2S_SD_PIN      6   // DOUT / SD

// --- Піни SPI microSD-карти ---
#define SD_CS_PIN       10  // CS
#define SD_MOSI_PIN     11  // MOSI (DI)
#define SD_CLK_PIN      12  // SCK (CLK)
#define SD_MISO_PIN     13  // MISO (DO)

// --- Керування записом та індикація ---
#define RECORD_BTN_PIN  14  // Кнопка старту/зупинки запису (підтягнута до VCC, замикання на GND)
#define STATUS_LED_PIN  2   // Зовнішній світлодіод статусу запису (або вбудований, якщо є)

// --- Налаштування аудіо та БПФ (FFT) ---
#define SAMPLE_RATE     16000  // 16 кГц (покриває діапазон до 8 кГц)
#define SAMPLES         1024   // Розмір буфера FFT (ступінь двійки)
#define I2S_PORT        I2S_NUM_0

// Діапазон частот, характерний для гвинтів дронів (Гц)
#define DRONE_MIN_FREQ  120.0
#define DRONE_MAX_FREQ  2500.0

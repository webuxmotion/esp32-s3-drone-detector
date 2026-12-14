#include <Arduino.h>
#include <driver/i2s.h>
#include <arduinoFFT.h>
#include "config.h"
#include "wav_recorder.h"

double vReal[SAMPLES];
double vImag[SAMPLES];
int32_t rawSamples[SAMPLES];
int16_t pcmSamples[SAMPLES];

ArduinoFFT<double> FFT = ArduinoFFT<double>(vReal, vImag, SAMPLES, SAMPLE_RATE);
WavRecorder recorder;

bool lastBtnState = HIGH;
unsigned long lastDebounceTime = 0;
unsigned long lastPrintTime = 0;

void setupI2S() {
    const i2s_config_t i2s_config = {
        .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
        .sample_rate = SAMPLE_RATE,
        .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
        .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT, // L/R пін мікрофона на GND
        .communication_format = I2S_COMM_FORMAT_STAND_I2S,
        .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
        .dma_buf_count = 6,
        .dma_buf_len = 512,
        .use_apll = false,
        .tx_desc_auto_clear = false,
        .fixed_mclk = 0
    };

    const i2s_pin_config_t pin_config = {
        .bck_io_num = I2S_SCK_PIN,
        .ws_io_num = I2S_WS_PIN,
        .data_out_num = I2S_PIN_NO_CHANGE,
        .data_in_num = I2S_SD_PIN
    };

    if (i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL) != ESP_OK) {
        Serial.println("Помилка ініціалізації I2S драйвера!");
        while (true) delay(1000);
    }

    if (i2s_set_pin(I2S_PORT, &pin_config) != ESP_OK) {
        Serial.println("Помилка налаштування пінів I2S!");
        while (true) delay(1000);
    }

    i2s_zero_dma_buffer(I2S_PORT);
}

void toggleRecording() {
    if (!recorder.isSdReady()) {
        Serial.println("[SD] Карта пам'яті не ініціалізована!");
        return;
    }

    if (!recorder.isRecording()) {
        if (recorder.startRecording(SAMPLE_RATE)) {
            digitalWrite(STATUS_LED_PIN, HIGH);
            Serial.printf("[REC] Запис розпочато -> %s\n", recorder.getCurrentFileName().c_str());
        } else {
            Serial.println("[REC] Не вдалося створити файл!");
        }
    } else {
        uint32_t duration = recorder.getRecordedSeconds();
        recorder.stopRecording();
        digitalWrite(STATUS_LED_PIN, LOW);
        Serial.printf("[REC] Запис збережено (%lu сек) -> %s\n", duration, recorder.getCurrentFileName().c_str());
    }
}

void handleControls() {
    // 1. Обробка фізичної кнопки (замикання GPIO 14 на GND)
    bool currentBtn = digitalRead(RECORD_BTN_PIN);
    if (currentBtn != lastBtnState) {
        lastDebounceTime = millis();
    }
    if ((millis() - lastDebounceTime) > 50) {
        static bool buttonPressed = false;
        if (currentBtn == LOW && !buttonPressed) {
            buttonPressed = true;
            toggleRecording();
        } else if (currentBtn == HIGH) {
            buttonPressed = false;
        }
    }
    lastBtnState = currentBtn;

    // 2. Обробка команд з Serial Monitor ('r' - старт/стоп запису)
    if (Serial.available()) {
        char cmd = Serial.read();
        if (cmd == 'r' || cmd == 'R') {
            toggleRecording();
        }
    }
}

void setup() {
    Serial.begin(115200);
    pinMode(RECORD_BTN_PIN, INPUT_PULLUP);
    pinMode(STATUS_LED_PIN, OUTPUT);
    digitalWrite(STATUS_LED_PIN, LOW);

    delay(1500);
    Serial.println("=== ESP32-S3 Acoustic Drone Detector + WAV Recorder ===");

    setupI2S();
    Serial.println("[I2S] Мікрофон готовий.");

    if (recorder.begin(SD_CS_PIN, SD_CLK_PIN, SD_MISO_PIN, SD_MOSI_PIN)) {
        Serial.println("[SD] microSD-карта підключена. Папка /records готова.");
    } else {
        Serial.println("[SD] ПОМИЛКА: microSD-карту не знайдено! Перевірте підключення.");
    }

    Serial.println("Керування: натисніть кнопку (GPIO 14 -> GND) або відправте 'r' у Serial для запису.");
}

void loop() {
    handleControls();

    size_t bytesRead = 0;
    esp_err_t result = i2s_read(I2S_PORT, &rawSamples, sizeof(rawSamples), &bytesRead, portMAX_DELAY);

    if (result == ESP_OK && bytesRead > 0) {
        int samplesRead = bytesRead / sizeof(int32_t);
        double mean = 0;

        // Конвертуємо 32-бітний I2S фрейм у 16-бітний PCM (з підсиленням для MEMS-мікрофона)
        for (int i = 0; i < samplesRead; i++) {
            int32_t val = rawSamples[i] >> 12; // Зсув на 12 біт дає хороший рівень гучності для INMP441/ICS-43434
            if (val > 32767) val = 32767;
            if (val < -32768) val = -32768;

            pcmSamples[i] = (int16_t)val;
            vReal[i] = (double)val;
            vImag[i] = 0.0;
            mean += vReal[i];
        }

        // Якщо активний запис — одразу пишемо сирий PCM на microSD
        if (recorder.isRecording()) {
            recorder.writeSamples(pcmSamples, samplesRead);
        }

        // Прибираємо DC offset та виконуємо FFT для моніторингу спектру в реальному часі
        mean /= samplesRead;
        for (int i = 0; i < samplesRead; i++) {
            vReal[i] -= mean;
        }

        FFT.windowing(FFTWindow::Hamming, FFTDirection::Forward);
        FFT.compute(FFTDirection::Forward);
        FFT.complexToMagnitude();

        double maxMag = 0;
        double peakFreq = 0;
        int minBin = (int)(DRONE_MIN_FREQ * SAMPLES / SAMPLE_RATE);
        int maxBin = (int)(DRONE_MAX_FREQ * SAMPLES / SAMPLE_RATE);

        for (int i = minBin; i <= maxBin && i < (SAMPLES / 2); i++) {
            if (vReal[i] > maxMag) {
                maxMag = vReal[i];
                peakFreq = (i * 1.0 * SAMPLE_RATE) / SAMPLES;
            }
        }

        // Виводимо телеметрію кожні 250 мс, щоб не засмічувати Serial
        if (millis() - lastPrintTime >= 250) {
            lastPrintTime = millis();
            if (recorder.isRecording()) {
                Serial.printf("[REC %3lus] Peak: %7.1f Hz | Mag: %9.1f\n",
                              recorder.getRecordedSeconds(), peakFreq, maxMag);
            } else {
                Serial.printf("[IDLE]     Peak: %7.1f Hz | Mag: %9.1f\n", peakFreq, maxMag);
            }
        }
    }
}

#include <Arduino.h>
#include "config.h"
#include "audio_input.h"
#include "drone_detector.h"

AudioInput mic;
DroneDetector detector;
double audioChunk[HOP_SIZE];

void setup() {
    Serial.begin(115200);

    // Очікуємо підключення нативного USB CDC (до 3 сек), щоб не пропустити перші логи
    unsigned long startWait = millis();
    while (!Serial && (millis() - startWait < 3000)) {
        delay(10);
    }

    Serial.println("=== ДЕТЕКТОР ІЗ АДАПТИВНОЮ ЧУТЛИВІСТЮ (ESP32-S3) ===");

    if (!mic.begin()) {
        Serial.println("[ПОМИЛКА] Не вдалося ініціалізувати I2S мікрофон!");
        while (true) delay(1000);
    }

    detector.begin();

    Serial.println("Помовчи 3 секунди для калібрування фону, потім увімкни звук дрона.");
    Serial.println("[0 мс] ✅ Старт моніторингу...");
}

void loop() {
    // 1. Отримуємо чергову порцію звуку (512 семплів / ~32 мс)
    if (!mic.readChunk(audioChunk, HOP_SIZE)) {
        return;
    }

    // 2. Проганяємо через математичний детектор
    DetectionResult res = detector.process(audioChunk, HOP_SIZE);

    // 3. Виводимо події детекції
    if (res.stateChanged) {
        if (res.state == STATE_ALARM) {
            Serial.printf("[%lu мс] 🚨 ТРИВОГА: Дрон виявлено! | f0: %5.1f Гц | Індекс: %4.1f дБ | Впевненість: %3.0f%%\n",
                          millis(), res.f0, res.score, res.confidence * 100.0);
        } else if (res.state == STATE_TRACKING) {
            Serial.printf("[%lu мс] 🔍 Аналіз цілі... | f0: %5.1f Гц | RMS: %.4f (поріг: %.4f)\n",
                          millis(), res.f0, res.rms, res.dynamicGate);
        } else {
            Serial.printf("[%lu мс] ✅ Тиша / Фон (базовий шум RMS: %.4f)\n",
                          millis(), res.bgRms);
        }
    } else if (res.state == STATE_ALARM && (res.frameCount % 15 == 0)) {
        Serial.printf("[%lu мс]    ↳ Ведення цілі: f0 = %5.1f Гц | Індекс = %4.1f дБ | Впевненість = %3.0f%%\n",
                      millis(), res.f0, res.score, res.confidence * 100.0);
    }
}

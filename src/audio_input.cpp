#include "audio_input.h"

bool AudioInput::begin() {
    // 1. Створюємо стандартний канал прийому I2S_NUM_0 у режимі Master
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = 6;
    chan_cfg.dma_frame_num = HOP_SIZE;

    if (i2s_new_channel(&chan_cfg, NULL, &_rxHandle) != ESP_OK) {
        return false;
    }

    // 2. Налаштовуємо формат Philips I2S, 32 біти, моно (лівий канал, L/R на GND)
    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = (gpio_num_t)I2S_SCK_PIN,
            .ws = (gpio_num_t)I2S_WS_PIN,
            .dout = I2S_GPIO_UNUSED,
            .din = (gpio_num_t)I2S_SD_PIN,
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false,
            },
        },
    };
    // Явно вказуємо читати лише лівий слот (коли пін L/R на мікрофоні замкнутий на GND)
    std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

    if (i2s_channel_init_std_mode(_rxHandle, &std_cfg) != ESP_OK) {
        return false;
    }

    if (i2s_channel_enable(_rxHandle) != ESP_OK) {
        return false;
    }

    return true;
}

bool AudioInput::readChunk(double* outBuffer, size_t samplesCount) {
    if (!_rxHandle || samplesCount > HOP_SIZE) return false;

    size_t bytesRead = 0;
    size_t bytesToRead = samplesCount * sizeof(int32_t);
    esp_err_t result = i2s_channel_read(_rxHandle, _rawBuffer, bytesToRead, &bytesRead, portMAX_DELAY);

    if (result != ESP_OK || bytesRead < bytesToRead) {
        return false;
    }

    for (size_t i = 0; i < samplesCount; i++) {
        // Зсув на 12 біт для підсилення сигналу MEMS-мікрофона до 16-бітного діапазону
        int32_t val = _rawBuffer[i] >> 12;
        if (val > 32767) val = 32767;
        if (val < -32768) val = -32768;

        // Нормалізація у [-1.0, 1.0] для математичного аналізу
        outBuffer[i] = (double)val / 32768.0;
    }

    return true;
}

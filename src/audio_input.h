#pragma once
#include <Arduino.h>
#include <driver/i2s_std.h>
#include "config.h"

class AudioInput {
public:
    bool begin();
    bool readChunk(double* outBuffer, size_t samplesCount);

private:
    i2s_chan_handle_t _rxHandle = NULL;
    int32_t _rawBuffer[HOP_SIZE];
};

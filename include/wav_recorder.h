#pragma once
#include <Arduino.h>
#include <FS.h>
#include <SD.h>

class WavRecorder {
public:
    bool begin(uint8_t csPin, uint8_t sckPin, uint8_t misoPin, uint8_t mosiPin);
    bool startRecording(uint32_t sampleRate);
    void writeSamples(const int16_t* samples, size_t count);
    void stopRecording();
    bool isRecording() const { return _recording; }
    bool isSdReady() const { return _sdReady; }
    String getCurrentFileName() const { return _fileName; }
    uint32_t getRecordedSeconds() const;

private:
    bool _sdReady = false;
    bool _recording = false;
    File _file;
    String _fileName;
    uint32_t _dataBytesWritten = 0;
    uint32_t _sampleRate = 16000;

    void writeWavHeader(File& file, uint32_t sampleRate, uint32_t dataSize);
    String generateNextFileName();
};

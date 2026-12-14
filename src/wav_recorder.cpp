#include "wav_recorder.h"
#include <SPI.h>

struct WavHeader {
    char riff[4] = {'R', 'I', 'F', 'F'};
    uint32_t fileSize;
    char wave[4] = {'W', 'A', 'V', 'E'};
    char fmt[4] = {'f', 'm', 't', ' '};
    uint32_t fmtSize = 16;
    uint16_t audioFormat = 1;      // PCM
    uint16_t numChannels = 1;      // Mono
    uint32_t sampleRate;
    uint32_t byteRate;
    uint16_t blockAlign = 2;       // 16-bit mono = 2 bytes
    uint16_t bitsPerSample = 16;
    char data[4] = {'d', 'a', 't', 'a'};
    uint32_t dataSize;
};

bool WavRecorder::begin(uint8_t csPin, uint8_t sckPin, uint8_t misoPin, uint8_t mosiPin) {
    SPI.begin(sckPin, misoPin, mosiPin, csPin);
    if (!SD.begin(csPin, SPI, 20000000)) { // 20 МГц для стабільного швидкого запису
        _sdReady = false;
        return false;
    }
    if (!SD.exists("/records")) {
        SD.mkdir("/records");
    }
    _sdReady = true;
    return true;
}

String WavRecorder::generateNextFileName() {
    char path[32];
    for (int i = 1; i < 10000; i++) {
        snprintf(path, sizeof(path), "/records/drone_%04d.wav", i);
        if (!SD.exists(path)) {
            return String(path);
        }
    }
    return "/records/drone_overflow.wav";
}

void WavRecorder::writeWavHeader(File& file, uint32_t sampleRate, uint32_t dataSize) {
    WavHeader header;
    header.sampleRate = sampleRate;
    header.byteRate = sampleRate * 2;
    header.dataSize = dataSize;
    header.fileSize = dataSize + sizeof(WavHeader) - 8;

    file.seek(0);
    file.write((const uint8_t*)&header, sizeof(WavHeader));
}

bool WavRecorder::startRecording(uint32_t sampleRate) {
    if (!_sdReady || _recording) return false;

    _sampleRate = sampleRate;
    _fileName = generateNextFileName();
    _file = SD.open(_fileName, FILE_WRITE);
    if (!_file) {
        return false;
    }

    _dataBytesWritten = 0;
    writeWavHeader(_file, _sampleRate, 0);
    _recording = true;
    return true;
}

void WavRecorder::writeSamples(const int16_t* samples, size_t count) {
    if (!_recording || !_file) return;
    size_t bytesToWrite = count * sizeof(int16_t);
    size_t written = _file.write((const uint8_t*)samples, bytesToWrite);
    _dataBytesWritten += written;
}

void WavRecorder::stopRecording() {
    if (!_recording) return;
    _recording = false;
    if (_file) {
        writeWavHeader(_file, _sampleRate, _dataBytesWritten);
        _file.flush();
        _file.close();
    }
}

uint32_t WavRecorder::getRecordedSeconds() const {
    if (_sampleRate == 0) return 0;
    return _dataBytesWritten / (_sampleRate * sizeof(int16_t));
}

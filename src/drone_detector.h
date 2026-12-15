#pragma once
#include <Arduino.h>
#include <arduinoFFT.h>
#include "config.h"

enum DetectorState {
    STATE_IDLE = 0,
    STATE_TRACKING = 1,
    STATE_ALARM = 2
};

struct DetectionResult {
    DetectorState state;
    bool stateChanged;
    double f0;
    double score;
    double confidence;
    double rms;
    double dynamicGate;
    double bgRms;
    uint32_t frameCount;
};

class DroneDetector {
public:
    DroneDetector();
    void begin();
    DetectionResult process(const double* newSamples, size_t samplesCount);

private:
    struct Biquad {
        double b0, b1, b2, a1, a2;
        double z1 = 0.0, z2 = 0.0;
        void setHighpass(double fs, double fc, double Q);
        double process(double in);
    };

    void computeCfarSnr();

    ArduinoFFT<double> _fft;
    double _vReal[FFT_SIZE];
    double _vImag[FFT_SIZE];
    double _audioBuffer[FFT_SIZE];
    double _filteredChunk[HOP_SIZE];
    double _spectrumDb[FFT_SIZE / 2];
    double _snrSpec[FFT_SIZE / 2];

    Biquad _hpfStage1;
    Biquad _hpfStage2;

    const double _binHz;
    const int _minBin;
    const int _maxBin;

    double _confidence;
    double _lockedF0;
    bool _isAlarmActive;
    DetectorState _prevState;
    uint32_t _frameCounter;
    double _bgRms;
};

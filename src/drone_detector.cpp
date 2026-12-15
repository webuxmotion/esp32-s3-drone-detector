#include "drone_detector.h"
#include <math.h>
#include <string.h>

void DroneDetector::Biquad::setHighpass(double fs, double fc, double Q) {
    double w0 = 2.0 * M_PI * fc / fs;
    double cos_w0 = cos(w0);
    double alpha = sin(w0) / (2.0 * Q);
    double a0 = 1.0 + alpha;

    b0 = ((1.0 + cos_w0) / 2.0) / a0;
    b1 = -(1.0 + cos_w0) / a0;
    b2 = ((1.0 + cos_w0) / 2.0) / a0;
    a1 = (-2.0 * cos_w0) / a0;
    a2 = (1.0 - alpha) / a0;
    z1 = 0.0;
    z2 = 0.0;
}

double DroneDetector::Biquad::process(double in) {
    double out = b0 * in + z1;
    z1 = b1 * in - a1 * out + z2;
    z2 = b2 * in - a2 * out;
    return out;
}

DroneDetector::DroneDetector()
    : _fft(_vReal, _vImag, FFT_SIZE, SAMPLE_RATE),
      _binHz((double)SAMPLE_RATE / FFT_SIZE),
      _minBin((int)(MIN_F0 / ((double)SAMPLE_RATE / FFT_SIZE))),
      _maxBin((int)(MAX_F0 / ((double)SAMPLE_RATE / FFT_SIZE))),
      _confidence(0.0),
      _lockedF0(-1.0),
      _isAlarmActive(false),
      _prevState(STATE_IDLE),
      _frameCounter(0),
      _bgRms(0.003) {}

void DroneDetector::begin() {
    // ФВЧ Баттерворта 4-го порядку (Q1 = 0.5412, Q2 = 1.3066)
    _hpfStage1.setHighpass(SAMPLE_RATE, HIGHPASS_CUTOFF, 0.54119610);
    _hpfStage2.setHighpass(SAMPLE_RATE, HIGHPASS_CUTOFF, 1.30656296);

    memset(_audioBuffer, 0, sizeof(_audioBuffer));
    _confidence = 0.0;
    _lockedF0 = -1.0;
    _isAlarmActive = false;
    _prevState = STATE_IDLE;
    _frameCounter = 0;
    _bgRms = 0.003;
}

void DroneDetector::computeCfarSnr() {
    int n = FFT_SIZE / 2;
    int pad = GUARD_BINS + REF_BINS;
    memset(_snrSpec, 0, sizeof(_snrSpec));

    for (int i = pad; i < n - pad; i++) {
        double noise_sum = 0.0;
        for (int j = i - pad; j < i - GUARD_BINS; j++) {
            noise_sum += _spectrumDb[j];
        }
        for (int j = i + GUARD_BINS + 1; j <= i + pad; j++) {
            noise_sum += _spectrumDb[j];
        }
        double local_noise = noise_sum / (2.0 * REF_BINS);
        double val = _spectrumDb[i] - local_noise;
        _snrSpec[i] = (val > 0.0) ? val : 0.0;
    }
}

DetectionResult DroneDetector::process(const double* newSamples, size_t samplesCount) {
    // 1. Фільтрація вхідного блоку (ФВЧ 120 Гц)
    for (size_t i = 0; i < samplesCount; i++) {
        double f1 = _hpfStage1.process(newSamples[i]);
        _filteredChunk[i] = _hpfStage2.process(f1);
    }

    // 2. Зсув кільцевого буфера (перекриття вікон)
    memmove(_audioBuffer, &_audioBuffer[samplesCount], (FFT_SIZE - samplesCount) * sizeof(double));
    memcpy(&_audioBuffer[FFT_SIZE - samplesCount], _filteredChunk, samplesCount * sizeof(double));

    // 3. Розрахунок RMS
    double sum_sq = 0.0;
    for (int i = 0; i < FFT_SIZE; i++) {
        sum_sq += _audioBuffer[i] * _audioBuffer[i];
    }
    double rms = sqrt(sum_sq / FFT_SIZE);

    // Плавне оновлення фонового шуму в режимі IDLE
    if (_prevState == STATE_IDLE) {
        if (rms < _bgRms) {
            _bgRms = 0.90 * _bgRms + 0.10 * rms;
        } else {
            _bgRms = 0.99 * _bgRms + 0.01 * rms;
        }
    }

    double dynamic_gate = fmax(ABS_MIN_RMS, _bgRms * RMS_MULTIPLIER);
    double best_score = 0.0;
    double best_f0 = 0.0;

    // 4. Спектральний аналіз (якщо гучність перевищує поріг)
    if (rms >= dynamic_gate) {
        memcpy(_vReal, _audioBuffer, sizeof(_audioBuffer));
        memset(_vImag, 0, sizeof(_vImag));

        _fft.windowing(FFTWindow::Hann, FFTDirection::Forward);
        _fft.compute(FFTDirection::Forward);
        _fft.complexToMagnitude();

        for (int i = 0; i < FFT_SIZE / 2; i++) {
            _spectrumDb[i] = 20.0 * log10(_vReal[i] + 1e-9);
        }

        computeCfarSnr();

        // Пошук гармонійного ряду (f0)
        for (int b0 = _minBin; b0 <= _maxBin; b0++) {
            int half_bin = b0 / 2;
            if (half_bin >= _minBin) {
                double max_half = fmax(_snrSpec[half_bin - 1], fmax(_snrSpec[half_bin], _snrSpec[half_bin + 1]));
                if (max_half > 6.5) continue;
            }

            double score = 0.0;
            int valid_harmonics = 0;

            for (int h = 1; h <= NUM_HARMONICS; h++) {
                int target_bin = b0 * h;
                if (target_bin + 1 >= FFT_SIZE / 2) break;

                double h_snr = fmax(_snrSpec[target_bin - 1], fmax(_snrSpec[target_bin], _snrSpec[target_bin + 1]));
                if (h_snr >= HARMONIC_MIN_SNR) {
                    valid_harmonics++;
                }
                score += h_snr;
            }

            if (valid_harmonics >= MIN_VALID_HARM && score > best_score) {
                best_score = score;
                best_f0 = b0 * _binHz;
            }
        }
    }

    // 5. Frequency Lock та гістерезис
    if (best_score >= SCORE_THRESHOLD) {
        if (_lockedF0 < 0.0) {
            _lockedF0 = best_f0;
            _confidence = CONFIDENCE_UP;
        } else if (fabs(best_f0 - _lockedF0) <= FREQ_TOLERANCE_HZ) {
            _lockedF0 = 0.85 * _lockedF0 + 0.15 * best_f0;
            _confidence = fmin(1.0, _confidence + CONFIDENCE_UP);
        } else {
            _confidence = fmax(0.0, _confidence - CONFIDENCE_DOWN);
            if (_confidence == 0.0) _lockedF0 = best_f0;
        }
    } else {
        _confidence = fmax(0.0, _confidence - CONFIDENCE_DOWN);
        if (_confidence == 0.0) _lockedF0 = -1.0;
    }

    if (!_isAlarmActive && _confidence >= ALARM_ON) {
        _isAlarmActive = true;
    } else if (_isAlarmActive && _confidence <= ALARM_OFF) {
        _isAlarmActive = false;
    }

    DetectorState curr_state = STATE_IDLE;
    if (_isAlarmActive) {
        curr_state = STATE_ALARM;
    } else if (_confidence >= 0.40) {
        curr_state = STATE_TRACKING;
    }

    bool changed = (curr_state != _prevState);
    _prevState = curr_state;
    _frameCounter++;

    DetectionResult res;
    res.state = curr_state;
    res.stateChanged = changed;
    res.f0 = _lockedF0;
    res.score = best_score;
    res.confidence = _confidence;
    res.rms = rms;
    res.dynamicGate = dynamic_gate;
    res.bgRms = _bgRms;
    res.frameCount = _frameCounter;

    return res;
}

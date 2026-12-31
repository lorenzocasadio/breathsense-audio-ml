# BreathSense

### Acoustic Respiratory Monitoring Using Consumer Bluetooth Headsets and Machine Learning

## Overview

BreathSense is a biomedical engineering project investigating
the feasibility of estimating respiratory parameters from
acoustic signals acquired using consumer-grade Bluetooth earbuds.

The project combines digital signal processing, audio feature
extraction and supervised machine learning.

## Objectives

- Acquire respiratory sounds using Bluetooth microphones.
- Characterize respiratory acoustic signals.
- Develop a signal processing pipeline for respiratory event detection.
- Train and evaluate machine learning classifiers.
- Estimate respiratory parameters.
- Develop an interactive visualization dashboard.

## Target Respiratory Parameters

- Respiratory rate (breaths/min)
- Respiratory cycle duration (s)
- Breathing variability (%)
- Inspiratory duration (s)
- Expiratory duration (s)
- Inspiratory-to-expiratory ratio (I:E)

## Hardware

- Soundcore P20i Bluetooth earbuds
- Windows PC

## Planned Technologies

- Python
- NumPy
- SciPy
- Librosa
- Scikit-learn
- Pandas
- Matplotlib
- Streamlit

## Preliminary Experimental Results

A 60-second respiratory recording was acquired using
Soundcore P20i Bluetooth earbuds through Windows WASAPI.

### Acquisition specifications

| Parameter | Value |
|---|---|
| Sampling frequency | 16 kHz |
| Audio resolution | PCM 16-bit |
| Channels | Mono |
| Recording duration | 60 seconds |
| Manual respiratory rate | 13 breaths/min |

### Signal characterization

![Respiratory signal](results/figures/respiratory_signal.png)

### Harmonic analysis

Spectral analysis revealed a respiratory fundamental
frequency of approximately 0.212 Hz and a dominant
second harmonic at approximately 0.422 Hz.

![Harmonic analysis](results/figures/harmonic_analysis.png)

The dominant second harmonic resulted in respiratory
rate overestimation when selecting the strongest
spectral component.

### Algorithm comparison

![Algorithm comparison](results/figures/algorithm_comparison.png)

Autocorrelation estimated a respiratory rate of
12.698 breaths/min, with an absolute error of
0.302 breaths/min relative to the manual reference.

These results represent a preliminary single-participant,
single-recording feasibility experiment.

## Development Roadmap

- [x] Bluetooth audio acquisition
- [x] Signal quality assessment
- [x] RMS envelope extraction
- [x] Automatic peak detection
- [x] Autocorrelation analysis
- [x] FFT and Welch spectral analysis
- [x] Harmonic analysis
- [ ] Multi-session dataset acquisition
- [ ] Respiratory phase annotation
- [ ] Acoustic feature extraction
- [ ] Machine learning classification
- [ ] Independent performance evaluation
- [ ] Interactive dashboard

## Disclaimer

This project is intended for educational and experimental purposes only. 
It is not a validated medical device and must not be used for clinical decision-making.
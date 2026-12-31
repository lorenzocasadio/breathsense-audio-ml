"""
BreathSense — Audio Acquisition Module

Acquisition and storage of respiratory acoustic signals
using consumer Bluetooth microphones.
"""

import json
import time

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import soundfile as sf


# ============================================================
# ACQUISITION CONFIGURATION
# ============================================================

DEVICE_ID = 14
SAMPLING_RATE = 16000
CHANNELS = 1
DURATION = 60
COUNTDOWN = 5

PARTICIPANT_ID = "S01"
RECORDING_TYPE = "normal_breathing"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"


# ============================================================
# COUNTDOWN
# ============================================================

def countdown(seconds: int) -> None:
    """Display a countdown before starting acquisition."""

    print("\nPrepare for recording.")

    for remaining in range(seconds, 0, -1):
        print(f"Starting in {remaining}...")
        time.sleep(1)


# ============================================================
# AUDIO ACQUISITION
# ============================================================

def record_audio(
    device_id: int,
    sampling_rate: int,
    duration: float
) -> np.ndarray:
    """Record a mono audio signal."""

    sd.check_input_settings(
        device=device_id,
        channels=CHANNELS,
        samplerate=sampling_rate,
        dtype="float32"
    )

    number_samples = int(sampling_rate * duration)

    print("\nRECORDING STARTED")

    audio = sd.rec(
        frames=number_samples,
        samplerate=sampling_rate,
        channels=CHANNELS,
        dtype="float32",
        device=device_id
    )

    status = sd.wait()

    if status:
        print(f"Audio stream warning: {status}")

    print("RECORDING COMPLETED")

    return audio.flatten()


# ============================================================
# SIGNAL QUALITY METRICS
# ============================================================

def calculate_signal_metrics(
    audio: np.ndarray
) -> dict:
    """Calculate basic signal quality indicators."""

    audio = audio.astype(np.float64)

    rms = np.sqrt(np.mean(audio ** 2))

    peak = np.max(np.abs(audio))

    rms_dbfs = 20 * np.log10(max(rms, 1e-12))

    peak_dbfs = 20 * np.log10(max(peak, 1e-12))

    dc_offset = np.mean(audio)

    clipping_percentage = (
        np.mean(np.abs(audio) >= 0.999) * 100
    )

    zero_percentage = (
        np.mean(audio == 0) * 100
    )

    crest_factor = peak / rms if rms > 0 else None

    metrics = {
        "rms": float(rms),
        "rms_dbfs": float(rms_dbfs),
        "peak_amplitude": float(peak),
        "peak_dbfs": float(peak_dbfs),
        "dc_offset": float(dc_offset),
        "clipping_percentage": float(clipping_percentage),
        "zero_percentage": float(zero_percentage),
        "crest_factor": (
            float(crest_factor)
            if crest_factor is not None
            else None
        )
    }

    return metrics


# ============================================================
# DATA STORAGE
# ============================================================

def save_recording(
    audio: np.ndarray,
    sampling_rate: int,
    device_id: int,
    metrics: dict
) -> None:
    """Save audio and acquisition metadata."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    filename = (
        f"{PARTICIPANT_ID}_"
        f"{RECORDING_TYPE}_"
        f"{timestamp}"
    )

    audio_path = OUTPUT_DIR / f"{filename}.wav"
    metadata_path = OUTPUT_DIR / f"{filename}.json"

    device = sd.query_devices(device_id, "input")

    host_api = sd.query_hostapis(
        device["hostapi"]
    )["name"]

    sf.write(
        audio_path,
        audio,
        sampling_rate,
        subtype="PCM_16"
    )

    metadata = {
        "participant_id": PARTICIPANT_ID,
        "recording_type": RECORDING_TYPE,
        "saved_at": timestamp,
        "device_name": device["name"],
        "device_id": device_id,
        "host_api": host_api,
        "sampling_rate_hz": sampling_rate,
        "duration_seconds": len(audio) / sampling_rate,
        "number_samples": len(audio),
        "channels": CHANNELS,
        "format": "WAV",
        "subtype": "PCM_16",
        "signal_metrics": metrics
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"\nAudio saved: {audio_path.name}")
    print(f"Metadata saved: {metadata_path.name}")


# ============================================================
# SIGNAL VISUALIZATION
# ============================================================

def plot_waveform(
    audio: np.ndarray,
    sampling_rate: int
) -> None:
    """Plot the acquired audio waveform."""

    time_axis = np.arange(len(audio)) / sampling_rate

    fig, ax = plt.subplots(figsize=(15, 5))

    ax.plot(
        time_axis,
        audio,
        color="#007C83",
        linewidth=0.6
    )

    ax.set_title(
        "BreathSense — Raw Respiratory Acoustic Signal",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Amplitude [FS]")

    ax.set_xlim(0, len(audio) / sampling_rate)

    ax.grid(
        True,
        alpha=0.3,
        linestyle="--"
    )

    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("\n" + "=" * 60)
    print("BREATHSENSE — AUDIO ACQUISITION")
    print("=" * 60)

    device = sd.query_devices(DEVICE_ID, "input")

    if "p20i" not in device["name"].lower():
        raise RuntimeError(
            "Selected device is not the Soundcore P20i. "
            "Run audio_devices.py again."
        )

    print(f"\nMicrophone: {device['name']}")
    print(f"Sampling rate: {SAMPLING_RATE} Hz")
    print(f"Duration: {DURATION} seconds")
    print(f"Recording type: {RECORDING_TYPE}")
    print(f"Participant: {PARTICIPANT_ID}")

    countdown(COUNTDOWN)

    audio = record_audio(
        DEVICE_ID,
        SAMPLING_RATE,
        DURATION
    )

    metrics = calculate_signal_metrics(audio)

    print("\nSIGNAL QUALITY METRICS")
    print("-" * 40)

    for name, value in metrics.items():
        if value is not None:
            print(f"{name:<25} {value:.6f}")
        else:
            print(f"{name:<25} Undefined")

    if metrics["clipping_percentage"] > 0:
        print("\nWARNING: Possible signal clipping.")

    if metrics["zero_percentage"] > 90:
        print("\nWARNING: Signal is predominantly zero.")

    save_recording(
        audio,
        SAMPLING_RATE,
        DEVICE_ID,
        metrics
    )

    plot_waveform(audio, SAMPLING_RATE)


if __name__ == "__main__":
    main()
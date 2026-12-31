"""
BreathSense — Audio Device Inspection

Identify available audio input devices and evaluate
supported sampling frequencies.

Author: Your Name
"""

import sounddevice as sd
import pandas as pd


SAMPLING_RATES = [
    8000,
    16000,
    22050,
    32000,
    44100,
    48000
]


def list_input_devices() -> pd.DataFrame:
    """
    Retrieve available audio input devices.

    Returns
    -------
    pd.DataFrame
        Audio input devices and their characteristics.
    """

    devices = sd.query_devices()
    #This retrieves the audio devices exposed to Python through PortAudio.
    
    host_apis = sd.query_hostapis()

    input_devices = []

    for index, device in enumerate(devices):

        if device["max_input_channels"] > 0:

            input_devices.append({
                "ID": index,
                "Device": device["name"],
                "Host API": host_apis[device["hostapi"]]["name"],
                "Channels": device["max_input_channels"],
                "Default Fs (Hz)": int(
                    device["default_samplerate"]
                ),
                "Latency (ms)": round(
                    device["default_low_input_latency"] * 1000,
                    2
                )
            })

    return pd.DataFrame(input_devices)


def check_sampling_rates(device_id: int) -> pd.DataFrame:
    """
    Check supported sampling frequencies for mono acquisition.
    """

    results = []

    for fs in SAMPLING_RATES:

        try:
            sd.check_input_settings(
                device=device_id,
                channels=1,
                samplerate=fs,
                dtype="float32"
            )

            supported = True

        except sd.PortAudioError:
            supported = False

        results.append({
            "Sampling rate (Hz)": fs,
            "Supported": supported
        })

    return pd.DataFrame(results)


def main() -> None:

    print("\n" + "=" * 70)
    print("BREATHSENSE — AUDIO DEVICE INSPECTION")
    print("=" * 70)

    devices = list_input_devices()

    if devices.empty:
        print("No audio input devices detected.")
        return

    print("\nAvailable input devices:\n")
    print(devices.to_string(index=False))

    try:
        device_id = int(
            input("\nEnter the microphone device ID: ")
        )

    except ValueError:
        print("Please enter a valid integer.")
        return

    if device_id not in devices["ID"].values:
        print("Invalid input device ID.")
        return

    selected_device = sd.query_devices(device_id, "input")

    print("\nSelected microphone:")
    print(selected_device["name"])

    print("\nSampling rate compatibility:\n")

    compatibility = check_sampling_rates(device_id)

    print(compatibility.to_string(index=False))

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
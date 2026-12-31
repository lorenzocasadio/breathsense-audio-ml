"""
BreathSense — Dataset management module.

Functions for loading respiratory acoustic recordings,
acquisition metadata and manual reference measurements.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


# ============================================================
# PROJECT DIRECTORIES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "raw"

ANNOTATIONS_DIR = DATA_DIR / "annotations"

LOG_PATH = ANNOTATIONS_DIR / "recording_log.csv"


# ============================================================
# LOAD RECORDING LOG
# ============================================================

def load_recording_log() -> pd.DataFrame:
    """
    Load and validate the experimental recording log.

    Returns
    -------
    pd.DataFrame
        Experimental recording information.
    """

    if not LOG_PATH.exists():
        raise FileNotFoundError(
            f"Recording log not found: {LOG_PATH}"
        )

    df = pd.read_csv(LOG_PATH)

    # Required CSV columns
    required_columns = [
        "filename",
        "participant_id",
        "condition",
        "duration_s",
        "manual_breath_count",
        "manual_rr_bpm",
        "position",
        "environment",
        "notes"
    ]

    # Check for missing columns
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    # Check for missing filenames
    if df["filename"].isna().any():
        raise ValueError(
            "Missing recording filenames detected."
        )

    # Check for duplicate recordings
    if df["filename"].duplicated().any():
        raise ValueError(
            "Duplicate recording filenames detected."
        )

    # Validate numerical columns
    numeric_columns = [
        "duration_s",
        "manual_breath_count",
        "manual_rr_bpm"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    return df


# ============================================================
# LOAD INDIVIDUAL RECORDING
# ============================================================

def load_recording(filename: str) -> dict:
    """
    Load a WAV recording, its JSON metadata
    and associated manual annotations.

    Parameters
    ----------
    filename : str
        Name of the WAV recording.

    Returns
    -------
    dict
        Audio signal, sampling frequency, time axis,
        metadata and experimental annotations.
    """

    # Load experimental log
    df = load_recording_log()

    # Find corresponding annotation
    matching_rows = df[df["filename"] == filename]

    if matching_rows.empty:
        raise ValueError(
            f"No annotation found for {filename}"
        )

    annotation = matching_rows.iloc[0].to_dict()

    # Define file paths
    audio_path = RAW_DIR / filename

    metadata_path = audio_path.with_suffix(".json")

    # Verify file existence
    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}"
        )

    # Load WAV recording
    audio, fs = sf.read(audio_path)

    # Verify mono configuration
    if audio.ndim != 1:
        raise ValueError(
            "Expected a mono audio recording."
        )

    if len(audio) == 0:
        raise ValueError(
            "Empty audio recording."
        )

    if not np.all(np.isfinite(audio)):
        raise ValueError(
            "Invalid audio samples detected."
        )

    # Load JSON metadata
    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # Calculate signal characteristics
    number_samples = len(audio)

    duration = number_samples / fs

    time_axis = np.arange(number_samples) / fs

    # ========================================================
    # DATA CONSISTENCY CHECKS
    # ========================================================

    if metadata["sampling_rate_hz"] != fs:
        raise ValueError(
            "Sampling frequency mismatch between WAV and JSON."
        )

    if metadata["number_samples"] != number_samples:
        raise ValueError(
            "Sample count mismatch between WAV and JSON."
        )

    if not np.isclose(
        annotation["duration_s"],
        duration,
        atol=0.1
    ):
        raise ValueError(
            "Duration mismatch between WAV and CSV."
        )

    if metadata["participant_id"] != annotation["participant_id"]:
        raise ValueError(
            "Participant ID mismatch between JSON and CSV."
        )

    # ========================================================
    # MANUAL REFERENCE RESPIRATORY RATE
    # ========================================================

    breath_count = annotation["manual_breath_count"]

    if pd.notna(breath_count):

        if breath_count < 0 or not float(breath_count).is_integer():
            raise ValueError(
                "Invalid manual breath count."
            )

        manual_rr = breath_count * 60 / duration

        recorded_rr = annotation["manual_rr_bpm"]

        if pd.notna(recorded_rr):

            if not np.isclose(
                manual_rr,
                recorded_rr,
                atol=0.05
            ):
                raise ValueError(
                    "Manual respiratory rate mismatch."
                )

    else:
        manual_rr = np.nan

    # ========================================================
    # RETURN RECORDING INFORMATION
    # ========================================================

    return {
        "filename": filename,
        "audio": audio,
        "fs": fs,
        "duration": duration,
        "number_samples": number_samples,
        "time": time_axis,
        "metadata": metadata,
        "annotation": annotation,
        "manual_breath_count": breath_count,
        "manual_rr": manual_rr
    }


# ============================================================
# VALIDATE ENTIRE DATASET
# ============================================================

def validate_dataset() -> pd.DataFrame:
    """
    Validate all recordings registered in the CSV file.
    """

    df = load_recording_log()

    results = []

    for filename in df["filename"]:

        try:

            recording = load_recording(filename)

            results.append({
                "Filename": filename,
                "Duration": recording["duration"],
                "Fs": recording["fs"],
                "Manual RR": recording["manual_rr"],
                "Status": "OK"
            })

        except (
            ValueError,
            OSError,
            KeyError,
            RuntimeError,
            TypeError
        ) as error:

            results.append({
                "Filename": filename,
                "Duration": np.nan,
                "Fs": np.nan,
                "Manual RR": np.nan,
                "Status": str(error)
            })

    return pd.DataFrame(results)


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("\n" + "=" * 70)
    print("BREATHSENSE — DATASET VALIDATION")
    print("=" * 70)

    results = validate_dataset()

    if results.empty:
        print("\nNo recordings available.")
        return

    print("\nREGISTERED RECORDINGS\n")

    print(results.to_string(index=False))

    valid = results["Status"] == "OK"

    print("\nDATASET SUMMARY")
    print("-" * 45)

    print(f"Total recordings: {len(results)}")

    print(f"Valid recordings: {valid.sum()}")

    print(f"Invalid recordings: {(~valid).sum()}")

    print(
        f"Total duration: "
        f"{results['Duration'].sum():.1f} seconds"
    )

    print(
        f"Manually counted recordings: "
        f"{results['Manual RR'].notna().sum()}"
    )

    print("\nValidation completed.")


if __name__ == "__main__":
    main()
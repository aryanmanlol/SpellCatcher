
import csv
import numpy as np
from pathlib import Path

# ==========================================
# 1. SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "imu_recordings"
OUTPUT_PATH = BASE_DIR / "data" / "processed_dataset.npz"

CHANNELS = [f"channel_{i}" for i in range(1, 10)]

SPELLS = [
    "Lumos",
    "Expelliarmus",
    "Wingardium_Leviosa",
    "No_Spell"
]

NUM_POINTS = 64

LABEL_TO_ID = {
    spell: index for index, spell in enumerate(SPELLS)
}


# ==========================================
# 2. LOAD ONE IMU RECORDING
# ==========================================

def load_recording(csv_path):

    samples = []
    labels = set()

    with open(csv_path, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        required_columns = set(CHANNELS + ["label"])

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Missing required IMU columns")

        for row in reader:

            try:
                values = [float(row[channel]) for channel in CHANNELS]

                if not np.all(np.isfinite(values)):
                    continue

                samples.append(values)
                labels.add(row["label"].strip())

            except (ValueError, TypeError):
                continue

    if len(samples) < 2:
        raise ValueError("Not enough valid sensor samples")

    if len(labels) != 1:
        raise ValueError(f"Recording has inconsistent labels: {labels}")

    label = labels.pop()

    if label not in LABEL_TO_ID:
        raise ValueError(f"Unknown spell label: {label}")

    return np.array(samples, dtype=np.float32), label


# ==========================================
# 3. RESAMPLE TO 64 TIME STEPS
# ==========================================

def resample_recording(samples, num_points=64):

    old_positions = np.linspace(
        0, 1, len(samples)
    )

    new_positions = np.linspace(
        0, 1, num_points
    )

    resampled_channels = []

    for channel in range(samples.shape[1]):

        values = np.interp(
            new_positions,
            old_positions,
            samples[:, channel]
        )

        resampled_channels.append(values)

    return np.array(
        resampled_channels,
        dtype=np.float32
    ).T


# ==========================================
# 4. EXTRACT FEATURES
# ==========================================

def extract_features(samples):

    # 64 time steps x 9 sensor channels
    # Flatten into 576 features

    return samples.flatten()


# ==========================================
# 5. PROCESS ALL RECORDINGS
# ==========================================

def main():

    X = []
    y = []
    source_files = []

    print("\nSPELLCATCHER IMU PREPROCESSING")
    print("=" * 40)

    if not DATASET_PATH.is_dir():
        print("Dataset folder not found:", DATASET_PATH)
        return

    csv_files = sorted(DATASET_PATH.rglob("*.csv"))

    if not csv_files:
        print("No CSV recordings found!")
        return

    class_counts = {spell: 0 for spell in SPELLS}

    for csv_path in csv_files:

        try:
            # Load sensor samples and label
            samples, label = load_recording(csv_path)

            # Resample to fixed length
            samples = resample_recording(
                samples,
                NUM_POINTS
            )

            # Convert to feature vector
            features = extract_features(samples)

            X.append(features)
            y.append(LABEL_TO_ID[label])

            source_files.append(
                str(csv_path.relative_to(BASE_DIR))
            )

            class_counts[label] += 1

            print(f"Processed: {csv_path.name} -> {label}")

        except (ValueError, OSError, KeyError) as error:

            print(f"Skipped {csv_path.name}: {error}")

    # ======================================
    # 6. CHECK RESULTS
    # ======================================

    if len(X) == 0:
        print("\nNo valid recordings found!")
        return

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    # ======================================
    # 7. SAVE DATASET
    # ======================================

    np.savez_compressed(
        OUTPUT_PATH,
        X=X,
        y=y,
        label_names=np.array(SPELLS),
        source_files=np.array(source_files)
    )

    # ======================================
    # 8. DISPLAY SUMMARY
    # ======================================

    print("\n" + "=" * 40)
    print("PREPROCESSING COMPLETED!")
    print("=" * 40)

    print("Total recordings:", len(X))
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)

    print("\nClass distribution:")

    for spell in SPELLS:
        print(f"{spell}: {class_counts[spell]}")

    print("\nSaved dataset:")
    print(OUTPUT_PATH)

    print("\nReady for model training!")


if __name__ == "__main__":
    main()

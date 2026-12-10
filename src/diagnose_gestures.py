
import csv
import numpy as np
from pathlib import Path

# ==========================================
# 1. SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "imu_recordings"

OUTPUT_PATH = BASE_DIR / "data" / "gesture_diagnostics.csv"

CHANNELS = [f"channel_{i}" for i in range(1, 10)]

SPELLS = [
    "Lumos",
    "Expelliarmus",
    "Wingardium_Leviosa",
    "No_Spell"
]


# ==========================================
# 2. LOAD RECORDING
# ==========================================

def load_recording(filepath):

    samples = []
    labels = set()

    with open(filepath, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        required = CHANNELS + ["label"]

        if not reader.fieldnames or not all(
            col in reader.fieldnames for col in required
        ):
            raise ValueError("Missing required columns")

        for row in reader:

            try:
                values = [
                    float(row[channel])
                    for channel in CHANNELS
                ]

                values = np.asarray(values, dtype=np.float32)

                if not np.all(np.isfinite(values)):
                    continue

                samples.append(values)
                labels.add(row["label"].strip())

            except (ValueError, TypeError, KeyError):
                continue

    if len(samples) < 2:
        raise ValueError("Not enough valid samples")

    if len(labels) != 1:
        raise ValueError(f"Inconsistent labels: {labels}")

    label = labels.pop()

    if label not in SPELLS:
        raise ValueError(f"Unknown label: {label}")

    return np.asarray(samples), label


# ==========================================
# 3. EXTRACT SENSOR FEATURES
# ==========================================

def extract_features(samples):

    features = {}

    for i in range(samples.shape[1]):

        signal = samples[:, i]

        differences = np.diff(signal)

        channel = i + 1

        features[f"ch{channel}_mean"] = np.mean(signal)

        features[f"ch{channel}_std"] = np.std(signal)

        features[f"ch{channel}_range"] = (
            np.max(signal) - np.min(signal)
        )

        features[f"ch{channel}_mean_change"] = (
            np.mean(np.abs(differences))
        )

        features[f"ch{channel}_rms"] = np.sqrt(
            np.mean(signal ** 2)
        )

        features[f"ch{channel}_net_change"] = (
            signal[-1] - signal[0]
        )

    features["sample_count"] = len(samples)

    return features


# ==========================================
# 4. COHEN'S D EFFECT SIZE
# ==========================================

def calculate_effect_size(values_a, values_b):

    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)

    if len(values_a) < 2 or len(values_b) < 2:
        return 0.0

    pooled_variance = (
        (len(values_a) - 1) * np.var(values_a, ddof=1)
        + (len(values_b) - 1) * np.var(values_b, ddof=1)
    ) / (len(values_a) + len(values_b) - 2)

    if pooled_variance <= 0:
        return 0.0

    pooled_std = np.sqrt(pooled_variance)

    return (
        np.mean(values_a) - np.mean(values_b)
    ) / pooled_std


# ==========================================
# 5. MAIN DIAGNOSTIC
# ==========================================

def main():

    print("\nSPELLCATCHER GESTURE DIAGNOSTICS")
    print("=" * 50)

    if not DATASET_PATH.exists():

        print("Dataset folder not found:", DATASET_PATH)
        return

    csv_files = sorted(DATASET_PATH.rglob("*.csv"))

    if not csv_files:

        print("No recordings found!")
        return

    recordings = []
    class_counts = {spell: 0 for spell in SPELLS}

    # Load all original recordings
    for filepath in csv_files:

        try:

            samples, label = load_recording(filepath)

            features = extract_features(samples)

            features["filename"] = filepath.name
            features["label"] = label

            recordings.append(features)

            class_counts[label] += 1

            print(
                f"Loaded: {filepath.name} -> {label}"
            )

        except (ValueError, OSError) as error:

            print(
                f"Skipped {filepath.name}: {error}"
            )

    if not recordings:

        print("\nNo valid recordings found!")
        return

    # ======================================
    # 6. SAVE FEATURE REPORT
    # ======================================

    feature_names = [
        key for key in recordings[0]
        if key not in ["filename", "label"]
    ]

    fieldnames = [
        "filename",
        "label",
        *feature_names
    ]

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(recordings)

    # ======================================
    # 7. CLASS DISTRIBUTION
    # ======================================

    print("\n" + "=" * 50)
    print("CLASS DISTRIBUTION")
    print("=" * 50)

    for spell in SPELLS:

        print(
            f"{spell}: {class_counts[spell]} recordings"
        )

    # ======================================
    # 8. COMPARE LUMOS AND EXPELLIARMUS
    # ======================================

    print("\n" + "=" * 50)
    print("LUMOS VS EXPELLIARMUS")
    print("=" * 50)

    lumos = [
        row for row in recordings
        if row["label"] == "Lumos"
    ]

    expelliarmus = [
        row for row in recordings
        if row["label"] == "Expelliarmus"
    ]

    if len(lumos) < 2 or len(expelliarmus) < 2:

        print("Not enough recordings for comparison.")
        return

    comparisons = []

    for feature in feature_names:

        if feature == "sample_count":
            continue

        lumos_values = [
            row[feature] for row in lumos
        ]

        expelliarmus_values = [
            row[feature] for row in expelliarmus
        ]

        effect = calculate_effect_size(
            lumos_values,
            expelliarmus_values
        )

        comparisons.append(
            (feature, effect)
        )

    comparisons.sort(
        key=lambda item: abs(item[1]),
        reverse=True
    )

    print("\nTop 10 potentially distinguishing features:")
    print("(Larger absolute effect size = greater separation)")

    for feature, effect in comparisons[:10]:

        print(
            f"{feature:25s} Effect size: {effect:+.3f}"
        )

    # ======================================
    # 9. SENSOR CHANNEL SUMMARY
    # ======================================

    print("\n" + "=" * 50)
    print("CHANNEL MOVEMENT COMPARISON")
    print("=" * 50)

    for channel in range(1, 10):

        feature = f"ch{channel}_mean_change"

        lumos_avg = np.mean([
            row[feature] for row in lumos
        ])

        exp_avg = np.mean([
            row[feature] for row in expelliarmus
        ])

        print(
            f"Channel {channel}: "
            f"Lumos={lumos_avg:.4f} | "
            f"Expelliarmus={exp_avg:.4f}"
        )

    # ======================================
    # 10. COMPLETION
    # ======================================

    print("\n" + "=" * 50)
    print("DIAGNOSTICS COMPLETED!")
    print("=" * 50)

    print("Total valid recordings:", len(recordings))

    print("Report saved to:")
    print(OUTPUT_PATH)

    print("\nNo original recordings were modified.")


if __name__ == "__main__":
    main()


import csv
import numpy as np

from pathlib import Path


# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "spell_patterns"

OUTPUT_PATH = BASE_DIR / "data" / "processed_dataset.npz"

SPELLS = [
    "Lumos",
    "Expelliarmus",
    "Wingardium_Leviosa"
]

NUM_POINTS = 64


# ==========================================
# 2. LOAD CSV FILE
# ==========================================

def load_gesture(csv_path):

    coordinates = []

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {"x", "y"}

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain x and y columns")

        for row in reader:

            x = float(row["x"])
            y = float(row["y"])

            if not np.isfinite(x) or not np.isfinite(y):
                continue

            coordinates.append([x, y])

    return np.array(coordinates, dtype=np.float32)


# ==========================================
# 3. RESAMPLE GESTURE TO 64 POINTS
# ==========================================

def resample_gesture(points, num_points=64):

    if len(points) < 2:
        raise ValueError("Not enough points")

    # Calculate distance between consecutive points
    differences = np.diff(points, axis=0)

    distances = np.sqrt(
        np.sum(differences ** 2, axis=1)
    )

    # Calculate cumulative distance
    cumulative_distance = np.concatenate([
        [0],
        np.cumsum(distances)
    ])

    total_distance = cumulative_distance[-1]

    if total_distance < 1e-6:
        raise ValueError("Gesture has no meaningful movement")

    # Remove repeated distance values
    unique_distances, unique_indices = np.unique(
        cumulative_distance,
        return_index=True
    )

    unique_points = points[unique_indices]

    # Generate 64 evenly spaced positions
    target_distances = np.linspace(
        0,
        total_distance,
        num_points
    )

    # Interpolate X and Y separately
    new_x = np.interp(
        target_distances,
        unique_distances,
        unique_points[:, 0]
    )

    new_y = np.interp(
        target_distances,
        unique_distances,
        unique_points[:, 1]
    )

    resampled = np.column_stack([
        new_x,
        new_y
    ])

    return resampled.astype(np.float32)


# ==========================================
# 4. NORMALIZE GESTURE
# ==========================================

def normalize_gesture(points):

    # Find bounding box
    min_x = np.min(points[:, 0])
    max_x = np.max(points[:, 0])

    min_y = np.min(points[:, 1])
    max_y = np.max(points[:, 1])

    # Calculate center of bounding box
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2

    # Calculate maximum dimension
    scale = max(
        max_x - min_x,
        max_y - min_y
    )

    if scale < 1e-6:
        raise ValueError("Invalid gesture dimensions")

    # Move gesture to center and normalize size
    normalized = points.copy()

    normalized[:, 0] = (
        normalized[:, 0] - center_x
    ) / scale

    normalized[:, 1] = (
        normalized[:, 1] - center_y
    ) / scale

    return normalized


# ==========================================
# 5. EXTRACT FEATURES
# ==========================================

def extract_features(points):

    # Convert 64 X,Y coordinate pairs
    # into a single array of 128 values

    features = points.flatten()

    return features


# ==========================================
# 6. PROCESS ALL GESTURES
# ==========================================

def main():

    X = []

    y = []

    source_files = []

    label_names = SPELLS

    print("\nSPELLCATCHER DATA PREPROCESSING")
    print("--------------------------------")

    for label, spell in enumerate(SPELLS):

        spell_folder = DATASET_PATH / spell

        if not spell_folder.is_dir():

            print(f"Missing folder: {spell_folder}")
            continue

        csv_files = sorted(
            spell_folder.glob("gesture_*.csv")
        )

        print(f"\nProcessing {spell}...")

        successful = 0

        for csv_path in csv_files:

            try:

                # Load raw coordinates
                points = load_gesture(csv_path)

                # Resample to 64 points
                points = resample_gesture(
                    points,
                    NUM_POINTS
                )

                # Normalize position and size
                points = normalize_gesture(points)

                # Extract 128 features
                features = extract_features(points)

                X.append(features)

                y.append(label)

                source_files.append(
                    str(csv_path.relative_to(BASE_DIR))
                )

                successful += 1

            except (ValueError, OSError, KeyError) as error:

                print(
                    f"Skipped {csv_path.name}: {error}"
                )

        print(
            f"Successfully processed: {successful}"
        )

    # ======================================
    # 7. CONVERT TO NUMPY ARRAYS
    # ======================================

    if len(X) == 0:

        print("\nNo valid gestures found!")
        return

    X = np.array(X, dtype=np.float32)

    y = np.array(y, dtype=np.int64)

    # ======================================
    # 8. SAVE PROCESSED DATASET
    # ======================================

    np.savez_compressed(
        OUTPUT_PATH,
        X=X,
        y=y,
        label_names=np.array(label_names),
        source_files=np.array(source_files)
    )

    # ======================================
    # 9. DISPLAY RESULTS
    # ======================================

    print("\n================================")
    print("PREPROCESSING COMPLETED!")
    print("================================")

    print("Total valid gestures:", len(X))

    print("Feature shape:", X.shape)

    print("Label shape:", y.shape)

    print("\nClass distribution:")

    for label, spell in enumerate(SPELLS):

        count = np.sum(y == label)

        print(f"{spell}: {count}")

    print("\nSaved dataset at:")
    print(OUTPUT_PATH)

    print("\nReady for Phase 5!")


# ==========================================
# 10. RUN PROGRAM
# ==========================================

if __name__ == "__main__":

    main()

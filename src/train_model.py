
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "processed_dataset.npz"

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "imu_spell_model.pkl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nSPELLCATCHER MODEL TRAINING")
print("=" * 50)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        "Processed dataset not found. Run preprocessing.py first."
    )

dataset = np.load(DATASET_PATH, allow_pickle=True)

X = np.asarray(dataset["X"], dtype=np.float64)
y = np.asarray(dataset["y"], dtype=int)
labels = dataset["label_names"].tolist()

print("\nDataset loaded!")
print("Feature shape:", X.shape)
print("Label shape:", y.shape)
print("Classes:", labels)


# ==========================================
# 3. VALIDATE DATASET
# ==========================================

if X.ndim != 2 or X.shape[1] != 576:
    raise ValueError(
        f"Expected 576 features per recording, got {X.shape}"
    )

if len(X) != len(y):
    raise ValueError("Feature and label counts do not match.")

if not np.all(np.isfinite(X)):
    raise ValueError("Dataset contains NaN or infinite values.")

if set(np.unique(y)) != set(range(len(labels))):
    raise ValueError("Class IDs do not match label_names.")

print("\nCLASS DISTRIBUTION")

for class_id, label in enumerate(labels):
    count = np.sum(y == class_id)
    print(f"{label:22s}: {count}")


# ==========================================
# 4. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining recordings:", len(X_train))
print("Testing recordings:", len(X_test))


# ==========================================
# 5. CREATE MODEL PIPELINE
# ==========================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),

    ("classifier", SVC(
        kernel="rbf",
        class_weight="balanced",
        probability=True,
        random_state=42
    ))
])


# ==========================================
# 6. SEARCH FOR BETTER PARAMETERS
# ==========================================

print("\nSearching for better SVM parameters...")

parameter_grid = {
    "classifier__C": [0.1, 1, 10, 100],

    "classifier__gamma": [
        "scale",
        0.001,
        0.01,
        0.1
    ]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grid,
    cv=cv,
    scoring="balanced_accuracy",
    n_jobs=-1,
    refit=True
)

search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\nBEST PARAMETERS:")
print(search.best_params_)

print(
    "Best CV balanced accuracy:",
    round(search.best_score_ * 100, 2),
    "%"
)


# ==========================================
# 7. EVALUATE ON UNSEEN TEST RECORDINGS
# ==========================================

predictions = best_model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    predictions
)

print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print("Test accuracy:", round(accuracy * 100, 2), "%")

print(
    "Balanced accuracy:",
    round(balanced_accuracy * 100, 2),
    "%"
)

print("\nCLASSIFICATION REPORT:\n")

print(
    classification_report(
        y_test,
        predictions,
        labels=np.arange(len(labels)),
        target_names=labels,
        zero_division=0
    )
)

print("CONFUSION MATRIX:\n")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(labels))
    )
)


# ==========================================
# 8. TRAIN FINAL MODEL ON ALL RECORDINGS
# ==========================================

print("\nTraining final model on all recordings...")

final_model = search.best_estimator_

final_model.fit(X, y)


# ==========================================
# 9. SAVE MODEL
# ==========================================

model_bundle = {
    "model": final_model,
    "labels": labels,
    "num_points": 64,
    "channels": 9
}

joblib.dump(
    model_bundle,
    MODEL_PATH
)

print("\n" + "=" * 50)
print("MODEL SAVED SUCCESSFULLY!")
print("=" * 50)

print("Location:", MODEL_PATH)
print("Classes:", labels)

print("\nTraining completed!")

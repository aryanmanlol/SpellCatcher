
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed_dataset.npz"

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "spell_model.pkl"


# ==========================================
# 2. LOAD PROCESSED DATASET
# ==========================================

print("\nSPELLCATCHER - MODEL TRAINING")
print("--------------------------------")

if not DATA_PATH.is_file():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

data = np.load(DATA_PATH, allow_pickle=False)

X = data["X"]
y = data["y"]
label_names = data["label_names"].tolist()

print("Dataset loaded successfully!")

print("Features:", X.shape)
print("Labels:", y.shape)

print("\nSpell distribution:")

for label, spell in enumerate(label_names):

    count = np.sum(y == label)

    print(f"{spell}: {count}")


# ==========================================
# 3. VALIDATE DATA
# ==========================================

if len(X) != len(y):
    raise ValueError("Feature and label counts do not match!")

if not np.isfinite(X).all():
    raise ValueError("Dataset contains invalid numerical values!")

if len(np.unique(y)) < 2:
    raise ValueError("At least two spell classes are required!")

if X.shape[1] != 128:
    raise ValueError("Expected 128 features per gesture!")


# ==========================================
# 4. SPLIT TRAINING AND TESTING DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("\nDataset split completed!")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 5. CREATE RANDOM FOREST MODEL
# ==========================================

model = RandomForestClassifier(

    n_estimators=200,

    max_depth=10,

    min_samples_split=2,

    min_samples_leaf=1,

    class_weight="balanced",

    random_state=42,

    n_jobs=-1

)

print("\nRandom Forest model created!")


# ==========================================
# 6. TRAIN MODEL
# ==========================================

print("\nTraining started...")

model.fit(X_train, y_train)

print("Training completed successfully!")


# ==========================================
# 7. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 8. EVALUATE MODEL
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print("MODEL EVALUATION")
print("================================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(label_names)),
        target_names=label_names,
        zero_division=0
    )
)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(label_names))
)

print("\nConfusion Matrix:")

print(cm)

print("\nRows = Actual spells")
print("Columns = Predicted spells")


# ==========================================
# 10. SAVE TRAINED MODEL
# ==========================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model_bundle = {

    "model": model,

    "label_names": label_names,

    "feature_count": X.shape[1],

    "accuracy": accuracy

}

joblib.dump(
    model_bundle,
    MODEL_PATH
)

print("\n================================")
print("MODEL SAVED SUCCESSFULLY!")
print("================================")

print("Location:", MODEL_PATH)

print("\nSpellCatcher is ready for live prediction!")

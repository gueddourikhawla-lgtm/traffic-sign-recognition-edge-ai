
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Définir les chemins
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = BASE_DIR / "dataset" / "processed" / "gtsrb_32x32.npz"

OUTPUT_PATH = BASE_DIR / "dataset" / "processed"

# 2. Charger le dataset
data = np.load(DATASET_PATH)

X = data["X"]
y = data["y"]

print("Dataset chargé :", X.shape, y.shape)

# 3. Normaliser les pixels entre 0 et 1
X = X.astype("float32") / 255.0

print("\nAprès normalisation :")
print("Valeur minimale :", X.min())
print("Valeur maximale :", X.max())

# 4. Séparer les données : 80% entraînement, 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Afficher les dimensions
print("\nDimensions après séparation :")
print("X_train :", X_train.shape)
print("y_train :", y_train.shape)
print("X_val   :", X_val.shape)
print("y_val   :", y_val.shape)

# 6. Sauvegarder les ensembles préparés
np.savez_compressed(
    OUTPUT_PATH / "gtsrb_train_val.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val
)

print("\nDataset d'entraînement et de validation sauvegardé !")

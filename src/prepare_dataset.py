
import cv2
import numpy as np
from pathlib import Path

# 1. Définir les chemins
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR
    / "dataset"
    / "GTSRB_Final_Training_Images"
    / "GTSRB"
    / "Final_Training"
    / "Images"
)

OUTPUT_PATH = BASE_DIR / "dataset" / "processed"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# 2. Définir la taille des images
IMG_SIZE = 32

images = []
labels = []

# 3. Parcourir les 43 classes
class_folders = sorted(
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
)

for class_folder in class_folders:

    class_id = int(class_folder.name)

    image_files = sorted(class_folder.glob("*.ppm"))

    for image_path in image_files:

        # Lire l'image
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        # Convertir BGR vers RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Redimensionner en 32 x 32
        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

        images.append(image)
        labels.append(class_id)

# 4. Convertir les listes en tableaux NumPy
X = np.array(images, dtype=np.uint8)
y = np.array(labels, dtype=np.int64)

# 5. Afficher les informations
print("Préparation terminée !")
print("Nombre d'images :", len(X))
print("Nombre de labels :", len(y))
print("Dimensions de X :", X.shape)
print("Dimensions de y :", y.shape)
print("Nombre de classes :", len(np.unique(y)))
print("Valeur minimale des pixels :", X.min())
print("Valeur maximale des pixels :", X.max())

# 6. Sauvegarder le dataset préparé
np.savez_compressed(
    OUTPUT_PATH / "gtsrb_32x32.npz",
    X=X,
    y=y
)

print("\nDataset sauvegardé dans :", OUTPUT_PATH)

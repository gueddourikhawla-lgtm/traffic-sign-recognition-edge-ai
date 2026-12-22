
import cv2
from pathlib import Path
from collections import Counter

# Chemin du dataset
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR
    / "dataset"
    / "GTSRB_Final_Training_Images"
    / "GTSRB"
    / "Final_Training"
    / "Images"
)

# Récupérer toutes les images
image_files = list(DATASET_PATH.rglob("*.ppm"))

widths = []
heights = []
sizes = []

# Lire les dimensions de chaque image
for image_path in image_files:
    image = cv2.imread(str(image_path))

    if image is not None:
        height, width = image.shape[:2]

        widths.append(width)
        heights.append(height)
        sizes.append((width, height))

# Afficher les résultats
print("Nombre total d'images analysées :", len(sizes))

print("\nDimensions des images :")
print("Largeur minimale :", min(widths), "pixels")
print("Largeur maximale :", max(widths), "pixels")
print("Hauteur minimale :", min(heights), "pixels")
print("Hauteur maximale :", max(heights), "pixels")

print("\nDimensions moyennes :")
print("Largeur moyenne :", round(sum(widths) / len(widths), 2))
print("Hauteur moyenne :", round(sum(heights) / len(heights), 2))

# Afficher les 5 dimensions les plus fréquentes
print("\nLes 5 dimensions les plus fréquentes :")

for size, count in Counter(sizes).most_common(5):
    print(f"{size[0]} x {size[1]} : {count} images")

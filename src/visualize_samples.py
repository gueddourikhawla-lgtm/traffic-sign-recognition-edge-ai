
import os
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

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

# Quelques classes à visualiser
selected_classes = [
    "00000", "00002", "00012",
    "00014", "00017", "00025",
    "00033", "00038", "00042"
]

plt.figure(figsize=(12, 9))

for i, class_id in enumerate(selected_classes):
    class_path = DATASET_PATH / class_id

    images = sorted([
        file for file in os.listdir(class_path)
        if file.lower().endswith(".ppm")
    ])

    image_path = class_path / images[0]

    # Lire et convertir l'image
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Afficher l'image
    plt.subplot(3, 3, i + 1)
    plt.imshow(image)
    plt.title(f"Classe {class_id}")
    plt.axis("off")

plt.suptitle("Exemples de panneaux du dataset GTSRB")
plt.tight_layout()

# Sauvegarder le résultat
RESULTS_PATH = BASE_DIR / "results"
RESULTS_PATH.mkdir(exist_ok=True)

plt.savefig(RESULTS_PATH / "sample_images.png")
plt.show()

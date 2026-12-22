
import os
import pandas as pd
import matplotlib.pyplot as plt

# Chemin vers le dataset
DATASET_PATH = r"C:\Traffic-Sign-Recognition\dataset\GTSRB_Final_Training_Images\GTSRB\Final_Training\Images"

# Vérifier le chemin
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dossier introuvable : {DATASET_PATH}")

# Récupérer les dossiers des 43 classes
classes = sorted(
    [folder for folder in os.listdir(DATASET_PATH)
     if os.path.isdir(os.path.join(DATASET_PATH, folder))]
)

print("Nombre de classes :", len(classes))

# Compter les images dans chaque classe
class_counts = {}

for class_id in classes:
    class_path = os.path.join(DATASET_PATH, class_id)

    images = [
        file for file in os.listdir(class_path)
        if file.lower().endswith((".ppm", ".png", ".jpg", ".jpeg"))
    ]

    class_counts[class_id] = len(images)

# Afficher les résultats
print("\nNombre d'images par classe :")

for class_id, count in class_counts.items():
    print(f"Classe {class_id} : {count} images")

print("\nNombre total d'images :", sum(class_counts.values()))

# Créer un graphique
plt.figure(figsize=(15, 6))
plt.bar(class_counts.keys(), class_counts.values())
plt.xlabel("Classes de panneaux")
plt.ylabel("Nombre d'images")
plt.title("Distribution des images dans le dataset GTSRB")
plt.xticks(rotation=90)
plt.tight_layout()

# Sauvegarder le graphique
os.makedirs("../results", exist_ok=True)
plt.savefig("../results/class_distribution.png")

plt.show()

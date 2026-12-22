import csv
import json
import time
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path

# 1. Définir les chemins
BASE_DIR = Path(__file__).resolve().parents[1]

TEST_IMAGES = (
    BASE_DIR / "dataset" / "GTSRB_Final_Test_Images"
    / "GTSRB" / "Final_Test" / "Images"
)
GT_CSV = BASE_DIR / "dataset" / "GTSRB_Final_Test_GT" / "GT-final_test.csv"
MODEL_FILE = BASE_DIR / "models" / "baseline_fp32.keras"
RESULTS_PATH = BASE_DIR / "results"
RESULTS_PATH.mkdir(exist_ok=True)

# 2. Charger les labels du test
filenames, labels = [], []
with open(GT_CSV, newline="") as f:
    reader = csv.DictReader(f, delimiter=";")
    for row in reader:
        filenames.append(row["Filename"])
        labels.append(int(row["ClassId"]))

# 3. Charger les images avec le même prétraitement que l'entraînement
images = []
for name in filenames:
    image = cv2.imread(str(TEST_IMAGES / name))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (32, 32))
    images.append(image)

X_test = np.array(images, dtype=np.uint8)
y_test = np.array(labels, dtype=np.int64)
print("X_test :", X_test.shape)
print("y_test :", y_test.shape)

# 4. Charger le modèle et prédire
model = tf.keras.models.load_model(MODEL_FILE)
predictions = model.predict(X_test, batch_size=256)
y_pred = np.argmax(predictions, axis=1)

# 5. Calculer les métriques
accuracy = float(np.mean(y_pred == y_test))

confusion = np.zeros((43, 43), dtype=int)
for true_label, pred_label in zip(y_test, y_pred):
    confusion[true_label, pred_label] += 1

precisions, recalls, f1_scores = [], [], []
for c in range(43):
    tp = confusion[c, c]
    fp = confusion[:, c].sum() - tp
    fn = confusion[c, :].sum() - tp
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    precisions.append(precision)
    recalls.append(recall)
    f1_scores.append(f1)

# 6. Mesurer le temps d'inférence (1 image)
model.predict(X_test[:1], verbose=0)
start = time.time()
for i in range(50):
    model.predict(X_test[i:i+1], verbose=0)
latency_ms = (time.time() - start) / 50 * 1000

# 7. Afficher et sauvegarder les résultats
metrics = {
    "model": "baseline_fp32",
    "test_images": int(len(X_test)),
    "accuracy": accuracy,
    "precision_macro": float(np.mean(precisions)),
    "recall_macro": float(np.mean(recalls)),
    "f1_macro": float(np.mean(f1_scores)),
    "model_size_mb": MODEL_FILE.stat().st_size / (1024 * 1024),
    "parameters": int(model.count_params()),
    "latency_ms_per_image": float(latency_ms),
}

print(json.dumps(metrics, indent=2))
with open(RESULTS_PATH / "baseline_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
np.save(RESULTS_PATH / "baseline_confusion_matrix.npy", confusion)
print("Résultats sauvegardés dans :", RESULTS_PATH)
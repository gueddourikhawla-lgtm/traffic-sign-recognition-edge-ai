
import numpy as np
import tensorflow as tf
from pathlib import Path

# 1. Définir les chemins
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = BASE_DIR / "dataset" / "processed" / "gtsrb_train_val.npz"

MODEL_PATH = BASE_DIR / "models"
MODEL_PATH.mkdir(exist_ok=True)

# 2. Charger les données préparées
data = np.load(DATASET_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

# 3. Afficher les informations
print("Données chargées avec succès !")

print("X_train :", X_train.shape)
print("y_train :", y_train.shape)

print("X_val :", X_val.shape)
print("y_val :", y_val.shape)

print("TensorFlow version :", tf.__version__)

# 4. Construire l'architecture CNN
model = tf.keras.Sequential([

    # Couche d'entrée
    tf.keras.layers.Input(shape=(32, 32, 3)),

    # Première couche convolutionnelle
    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Deuxième couche convolutionnelle
    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Troisième couche convolutionnelle
    tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu"
    ),

    # Classification
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(43, activation="softmax")
])

# 5. Compiler le modèle
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 6. Afficher l'architecture
model.summary()
# 7. Entraîner le modèle
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=32
)

# 8. Sauvegarder le modèle baseline
model.save(MODEL_PATH / "baseline_fp32.keras")
print("Modèle sauvegardé dans :", MODEL_PATH / "baseline_fp32.keras")
# Traffic Sign Recognition – Edge AI

Projet Capstone Edge AI (ENIAD) : reconnaissance de panneaux de signalisation sur le dataset **GTSRB** (43 classes), optimisation du modèle (quantization FP16 / INT8, pruning, encoding), puis déploiement embarqué (Jetson Nano de la salle robotique ou PC), avec rapport technique et présentation de 10 minutes avec démo.

> **État au 22 décembre 2026 : projet en cours.** Le dataset est préparé, le modèle baseline est entraîné et évalué sur le jeu de test officiel. Les optimisations sont la prochaine étape.

## État d'avancement

### Fait

- [x] Choix et téléchargement du dataset GTSRB officiel
- [x] Exploration du dataset : structure, dimensions des images, nombre d'images par classe, visualisation d'échantillons (`results/sample_images.png`)
- [x] Préparation des données : conversion BGR → RGB avec OpenCV, redimensionnement en 32×32, sans normalisation
- [x] Séparation train / validation : 31 367 images d'entraînement, 7 842 de validation
- [x] Modèle baseline CNN entraîné (TensorFlow / Keras, CPU)
- [x] Évaluation du baseline sur le jeu de test officiel GTSRB (12 630 images) — voir la remarque sur le prétraitement ci-dessous

### En cours

- [ ] Amélioration du baseline avant optimisation : normalisation des pixels (Rescaling 1/255), augmentation légère des données, Dropout, sauvegarde de la meilleure epoch. Le modèle actuel est conservé sous `models/baseline_v1.keras` pour la comparaison.
- [ ] Quantization FP16 : les scripts `src/optimization/quantize_fp16.py` et `src/optimization/evaluate_fp16.py` sont écrits, les résultats restent à générer. Ce script évalue aussi le FP32 avec le prétraitement corrigé (normalisation /255).

### À faire

- [ ] Quantization INT8 (avec calibration)
- [ ] Pruning à 30 % puis 50 %, avec fine-tuning
- [ ] Combinaison pruning + INT8
- [ ] Tableau comparatif de toutes les configurations (accuracy, taille, latence) et choix justifié du modèle final
- [ ] Déploiement sur matériel embarqué (Jetson Nano si possible, sinon PC) et mesure des performances
- [ ] Rapport technique
- [ ] Présentation de 10 minutes avec démo

Suivi des étapes : tableau Trello « Traffic Sign Recognition – Edge AI ».

## Résultats du baseline (v1)

Modèle : CNN de 361 067 paramètres, entrée 32×32×3, sortie 43 classes, entraîné 15 epochs.
Validation : accuracy finale 98,83 % (meilleure epoch : 99,39 % à l'epoch 8 ; le modèle sauvegardé est celui de l'epoch finale).

Évaluation sur le jeu de test officiel (12 630 images, source : `results/baseline_metrics.json`) :

| Métrique | Valeur |
|---|---|
| Accuracy | 89,98 % |
| Precision macro | 90,34 % |
| Recall macro | 86,73 % |
| F1 macro | 87,78 % |
| Taille du modèle | 4,17 Mio |
| Paramètres | 361 067 |
| Latence CPU | 208,7 ms / image |

**Remarque importante sur ces chiffres :** l'entraînement utilise des pixels normalisés entre 0 et 1 (`src/split_dataset.py` divise par 255), mais `src/evaluate_baseline.py` envoie les images de test en 0–255 sans normalisation. Ce décalage de prétraitement sous-estime l'accuracy réelle du modèle sur le test officiel. L'évaluation corrigée, avec normalisation, est intégrée à `src/optimization/evaluate_fp16.py` (elle écrit `results/fp32_metrics_corrected.json`) et reste à lancer. Les chiffres ci-dessus sont donc ceux de la première évaluation, à remplacer par les chiffres corrigés.

## Structure du dépôt

```text
src/
  check_image_dimensions.py   vérification des dimensions des images
  explore_dataset.py          exploration du dataset
  visualize_samples.py        visualisation d'échantillons
  prepare_dataset.py          prétraitement OpenCV (BGR → RGB, 32×32)
  split_dataset.py            séparation train / validation
  train_baseline.py           entraînement du CNN baseline
  evaluate_baseline.py        évaluation sur le test officiel GTSRB
  optimization/
    quantize_fp16.py          quantization FP16 (TensorFlow Lite)
    evaluate_fp16.py          évaluation du modèle FP16
models/
  baseline_fp32.keras         modèle baseline actuel
  baseline_v1.keras           copie de sauvegarde du baseline v1
results/
  baseline_metrics.json       métriques du baseline sur le test officiel
  baseline_v1_metrics.json    métriques de la v1
  baseline_confusion_matrix.npy
  sample_images.png
dataset/                      labels du test officiel uniquement (voir ci-dessous)
```

## Dataset

Les images GTSRB ne sont pas dans ce dépôt (exclues par `.gitignore`, trop lourdes). Pour reproduire :

1. Télécharger le dataset GTSRB officiel (Final Training Images, Final Test Images, Final Test GT).
2. Le placer localement sous `dataset/` avec la structure attendue par les scripts de `src/`.
3. Lancer la préparation puis la séparation train / validation.

## Lancer le projet

```bash
python -m venv venv
# Windows : venv\Scripts\activate
pip install tensorflow opencv-python numpy matplotlib scikit-learn

python src/prepare_dataset.py
python src/split_dataset.py
python src/train_baseline.py
python src/evaluate_baseline.py
```

Note : `requirements.txt` reste à compléter avec les versions exactes utilisées.

# Traffic Sign Recognition — Edge AI

Projet Capstone Edge AI (ENIAD) : reconnaissance de panneaux de signalisation sur le dataset **GTSRB** (43 classes), optimisation du modèle pour l'embarqué par quantification et pruning avec TensorFlow Lite, comparaison expérimentale des modèles, puis préparation du déploiement sur cible embarquée.

## Concept

Un CNN entraîné sur GTSRB est trop lourd pour une cible embarquée. Le projet compare plusieurs optimisations — Float16, INT8 post-training (PTQ), INT8 quantization-aware training (QAT), quantification hybride et pruning — afin de choisir le modèle offrant le meilleur compromis précision/taille pour un déploiement Edge AI.

## Résultats vérifiés

Évaluation sur le jeu de test officiel GTSRB (**12 630 images, 43 classes**), prétraitement cohérent entre entraînement et évaluation (images 32×32×3, normalisation /255). Source : `results/final_model_comparison.json`.

| Modèle | Accuracy | F1 macro | Taille |
|---|---:|---:|---:|
| Baseline FP32 corrigé | 93,40 % | 90,91 % | 4,173 Mo (fichier Keras) |
| Float16 | 93,40 % | 90,91 % | 0,695 Mo |
| INT8 PTQ | 93,37 % | 90,84 % | 0,360 Mo |
| **INT8 QAT (modèle final)** | **95,67 %** | **93,77 %** | **0,355 Mo** |

Expériences complémentaires présentes dans `results/` : modèle pruné (sparsité ≈ 50 %) et quantification hybride. Le modèle retenu est **INT8 QAT** : meilleure accuracy et F1 macro, fichier de 0,355 Mo, prêt pour un déploiement embarqué.

Remarque méthodologique : les latences mesurées pendant les expériences n'ont pas toutes été obtenues dans des configurations identiques ; elles ne constituent pas une comparaison matérielle équivalente.

## État d'avancement

Réalisé :

- Exploration et prétraitement du dataset GTSRB (31 367 images d'entraînement, 7 842 de validation).
- CNN baseline FP32 (361 067 paramètres, TensorFlow/Keras).
- Conversions et optimisations TensorFlow Lite : FP32, Float16, INT8 PTQ (calibration sur 300 images représentatives), INT8 QAT (fine-tuning puis conversion INT8 complète), hybride, pruning.
- Évaluation des modèles sur le test officiel et comparaison finale (`results/`).

Restant :

- Application de reconnaissance (image en entrée, panneau prédit en sortie).
- Déploiement et validation sur cible embarquée (Jetson Nano envisagée) : **non terminé à ce stade**.
- Mesures de performance sur la cible avec un protocole unique.

## Structure du dépôt

```text
traffic-sign-recognition-edge-ai/
├── src/
│   ├── explore_dataset.py        # exploration du dataset
│   ├── prepare_dataset.py        # prétraitement (BGR→RGB, 32×32)
│   ├── split_dataset.py          # séparation train/validation
│   ├── train_baseline.py         # entraînement du CNN baseline
│   ├── evaluate_baseline.py      # évaluation sur le test officiel
│   └── optimization/             # FP16, INT8 PTQ/QAT, hybride, pruning, comparaison
├── models/                       # modèles Keras et TensorFlow Lite
├── results/                      # métriques JSON et graphiques de comparaison
├── dataset/                      # labels uniquement (images exclues de Git)
└── requirements.txt
```

## Environnements Python

Deux environnements sont utilisés, pour des raisons de compatibilité des outils de quantification :

- `venv` : TensorFlow 2.22.0, Keras 3.16.0 — préparation, entraînement baseline, Float16, INT8 PTQ, évaluations.
- `venv_qat` : TensorFlow 2.15.1, Keras 2.15.0, TensorFlow Model Optimization 0.8.1, NumPy 1.26.4 — QAT et pruning.

## Dataset

Les images GTSRB ne sont pas versionnées (trop lourdes, exclues par `.gitignore`). Pour reproduire : télécharger le dataset officiel GTSRB (Final Training Images, Final Test Images, Final Test GT), le placer localement sous `dataset/` avec la structure attendue par les scripts, puis lancer la préparation et la séparation.

## Lancement indicatif

```bash
python -m venv venv
# Windows : venv\Scripts\activate
pip install tensorflow opencv-python numpy matplotlib scikit-learn

python src/prepare_dataset.py
python src/split_dataset.py
python src/train_baseline.py
python src/evaluate_baseline.py
```

Les scripts d'optimisation se trouvent dans `src/optimization/` ; le QAT et le pruning s'exécutent dans l'environnement `venv_qat`.

## Limites honnêtes

- Le déploiement embarqué complet (Jetson Nano / robot) n'a pas encore été réalisé ni validé.
- Le modèle est un classifieur : une chaîne robot complète nécessitera en plus la détection/localisation du panneau avant classification.
- Les résultats portent sur le test officiel GTSRB, pas encore sur des images réelles prises par une caméra embarquée.

## Auteure

Khawla Gueddouri — élève ingénieure en Robotique et Objets Connectés (ENIAD, Berkane). Projet réalisé en binôme.

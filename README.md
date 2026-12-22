# Traffic Sign Recognition – Edge AI

Projet Capstone Edge AI (ENIAD) : reconnaissance de panneaux de signalisation sur le dataset **GTSRB** (43 classes), optimisation du modèle par quantification (FP16, INT8 PTQ, INT8 QAT) avec TensorFlow Lite, comparaison des modèles, puis déploiement embarqué, rapport technique et présentation de 10 minutes avec démo.

> **État au 22 décembre 2026 : partie expérimentale terminée.** Dataset, prétraitement, CNN baseline, FP16, INT8 PTQ, INT8 QAT, évaluation des quatre modèles, comparaison finale et graphiques sont réalisés. Le modèle final choisi est **INT8 QAT** : accuracy **95,67 %** et taille **0,355 MB**. Restent l'application de reconnaissance, le déploiement, le rapport final et la présentation.

## État d'avancement

### Fait

- [x] Organisation du projet avec Trello
- [x] Choix, téléchargement et exploration du dataset GTSRB officiel (43 classes)
- [x] Prétraitement : conversion BGR → RGB, redimensionnement 32×32×3, normalisation /255 en float32
- [x] Séparation train / validation : 31 367 images d'entraînement, 7 842 de validation
- [x] CNN baseline FP32 entraîné (361 067 paramètres, TensorFlow / Keras)
- [x] Conversion FP32 en TensorFlow Lite
- [x] Quantification FP16
- [x] Quantification INT8 PTQ (calibration sur 300 images représentatives, graine 42)
- [x] Quantification INT8 QAT (transfert de poids vérifié, fine-tuning, conversion INT8 complète)
- [x] Évaluation des quatre modèles sur le jeu de test officiel GTSRB (12 630 images)
- [x] Comparaison finale des modèles (`results/final_model_comparison.json`)
- [x] Génération automatique des cinq graphiques de comparaison (`results/graphs/`, 300 DPI)
- [x] Choix du modèle final : **INT8 QAT**

### À faire

- [ ] Application de reconnaissance : fournir une image et afficher le panneau prédit
- [ ] Test du modèle final INT8 QAT sur des images
- [ ] Déploiement sur plateforme Edge AI si le matériel est disponible (Jetson Nano de la salle robotique, sinon PC) et mesure des performances
- [ ] Rapport technique final
- [ ] Présentation de 10 minutes avec démonstration

Suivi des étapes : tableau Trello « Traffic Sign Recognition – Edge AI ».

## Résultats finaux

Évaluation sur le jeu de test officiel GTSRB (12 630 images, 43 classes), avec un prétraitement cohérent entre entraînement et évaluation (normalisation /255). Source : `results/final_model_comparison.json`.

| Modèle | Accuracy | Precision macro | Recall macro | F1 macro | Taille |
|---|---:|---:|---:|---:|---:|
| Baseline FP32 corrigé | 93,40 % | 92,70 % | 90,19 % | 90,91 % | 4,173 MB |
| FP16 | 93,40 % | 92,70 % | 90,19 % | 90,91 % | 0,695 MB |
| INT8 PTQ | 93,37 % | 92,86 % | 89,99 % | 90,84 % | 0,360 MB |
| **INT8 QAT** | **95,67 %** | **94,57 %** | **93,49 %** | **93,77 %** | **0,355 MB** |

Le modèle **INT8 QAT** offre le meilleur compromis : meilleure accuracy (+2,26 points par rapport au FP32 corrigé), meilleur F1 macro et plus petite taille (−91,48 % par rapport au FP32). C'est le modèle retenu pour la suite du projet.

Remarque méthodologique : les mesures de latence ont été obtenues avec des configurations d'exécution pas toutes identiques ; elles ne doivent pas être interprétées comme une comparaison matérielle parfaitement équivalente.

## Environnements Python

Deux environnements virtuels sont utilisés :

- `venv` : TensorFlow 2.22.0, Keras 3.16.0 — préparation des données, entraînement du baseline, conversions FP16 et INT8 PTQ, évaluations.
- `venv_qat` : TensorFlow 2.15.1, Keras 2.15.0, TensorFlow Model Optimization 0.8.1, NumPy 1.26.4 — fine-tuning QAT, à cause des incompatibilités de versions. Le transfert des poids du modèle original vers cet environnement a été vérifié avant le fine-tuning (accord Top-1 de 100 % sur 100 entrées de contrôle).

## Structure du dépôt

```text
src/
  explore_dataset.py            exploration du dataset
  check_image_dimensions.py     vérification des dimensions des images
  visualize_samples.py          visualisation d'échantillons
  prepare_dataset.py            prétraitement (BGR → RGB, 32×32)
  split_dataset.py              séparation train / validation, normalisation
  train_baseline.py             entraînement du CNN baseline FP32
  evaluate_baseline.py          évaluation sur le test officiel GTSRB
  optimization/
    quantize_fp16.py            quantification FP16 (TensorFlow Lite)
    evaluate_fp16.py            évaluation FP16 et FP32 corrigé
    convert_fp32_tflite.py      conversion FP32 TensorFlow Lite
    quantize_int8_ptq.py        quantification INT8 PTQ
    evaluate_int8_ptq.py        évaluation INT8 PTQ
    export_qat_weights.py       export des poids pour QAT
    prepare_qat_weights.py      reconstruction et chargement des poids QAT
    train_int8_qat.py           fine-tuning QAT
    convert_int8_qat.py         conversion INT8 QAT finale
    evaluate_int8_qat.py        évaluation INT8 QAT
    compare_all_models.py       comparaison des quatre modèles
    plot_model_comparison.py    génération des graphiques
models/
  baseline_fp32.keras           modèle baseline de référence
  baseline_fp32.tflite          baseline au format TensorFlow Lite
  optimized_fp16.tflite         modèle FP16
  optimized_int8_ptq.tflite     modèle INT8 PTQ
  optimized_int8_qat.tflite     modèle final INT8 QAT
  qat_finetuned.h5              modèle QAT fine-tuné
results/
  fp32_metrics_corrected.json   métriques FP32 corrigées
  fp16_metrics.json             métriques FP16
  int8_ptq_metrics.json         métriques INT8 PTQ
  int8_qat_metrics.json         métriques INT8 QAT
  final_model_comparison.json   comparaison finale des quatre modèles
  graphs/                       cinq graphiques de comparaison (PNG, 300 DPI)
dataset/                        labels du test officiel uniquement (voir ci-dessous)
```

## Dataset

Les images GTSRB ne sont pas dans ce dépôt (exclues par `.gitignore`, trop lourdes). Pour reproduire :

1. Télécharger le dataset GTSRB officiel (Final Training Images, Final Test Images, Final Test GT) depuis le site officiel du benchmark.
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
python src/optimization/plot_model_comparison.py
```

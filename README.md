# EEG Sleep–Wake Classification with Machine Learning

Classifying 30-second EEG epochs as **Wake** or **Sleep** on the public [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) dataset, comparing classical machine-learning models on spectral features with deep-learning models on the raw signal.

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/MNE-EEG-4B8BBE" alt="MNE">
</p>

Semester project for the course *Measurements and Control in Biomedical Technology*, School of Electrical and Computer Engineering, National Technical University of Athens (January 2026).

## Highlights

- **End-to-end EEG pipeline**: loading PSG recordings and hypnograms, channel selection, band-pass filtering, 30 s epoching and Welch spectral features.
- **13 models compared**: SVM (linear and RBF), Decision Tree, Random Forest, Gradient Boosting, AdaBoost, Naive Bayes, MLP, kNN, Logistic Regression, plus CNN, Transformer and GRU networks in PyTorch.
- **Subject-independent evaluation**: no subject appears in both training and test data, so the scores measure generalization to new people.
- **Best results**: GRU with **97.7% accuracy** (AUROC 0.997) on held-out subjects; MLP, SVM and kNN reach about **95% accuracy** (Cohen's κ ≈ 0.88) with 5-fold group cross-validation.

## Pipeline

```
Sleep-EDF PSG recordings + hypnograms
        │
        ├─ Channel selection: EEG Fpz–Cz and Pz–Oz
        ├─ Band-pass filter 0.5–30 Hz
        ├─ 30 s epochs, labels: Wake (W) vs Sleep (N1, N2, N3, N4, REM); unknown stages removed
        │
        ├──► Classical ML: Welch PSD → band power features (δ, θ, α, ...) → standardization
        │      → 10 classifiers, 5-fold GroupKFold cross-validation by subject
        │
        └──► Deep learning: raw 2-channel epochs
               → CNN encoder per epoch
               → Transformer / GRU over sequences of neighbouring epochs
               → train / validation / test split by subject, early stopping
```

## Results

### Classical models: 10 subjects, ~27,600 epochs, 5-fold GroupKFold (mean ± std)

| Model | Accuracy | Cohen's κ |
|---|---|---|
| MLP | **0.953 ± 0.037** | **0.884 ± 0.108** |
| kNN (k = 5) | 0.950 ± 0.022 | 0.881 ± 0.063 |
| SVM (linear / RBF) | ≈ 0.95 | ≈ 0.88 |
| Gradient Boosting | 0.936 ± 0.065 | 0.831 ± 0.204 |
| Logistic Regression | 0.934 ± 0.042 | 0.845 ± 0.104 |
| Random Forest | 0.929 ± 0.057 | 0.820 ± 0.178 |
| Decision Tree | 0.910 ± 0.060 | 0.780 ± 0.177 |
| AdaBoost | 0.906 ± 0.054 | 0.767 ± 0.178 |
| Gaussian Naive Bayes | 0.732 ± 0.105 | 0.456 ± 0.156 |

### Deep learning: 152 recordings, split by subject 106 / 23 / 23 (test set)

| Model | Accuracy | Balanced accuracy | F1 | AUROC |
|---|---|---|---|---|
| GRU (on CNN embeddings) | **0.977** | **0.976** | **0.963** | **0.997** |
| Transformer (on CNN embeddings) | 0.975 | 0.973 | 0.961 | 0.997 |
| CNN | 0.973 | 0.974 | 0.957 | 0.995 |

<p align="center">
  <img src="docs/figures/tree_models_confusion_matrices.png" alt="Mean confusion matrices of the tree-based models over 5 folds" width="650">
</p>

**Observations**
- Most models perform well, which shows that band power in a few frequency bands already separates wake from sleep effectively.
- Performance varies between folds because of differences between subjects; one fold is clearly harder for every model.
- The networks converge within a few epochs. Sequence models (Transformer, GRU) that see neighbouring epochs give a small further gain over the single-epoch CNN.

## Repository structure

```
├── notebooks/
│   ├── 01_svm.ipynb
│   ├── 02_trees_and_boosting.ipynb
│   ├── 03_naive_bayes_and_mlp.ipynb
│   ├── 04_knn_and_logistic_regression.ipynb
│   └── 05_neural_networks_cnn_transformer_gru.ipynb
├── docs/
│   ├── report_el.pdf      # full project report (in Greek)
│   ├── slides_el.pdf      # presentation (in Greek)
│   └── figures/
└── requirements.txt
```

The notebooks keep their outputs, so the results and plots can be viewed directly on GitHub. Code comments are partly in Greek.

## Running the notebooks

- **Notebooks 01–04** were developed in Google Colab and download the recordings they need from PhysioNet automatically (with MNE or `wget`).
- **Notebook 05** was run on Kaggle with a GPU, using the Sleep-EDF Cassette dataset attached at `/kaggle/input/physiobank-database-sleep-edfx-cassette`. To run it elsewhere, download the dataset and change `DATA_DIR`.

To run them locally:

```bash
git clone https://github.com/MichailFra/eeg-sleep-wake-state-classification.git
cd eeg-sleep-wake-state-classification
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Dataset

[Sleep-EDF Database Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) (Sleep Cassette subset), PhysioNet. The data is not included in this repository.

> Kemp B., Zwinderman A. H., Tuk B., Kamphuisen H. A. C., Oberyé J. J. L. *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.* IEEE Transactions on Biomedical Engineering 47(9):1185–1194, 2000.
>
> Goldberger A. et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215–e220, 2000.

## Team

- Michail Frantzeskakis ([@MichailFra](https://github.com/MichailFra))
- Nikos Alexandropoulos ([@NALEX-0](https://github.com/NALEX-0))
- Theodoros Rimagmos ([@Teori14](https://github.com/Teori14))
- Panagiotis Avgerinos
- Konstantinos Mantzaris

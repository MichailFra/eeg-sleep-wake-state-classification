<h1 align="center">EEG Sleep–Wake State Classification</h1>

<p align="center">
  Wake/Sleep state classification of EEG signals (Sleep-EDF) with classical ML and CNN/Transformer networks
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/MNE-EEG-4B8BBE" alt="MNE">
  <img src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
</p>

<p align="center">
  <a href="#results-at-a-glance">Results</a> ·
  <a href="#method">Method</a> ·
  <a href="#detailed-results">Detailed results</a> ·
  <a href="#notebooks">Notebooks</a> ·
  <a href="#running-the-code">Running</a> ·
  <a href="docs/report_el.pdf">Report (PDF)</a>
</p>

---

Semester project for the course *Measurements and Control in Biomedical Technology*, School of Electrical and Computer Engineering, National Technical University of Athens (January 2026).

- **Preprocessing:** an EEG dataset of 10 recordings with ~27,600 30-second epochs in total, using signal filtering and spectral feature extraction with Welch's method, in Python.
- **Models:** trained 10 classical ML algorithms and 3 neural networks (CNN, Transformer, GRU), evaluated with grouped 5-fold cross-validation and a held-out test set, and compared their performance using appropriate evaluation metrics (accuracy, Cohen's κ, F1, AUROC).

## Results at a glance

| | Best model | Accuracy | Other metrics | Evaluation |
|---|---|---|---|---|
| **Classical ML** | MLP | **95.3%** | Cohen's κ 0.88 | 5-fold cross-validation, grouped by recording |
| **Deep learning** | GRU on CNN embeddings | **97.7%** | AUROC 0.997 · F1 0.963 | held-out test recordings |

<p align="center">
  <img src="docs/figures/mlp_confusion_matrix.png" alt="MLP confusion matrix summed over the 5 folds" width="330">
  <img src="docs/figures/gru_confusion_matrix_test.png" alt="GRU confusion matrix on the test set" width="370">
</p>
<p align="center"><sub>The best model of each family. Left: MLP, confusion matrix summed over the 5 folds. Right: GRU on the held-out test set (~61,000 epochs).<br>Confusion matrices for all 13 models are under <a href="#confusion-matrices-for-all-models">Detailed results</a>.</sub></p>

## Method

```
Sleep-EDF PSG recordings + hypnograms
        │
        ├─ Channels: EEG Fpz–Cz and Pz–Oz (100 Hz)
        ├─ Band-pass filter 0.5–30 Hz
        ├─ 30 s epochs · labels: Wake (W) vs Sleep (N1, N2, N3, N4, REM) · unknown stages removed
        │
        ├──► Classical ML
        │      Welch PSD → band power per epoch (δ 0.5–4, θ 4–8, α 8–13, β 13–30 Hz) → standardization
        │      → SVM, trees, boosting, Naive Bayes, MLP, kNN, Logistic Regression
        │      → 5-fold GroupKFold
        │
        └──► Deep learning (PyTorch)
               raw 2-channel epochs (2 × 3000 samples)
               → CNN encoder per epoch
               → Transformer / GRU over sequences of neighbouring epochs
               → 70 / 15 / 15 split by recording · early stopping on validation F1
```

**Evaluation choices**
- **Grouped splits.** All epochs of a recording stay on the same side of every split, so a model is never tested on a night it has seen during training. The SVM notebook uses one night from each of 10 different subjects, so its folds are also subject-independent. In the other notebooks, the two nights of the same subject can fall on different sides of a split.
- **Metrics beyond accuracy.** About 70% of the epochs are Wake, so we also report Cohen's κ, balanced accuracy, F1 and AUROC.

## Detailed results

### Classical models: 10 recordings, ~27,600 epochs, 5-fold GroupKFold (mean ± std)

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

### Deep learning: 152 recordings, 106 / 23 / 23 split by recording (test set)

| Model | Accuracy | Balanced accuracy | F1 | AUROC |
|---|---|---|---|---|
| GRU (on CNN embeddings) | **0.977** | **0.976** | **0.963** | **0.997** |
| Transformer (on CNN embeddings) | 0.975 | 0.973 | 0.961 | 0.997 |
| CNN | 0.973 | 0.974 | 0.957 | 0.995 |

### Confusion matrices for all models

<details>
<summary><b>Show all 13 confusion matrices</b> (click to expand)</summary>
<br>

**SVM (linear and RBF)**, summed over 5 folds
<p align="center"><img src="docs/figures/svm_confusion_matrices.png" alt="Linear and RBF SVM confusion matrices" width="620"></p>

**Decision Tree, Random Forest, Gradient Boosting, AdaBoost**, mean over 5 folds
<p align="center"><img src="docs/figures/tree_models_confusion_matrices.png" alt="Tree-based models confusion matrices" width="620"></p>

**Naive Bayes and MLP**, summed over 5 folds
<p align="center">
  <img src="docs/figures/naive_bayes_confusion_matrix.png" alt="Naive Bayes confusion matrix" width="300">
  <img src="docs/figures/mlp_confusion_matrix.png" alt="MLP confusion matrix" width="300">
</p>

**kNN and Logistic Regression**, summed over 5 folds
<p align="center">
  <img src="docs/figures/knn_confusion_matrix.png" alt="kNN confusion matrix" width="300">
  <img src="docs/figures/logistic_regression_confusion_matrix.png" alt="Logistic Regression confusion matrix" width="340">
</p>

**CNN, Transformer, GRU**, test set
<p align="center">
  <img src="docs/figures/cnn_confusion_matrix_test.png" alt="CNN confusion matrix" width="280">
  <img src="docs/figures/transformer_confusion_matrix_test.png" alt="Transformer confusion matrix" width="280">
  <img src="docs/figures/gru_confusion_matrix_test.png" alt="GRU confusion matrix" width="280">
</p>
</details>

### Key findings
- **Simple spectral features go a long way.** Band power in four frequency bands is enough for most classical models to reach about 95% accuracy, and even a linear SVM does well.
- **Context helps the networks.** The Transformer and GRU, which look at neighbouring epochs, improve slightly on the single-epoch CNN.
- **Recordings differ.** One fold is clearly harder for every classical model, which shows how much performance depends on the individual recording.
- **Naive Bayes performs worst**: it often labels wake epochs as sleep, which lowers its recall for the Wake class.

### Future work
- Full sleep staging (W, N1, N2, N3, REM) instead of binary Wake/Sleep.
- Adding EOG and EMG channels.
- Strict subject-level splits for all models, using both nights of each subject on the same side.
- Robustness to noisy or artefact-heavy recordings.

## Notebooks

| Notebook | Models |
|---|---|
| [`01_svm.ipynb`](notebooks/01_svm.ipynb) | Linear SVM, RBF SVM |
| [`02_trees_and_boosting.ipynb`](notebooks/02_trees_and_boosting.ipynb) | Decision Tree, Random Forest, Gradient Boosting, AdaBoost |
| [`03_naive_bayes_and_mlp.ipynb`](notebooks/03_naive_bayes_and_mlp.ipynb) | Gaussian Naive Bayes, MLP |
| [`04_knn_and_logistic_regression.ipynb`](notebooks/04_knn_and_logistic_regression.ipynb) | kNN, Logistic Regression |
| [`05_neural_networks_cnn_transformer_gru.ipynb`](notebooks/05_neural_networks_cnn_transformer_gru.ipynb) | CNN, Transformer, GRU |

The notebooks keep their outputs, so all results and plots can be viewed directly on GitHub. Code comments are partly in Greek. The full report and slides (in Greek) are in [`docs/`](docs/).

## Running the code

- **Notebooks 01–04** were developed in Google Colab and download the recordings they need from PhysioNet automatically (with MNE or `wget`).
- **Notebook 05** was run on Kaggle with a GPU, using the Sleep-EDF Cassette dataset attached at `/kaggle/input/physiobank-database-sleep-edfx-cassette`. To run it elsewhere, download the dataset and change `DATA_DIR`.

```bash
git clone https://github.com/MichailFra/eeg-sleep-wake-state-classification.git
cd eeg-sleep-wake-state-classification
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Dataset

[Sleep-EDF Database Expanded](https://physionet.org/content/sleep-edfx/1.0.0/), Sleep Cassette subset, from PhysioNet. The data is not included in this repository.

> Kemp B., Zwinderman A. H., Tuk B., Kamphuisen H. A. C., Oberyé J. J. L. *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.* IEEE Transactions on Biomedical Engineering 47(9):1185–1194, 2000.
>
> Goldberger A. et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215–e220, 2000.

## Team

- Michail Frantzeskakis ([@MichailFra](https://github.com/MichailFra))
- Nikos Alexandropoulos ([@NALEX-0](https://github.com/NALEX-0))
- Theodoros Rimagmos ([@Teori14](https://github.com/Teori14))
- Panagiotis Avgerinos
- Konstantinos Mantzaris

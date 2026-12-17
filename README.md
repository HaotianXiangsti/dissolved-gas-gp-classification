# Dissolved-gas identification from CV curves with Gaussian-process regression

This repository identifies which gas (CH<sub>4</sub>, CO<sub>2</sub> or N<sub>2</sub>O) is dissolved in water from cyclic-voltammetry (CV) curves recorded with catalyst-modified electrodes. Two settings are covered:

- **One electrode in the water**: a single electrode identifies the gas.
- **Several electrodes in the same water**: the curves of several electrodes are combined.

## Getting started

**1. Get the code.** Clone the repository, or click **Code → Download ZIP** on this page and unzip it:

```bash
git clone https://github.com/HaotianXiangsti/dissolved-gas-gp-classification.git
cd dissolved-gas-gp-classification
```

**2. Put the data workbook in the repository folder.** Copy `CV_Data_Different_Catalyst_Dissolved_Gas_.xlsx` into the top-level folder, at the same level as the `.py` scripts (not inside `results/`):

```
dissolved-gas-gp-classification/
├── CV_Data_Different_Catalyst_Dissolved_Gas_.xlsx   <- put the workbook here
├── prepare_data.py
├── gp_gas_classification.py
├── compare_classifiers.py
├── requirements.txt
├── README.md
└── results/
```

`prepare_data.py` reads the `.xlsx` file it finds in this folder, so the file name does not need to match exactly; keep only one `.xlsx` file there. A workbook stored elsewhere can be given by its path instead: `python prepare_data.py /path/to/workbook.xlsx`.

**3. Install the packages and run.**

```bash
pip install -r requirements.txt
python prepare_data.py                               # reads the .xlsx in this folder, writes data/*.csv
python gp_gas_classification.py                      # each electrode alone, and all 9 together
```

More options are listed under [Usage](#usage).

## Data

The workbook has one sheet per electrode:

- **Electrodes (9):** Ni, Zn, Co, Pt, Pd, Ag, Au, Cu on zeolite/CNT/Au SPE, and zeolite only.
- **Gases and concentrations (ppm):**

  | Level | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | CH<sub>4</sub> | 1.1 | 2.2 | 6.8 | 11.35 | 15.98 |
  | CO<sub>2</sub> | 0.5 | 1 | 2 | 4 | 8 |
  | N<sub>2</sub>O | 1.2 | 3.6 | 6 | 8.4 | 12 |

  Each gas also has a 0 ppm measurement.
- **Curves:** three CV cycles per condition, 0 → 1 → 0 V, 200 potential points.

`prepare_data.py` converts the workbook into `data/gas_cv_curves.csv` (one row per curve, 486 rows) and `data/gas_cv_potential.csv` (the potential of each current column).

## Method

**1. Blank subtraction.** Each curve is referenced to the mean of the three 0 ppm curves of the same electrode and gas:

```math
\Delta\mathbf{x} = \mathbf{x} - \bar{\mathbf{x}}_{0}, \qquad \bar{\mathbf{x}}_{0} = \frac{1}{3}\sum_{k=1}^{3} \mathbf{x}_{0,k}
```

where $`\mathbf{x}`$ is the current at the 200 potentials and $`\mathbf{x}_{0,k}`$ are the three 0 ppm curves.

**2. Several electrodes in the same water.** The blank-subtracted curves of the electrodes in $`S = \{e_1, \dots, e_k\}`$ are joined end to end; $`k = 1`$ is the single-electrode case:

```math
\Delta\mathbf{x}_{S} = \big[\,\Delta\mathbf{x}_{e_1}^{\top},\ \Delta\mathbf{x}_{e_2}^{\top},\ \dots,\ \Delta\mathbf{x}_{e_k}^{\top}\,\big]^{\top}
```

**3. Standardization and PCA.** Each entry is standardized with the training mean $`m_j`$ and standard deviation $`s_j`$, then projected onto the principal directions $`\mathbf{W}`$ that keep 99% of the training variance:

```math
z_j = \frac{\Delta x_j - m_j}{s_j}, \qquad \mathbf{u} = \mathbf{W}^{\top}\mathbf{z}
```

**4. GP regression classifier.** For each gas $`c`$, a GP regression is fitted to the targets

```math
y_i^{(c)} = \begin{cases} +1, & \text{sample } i \text{ is gas } c\\ -1, & \text{otherwise} \end{cases}
```

with a zero-mean prior $`f_c \sim \mathcal{GP}(0, k)`$ and an RBF kernel shared by the three gases,

```math
k(\mathbf{u},\mathbf{u}') = \sigma_f^{2}\exp\Big(-\frac{\lVert\mathbf{u}-\mathbf{u}'\rVert^{2}}{2\ell^{2}}\Big).
```

The predicted gas has the largest posterior mean,

```math
\mu_c(\mathbf{u}_*) = \mathbf{k}_*^{\top}\big(\mathbf{K} + \sigma_n^{2}\mathbf{I}\big)^{-1}\mathbf{y}^{(c)}, \qquad \hat{c} = \arg\max_{c}\ \mu_c(\mathbf{u}_*),
```

where $`\mathbf{u}_*`$ is the test sample, $`K_{ij} = k(\mathbf{u}_i, \mathbf{u}_j)`$ over the $`n`$ training samples, $`[\mathbf{k}_*]_i = k(\mathbf{u}_*, \mathbf{u}_i)`$ and $`\sigma_n^2`$ is the noise variance. The hyperparameters $`\boldsymbol{\theta} = (\sigma_f, \ell, \sigma_n)`$ maximize the marginal likelihood:

```math
\boldsymbol{\theta}^{\star} = \arg\max_{\boldsymbol{\theta}} \sum_{c} \log \mathcal{N}\big(\mathbf{y}^{(c)};\, \mathbf{0},\, \mathbf{K}_{\boldsymbol{\theta}} + \sigma_n^{2}\mathbf{I}\big)
```

**5. Evaluation.** Leave-one-out over the 45 samples of each electrode set (3 gases × 5 concentrations × 3 cycles): each sample is predicted by a model trained on the other 44. Standardization, PCA and the GP are fitted on the training samples only.

## Usage

```bash
pip install -r requirements.txt
python prepare_data.py                               # reads the .xlsx in this folder, writes data/*.csv
python gp_gas_classification.py                      # each electrode alone, and all 9 together
python gp_gas_classification.py --electrodes Ni,Zn   # any chosen set of electrodes in the same water
python gp_gas_classification.py --subsets            # all 511 electrode sets (a few minutes)
python compare_classifiers.py                        # GP regression and other classifiers
```

Outputs are written to `results/`.

## Results

### One electrode in the water

| Electrode | Ni | Zn | Co | Pt | Pd | Ag | Au | Cu | Zeolite only |
|---|---|---|---|---|---|---|---|---|---|
| Accuracy | 100% | 100% | 100% | 100% | 97.8% | 100% | 100% | 97.8% | 100% |

403 of 405 leave-one-out predictions are correct (99.5% on average).

### Several electrodes in the same water

| Number of electrodes | Electrode sets | Mean accuracy | Worst set | Sets at 100% |
|---|---|---|---|---|
| 1 | 9 | 99.5% | 97.8% | 7 of 9 |
| 2 | 36 | 99.9% | 97.8% | 34 of 36 |
| 3 to 9 | 466 | 100% | 100% | 466 of 466 |

Any set of three or more electrodes identifies the gas in every sample.

### Comparison with other classifiers

Same features (blank subtraction, standardization, PCA) and the same leave-one-out protocol:

| Classifier | One electrode (mean of 9) | All 9 electrodes |
|---|---|---|
| **GP regression** | **99.5%** | **100%** |
| LDA (shrinkage) | 99.5% | 100% |
| Logistic regression | 99.0% | 100% |
| kNN (3 neighbors) | 99.0% | 100% |
| MLP (32 hidden units) | 99.0% | 100% |
| GP classifier (Laplace) | 98.8% | 100% |
| SVM (RBF kernel) | 98.0% | 100% |

### Result files

| File | Content |
|---|---|
| `results/loocv_summary.txt` | Accuracy and confusion matrix of each electrode and of all 9 together |
| `results/loocv_predictions.csv` | Prediction and class probabilities for every sample |
| `results/subsets_summary.txt` | Accuracy by number of electrodes |
| `results/subsets_accuracy.csv` | Accuracy of each of the 511 electrode sets |
| `results/classifier_comparison.txt`, `.csv` | Leave-one-out accuracy of each classifier and electrode set |

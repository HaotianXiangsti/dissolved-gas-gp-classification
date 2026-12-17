"""Leave-one-out accuracy of the GP regression classifier and other scikit-learn classifiers.

Every classifier uses the same features as gp_gas_classification.py: blank-subtracted curves,
standardized, then PCA keeping 99% of the variance (fitted on the training data of each fold).
Feature sets: each electrode alone, and the nine electrodes joined end to end.

Usage: python compare_classifiers.py [--data-dir data] [--out-dir results] [--jobs 2]
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from gp_gas_classification import GPRegressionClassifier, load_blank_subtracted

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")  # also silences the parallel workers

CLASSIFIERS = {
    "GP regression": lambda: GPRegressionClassifier(),
    "LDA (shrinkage)": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    "Logistic regression": lambda: LogisticRegression(max_iter=5000),
    "kNN (3 neighbors)": lambda: KNeighborsClassifier(3),
    "MLP (32 hidden units)": lambda: MLPClassifier((32,), max_iter=3000, random_state=0),
    "GP classifier (Laplace)": lambda: GaussianProcessClassifier(ConstantKernel() * RBF(), random_state=0),
    "SVM (RBF kernel)": lambda: SVC(),
}


def loocv_accuracy(X, y):
    acc = {}
    for name, make in CLASSIFIERS.items():
        correct = 0
        for i in range(len(y)):
            train = np.arange(len(y)) != i
            model = make_pipeline(StandardScaler(), PCA(n_components=0.99), make()).fit(X[train], y[train])
            correct += int(model.predict(X[i:i + 1])[0] == y[i])
        acc[name] = correct / len(y)
    return acc


def run_set(name, X, y):
    return name, loocv_accuracy(X, y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data-dir", default=os.path.join(here, "data"))
    ap.add_argument("--out-dir", default=os.path.join(here, "results"))
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    X, samples = load_blank_subtracted(a.data_dir)
    y = samples.label.to_numpy()
    sets = {e: X[e] for e in X}
    sets["All 9 electrodes"] = np.concatenate(list(X.values()), axis=1)
    results = dict(Parallel(n_jobs=a.jobs)(delayed(run_set)(n, F, y) for n, F in sets.items()))

    table = pd.DataFrame(results).T[list(CLASSIFIERS)]
    singles = [n for n in table.index if n != "All 9 electrodes"]
    table.loc["Mean of single electrodes"] = table.loc[singles].mean()
    table = table.loc[singles + ["Mean of single electrodes", "All 9 electrodes"]]
    table.round(4).to_csv(os.path.join(a.out_dir, "classifier_comparison.csv"), index_label="electrodes")
    text = "Leave-one-out accuracy (45 samples per electrode set)\n\n" + (table * 100).round(1).to_string() + "\n"
    open(os.path.join(a.out_dir, "classifier_comparison.txt"), "w").write(text)
    print(text)

"""Dissolved-gas identification from cyclic-voltammetry curves with Gaussian-process regression.

Data (written by prepare_data.py into data/)
  gas_cv_curves.csv     one row per CV curve (486 rows):
                        electrode, sheet, gas (CH4/CO2/N2O), concentration_ppm, level (0 = 0 ppm blank, 1-5),
                        cycle (1-3), I_001 ... I_200 = current in uA at the 200 potential points
  gas_cv_potential.csv  potential (V vs Ag/AgCl) of each current column I_001 ... I_200; 0 -> 1 V forward, then back to 0 V

Pipeline (same for every electrode set)
  1. Blank subtraction: dI = I - mean of the three 0 ppm curves of the same electrode and gas block.
  2. Features: dI of one electrode (200 values), or dI of several electrodes placed end to end
     (the same water sample read by each electrode: same gas, concentration and cycle).
  3. Standardize each feature, then PCA keeping 99% of the variance (fitted on the training data only).
  4. GP regression classifier: for each gas c, a GP regression on targets +1 (sample is gas c) / -1 (not c).
     The three GPs share one kernel  k(u,u') = s_f^2 exp(-|u-u'|^2 / (2 l^2)) + s_n^2 [u = u'],
     whose hyperparameters maximize the marginal likelihood. Predicted gas = largest posterior mean.
     Class probabilities = P(gas c has the largest GP value), estimated from the posterior mean and std.
  5. Leave-one-out: hold out one sample, train on the other 44, predict it; repeat for all 45.

Usage
  python gp_gas_classification.py                      each electrode alone + all 9 together
  python gp_gas_classification.py --electrodes Ni,Zn   one chosen set of electrodes in the same water
  python gp_gas_classification.py --subsets            all 511 electrode sets (k = 1..9), several minutes
  Options: --data-dir DIR (default data), --out-dir DIR (default results), --jobs N
"""
import argparse
import itertools
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")  # also silences the parallel workers
GASES = ["CH4", "CO2", "N2O"]
CURRENT_COLS = [f"I_{i:03d}" for i in range(1, 201)]


# ----------------------------------------------------------------------------- data
def load_blank_subtracted(data_dir):
    """Return {electrode: dI array (45, 200)} and the sample table (45 rows: gas, level, ppm, cycle, label)."""
    df = pd.read_csv(os.path.join(data_dir, "gas_cv_curves.csv"))
    samples = (df[df.level > 0][["gas", "level", "concentration_ppm", "cycle"]]
               .drop_duplicates().sort_values(["gas", "level", "cycle"]).reset_index(drop=True))
    samples["label"] = samples.gas.map({g: i for i, g in enumerate(GASES)})
    X = {}
    for elec, d in df.groupby("electrode", sort=False):
        rows = []
        for _, s in samples.iterrows():
            blank = d[(d.gas == s.gas) & (d.level == 0)][CURRENT_COLS].to_numpy().mean(0)
            curve = d[(d.gas == s.gas) & (d.level == s.level) & (d.cycle == s.cycle)][CURRENT_COLS].to_numpy()[0]
            rows.append(curve - blank)
        X[elec] = np.array(rows)
    return X, samples


# ----------------------------------------------------------------------------- model
class GPRegressionClassifier(BaseEstimator, ClassifierMixin):
    """One GP regression per class on +1/-1 targets, shared kernel; predict the class with largest mean."""

    def __init__(self, n_restarts=2, n_draws=4000):
        self.n_restarts = n_restarts
        self.n_draws = n_draws

    def fit(self, U, y):
        self.n_classes_ = 3
        Y = 2.0 * np.eye(self.n_classes_)[y] - 1.0
        kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.1)
        self.gp_ = GaussianProcessRegressor(kernel, n_restarts_optimizer=self.n_restarts, random_state=0).fit(U, Y)
        return self

    def predict(self, U):
        return self.gp_.predict(U).argmax(1)

    def predict_proba(self, U):
        mu, sd = self.gp_.predict(U, return_std=True)
        sd = np.broadcast_to(np.asarray(sd).reshape(len(U), -1), mu.shape)
        draws = mu[None] + sd[None] * np.random.default_rng(0).standard_normal((self.n_draws, *mu.shape))
        winner = draws.argmax(-1)
        return np.stack([(winner == c).mean(0) for c in range(self.n_classes_)], axis=1)


def make_model(n_restarts=2):
    return make_pipeline(StandardScaler(), PCA(n_components=0.99), GPRegressionClassifier(n_restarts))


def loocv(X, y, with_proba=True, n_restarts=2):
    n = len(y)
    pred, proba = np.zeros(n, int), np.zeros((n, 3))
    for i in range(n):
        train = np.arange(n) != i
        m = make_model(n_restarts).fit(X[train], y[train])
        pred[i] = m.predict(X[i:i + 1])[0]
        if with_proba:
            proba[i] = m.predict_proba(X[i:i + 1])[0]
    return pred, proba


# ----------------------------------------------------------------------------- reports
def confusion(y, pred):
    cm = pd.DataFrame(0, index=[f"true {g}" for g in GASES], columns=[f"pred {g}" for g in GASES])
    for t, p in zip(y, pred):
        cm.iloc[t, p] += 1
    return cm


def run_sets(X, samples, sets, out_dir, jobs):
    y = samples.label.to_numpy()

    def one(name, elecs):
        feats = np.concatenate([X[e] for e in elecs], axis=1)
        return name, loocv(feats, y)

    results = dict(Parallel(n_jobs=jobs)(delayed(one)(n, e) for n, e in sets.items()))
    lines, tables = [], []
    lines.append(f"Leave-one-out accuracy (45 samples each)\n{'electrodes':30s} correct  accuracy")
    for name, (pred, proba) in results.items():
        ok = pred == y
        lines.append(f"{name:30s} {ok.sum():3d}/45   {ok.mean():6.1%}")
        t = samples[["gas", "concentration_ppm", "cycle"]].copy()
        t.insert(0, "electrodes", name)
        t["predicted"] = [GASES[p] for p in pred]
        t["correct"] = ok
        for c, g in enumerate(GASES):
            t[f"P({g})"] = proba[:, c].round(4)
        tables.append(t)
    singles = [n for n in results if n in X]
    if len(singles) > 1:
        lines.append(f"{'mean over single electrodes':30s}          "
                     f"{np.mean([(results[n][0] == y).mean() for n in singles]):6.1%}")
    allpred = pd.concat(tables, ignore_index=True)
    wrong = allpred[~allpred.correct]
    lines.append(f"\nMisclassified samples ({len(wrong)}):")
    lines += [f"  {r.electrodes:28s} {r.gas} {r.concentration_ppm:g} ppm cycle {r.cycle} -> {r.predicted}"
              for r in wrong.itertuples()] or ["  none"]
    for name, (pred, _) in results.items():
        lines.append(f"\nConfusion matrix: {name}\n{confusion(y, pred).to_string()}")
    report = "\n".join(lines)
    allpred.to_csv(os.path.join(out_dir, "loocv_predictions.csv"), index=False)
    with open(os.path.join(out_dir, "loocv_summary.txt"), "w") as f:
        f.write(report + "\n")
    print(report)


def run_all_subsets(X, samples, out_dir, jobs):
    y = samples.label.to_numpy()
    E = list(X)
    subsets = [s for k in range(1, len(E) + 1) for s in itertools.combinations(E, k)]

    def one(s):
        pred, _ = loocv(np.concatenate([X[e] for e in s], axis=1), y, with_proba=False, n_restarts=0)
        return s, (pred == y).mean()

    acc = dict(Parallel(n_jobs=jobs)(delayed(one)(s) for s in subsets))
    pd.DataFrame([dict(k=len(s), electrodes="+".join(s), accuracy=a) for s, a in acc.items()]) \
        .to_csv(os.path.join(out_dir, "subsets_accuracy.csv"), index=False)
    lines = [f"All electrode sets, leave-one-out accuracy\n"
             f"{'k':>2s} {'sets':>5s} {'mean':>7s} {'worst':>7s} {'best':>7s} {'sets at 100%':>13s}"]
    for k in range(1, len(E) + 1):
        a = np.array([v for s, v in acc.items() if len(s) == k])
        lines.append(f"{k:2d} {len(a):5d} {a.mean():7.1%} {a.min():7.1%} {a.max():7.1%} {(a > 0.9995).mean():13.0%}")
    report = "\n".join(lines)
    with open(os.path.join(out_dir, "subsets_summary.txt"), "w") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data-dir", default=os.path.join(here, "data"))
    ap.add_argument("--out-dir", default=os.path.join(here, "results"))
    ap.add_argument("--electrodes", help="comma-separated electrodes used together, e.g. Ni,Zn")
    ap.add_argument("--subsets", action="store_true", help="evaluate all 511 electrode sets")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    X, samples = load_blank_subtracted(a.data_dir)
    if a.subsets:
        run_all_subsets(X, samples, a.out_dir, a.jobs)
    elif a.electrodes:
        chosen = a.electrodes.split(",")
        run_sets(X, samples, {"+".join(chosen): chosen}, a.out_dir, a.jobs)
    else:
        sets = {e: [e] for e in X}
        sets["All 9 electrodes"] = list(X)
        run_sets(X, samples, sets, a.out_dir, a.jobs)

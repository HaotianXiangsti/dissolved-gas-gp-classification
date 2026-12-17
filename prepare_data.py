"""Convert the CV workbook into the two CSV files read by the other scripts.

The workbook has one sheet per electrode. Each sheet holds three gas blocks (CH4, CO2, N2O); each block
has a potential column followed by 18 current columns: 0 ppm and five concentrations, three cycles each.

Usage: python prepare_data.py [workbook.xlsx] [--out-dir data]
With no workbook given, the .xlsx file placed in this folder is used.
"""
import argparse
import glob
import os
import sys

import numpy as np
import openpyxl
import pandas as pd

GAS_BLOCKS = {"CH4": 0, "CO2": 20, "N2O": 40}


def main(xlsx, out_dir):
    wb = openpyxl.load_workbook(xlsx, data_only=True, read_only=True)
    rows, potential = [], None
    for ws in wb.worksheets:
        sheet = list(ws.iter_rows(values_only=True))
        header, body = sheet[0], sheet[2:202]
        electrode = ws.title.replace("Zeolite CNT Au SPE", "").strip() or "Zeolite_only"
        for gas, c0 in GAS_BLOCKS.items():
            v = np.array([r[c0] for r in body], float)
            potential = v if potential is None else potential
            for level in range(6):
                for k in range(3):
                    j = c0 + 1 + 3 * level + k
                    conc = 0.0 if header[j] == 0 else float(str(header[j]).split()[0])
                    rows.append(dict(electrode=electrode, sheet=ws.title, gas=gas, concentration_ppm=conc,
                                     level=level, cycle=k + 1,
                                     **{f"I_{i + 1:03d}": float(r[j]) for i, r in enumerate(body)}))
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "gas_cv_curves.csv"), index=False)
    turn = int(np.argmax(potential))
    pd.DataFrame(dict(column=[f"I_{i + 1:03d}" for i in range(200)], potential_V=potential,
                      sweep=["forward" if i <= turn else "reverse" for i in range(200)])) \
        .to_csv(os.path.join(out_dir, "gas_cv_potential.csv"), index=False)
    print(f"wrote {len(rows)} curves from {len(wb.worksheets)} electrodes to {out_dir}/")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xlsx", nargs="?")
    ap.add_argument("--out-dir", default=os.path.join(here, "data"))
    a = ap.parse_args()
    xlsx = a.xlsx
    if xlsx is None:
        found = sorted(f for f in glob.glob(os.path.join(here, "*.xlsx")) if not os.path.basename(f).startswith("~$"))
        if len(found) != 1:
            sys.exit("Place the CV workbook (.xlsx) in this folder, or give its path: python prepare_data.py <workbook>.xlsx")
        xlsx = found[0]
    print(f"reading {os.path.basename(xlsx)}")
    main(xlsx, a.out_dir)

"""ラベルファイルのそろい具合を点検する。
使い方: python check_labels.py data/labels split.json
分割にある全タンパク質について、3レプリカ x 7現象のラベルと
静的特徴量がそろっているかを表示する。
"""
import json
import sys
from pathlib import Path

import numpy as np

MODES = ("rot_flip", "sasa_expose", "sasa_bury", "ss_form", "ss_diss",
         "pocket_open", "pocket_close")


def main():
    labels_dir = Path(sys.argv[1])
    split = json.loads(Path(sys.argv[2]).read_text())
    groups = {p: g for g in ("train", "val", "test") for p in split[g]}
    bad = []
    for prot in split["train"] + split["val"] + split["test"]:
        f = labels_dir / f"{prot}.npz"
        if not f.exists():
            bad.append((prot, "file missing"))
            continue
        z = np.load(f)
        total = 0
        for r in (1, 2, 3):
            if f"r{r}_res_X" not in z.files:
                bad.append((prot, f"r{r} res_X missing"))
            for m in MODES:
                for kind in ("res", "y"):
                    if f"r{r}_{m}_{kind}" not in z.files:
                        bad.append((prot, f"r{r} {m}_{kind} missing"))
                if f"r{r}_{m}_y" in z.files:
                    y = z[f"r{r}_{m}_y"]
                    if y.shape[1] != 6:
                        bad.append((prot, f"r{r} {m}_y shape {y.shape}"))
                    total += len(y)
        print(f"{prot} [{groups[prot]}] candidates_total={total}")
    print("NG:", bad if bad else "none - all 30 proteins complete")


if __name__ == "__main__":
    main()

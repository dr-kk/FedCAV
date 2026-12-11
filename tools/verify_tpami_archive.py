#!/usr/bin/env python3
"""Validate the captured FedCAV-T evidence ZIP without GPU training."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import statistics
import zipfile

SEEDS = (42, 123, 2026)
EXPECTED = {
    "accuracy": (31.296, 0.942),
    "f1": (29.781, 1.095),
    "forgetting": (19.792, 1.613),
    "bwt": (-19.792, 1.613),
}
FIELDS = {
    "accuracy": "final_avg_accuracy",
    "f1": "final_avg_f1",
    "forgetting": "avg_forgetting",
    "bwt": "bwt",
}
def check(archive):
    with zipfile.ZipFile(archive) as z:
        names = {n.replace("\\", "/"): n for n in z.namelist()}
        py = [n for n in names if n.endswith(".py")]
        csvs = [n for n in names if n.endswith(".csv")]
        assert len(py) == 4, f"Expected 4 training source files, found {len(py)}"
        assert len(csvs) == 287, f"Expected 287 CSV files, found {len(csvs)}"
        records = []
        for seed in SEEDS:
            stem = f"results/e21_fedproto_ucf_s{seed}"
            path = names[f"{stem}/e16_summary.csv"]
            row = next(csv.DictReader(io.StringIO(z.read(path).decode("utf-8-sig"))))
            assert int(row["seed"]) == seed
            assert int(row["clients"]) == 5
            assert int(row["prototype_classes"]) == 101
            r = {k: float(row[v]) for k, v in FIELDS.items()}
            assert all(math.isfinite(v) for v in r.values())
            records.append(r)
        print("FedProto E21 verified:")
        for k, (m, sd) in EXPECTED.items():
            vals = [r[k] for r in records]
            mean, stdev = statistics.mean(vals), statistics.stdev(vals)
            assert abs(mean-m) < 0.001 and abs(stdev-sd) < 0.001, (
                k, mean, stdev, m, sd
            )
            print(f"  {k}: {mean:.3f} +/- {stdev:.3f}")
        print("Source files:", len(py), "CSV files:", len(csvs))
        print("SHA256:", hashlib.sha256(Path(archive).read_bytes()).hexdigest())
        print("ARCHIVE CHECK PASSED")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    check(args.archive)

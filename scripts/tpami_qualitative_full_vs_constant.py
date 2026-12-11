"""Qualitative UCF101 FedCAV-T Full vs Constant-State, stage-5 matched checkpoints.

Reuses the exact official Split-1 test-video preprocessing and stage-5 evaluation
state/prototype-memory rules in scripts/fedcav_t_full.py. Does not train a model.

Run locally from the repository root. Do not use this on untrusted .pt files.
"""
import argparse
import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import TimesformerConfig, TimesformerForVideoClassification
from fedcav_t_full import UCFStageDataset, build_prototype_memory
from fedcav_t_model_v3 import FedCAVTModel


STAGES = [range(0, 20), range(20, 40), range(40, 60), range(60, 80), range(80, 101)]
STATE = [0.0, 0.5, 0.5, 0.5]
CATEGORIES = ("full_only", "constant_only", "both_correct", "both_wrong")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--split-root", required=True)
    p.add_argument("--full-ckpt", required=True)
    p.add_argument("--constant-ckpt", required=True)
    p.add_argument("--stage", type=int, default=5, choices=[1, 2, 3, 4, 5])
    p.add_argument("--limit", type=int, default=400, help="0=all; positive is stratified sampling, not a full metric")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/qualitative_tpami_s42")
    p.add_argument("--examples-per-category", type=int, default=2)
    return p.parse_args()


def load_model(path, device):
    # Never load checkpoints from untrusted sources: pickle contents may execute.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not {"model", "prototype_bank", "stage"}.issubset(ckpt):
        raise ValueError(f"Not a FedCAV-T checkpoint: {path}")
    config = TimesformerConfig.from_pretrained("facebook/timesformer-base-finetuned-k400")
    config.num_labels = 101
    backbone = TimesformerForVideoClassification(config)
    model = FedCAVTModel(backbone, num_labels=101)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    bank = ckpt["prototype_bank"]
    args = ckpt.get("args", {})
    n_items = int(args.get("prototype_attention_items", 128))
    mem = build_prototype_memory(bank, device, max_items=n_items)
    return model, ckpt, mem


def sample_indices(ds, stage, limit, seed):
    groups = [[] for _ in range(stage)]
    for i, (_, y) in enumerate(ds.samples):
        groups[min(y // 20, 4)].append(i)
    if limit <= 0 or limit >= len(ds):
        return list(range(len(ds)))
    rng = random.Random(seed)
    # Round-robin stage-balanced allocation; not equal per class.
    for g in groups:
        rng.shuffle(g)
    out = []
    while len(out) < limit and any(groups):
        for g in groups:
            if g and len(out) < limit:
                out.append(g.pop())
    return sorted(out)


def make_contact_sheet(rows, path, num):
    examples = []
    for cat in CATEGORIES:
        matches = [r for r in rows if r["category"] == cat]
        matches.sort(key=lambda r: (r["ground_truth"], r["video_path"]))
        examples.extend(matches[:num])
    if not examples:
        return
    W, H = 216, 124
    panels = []
    for r in examples:
        cap = cv2.VideoCapture(r["video_path"])
        if not cap.isOpened():
            continue
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for x in [0.2, 0.5, 0.8]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int((count - 1) * x)))
            ok, f = cap.read()
            if ok:
                frames.append(cv2.resize(f, (W, H)))
            else:
                frames.append(np.zeros((H, W, 3), np.uint8))
        cap.release()
        tile = np.full((H + 105, W * 3, 3), 255, dtype=np.uint8)
        tile[:H, :] = np.hstack(frames)
        labels = [
            f"Case: {r['category']}",
            f"Ground truth: {r['ground_truth']}",
            f"Full: {r['full_prediction']}",
            f"Constant: {r['constant_prediction']}",
        ]
        for j, line in enumerate(labels):
            cv2.putText(tile, line[:85], (6, H + 18 + 22*j),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (15, 15, 15), 1, cv2.LINE_AA)
        panels.append(tile)
    if panels:
        cv2.imwrite(str(path), np.vstack(panels))


def main():
    a = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full, cf, mf = load_model(a.full_ckpt, device)
    constant, cc, mc = load_model(a.constant_ckpt, device)
    for c, path in [(cf, a.full_ckpt), (cc, a.constant_ckpt)]:
        if int(c["stage"]) != a.stage:
            raise ValueError(f"Checkpoint stage mismatch: {path}")
    for field in ["seed", "clients", "alpha", "frames", "image_size", "max_stages"]:
        v1 = cf.get("args", {}).get(field)
        v2 = cc.get("args", {}).get(field)
        if v1 is not None and v2 is not None and v1 != v2:
            raise ValueError(f"Checkpoint args mismatch in {field}: {v1} vs {v2}")
    frames = int(cf.get("args", {}).get("frames", 8))
    size = int(cf.get("args", {}).get("image_size", 224))
    class_file = Path(a.split_root) / "classInd.txt"
    names = {}
    for line in class_file.read_text(encoding="utf-8").splitlines():
        index, name = line.strip().split(maxsplit=1)
        names[int(index) - 1] = name
    seen = list(range(sum(len(g) for g in STAGES[:a.stage])))
    ds = UCFStageDataset(a.data_root, str(Path(a.split_root) / "testlist01.txt"),
                         str(class_file), seen, frames=frames, size=size, train=False)
    idxs = sample_indices(ds, a.stage, a.limit, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["sample_index", "video_path", "ground_truth_id", "ground_truth",
            "stage_group", "full_prediction_id", "full_prediction", "full_confidence",
            "constant_prediction_id", "constant_prediction", "constant_confidence",
            "full_correct", "constant_correct", "category"]
    rows, errors = [], []
    state = torch.tensor(STATE, dtype=torch.float32, device=device)
    seen_mask = torch.ones(101, dtype=torch.bool, device=device)
    seen_mask[seen] = False
    for k, i in enumerate(idxs, start=1):
        path, label = ds.samples[i]
        try:
            clip, _ = ds[i]
        except Exception as e:
            errors.append([i, path, str(e)])
            continue
        with torch.inference_mode():
            predictions = []
            for model, memory in [(full, mf), (constant, mc)]:
                logits = model.forward_features(
                    clip.unsqueeze(0).to(device),
                    client_state=state,
                    prototype_features=memory
                )["logits"].float()
                logits[:, seen_mask] = -1e9
                probs = logits.softmax(dim=-1)
                val, pred = probs.max(dim=-1)
                predictions.append((int(pred.item()), float(val.item())))
        (fp, fc), (cp, cconf) = predictions
        f_ok, c_ok = fp == label, cp == label
        cat = ("both_correct" if f_ok and c_ok else
               "full_only" if f_ok else "constant_only" if c_ok else "both_wrong")
        rows.append({
            "sample_index": i, "video_path": path, "ground_truth_id": label,
            "ground_truth": names[label], "stage_group": min(label // 20, 4) + 1,
            "full_prediction_id": fp, "full_prediction": names[fp],
            "full_confidence": f"{fc:.6f}", "constant_prediction_id": cp,
            "constant_prediction": names[cp], "constant_confidence": f"{cconf:.6f}",
            "full_correct": int(f_ok), "constant_correct": int(c_ok), "category": cat
        })
        if k % 50 == 0:
            print(f"Evaluated {k}/{len(idxs)}", flush=True)
    with (out / "matched_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with (out / "decode_errors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["sample_index", "video_path", "reason"]); w.writerows(errors)
    count = Counter(r["category"] for r in rows)
    print("Matched clips:", len(rows), "decode errors:", len(errors))
    print("Categories:", dict(count))
    for group in range(1, a.stage + 1):
        group_rows = [r for r in rows if r["stage_group"] == group]
        if group_rows:
            n = len(group_rows)
            fa = 100 * sum(r["full_correct"] for r in group_rows) / n
            ca = 100 * sum(r["constant_correct"] for r in group_rows) / n
            print(f"Stage group {group}: n={n}; Full={fa:.2f}% Constant={ca:.2f}%")
    make_contact_sheet(rows, out / "qualitative_examples.jpg", a.examples_per_category)
    print("SAVED:", out)
    print("NOTE: Sampled results are illustrative; do not cite as whole-split accuracy.")
    print("NOTE: Global checkpoints use neutral evaluation state [0, .5, .5, .5] in both runs.")


if __name__ == "__main__":
    main()

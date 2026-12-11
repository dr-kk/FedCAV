#!/usr/bin/env python3
"""Publish selected FedCAV-T code and archived CSVs from a local evidence ZIP.

Uses a temporary Git clone; does not modify the user's working experiment tree.
Run: python tools/publish_tpami_evidence.py --archive D:\\RnD\\FedCAV\\FedCAV_TPAMI_Evidence.zip
Requires: Python 3.9+, Git, and GitHub authentication configured for 'git push'.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import zipfile

REPO = "https://github.com/dr-kk/FedCAV.git"
EXPECTED_SOURCE_SHA256 = {
    "fedcav_t_full.py": "f8c3308393e9f1c450c5cd9480ae20375cd222a1927e261925373c8566255f43",
    "fedcav_t_constant_state.py": "f0248081b1fb964737d338c6e2abf20ebea64706900834506aa680dcbabb430c",
    "fedcav_t_model_v3.py": "a30707b1e777a54edf2981218b1018028452639671c83f5f35db7a7b4e5375c1",
    "e16_fedproto_video_ready.py": "2d781ede046b0c6dece85ddee711bdd3f681e0f7b7eb0e7aa719e0d1192d86a2",
}
BANNED_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".avi", ".mp4", ".mov", ".zip", ".env", ".pem", ".key"}
SOURCE = "source/"
RESULTS = "results/"
BUNDLE = "reproducibility/TPAMI_2026-12-11"

def run(*args, cwd=None):
    print("$", " ".join(str(a) for a in args))
    subprocess.run([str(a) for a in args], cwd=cwd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.archive.is_file():
        ap.error(f"Evidence ZIP not found: {args.archive}")
    if not shutil.which("git"):
        ap.error("git is required on PATH")

    entries = {}
    with zipfile.ZipFile(args.archive) as z:
        for info in z.infolist():
            if info.is_dir() or info.filename.endswith("\\"):
                continue
            # PowerShell Compress-Archive on Windows stores backslash separators.
            name = info.filename.replace("\\", "/")
            pure = PurePosixPath(name)
            if pure.is_absolute() or ".." in pure.parts:
                raise ValueError(f"Unsafe ZIP path: {name}")
            if info.file_size > 5_000_000 or pure.suffix.lower() in BANNED_SUFFIXES:
                raise ValueError(f"Unexpected large or disallowed file: {name}")
            if name.startswith(SOURCE) and pure.suffix == ".py":
                if pure.name not in EXPECTED_SOURCE_SHA256 or len(pure.parts) != 2:
                    raise ValueError(f"Unexpected code file: {name}")
                output = f"{BUNDLE}/source/{pure.name}"
            elif name.startswith(RESULTS) and pure.suffix == ".csv":
                output = f"{BUNDLE}/{name}"
            else:
                raise ValueError(f"Unexpected ZIP entry: {name}")
            if output in entries:
                raise ValueError(f"Duplicate path: {output}")
            data = z.read(info)
            digest = hashlib.sha256(data).hexdigest()
            if pure.name in EXPECTED_SOURCE_SHA256:
                if digest != EXPECTED_SOURCE_SHA256[pure.name]:
                    raise ValueError(f"Training code SHA256 mismatch: {name}")
            entries[output] = (data, digest)
    manifest = {
        "source_archive": args.archive.name,
        "sha256_source_archive": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "records": len(entries),
        "files": {p: sha for p, (_, sha) in sorted(entries.items())},
        "notes": [
            "Archived CSV output only. No training was performed by this publication script.",
            "FedProto-adapted E21 reports averaged persistent-client metrics; not directly comparable to global-model FedCAV-T.",
            "Source and result provenance is reported without a claim of perfect experimental equivalence."
        ],
    }
    print(f"Validated {len(entries)} files; source SHA256 checks passed.")
    if args.dry_run:
        print("Dry run passed. No remote changes.")
        return

    with tempfile.TemporaryDirectory(prefix="fedcav-publish-") as tmp:
        root = Path(tmp) / "FedCAV"
        run("git", "clone", "--branch", "main", REPO, root)
        for path, (data, _) in entries.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        index = root / BUNDLE / "manifest.json"
        index.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Keep original captured source in a separate provenance directory.
        # Canonical scripts/ are maintained separately in the repository.
        run("git", "add", "-f", BUNDLE, cwd=root)
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
        if not status.strip():
            print("No changes; GitHub already has this evidence.")
            return
        run("git", "commit", "-m", "repro: publish audited TPAMI experiment code and CSV evidence", cwd=root)
        run("git", "push", "origin", "main", cwd=root)
        print("SUCCESS: https://github.com/dr-kk/FedCAV/tree/main/" + BUNDLE)

if __name__ == "__main__":
    main()

# FedCAV-T reproducibility (December 2026)

This repository holds code and archived experimental records for the five-client, five-stage class-incremental video experiments on UCF101 and HMDB51.

## Source
- `scripts/fedcav_t_full.py`: complete TimeSformer/FedCAV-T training pipeline.
- `scripts/fedcav_t_constant_state.py`: matched control with fixed state vector.
- `scripts/fedcav_t_model_v3.py`: prototype-attention model.
- `scripts/e16_fedproto_video_ready.py`: FedProto-adapted video baseline.
- `requirements_tpami.txt`: import dependencies (versions are not pinned because an exact historical environment manifest is unavailable).
- `docs/TPAMI_experimental_summary_2026-12-11.md`: corrected three-seed results and interpretation.
- `tools/publish_tpami_evidence.py`: validated publisher for the original 4-code + 287-CSV evidence ZIP.

## Reproducing experiments
Install a compatible Python, PyTorch and CUDA environment, then `pip install -r requirements_tpami.txt`. Download UCF101/HMDB51 and official splits separately; never commit video files or checkpoints.

Example UCF101 five-client fixed-replay experiment, run from repository root (PowerShell):

```powershell
$DATA = "D:\RnD\ST-EdgeViT\datasets\UCF101"
$SPLIT = "D:\RnD\FedCAV\data\ucfTrainTestlist"
foreach ($seed in @(42, 123, 2026)) {
  python scripts/fedcav_t_full.py `
    --data-root $DATA --split-root $SPLIT `
    --frames 8 --image-size 224 --batch-size 2 `
    --clients 5 --alpha 0.5 --rounds-per-stage 1 `
    --local-epochs 1 --last-blocks 2 `
    --replay-controller fixed --lambda-replay 1.0 `
    --mu-controller fixed --mu-prox 0.1 `
    --seed $seed --max-stages 5 `
    --checkpoint-dir "checkpoints/repro_full_s$seed" `
    --results-dir "results/repro_full_s$seed"
  if ($LASTEXITCODE -ne 0) { throw "Failed seed $seed" }
}
```

For the matched state ablation substitute `scripts/fedcav_t_constant_state.py` and use unique output folders, leaving all other arguments unchanged.

**Warning:** The above is an intended fixed-parameter configuration, not an assertion that every historical run used the same effective arguments. Archived controller histories and invocation metadata must be checked before claiming exact replication.

## E21 FedProto-adapted benchmark
Five clients, alpha 0.5, one round and epoch per stage, 8 frames at 224px, last two TimeSformer blocks, seed 42/123/2026, prototype lambda 1.0:

```powershell
foreach ($seed in @(42, 123, 2026)) {
  python scripts/e16_fedproto_video_ready.py `
    --data-root $DATA --split-root $SPLIT `
    --frames 8 --image-size 224 --batch-size 2 `
    --clients 5 --alpha 0.5 --rounds-per-stage 1 `
    --local-epochs 1 --last-blocks 2 `
    --lr 0.00002 --weight-decay 0.05 --workers 0 `
    --seed $seed --proto-lambda 1.0 --max-stages 5 `
    --checkpoint-dir "checkpoints/e21_fedproto_ucf_s$seed" `
    --results-dir "results/e21_fedproto_ucf_s$seed"
  if ($LASTEXITCODE -ne 0) { throw "E21 failed seed $seed" }
}
```

**Comparison caveat:** E21 averages evaluations of persistent client models. FedCAV-T evaluates an aggregated global model. These results are not a fully matched architectural comparison.

## Publish complete audited evidence archive
The author's `FedCAV_TPAMI_Evidence.zip` contains 4 Python sources and 287 result CSVs, totaling 291 files. The publisher validates original source SHA-256 hashes, archives data and source under `reproducibility/TPAMI_2026-12-11/`, writes a manifest, commits and pushes. It excludes dataset videos and large checkpoints.

From Windows PowerShell with GitHub Git credentials configured:

```powershell
cd D:\RnD\FedCAV
git clone https://github.com/dr-kk/FedCAV.git "$env:TEMP\FedCAV-Publish"
python "$env:TEMP\FedCAV-Publish\tools\publish_tpami_evidence.py" --archive "D:\RnD\FedCAV\FedCAV_TPAMI_Evidence.zip" --dry-run
python "$env:TEMP\FedCAV-Publish\tools\publish_tpami_evidence.py" --archive "D:\RnD\FedCAV\FedCAV_TPAMI_Evidence.zip"
```

This does not retrain models or modify the original `D:\RnD\FedCAV` working files.

## Scientific limitations
- The Full vs Constant-State advantage on UCF101 is small (about +0.134 pp accuracy).
- On HMDB51 the capacity-matched E1 variant exceeds Full in accuracy, so uniform superiority is not established.
- The archive lacks complete environment locking, historical split/checkpoint hashes and all effective run manifests.
- Signed forgetting and task-wise-clipped forgetting are different quantities.
- Three-seed summaries are descriptive and should not be presented as conclusive statistical superiority.

Do not upload private credentials, dataset videos, training checkpoints, or unpublished personal information.

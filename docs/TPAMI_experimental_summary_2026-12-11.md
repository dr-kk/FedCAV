# FedCAV-T: TPAMI experimental verification (11 December 2026)

This record consolidates experimental summaries from the author's December 2026 runs. Values are **three-seed mean ± sample standard deviation**, unless noted. These are stage-group-averaged metrics and **not pooled clip-level accuracies**.

## UCF101, Split 1 (seeds 42, 123, 2026)

Five clients, Dirichlet alpha 0.5, five stages, TimeSformer; matched recorded parameters for Full vs Constant-State.

| Method | Accuracy (%) | Macro-F1 (%) | Signed forgetting (pp) | BWT (pp) |
|---|---:|---:|---:|---:|
| Full FedCAV-T (fixed replay and proximal settings) | 78.5727 ± 2.5743 | 82.1356 ± 2.7078 | 4.0615 ± 0.9777 | 8.8795 ± 0.2203 |
| Constant-State | 78.4389 ± 2.5380 | 82.0672 ± 2.7077 | 4.4687 ± 1.1658 | 8.3954 ± 0.3733 |
| E2 | 77.009 ± 3.142 | 80.633 ± 3.195 | — | 4.727 ± 1.333 |
| FedProto-adapted E21 (mean client-model evaluation) | 31.296 ± 0.942 | 29.781 ± 1.095 | 19.792 ± 1.613 | −19.792 ± 1.613 |

Full-minus-Constant paired seed-indexed differences: accuracy +0.1338 ± 0.1592 pp; Macro-F1 +0.0684 ± 0.1069 pp; forgetting −0.4073 ± 0.1907 pp; BWT +0.4841 ± 0.2269 pp.

Full and Constant-State source comparison found one functional change at the client-state assignment: the historical state function was replaced by `[0.0, 0.5, 0.5, 0.5]`. Seed and Dirichlet partition functions are identical. Identical historical assignments or checkpoint-to-source identity have not been independently proven.

## HMDB51 (seeds 42, 123, 3407)

Five clients; corresponding aligned-baseline protocol qualifications apply.

| Method | Accuracy (%) | Macro-F1 (%) | Reported signed forgetting (pp) | BWT (pp) |
|---|---:|---:|---:|---:|
| Full Fixed-μ | 46.287 ± 1.795 | 54.496 ± 2.771 | 2.955 ± 0.787 | 5.606 ± 1.363 |
| E1 Fixed-μ | 49.176 ± 1.916 | 57.170 ± 2.326 | 1.227 ± 2.349 | 11.899 ± 1.855 |
| FedProx + Replay | 40.982 ± 0.958 | 48.879 ± 2.091 | −0.972 ± 0.503 | 6.199 ± 1.893 |
| FedAvg Aligned | 28.398 ± 1.998 | 33.924 ± 1.499 | 19.045 ± 2.382 | −19.045 ± 2.382 |
| FedProx Aligned | 27.861 ± 1.776 | 33.484 ± 1.201 | 18.646 ± 2.021 | −18.646 ± 2.021 |
| Full Fixed-Corrected | 45.642 ± 1.575 | 54.030 ± 2.567 | 1.980 ± 1.329 | 7.106 ± 1.272 |

E1 exceeds Full Fixed-μ by +2.889 pp in accuracy, +2.674 pp in Macro-F1, and +6.293 pp BWT. Full performed better on latest-stage accuracy in the matched analysis (20.667 vs 17.222%). This indicates a dataset-dependent retention/acquisition trade-off; do not claim uniform architectural superiority.

## FedProto E21: interpretation and comparability

E21 is a **FedProto-adapted class-incremental video-learning baseline**, not an established exact reproduction of the published FedProto benchmark. It uses five clients but reports the unweighted mean of persistent client-model evaluations, whereas FedCAV-T reports an aggregated global model. **Do not interpret their accuracy gap as a controlled architectural advantage.**

## Reproducibility and limitations

- Figures above are transcribed from the author's experiment consolidation, not independently re-run here.
- Full vs Constant-State recorded training-argument audit passed for seeds 42, 123, 2026 after selecting `gateA_fixed_s42` rather than the adaptive seed-42 run.
- Only three seeds, one class ordering, and the tested heterogeneity setting are documented.
- Signed forgetting can be negative; never silently replace it with nonnegative/clipped forgetting.
- No raw datasets, large checkpoints, or private information belong in this public summary.
- Refer to experiment-specific CSVs and scripts for exact implementation and result provenance.

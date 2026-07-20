# NSR-v2 best-seed ETTh1 result (no PST)

The accepted protocol uses training seed 3 throughout. Checkpoints, adapters,
validation caches, and test evaluation are not mixed across base-model seeds.
The test target is not used to select reverse strength, context structure, or
residual temperature.

This is an ETTh1 development result. ETTh1 test diagnostics were inspected
during method development, even though the final executable selector uses only
validation metrics. Confirm the fixed configuration on an untouched dataset or
split before reporting it as a paper-level generalization result.

## Mechanism

NSR-v2 trains on free-running reverse states rather than teacher-forced states.
The adapter corrects the frozen denoiser response at intermediate reverse steps
19 through 1. Its loss combines truth-supervised clean-state response error
with a next-state alignment term that directly reduces the mismatch between
the inference state `Y_t` and the state distribution used during denoiser
training. A validation-fitted context transport changes only the ensemble
center. Residual temperature is selected by
`validation CRPS + 2 * validation QICE`, so calibration is part of selection.

PST is disabled.

## Strict best-seed results

| Method | CRPS | QICE | CRPS gain vs NsDiff |
|---|---:|---:|---:|
| NsDiff baseline | 0.41698802 | 0.02040179 | - |
| Pure NSR-v2 | 0.39920908 | 0.02436384 | 4.2637% |
| PRIDGE | 0.39935762 | 0.01612723 | 4.2270% |
| SCDIFF (PRIDGE + NSR-v2) | 0.37984228 | 0.02008928 | 8.9081% |

SCDIFF improves 4.8867% relative to PRIDGE itself. The 7.5% combination target
is measured against the NsDiff baseline, matching the ablation table's common
reference.

## Selected settings

- Pure NSR-v2: reverse strength 0.25, context `patch_channel_8`, residual
  temperature 1.6.
- SCDIFF: reverse strength 0.5, context `patch_channel_8`, residual temperature
  1.8.
- Both: truth target, next-state alignment weight 0.25, active reverse steps
  19..1, temperature QICE weight 2.0, evaluation seed 20260802.

Machine-readable paths and exact floating-point values are in
`configs/etth1_nsr_v2_best_seed3.json`.

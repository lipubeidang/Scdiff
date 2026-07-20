# Complete NSR without PST

The benchmark pipeline now treats the old complete NSR configuration as the
default NSR result:

1. Apply the exposure-response adapter inside reverse sampling.
2. Select adapter strength on validation CRPS after baseline-centered residual
   restoration.
3. Build paired PRIDGE and NSR ensembles with common sampling seeds.
4. Train the conditional residual gate on fit/calibration cases only.
5. Fit history-visible context center transport on validation cases only.
6. Freeze all choices and evaluate the test split once.

PST, periodic output calibration, SSSC, oracle priors, RCLR, and rollout-CRPS
adapters are not called by this pipeline.

## ETTh1 reference reproduction

Using the original seed-1 paired ensemble and residual gate, the restored
SCDIFF path reproduces:

| Method | CRPS | Improvement vs PRIDGE |
|---|---:|---:|
| PRIDGE | 0.3993576765 | - |
| Complete NSR, no PST | 0.3828083873 | 4.14398% |

The previous saved result was 0.3828107119 / 4.14339%; the difference is about
2.3e-6 CRPS and comes from repeating the validation optimization.

## Entry points

- `scripts/run_complete_nsr.ps1`: run the complete NSR stages for one trained
  PRIDGE checkpoint and NSR adapter.
- `scripts/run_benchmarks.ps1`: runs complete NSR by default after training the
  adapter. Pass `-PureNSROnly` only for the chain-only ablation.
- Final result:
  `results/benchmark_pridge_nsr/<dataset>/seed<seed>/complete_nsr/context/nsr_context_transport.json`

The complete NSR tools retain the original eight-window diagnostic validation
and test protocol. They should be labelled as fast diagnostic results rather
than multi-seed full-split paper results.

# Monthly online learning with delayed returns

[简体中文](online-learning.zh-CN.md) · [Run instructions](../README.md) · [Paired results](../results/monthly_ablation.json)

## Contribution

We separate slow representation learning from fast calibration. The deployed networks extract forecasts and market structure. The adaptive layer learns which forecast errors remain predictable, then limits the size of each incremental correction relative to the existing forecast. A shared stream of bars feeds two copies of the same initial model. We change only the policy for updating monthly state. This permits a paired test without retraining the feature networks or choosing coefficients from reported IC.

### Predict, seal, then update

1. Start month *m* with information available before its first minute. Both arms compute current features and can use already realized within-month errors. The earlier forecast has to exist and its horizon has to have elapsed. Frozen refers to the monthly state.
2. Compute the 24 successive corrections, the 34-input combination, six incremental readouts, the cross-contract gate and the final multi-horizon residual forecast. Save each arm’s output and its digest before settling the month. Check that February 2021 starts with identical parameters and forecasts.
3. For a bar at *t*, the target is the close at the 30th subsequent observed row of that contract divided by the current close, less one, within the same trading block. Only finite labels with **t < realization time < start of m+1** enter the update. A target spanning the monthly cut is omitted from this fit. The independently constructed scoring target may cross a calendar month within one session. The 34-input fit uses its original traded-row mask. Evaluation retains all forecasts with defined labels, including zeros.
4. For the online arm, append the 24 correction histories, refit the 34-input readout and update covariance, relationship graphs and regression statistics. The frozen arm skips settlement. The final requested month needs no update. Each invocation rebuilds state chronologically from the January checkpoint. No state or neural weights are written back to the release.
5. After both streams finish, verify key order, forecast hashes and full raw coverage. Assign one common target vector to both arms. Scores never drive the update. This implements the monthly rolling protocol allowed in project section 7(c).

### How the correction is constrained

Let *p* be the current prediction and *X* the next feature block. Use historical inner products to remove the projection of each column on *p*, giving *Z = X − p(pᵀX)/(pᵀp)*. Standardize by the column norms with a numerical floor, solve ridge regression against realized returns, then undo the scaling. If the resulting correction is *u*, apply *p + αu* with *α = min(1, cap × ‖p‖ / ‖u‖)*. The cap uses **historical** energy. Only sufficient statistics are needed for these readouts.

| Increment | Inputs | History | Ridge | Cap |
|---|---:|---|---:|---:|
| Quarterly network mean | 1 | expanding | 0.03 | 30% |
| Cross-contract events | 112 | expanding | 0.03 | 30% |
| Cross-contract price moves | 112 | expanding | 0.03 | 30% |
| Realized forecast errors | 8 | 6 months | 3.00 | 10% |
| Price geometry | 8 | 6 months | 0.30 | 60% |
| Relative signals | 48 | 6 months | 0.30 | 60% |
| Cross-contract gate | 12 | 3 months | 0.03 | 5% |

The six-stage design starts with one prediction and adds 289 columns. Including the target gives a 291 × 291 Gram matrix. The gate uses a separate 14 × 14 matrix. The [state update](../scripts/online.py) reuses the [historical solver](../runtime/tmp/qrestore18_locked_a/selection.py). The [runtime](../scripts/raw_tail.py) checks the reconstructed initial coefficients against the released checkpoint. The [state exporter](../research/export_state.py) is provenance code for the original research host. Users only need the included checkpoint.

## Historical ablation

We [replayed the frozen arm](../research/replay_history.py) on the original research host with the monthly state available at the **start of January 2018**. We paired it with the published adaptive predictions. Both use the same dated annual and quarterly forecasts and the same final residual network. The contrast includes monthly graph updates and coefficient changes together. It does not isolate the benefit of retraining the annual or quarterly networks. Both arms cover 11,571,174 rows across 51 contracts.

| Period | Valid labels | Frozen IC | Online IC | Difference |
|---|---:|---:|---:|---:|
| 2018 | 2,918,841 | 0.09052486 | 0.09759652 | +0.00707167 |
| 2019 | 3,259,107 | 0.07957700 | 0.08693389 | +0.00735689 |
| 2020 | 3,305,493 | 0.06970070 | 0.07732347 | +0.00762277 |
| 2021* | 319,785 | 0.06089444 | 0.06044466 | −0.00044978 |
| **2018–2021** | **9,803,226** | **0.07751940** | **0.08447410** | **+0.00695470** |

\* Through 2021-02-02 02:29. Differences use unrounded values. Pooled IC is the uncentered cosine across valid rows. Relative IC increased by 8.97%. January 2018 was identical, then 31 months improved and six declined. Excluding the shared first month gives +0.00705360.

The descriptive 95% percentile interval is **[+0.00338, +0.01031]**. We sampled paired circular blocks of three consecutive months 10,000 times with seed 2017, trimmed each draw to 38 months, summed dot products and squared norms and recomputed both pooled ICs. This resamples existing forecasts without refitting. A stale multi-year control, the short final month and prior exposure to test scores in upstream research limit interpretation. This is a retrospective estimate of IC, with no direct implication for trading profit or the size of a fresh 2021 update.

```bash
python scripts/verify.py
python scripts/ablation.py
python scripts/ablation.py --raw "$BARS"
```

The second command uses [monthly sufficient statistics](../results/monthly_moments.json). The third independently reconstructs targets from cumulative CSVs and checks both [frozen](../results/frozen_monthly.npz) and [online](../results/predictions.npz) archives month by month. Start and end are fixed to the original benchmark here.

## Prospective evaluation for the rest of 2021

```bash
export BARS=/absolute/path/to/cumulative_csv
docker build -t finance-prediction:replay .
./run.sh test "$BARS" ./runs --mode compare \
  --start 2021-02-02T02:30 --end 2021-12-31 --out /runs/extension
```

Use the same 51 cumulative files, original price convention and complete February history. Set the endpoint to the data actually supplied. Both arms start **at the end of January 2021** and share fixed deployed annual, quarterly, tree and residual networks. Online learning continues at the monthly layers only. Even when scoring a later interval, the online arm replays intervening months. The earlier archive is shared if requested. No real post-cutoff performance is available yet.

Read `runs/extension/comparison.json`. Report `pooled` for every requested minute and `after_first_update` for March onward. Report both even if the sign reverses. A null difference indicates unavailable IC. The February-only comparison cannot measure adaptation. Check actual endpoints, monthly counts, and `ledger.json` for hashes, settlement counts and last realization times. The [transition check](../results/online_smoke.json) uses time-shifted synthetic inputs after February. It tests state changes only and contributes no observations to performance estimates.

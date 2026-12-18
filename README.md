# China commodity futures | 30-minute return forecasts

[简体中文](README.zh-CN.md) · [Results](results/metrics.json) · [Training verification](results/retrain.json) · [Online learning and paired ablation](docs/online-learning.md)

**Pooled IC 0.08447410** on 51 continuous contracts. The published run covers 2018-01-02 08:59 through **2021-02-02 02:29**, the last supplied minute. The 2021 result is partial. To evaluate later dates, supply the additional bars in the same price convention. No later real-market score is claimed.

| Period | Forecasts | Valid labels | Pooled IC | MSE | R² |
|---|---:|---:|---:|---:|---:|
| 2018 | 3,419,412 | 2,918,841 | 0.09759652 | 8.959433e-6 | 0.00763383 |
| 2019 | 3,852,582 | 3,259,107 | 0.08693389 | 8.149790e-6 | 0.00656500 |
| 2020 | 3,915,511 | 3,305,493 | 0.07732347 | 1.355604e-5 | 0.00425296 |
| 2021 | 383,669 | 319,785 | 0.06044466 | 1.816409e-5 | 0.00262476 |
| 2018–2021 | 11,571,174 | 9,803,226 | 0.08447410 | 1.054043e-5 | 0.00561733 |

![Monthly pooled IC](results/monthly_ic.svg)

Across 38 calendar months, mean IC was 0.09068807 and population standard deviation was 0.02700310. Their ratio was **3.35843**. The final month contains only a small part of February.

## Core method · Monthly online learning with delayed labels

Holding dated annual and quarterly signals constant, freezing monthly state at the start of January 2018 gives **0.07751940** pooled IC. Updating monthly gives **0.08447410**, a difference of **+0.00695470**. Of 38 months, 31 improved, six declined and the first tied. Partial 2021 fell by 0.00044978. This retrospective ablation does not estimate trading returns or guarantee a future gain. See the [method and annual results](docs/online-learning.md).

## Choose a workflow

1. **Verify the reported score** with the published predictions and original CSVs on CPU.
2. **Extend 2021** with paired monthly updates and a frozen control. Both use the same pretrained networks and January 2021 state.
3. **Refit the final network** from pre-2018 bars, archived out-of-sample teacher forecasts and historical graph statistics. The upstream models are held fixed.

## Input contract

Use a single cumulative directory with one CSV per symbol, for example <code>AG.csv</code>. See the [51-symbol manifest](runtime/mnt/chronological_dec15/raw_manifest.json). T, TF, TS, IF, IC and IH are excluded. Original quotes are not redistributed. For extended inference keep the original history and append later records to each corresponding file. Do not restart the price normalization or duplicate the last original minute.

```text
Time,Open,High,Low,Close,Volume,Amount,Open Interest
```

Use local exchange timestamps such as <code>2021-03-01 09:05:00.345</code>. Times are floored to the minute. Keep strict ascending order within each symbol. Complete the available cross-section before issuing a minute. Dates and minute endpoints are inclusive. Supply all bars in each requested month up to the endpoint, including the part before a mid-month start.

## 1. Re-score the complete historical sample on CPU

Run from the repository root. Set BARS to the original CSV directory. Use a fresh output name for each run. Python 3.8 with NumPy 1.23.3 and pandas 1.5.2 was used for the server run. The scoring path only needs NumPy and pandas.

```bash
git clone https://github.com/chenhao-zju/finance_prediction.git
cd finance_prediction
export BARS=/absolute/path/to/minDataSum
python -m pip install numpy pandas
python scripts/verify.py
python -m unittest discover -s tests -v
python scripts/select_history.py
python scripts/test.py --archive --raw "$BARS" --start 2018-01-01 --end 2021-02-02 --out runs/history
```

Archive mode reads the published forecasts. The scorer reconstructs targets from the CSVs, checks each symbol and timestamp and refuses missing, duplicated or extra forecasts. It hashes the forecast file before and after scoring. To score an existing export, replace the archive flag with <code>--predictions runs/history/predictions.npz</code> and use another output directory.

## 2. Test a longer 2021 interval

Use Linux x86-64, Docker, a CUDA-capable NVIDIA GPU with a compatible driver, and NVIDIA Container Toolkit. The reference server used a Tesla P100 and PyTorch 1.13.1+cu116. The wrapper mounts the frozen files at the paths expected by their original loaders. The input directory is read-only. Commands below assume real quotes through December 31 have been appended.

```bash
export BARS=/absolute/path/to/cumulative_csv
docker build -t finance-prediction:replay .
./run.sh test "$BARS" ./runs --start 2021-01-01 --end 2021-12-31 --out /runs/year2021
./run.sh test "$BARS" ./runs --mode compare --start 2021-02-02T02:30 --end 2021-12-31 --out /runs/extension
./run.sh predict "$BARS" ./runs --mode online --start 2021-03-01 --end 2021-03-31 --out /runs/march.npz
```

The first test retains the default `--mode frozen`. **Use the second command with `--mode compare` for new data.** It writes separate predictions and metrics under `frozen/` and `online/`, plus `ledger.json` and `comparison.json`. The third exports online predictions only. For standalone online evaluation use `test` with `--mode online`. Choose a fresh output directory each time.

Both arms start February 2021 with the same state. Only the online arm settles matured labels at month end. March is the first possible divergence. Supply cumulative files including all of February even for a later start. Both arms share archived predictions before February. Inspect actual endpoints and use full default warm-up for reporting. Reserve `--warmup 5000` for smoke tests. To check the separate 38-month historical ablation on CPU run `python scripts/ablation.py --raw "$BARS"`. Omit `--raw` to reproduce only the aggregate statistics.

## 3. Train and check the residual network

```bash
./run.sh train "$BARS" ./runs --out /runs/refit
./run.sh test "$BARS" ./runs --head /runs/refit --start 2021-02-01 --end 2021-02-02T02:29 --warmup 5000 --out /runs/refit_check
```

Use the complete original history through December 2017. Later bars in the directory are excluded from training. The script reconstructs 3,133,153 rows and verifies monthly hashes of keys, features, observed residuals, targets and archived upstream inputs. It saves three checkpoints and a comparison report in a new directory. On the original server every tensor matched the released weights exactly in each epoch. Other hardware or numerical libraries can yield differences. Custom heads apply only to raw inference from February 2021.

## Model and validation

The base combines annual tabular networks, mirrored GRUs, quarterly distribution and sequence heads, boosted trees, historical residual corrections and a cross-symbol gate. The final network maps 85 directional features to 64 units. A separate path uses 53 context variables and an 8-dimensional symbol embedding to gate them. A 40-unit hidden layer feeds four heads for 1, 5, 15 and 30 bars.

The target for horizon h is the realized return less h/30 times the teacher forecast, divided by current risk times √h. Training clips this target to ±3. Risk-weighted MSE uses weights 0.08, 0.14, 0.23 and 0.55. Penalties discourage duplicating the teacher (0.40) and large differences between adjacent horizon errors (0.06). AdamW starts at 0.0017 with weight decay 0.035, batch size up to 8,192 and seed 480. Average the three epoch predictions, restore return units, scale by 0.30 and cap the incremental cross-sectional norm at 12% of the upstream norm per minute.

The history-only script replays 72 configurations from saved 2016–2017 validation moments. The selected residual head improved pooled IC from 0.11427014 to 0.11639344 in September–December 2017, winning three of four months. The published interval has been studied repeatedly. Earlier quarterly research compared test-period scores, and the initial rationale for a January 2020 feature reset is incompletely documented. This result is a retrospective benchmark. The upstream stack is supplied as frozen artifacts and historical teacher predictions. Rebuilding all upstream training and historical monthly states from scratch is outside the supplied training command.

## Scoring and files

The label is Close[t+30] / Close[t] − 1 over observed rows of the same symbol. Day and night blocks change at 06:00 and 18:00 local time. Skip short recesses, keep overnight continuity across midnight, and leave the last 30 rows of a block or truncated evaluation interval unlabeled. Every supplied minute receives an output. Remove only NaN labels for scoring. Pool symbols and minutes before computing the uncentered cosine IC. R² uses centered target variance. Months without a defined IC are reported as null.

Each test produces <code>metrics.json</code> and, where defined, <code>monthly_ic.svg</code>. Prediction files contain <code>timestamp_minute</code> (local clock minutes since 1970-01-01), <code>symbol_id</code> (zero-based), <code>symbols</code> and <code>prediction</code> (decimal return). Load with <code>numpy.load(..., allow_pickle=False)</code>.

The [runtime](runtime/) directory mirrors the historical filesystem for path and hash compatibility. Use the entry points above. [checkpoints](checkpoints/) holds the January state, [training](training/) contains the dated teacher forecasts and graph statistics, and [results](results/) contains forecasts and diagnostics. Verify the file hashes before loading trusted PyTorch and pickle artifacts. Upstream TabM and numerical embedding licenses are retained under the [vendor directory](runtime/mnt/codes/futures_tabm_official_v1/vendor/).

**Verification boundary.** The original Linux GPU environment passed historical scoring, three-epoch retraining and a synthetic March extension. The February reconstruction differed from the archived forecast by at most 2.33e-10. Appending four synthetic rows and requesting the first three left all 18,239 February predictions unchanged. The Docker wrapper has not been validated on a separate clean host.

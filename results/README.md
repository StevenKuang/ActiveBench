# How to read the paper scores

The [CSV](paper.csv) contains one row per slot in the published comparison.
It includes scalar scores and elapsed seconds. Raw images, poses and models
stay with the recordings. The script runs with the Python standard library.

```bash
python3 scripts/paper_results.py
python3 scripts/paper_results.py --scene apartment_1 --level d3
python3 scripts/paper_results.py --method raum
```

## Table 1

Each method has 6 scenes × 4 levels × 3 passes. The values below come from
the same scores as the [interactive leaderboard](https://stevenlk.xyz/activebench/leaderboard/).
PSNR is in dB. Higher is better for PSNR, SSIM and coverage. Lower is better for LPIPS.

| Method | Valid | Common PSNR | SSIM | LPIPS | Coverage (%) | Native PSNR | W | Moving (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random walk | 72/72 | 14.34 ± 0.17 | 0.474 | 0.610 | 36.4 ± 1.2 | — | 0.62 | 170 |
| FisherRF | 72/72 | 14.65 ± 0.22 | 0.487 | 0.556 | 29.5 ± 1.0 | 13.59 | 5.90 | 43 |
| ActiveGS | 72/72 | 20.02 ± 0.03 | 0.663 | 0.412 | 52.1 ± 1.4 | 15.96 | 0.85 | 149 |
| ActiveGAMER | 72/72 | 17.09 ± 0.19 | 0.590 | 0.476 | 41.9 ± 0.8 | 13.96 | 2.83 | 66 |
| MAGICIAN | 72/72 | 14.70 ± 0.03 | 0.469 | 0.528 | 30.4 ± 0.3 | — | 3.10 | 72 |
| GAVIS | 66/72 | 13.55 ± 0.25 | 0.445 | 0.610 | 25.8 ± 0.9 | 10.64 | 11.72 | 23 |
| TRACE | 72/72 | 17.55 ± 0.14 | 0.578 | 0.480 | 41.2 ± 1.3 | 14.43 | 1.55 | 113 |
| R3CON | 72/72 | 19.83 ± 0.29 | 0.671 | 0.419 | 58.7 ± 1.7 | — | 0.89 | 151 |
| RAUM | 72/72 | 21.09 ± 0.16 | 0.709 | 0.368 | 59.1 ± 1.5 | 15.96 | 0.12 | 266 |

Read this together with [the input declarations](../docs/METHODS.md#registered-methods).
The eight baselines receive ground-truth pose and depth. ActiveGAMER receives a
scene box and candidate depth queries. MAGICIAN receives a scene box, surface
samples and static mesh queries. RAUM estimates pose and depth from RGB and IMU.
The [two sensor delivery paths](../docs/BENCHMARK.md#how-sensor-data-travels) can
incur different transfer costs within the same 300 seconds.

## What one row means

- `method`, `scene`, `level` and `rep` identify a method, a scene, the dynamic
  level and a pass (1–3). The CSV uses short method labels. The
  [registry](../docs/METHODS.md#registered-methods) contains the launch names.
  In particular, `random` here means the paper's `random-public-v1`.
- `valid=0` means the table has no score for that slot. For GAVIS this affects
  Skokloster Castle D1 and D2 on all three passes. The table keeps these rows
  in the counts and leaves their measurements blank. The CSV covers the
  published slots. A new experiment should retain all attempts and failures.
- `psnr`, `ssim` and `lpips` measure the common offline reconstruction on held-out
  cube views. The evaluator can use recorded poses and depth after acquisition.
  `coverage` is the percentage of the reference surface observed. For the
  three Gaussian scenes the reference is a rendered surrogate.
- `native_psnr` evaluates each method's own map at the 300 s deadline where a
  renderable map was available. `native_refined_psnr` is a separate, later
  evaluation of RAUM (17.84 dB in aggregate). It gets no online credit.
- `moving_s`, `thinking_s` and `refused_s` measure time moving, waiting for the
  method and time lost after refused commands. Platform waits account for
  the remaining time. For the selected valid flights, W divides the sum of
  thinking and refused seconds by the sum of moving seconds.

The script first averages valid scores within each pass, then averages the
pass means. The ± values give the sample standard deviation of those means.
Moving time averages over valid flights. The script rounds only for display.
It checks all 648 slots before applying a filter.

To generate new evidence, follow [the reproduction guide](../docs/REPRODUCE.md).
The clock includes compute time, so repetitions can visit different rooms even
with the same start and seed. Compare three passes and report any missing slots.

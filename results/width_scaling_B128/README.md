# Compute-optimal training length at batch 128 (CIFAR-5M, 4x4 patches)

How long should each width be trained so that no other width reaches a lower loss for the same compute?
Constant-lr runs from 2026-12-03 at widths 128 to 512, about 50 minutes on one A100-40GB.

## Horizon fit

Fitted with the method of the supercollapse paper (`figures/fit_optimal_horizon.ipynb`), on the EMA test loss:

**compute = (params / 2.773e6)^2.366 petaflops** (R2 0.91, five interior widths)

As config values: `scale=2772590`, `exponent=2.365632`. On the raw test loss the fit is
compute = (params / 2.551e6)^2.418 (R2 0.87).

Compute is 6 x tokens x params, and a token is one 4x4 patch (64 per image), so at batch 128 one step is 8192 tokens.

## Predicted optimal number of steps per width

Steps at batch 128, from the horizon fit.

| width | params | compute (petaflops) | tokens | optimal steps (EMA loss) | optimal steps (raw test loss) | EMA loss there |
|---|---|---|---|---|---|---|
| 128 | 1.35M | 0.18 | 2.3e7 | 2,750 | 3,240 | 4.025 |
| 192 | 2.25M | 0.61 | 4.5e7 | 5,510 | 6,670 | 3.979 |
| 256 | 3.29M | 1.50 | 7.6e7 | 9,280 | 11,460 | 3.950 |
| 320 | 4.49M | 3.12 | 1.2e8 | 14,150 | 17,760 | 3.926 |
| 384 | 5.82M | 5.79 | 1.7e8 | 20,220 | 25,730 | 3.909 |
| 448 | 7.31M | 9.91 | 2.3e8 | 27,580 | 35,520 | 3.894 |
| 512 | 8.95M | 15.98 | 3.0e8 | 36,330 | 47,280 | 3.882 |

Extrapolated beyond the widths that were run (not measured):

| width | params | compute (petaflops) | tokens | optimal steps (EMA loss) | optimal steps (raw test loss) |
|---|---|---|---|---|---|
| 640 | 12.7M | 36 | 4.8e8 | 58,400 | 77,400 |
| 768 | 17.0M | 73 | 7.1e8 | 87,000 | 117,100 |
| 1024 | 27.3M | 224 | 1.4e9 | 167,000 | 230,500 |

One pass over CIFAR-5M is 3.8e8 tokens (46.8k steps), so the optimum of width 640 and above repeats data.

![loss against compute with the empirical frontier, and the winning width against compute](frontier.png)

Top: loss against compute, with the lowest loss over the widths dotted. Bottom: the parameters of the winning width at each
compute, with the fitted line.

## How the fit works

1. On a log grid of 1000 compute values, interpolate every width's loss curve and take the lowest loss (the empirical frontier),
   recording which width wins.
2. Drop the grid points won by the smallest and the largest width, whose ranges are cut off.
3. Fit a straight line to log compute against log params of the winner.

Where each width wins (EMA test loss):

| width | wins from (petaflops) | wins to (petaflops) | steps from | steps to | trained steps |
|---|---|---|---|---|---|
| 128 | - | 0.33 | - | 4,960 | 7,323 |
| 192 | 0.33 | 1.17 | 3,010 | 10,540 | 18,309 |
| 256 | 1.18 | 1.57 | 7,260 | 9,700 | 36,620 |
| 320 | 1.58 | 5.89 | 7,190 | 26,730 | 61,034 |
| 384 | 5.94 | 7.23 | 20,760 | 25,260 | 97,655 |
| 448 | 7.29 | 13.71 | 20,290 | 38,150 | 85,448 |
| 512 | 13.83 | - | 31,450 | - | 193,470 |

Every width was trained past the point where the next one overtakes it.

## Caveats

- **Mostly one seed.** Widths 128 and 192 have two seeds (averaged); the rest have one. Widths 256 and 384 win only a narrow
  range, which is probably noise in where neighbouring curves cross; the paper averages 5 seeds.
- **The exponent moved as widths were added**: 3.0 with four widths, 2.45 with six, 2.37 with seven.
- **The EMA and raw test loss disagree by 20-30% in optimal steps**, with the raw loss asking for longer training.
- **Repeated data.** Widths 320 to 512 trained for more than one pass over the dataset (1.3 to 4.1 passes), but each one's
  EMA-loss optimum is within the first pass (width 512's raw-loss optimum, 3.9e8 tokens, is just past it).
- **Width 512 was stopped early** at 193k of 232k steps, long after it had overtaken width 448.
- **The parametric joint fit** (loss = L0 + a tokens^-alpha + b params^-beta) is kept in `fits.txt` as a diagnostic only. It
  fits the curves to about 0.003 loss but gives a horizon exponent of 1.1 to 1.8 depending on how many early tokens are
  dropped, and its optimal lengths contradict the measured crossings.

## Timing

| width | ms per step | GPU utilization | training seconds |
|---|---|---|---|
| 128 | 3.2 | 68% | 54 |
| 192 | 3.1 | 83% | 88 |
| 256 | 3.1 | 94% | 148 |
| 320 | 3.5 | 100% | 254 |
| 384 | 4.0 | 100% | 430 |
| 448 | 5.0 | 100% | 472 |
| 512 | 5.6 | 100% | 1129 |

Seed 0. ms per step is the median over the train steps; utilization is the median over the second half of training; training
seconds include compilation and the evals.

## Experiment settings

| | |
|---|---|
| data | CIFAR-5M, grayscale, 32x32 pixels, 256 pixel values; sequential order (no shuffling), kept on the GPU |
| model | transformer, 3 layers, head dim 64 (so widths are multiples of 64), MLP expansion 1 |
| tokens | 4x4 pixel patches, 64 patches per image |
| precision | bf16 with cuDNN flash attention |
| optimizer | Adam (b1 0.9, b2 0.95, no weight decay), muP with base width 128, embedding lr x10, readout lr x1 |
| schedule | constant lr 0.01 after 625k tokens of linear warmup |
| batch | 128 images (8192 tokens) |
| metric | test loss of the power-function EMA of the weights (gamma 22), on the first 2048 test images, 400 evals per run |
| seeds | 0 for every width; also 1 for widths 128 and 192 (the seed only changes the initialization) |

## Files

- `D{width}.jsonl`, `D{width}_seed{seed}.jsonl`: the log of each run (config on the first line, then one row per train step and
  per eval; `time` is seconds since the start of training).
- `D{width}.gpu`: GPU utilization in percent, sampled every second during the run.
- `fits.txt`, `fits.json`: all tables, for the raw and the EMA test loss.
- `frontier.png`: the figure above. `widths.png`: each width's curve against the parametric joint fit (diagnostic).
- `D256_seed1.*.partial`: a run cut off at 10.6k steps when the worker expired; not used.

Regenerate the tables and figures with `python fit_horizon.py results/width_scaling_B128`.

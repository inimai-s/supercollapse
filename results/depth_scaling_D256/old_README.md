# Compute-optimal training length against depth at batch 128 (CIFAR-5M, 4x4 patches)

How long should each depth be trained so that no other depth reaches a lower loss for the same compute, and does the
answer depend on the residual branch multiplier alpha? Constant-lr runs at width 128 and depths 3, 6, ..., 24 (18 for alpha = 1), one seed, one variant per A100 worker,
about 1 hour on each plus a 30-minute worker for the depth-21 and 24 runs of alpha = sqrt(3/N). Runs from 2026-12-07.

The purpose is to check decay step counts fitted by someone else (table at the end): **their optima are 2-5x too long at
depth 12 and grow much too fast with depth**; measured, the optimal steps grow about 1.4-1.8x per 3 layers.

## Variants (`model.residual_mult`, `model.base_N=3`)

| folder | alpha (branch multiplier) | lr of the block weights | config |
|---|---|---|---|
| `alpha_1` | 1 | unchanged | `residual_mult=null` |
| `alpha_1overN` | 3 / N | unchanged | `residual_mult=complete_p` |
| `alpha_1oversqrtN` | sqrt(3 / N) | x sqrt(3 / N) (depth-muP with Adam) | `residual_mult=depth_mup` |

## Main results

Collapse of the constant-lr runs cut at their fitted optimal length, normalized to end at (1, 1) (as the paper's
constant-lr collapse; the noise-floor panel needs several seeds):

alpha = 1: ![collapse, alpha 1](alpha_1/collapse_ema_test_loss.png)

alpha = 3/N: ![collapse, alpha 3/N](alpha_1overN/collapse_ema_test_loss.png)

alpha = sqrt(3/N): ![collapse, alpha sqrt(3/N)](alpha_1oversqrtN/collapse_ema_test_loss.png)

Without depths 3 and 6, with the horizon refitted on depths 9 and up (so the optimal lengths change too; `fits_no3_6.txt`):

alpha = 1: ![collapse without 3 and 6, alpha 1](alpha_1/collapse_ema_test_loss_no3_6_refit.png)

alpha = 3/N: ![collapse without 3 and 6, alpha 3/N](alpha_1overN/collapse_ema_test_loss_no3_6_refit.png)

alpha = sqrt(3/N): ![collapse without 3 and 6, alpha sqrt(3/N)](alpha_1oversqrtN/collapse_ema_test_loss_no3_6_refit.png)

For alpha = 3/N and sqrt(3/N) the refit moves the optimal lengths by under 10% and the collapse is unchanged. For alpha = 1
the refit has only two interior depths and is unusable (exponent 8.6, R2 0.3): depth 18 never clearly overtakes depth 15
(the two alternate on the frontier), so depth 18's refitted horizon is beyond its run and it drops out, and depths 9-15
then collapse worse than with all depths. Either depth 15 of alpha = 1 is an unusually good seed or depth 18 needs more
steps; a second seed would tell. The deepest run of sqrt(3/N) (depth 24, 40k steps) is below its fitted horizon (49k) and
is likewise left out of its collapse plots.

Depth 3 sits above the others in every variant (as width 128 did in the width collapse); from depth 6 on the curves
overlap to within about 1-2% from 30% of compute, with alpha = sqrt(3/N) the tightest.

- **The optimal number of steps grows about 1.4-1.8x per 3 layers** (horizon exponent 4.6-6.5 in params, which only
  grow by 98k per layer on top of 1.06M of embeddings and readout). At depth 12 the fits give 5-9k steps against 19-27k
  in the external fit, and at depth 24 they give 24k (3/N) and 49k (sqrt(3/N)) against 130k and 103k.
- **Alpha = 3/N needs the fewest steps** (and its step was cheaper, but that is its worker); alpha = 1 needs the most,
  and its fit is the least stable: its exponent moved from 5.2 to 6.5 as depth 18 was added and extended, and its depth-3
  optimum fell to 560 steps, so its depth-24 extrapolation (90k steps) is not to be trusted. Its depth 18 was continued
  from its checkpoint to 61k steps (cut by the worker's expiry) and still only overtakes depth 15 at 34k of depth 15's
  80k steps, without staying ahead.
- **Each depth is overtaken by the next about 1.3-2.5x later than the previous one was** (in its own steps), so the
  run lengths only had to double per 3 layers, not grow 8x per doubling of depth as the external fit implied.

### Time per step (median over the train steps, A100-40GB, batch 128)

| depth | ms/step, alpha=1 | ms/step, alpha=3/N | ms/step, alpha=sqrt(3/N) | GPU busy |
|---|---|---|---|---|
| 3 | 3.4 | 2.9 | 3.0 | 71% |
| 6 | 4.7 | 4.1 | 4.3 | 67% |
| 9 | 6.7 | 5.4 | 6.4 | 58% |
| 12 | 8.8 | 6.7 | 8.0 | 57% |
| 15 | 11.1 | 8.0 | 10.6 | 51% |
| 18 | 13.0 | 9.5 | 13.0 | 48% |
| 21 |  | 11.0 | 11.0 | 64% |
| 24 |  | 12.4 | 12.6 | 64% |
| fit (ms = a + b N) | 1.0 + 0.66 N | 1.4 + 0.45 N | 2.0 + 0.49 N | |

### Compute-optimal steps per depth (EMA test loss; depths beyond the fitted ones are extrapolated)

| depth | params | steps, alpha=1 | steps, alpha=3/N | steps, alpha=sqrt(3/N) | decay-run minutes, alpha=1 | decay-run minutes, alpha=3/N | decay-run minutes, alpha=sqrt(3/N) |
|---|---|---|---|---|---|---|---|
| 3 | 1.35M | 564 | 822 | 879 | 0.8 | 0.8 | 0.8 |
| 6 | 1.65M | 1,662 | 1,688 | 2,069 | 0.9 | 0.9 | 0.9 |
| 9 | 1.94M | 4,093 | 3,080 | 4,228 | 1.2 | 1.0 | 1.2 |
| 12 | 2.24M | 8,873 | 5,160 | 7,809 | 2.1 | 1.3 | 1.8 |
| 15 | 2.53M | 17,475 | 8,109 | 13,366 | 3.9 | 1.9 | 2.8 |
| 18 | 2.83M | 31,935 | 12,123 | 21,560 | 7.6 | 2.7 | 4.6 |
| 21 | 3.12M | 54,968 | 17,415 | 33,163 | 14.4 | 3.9 | 7.5 |
| 24 | 3.42M | 90,084 | 24,210 | 49,065 | 26.0 | 5.7 | 12.0 |
| **sum (one seed)** | |  |  |  | 57 | 18 | 32 |

Horizon fits (compute = (params / scale)^exponent, petaflops): alpha=1: scale=2.245e+06, exponent=6.471, R2=0.83 (4 interior depths); alpha=3/N: scale=2.526e+06, exponent=4.649, R2=0.83 (5 interior depths); alpha=sqrt(3/N): scale=2.301e+06, exponent=5.338, R2=0.89 (6 interior depths)

Decay-run minutes assume one run at the fitted optimal length with the measured ms/step and 45 s of overhead; the sums
are for one seed over depths 3-24, so 4 seeds of all three variants would take about 5.5 GPU hours.

### Where each depth is overtaken (EMA test loss, same compute)

In the overtaken depth's own steps; `stays ahead` is whether the deeper run never falls behind again after that point.

```
== alpha_1
  N3      5000/5000 steps  3.43 ms/step  last loss 4.0043
  N6     15000/15000 steps  4.69 ms/step  last loss 3.9464
  N9     39000/39000 steps  6.66 ms/step  last loss 3.9093
  N12    35000/15000 steps  8.81 ms/step  last loss 3.9023
  N15    80000/80000 steps  11.05 ms/step  last loss 3.8760
  N18    61400/50000 steps  13.02 ms/step  last loss 3.8782
  N6 overtakes N3 at compute 0.120 PF = N3 step 1808 = N6 step 1484  (loss 4.0431); stays ahead after: True
  N9 overtakes N6 at compute 0.201 PF = N6 step 2487 = N9 step 2109  (loss 4.0152); stays ahead after: True
  N12 overtakes N9 at compute 0.655 PF = N9 step 6859 = N12 step 5955  (loss 3.9595); stays ahead after: False
  N15 overtakes N12 at compute 0.911 PF = N12 step 8290 = N15 step 7324  (loss 3.9463); stays ahead after: False
  N18 overtakes N15 at compute 4.201 PF = N15 step 33768 = N18 step 30244  (loss 3.8964); stays ahead after: False
== alpha_1overN
  N3      6000/6000 steps  2.88 ms/step  last loss 3.9986
  N6     16000/16000 steps  4.14 ms/step  last loss 3.9443
  N9     35000/35000 steps  5.43 ms/step  last loss 3.9132
  N12    30000/30000 steps  6.67 ms/step  last loss 3.9073
  N15    40000/40000 steps  7.99 ms/step  last loss 3.8938
  N18    60000/60000 steps  9.46 ms/step  last loss 3.8778
  N21    40000/40000 steps  10.97 ms/step  last loss 3.8828
  N24    30000/30000 steps  12.43 ms/step  last loss 3.8882
  N6 overtakes N3 at compute 0.082 PF = N3 step 1235 = N6 step 1014  (loss 4.0625); stays ahead after: True
  N9 overtakes N6 at compute 0.247 PF = N6 step 3055 = N9 step 2591  (loss 4.0044); stays ahead after: True
  N12 overtakes N9 at compute 0.348 PF = N9 step 3649 = N12 step 3168  (loss 3.9882); stays ahead after: False
  N15 overtakes N12 at compute 0.878 PF = N12 step 7989 = N15 step 7058  (loss 3.9488); stays ahead after: False
  N18 overtakes N15 at compute 0.375 PF = N15 step 3015 = N18 step 2700  (loss 3.9872); stays ahead after: False
  N21 overtakes N18 at compute 1.131 PF = N18 step 8140 = N21 step 7371  (loss 3.9377); stays ahead after: False
  N24 overtakes N21 at compute 4.039 PF = N21 step 26331 = N24 step 24058  (loss 3.8945); stays ahead after: False
== alpha_1oversqrtN
  N3      6000/6000 steps  3.04 ms/step  last loss 3.9990
  N6     15000/15000 steps  4.30 ms/step  last loss 3.9461
  N9     32000/32000 steps  6.42 ms/step  last loss 3.9154
  N12    30000/30000 steps  8.03 ms/step  last loss 3.9067
  N15    50000/50000 steps  10.64 ms/step  last loss 3.8875
  N18    60000/60000 steps  12.99 ms/step  last loss 3.8781
  N21    45000/45000 steps  10.98 ms/step  last loss 3.8826
  N24    40000/40000 steps  12.63 ms/step  last loss 3.8810
  N6 overtakes N3 at compute 0.082 PF = N3 step 1235 = N6 step 1014  (loss 4.0624); stays ahead after: True
  N9 overtakes N6 at compute 0.346 PF = N6 step 4270 = N9 step 3621  (loss 3.9882); stays ahead after: True
  N12 overtakes N9 at compute 0.583 PF = N9 step 6110 = N12 step 5304  (loss 3.9658); stays ahead after: True
  N15 overtakes N12 at compute 1.094 PF = N12 step 9949 = N15 step 8790  (loss 3.9405); stays ahead after: True
  N18 overtakes N15 at compute 1.844 PF = N15 step 14823 = N18 step 13276  (loss 3.9223); stays ahead after: True
  N21 overtakes N18 at compute 4.984 PF = N18 step 35878 = N21 step 32488  (loss 3.8917); stays ahead after: False
  N24 overtakes N21 at compute 1.703 PF = N21 step 11098 = N24 step 10140  (loss 3.9267); stays ahead after: False
```
== alpha_1
  N3      5000/5000 steps  3.43 ms/step  last loss 4.0043
  N6     15000/15000 steps  4.69 ms/step  last loss 3.9464
  N9     39000/39000 steps  6.66 ms/step  last loss 3.9093
  N12    35000/15000 steps  8.81 ms/step  last loss 3.9023
  N15    39487/80000 steps  10.98 ms/step  last loss 3.8924
  N6 overtakes N3 at compute 0.120 PF = N3 step 1808 = N6 step 1484  (loss 4.0431); stays ahead after: True
  N9 overtakes N6 at compute 0.201 PF = N6 step 2487 = N9 step 2109  (loss 4.0152); stays ahead after: True
  N12 overtakes N9 at compute 0.655 PF = N9 step 6859 = N12 step 5955  (loss 3.9595); stays ahead after: False
  N15 overtakes N12 at compute 0.911 PF = N12 step 8290 = N15 step 7324  (loss 3.9463); stays ahead after: False
== alpha_1overN
  N3      6000/6000 steps  2.88 ms/step  last loss 3.9986
  N6     16000/16000 steps  4.14 ms/step  last loss 3.9443
  N9     35000/35000 steps  5.43 ms/step  last loss 3.9132
  N12    30000/30000 steps  6.67 ms/step  last loss 3.9073
  N15    40000/40000 steps  7.99 ms/step  last loss 3.8938
  N18    27061/60000 steps  9.49 ms/step  last loss 3.8992
  N6 overtakes N3 at compute 0.082 PF = N3 step 1235 = N6 step 1014  (loss 4.0625); stays ahead after: True
  N9 overtakes N6 at compute 0.247 PF = N6 step 3055 = N9 step 2591  (loss 4.0044); stays ahead after: True
  N12 overtakes N9 at compute 0.348 PF = N9 step 3649 = N12 step 3168  (loss 3.9882); stays ahead after: False
  N15 overtakes N12 at compute 0.878 PF = N12 step 7989 = N15 step 7058  (loss 3.9488); stays ahead after: False
  N18 overtakes N15 at compute 0.375 PF = N15 step 3015 = N18 step 2700  (loss 3.9872); stays ahead after: False
== alpha_1oversqrtN
  N3      6000/6000 steps  3.04 ms/step  last loss 3.9990
  N6     15000/15000 steps  4.30 ms/step  last loss 3.9461
  N9     32000/32000 steps  6.42 ms/step  last loss 3.9154
  N12    30000/30000 steps  8.03 ms/step  last loss 3.9067
  N15    50000/50000 steps  10.64 ms/step  last loss 3.8875
  N18     2695/60000 steps  12.91 ms/step  last loss 3.9945
  N6 overtakes N3 at compute 0.082 PF = N3 step 1235 = N6 step 1014  (loss 4.0624); stays ahead after: True
  N9 overtakes N6 at compute 0.346 PF = N6 step 4270 = N9 step 3621  (loss 3.9882); stays ahead after: True
  N12 overtakes N9 at compute 0.583 PF = N9 step 6110 = N12 step 5304  (loss 3.9658); stays ahead after: True
  N15 overtakes N12 at compute 1.094 PF = N12 step 9949 = N15 step 8790  (loss 3.9405); stays ahead after: True
  N18 has not overtaken N15 yet (N15 loss at end 3.8875, N18 3.9958)
```

### The external fit this experiment checks

Fitted decay steps per seed from the other fit (alpha 1 / 3/N / 1/sqrt(N)): depth 3: 1,526 / 1,890 / 1,850; depth 6:
5,125 / 5,300 / 4,936; depth 12: 27,409 / 22,083 / 19,187; depth 24: 219,069 / 129,529 / 103,274.

## How the runs were sized

The constant-lr run of depth N must last until depth N+3 overtakes it, so each run was trained to about 2x the point
where its successor was projected to overtake it, projecting the crossover of the previous pair forward. The first runs
(depths 3-9) used 3x the external fit's optimum and were 4-9x longer than needed; from depth 12 on the lengths came
from the measured crossovers. A run that turned out too short is continued from its checkpoint (`N{depth}.ckpt`, saved
at the end of every run; `extend_depth.sh`) rather than restarted: `alpha_1/N12` was extended from 15k to 35k steps and `alpha_1/N18` from 50k to 61k (its
checkpoint is still the 50k one, since the extension was cut off).

## Caveats

- **One seed**, and the fits still move as depths are added (R2 0.6-0.8 with 2-3 interior depths).
- **The deepest run of each variant is cut off** (it is never overtaken), so its range is a lower bound and it is
  excluded from the fit.
- **ms/step differs between workers** (alpha = 3/N ran on a faster A100), so compare steps across variants, not minutes.
  At width 128 the step is launch-bound (GPU 50-70% busy) and grows linearly with depth, 0.45-0.65 ms per block.
- Depths 3-9 trained 4-9x past their crossover; harmless for the frontier, which only uses the lowest loss at each compute.
- Compute is 6 x tokens x params, so the horizon in params has a steep exponent; the per-depth optimal steps in the
  table are what matters for the decay runs.

## Experiment settings

Same as `results/width_scaling_B128` (constant lr 0.01 after 625k tokens of linear warmup, batch 128 = 8192 tokens per
step, Adam b1 0.9 b2 0.95, muP at base width 128, embedding lr x10, readout lr x1, bf16 with cuDNN flash attention,
power EMA of the weights with gamma 22, 400 evals of 2048 test images, data on the GPU in sequential order, seed 0), at
width 128 with `model.N` and `model.residual_mult` varied. The dataset is tokenized on each worker's local disk first
(grayscale CIFAR-5M, 1024 pixels per image, 64 patches of 4x4).

## Files

- `alpha_X/N{depth}.jsonl`: the log of each run (config on the first line, then one row per train step and per eval;
  `time` is seconds since the start); `N{depth}.gpu`: GPU utilization sampled every second; `N{depth}.ckpt`: the final
  params, Adam and EMA state (pickle) for continuing the run.
- `alpha_X/fits.txt`, `fits.json`: the horizon fit of that variant (`python fit_horizon.py results/depth_scaling_B128/alpha_X --by N`);
  `frontier.png`: loss against compute with the empirical frontier and the fit; `sizes.png`: each depth against the joint fit.
- `alpha_X/collapse_ema_test_loss.png`, `.txt`: the collapse figure and its table
  (`python plot_collapse.py results/depth_scaling_B128/alpha_X ema_test_loss --by N --horizon results/depth_scaling_B128/alpha_X/fits.json`).
- `alpha_X/fits_no3_6.txt`, `.json`, `collapse_ema_test_loss_no3_6_refit.png`, `.txt`: the same from depths 9 and up only
  (fit and plot run on a folder holding just those logs; `--without` would keep the all-depth horizons).
- The scripts (`run_depth.sh`, `extend_depth.sh`, `crossover.py`, `readme_tables.py`) are in the session scratchpad
  `/mnt/disks/lab-share/domingc7_mit_edu/tmp/claude-549124130/s/339168568587/scratchpad`; `readme_tables.py` and
  `crossover.py` print the tables above.

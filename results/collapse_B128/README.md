# Collapse of compute-optimally trained widths at batch 128 (CIFAR-5M, 4x4 patches)

Do the loss curves of widths 128 to 512 collapse onto one curve when each is trained with lr decay for its compute-optimal
length? Runs from 2026-12-03, about 55 minutes on one A100-40GB; 26 of the planned 35 runs finished before the worker expired.

## Main conclusions

- **The curves collapse well once width 128 is left out.** With all seven widths, width 128 sits above the rest for the first
  30% of training; without it the six remaining curves overlap from 10% of compute on.
- **The collapse deviation falls below most widths' seed noise, but not all.** Without width 128 it is about 0.4% up to 40% of
  compute, level with most noise floors, and below four of the six from about 45% on. Widths 256 and 384 have lower noise
  floors (0.1-0.2%), which the deviation only passes in the last 15-20% of training.
- **Leaving out width 192 as well changes little.** The deviation is about the same (0.3-0.5% early, 0.2% at half of training).
- **L0 depends on which widths are fitted**: 3.686 with all widths, 3.714 without 128, 3.725 without 128 and 192.

| widths | L0 | a | b |
|---|---|---|---|
| 128-512 | 3.686 | 0.274 | 0.121 |
| 192-512 | 3.714 | 0.246 | 0.137 |
| 256-512 | 3.725 | 0.235 | 0.146 |

Fit of the final EMA test loss = L0 + a compute^-b (compute in petaflops). The raw test loss gives the same values to within
0.005 in L0.

## Figures (EMA test loss)

Left: loss against compute with the fit of the final losses. Middle: (loss - L0) / (final loss - L0) against compute / final
compute, from 10% of compute on. Right: collapse deviation (relative spread of the normalized loss over all widths and seeds)
against the noise floor of each width (relative spread of its loss minus L0 over its seeds).

All widths:

![collapse of widths 128 to 512](collapse_ema_test_loss.png)

Without width 128:

![collapse of widths 192 to 512](collapse_ema_test_loss_no128.png)

Without widths 128 and 192:

![collapse of widths 256 to 512](collapse_ema_test_loss_no128_192.png)

## Final losses

| width | params | steps | compute (petaflops) | seeds | final EMA test loss | std over seeds |
|---|---|---|---|---|---|---|
| 128 | 1.35M | 2,750 | 0.18 | 4 | 4.0219 | 0.0015 |
| 192 | 2.25M | 5,512 | 0.61 | 4 | 3.9771 | 0.0015 |
| 256 | 3.29M | 9,281 | 1.50 | 4 | 3.9466 | 0.0003 |
| 320 | 4.49M | 14,152 | 3.12 | 4 | 3.9240 | 0.0009 |
| 384 | 5.82M | 20,221 | 5.79 | 4 | 3.9072 | 0.0004 |
| 448 | 7.31M | 27,584 | 9.91 | 3 | 3.8935 | 0.0007 |
| 512 | 8.95M | 36,333 | 15.98 | 3 | 3.8820 | 0.0008 |

## Caveats

- **3 to 4 seeds per width** (the paper uses 5), so each noise floor is a rough estimate.
- **The training lengths come from a mostly single-seed horizon fit** (`results/width_scaling_B128`), whose exponent was still
  moving as widths were added. A wrong horizon would itself spoil the collapse.
- **The seed only changes the initialization**; the data order is the same for every seed.
- The definitions of the two curves in the right panel follow the paper's figure caption; how the paper pools seeds in the
  collapse deviation was not checked against its equation.

## Experiment settings

Same as `results/width_scaling_B128` (3 layers, head dim 64, 4x4 patches, bf16 with flash attention, Adam with muP, batch 128,
data on the GPU), except:

| | |
|---|---|
| schedule | lr 0.01, linear decay to 0 over the whole run, after 625k tokens of linear warmup |
| training length | compute = (params / 2772590)^2.365632 petaflops, the EMA horizon of `results/width_scaling_B128` |
| evals | 1000 per run |
| seeds | 0 to 3 for widths 128-384, 0 to 2 for widths 448 and 512 |

## Files

- `D{width}_seed{seed}.jsonl`: the log of each run; `D{width}_seed{seed}.gpu`: GPU utilization sampled every second.
- `collapse_{metric}.png`, `.txt`: figure and table (final losses, timing, fit) for `test_loss` and `ema_test_loss`.
- `collapse_{metric}_no128.*`, `collapse_{metric}_no128_192.*`: the same without those widths.

Regenerate with `python plot_collapse.py results/collapse_B128 ema_test_loss --without 128` (or `--without 128 192`).

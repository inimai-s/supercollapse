# Critical batch size and minimum steps (CIFAR-5M, 4x4 patches)

How large can the batch be before training costs more tokens, and how few steps can training take regardless of batch size?
Runs from 2026-12-03, about 1 hour on one A100-40GB.

## Main conclusions (width 128, single seed)

- **Token-efficient up to about batch 192.** Reaching the loss that batch 64 has at the horizon costs 5% more tokens at
  batch 128, 3% at 192, 17% at 256 and 47% at 512. Going below 64 gains only 3-4%.
- **The step floor is about 500 steps.** From batch 2048 up, the steps to the target stop falling (514 / 502 / 526 steps at
  batch 2048 / 4096 / 8192), so larger batches only waste tokens.
- **The best lr rises with batch size and then saturates near 0.01**: about 0.003 at batch 16-32, 0.005 at 64, 0.008 at 128,
  0.008-0.009 at 192-256, 0.01 beyond. The optimum is flat (a factor of 2 either way costs under 0.005 loss), and shorter
  targets prefer a slightly higher lr.

![best lr, tokens to target and steps to target against batch size](critical_batch_D128_summary.png)

Width 128 at the horizon (2.0e7 tokens, target loss 4.0282). Left: best lr at 0.5x and 1.5x the horizon in grey.

The dashed fit (steps = min steps + min tokens / batch tokens) puts the 10% token penalty at 63 images, lower than the data
does: measured token cost is still within 5% at batch 192.

## Caveats

- One seed. The differences between batch 64 and 192 (0.001-0.002 loss) are probably within seed noise.
- Batch 1024, 4096 and 8192 have a single lr (0.01) and 2048 has two, so their costs are upper bounds.
- Width 192 has three batch sizes (64, 128, 256) with one lr each; width 256 and other depths were not run.
- Warmup is 625k tokens for every batch size, which is under 3 steps at batch 4096 and above.
- The horizons come from `results/horizon_fit_patch4`, which used batch 64 and lr 0.01 (0.005 is about 0.003 loss better).

## Experiment settings

| | |
|---|---|
| data | CIFAR-5M, grayscale, 32x32 pixels, 256 pixel values; sequential order (no shuffling), kept on the GPU |
| model | transformer, 3 layers, width 128, head dim 64, MLP expansion 1, 1.35M parameters at width 128 |
| tokens | 4x4 pixel patches, 64 patches per image; "tokens" always means patches |
| precision | bf16 with cuDNN flash attention |
| optimizer | Adam (b1 0.9, b2 0.95, no weight decay), muP with base width 128, embedding lr x10, readout lr x1 |
| schedule | constant lr after 625k tokens of linear warmup |
| metric | test loss of the power-function EMA of the weights (gamma 22), on the first 2048 test images, 200 evals per run |
| batch sizes | 16 to 8192 images; batches above 1024 use gradient accumulation over micro-batches of 1024 |
| learning rates | 2 to 9 per batch size, spaced by a factor of 1.4-2 around the optimum |
| horizon | compute-optimal training length from `results/horizon_fit_patch4` (EMA loss, fit from 2e6 tokens): 2.0e7 tokens at width 128, 5.7e7 at width 192 |
| target loss | the best loss of batch 64 after the target tokens (0.5x, 1x or 1.5x the horizon) |
| run length | 1.1x to 2x the horizon for batch <= 256; 2000 steps for batch 512-2048; 600 steps for batch 4096 and 8192 |
| seed | 0 |

## Files

- `D{width}_B{images}_lr{lr}.jsonl`: the log of each run (config on the first line, then one row per train step and per eval).
- `critical_batch.txt`, `critical_batch.json`: all tables and fits, including the three width-192 runs (too few for a figure).
- `critical_batch_D128_summary.png`: the three right-hand panels of the figure below, side by side.
- `critical_batch_D128.png`: loss against lr and best lr against batch size; loss against tokens and tokens to target; loss
  against steps and steps to target.
- `cancelled_width_check/`: partial logs of width 192 / 256 runs that were cancelled; not used in the fits.

Regenerate the tables and figures with `python fit_critical_batch.py results/critical_batch results/horizon_fit_patch4/fits.json`.

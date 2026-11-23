"""Collapse plot (as fig.png) of the finished learning-rate-decay runs logged with `log_path`.

usage: python plot_collapse.py RESULTS_DIR [METRIC] [L0 ...]   (reads RESULTS_DIR/*.jsonl, writes collapse_METRIC.png)
One normalized panel per given L0; without any, the L0 fitted to the final losses.
"""
import glob
import json
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fit_horizon import fit_power_law, power_law

SHOWN_FROM = 0.1  # the loss panel is zoomed on the part of each run after this fraction of its compute


def load_finished_runs(results_dir, metric):
  """The eval curves of the runs that reached their last step, as {width: [run per seed]}."""
  runs = defaultdict(list)
  for path in sorted(glob.glob(f'{results_dir}/*.jsonl')):
    with open(path) as log_file:
      rows = [json.loads(line) for line in log_file if line.endswith('\n')]
    evals = [row for row in rows[1:] if metric in row and row['step'] > 0]
    if not evals: continue
    config = rows[0]['config']
    planned_steps = config['T'] // round(evals[-1]['tokens'] / evals[-1]['step'])
    if evals[-1]['step'] != planned_steps - 1: continue
    runs[config['D']].append(dict(
        seed=config['seed'], compute=np.array([row['compute'] for row in evals]) / 1e15,
        loss=np.array([row[metric] for row in evals])))
  return dict(sorted(runs.items()))


def plot_collapse(runs, metric, irreducible_losses, path):
  """Loss against compute with the fit of the final losses, and the curves normalized to end at (1, 1) for each L0."""
  final_compute = np.array([seeds[0]['compute'][-1] for seeds in runs.values()])
  final_loss = np.array([np.mean([run['loss'][-1] for run in seeds]) for seeds in runs.values()])
  fit = fit_power_law(final_compute, final_loss)
  irreducible_losses = irreducible_losses or [fit['offset']]
  figure, (loss_axis, *collapse_axes) = plt.subplots(1, 1 + len(irreducible_losses), figsize=(7.5 * (1 + len(irreducible_losses)), 5.5))
  shown_loss_max = 0
  for (width, seeds), color in zip(runs.items(), plt.cm.plasma(np.linspace(0, 0.9, len(runs)))):
    compute = seeds[0]['compute']
    losses = np.array([run['loss'] for run in seeds])
    label = f'{width} ({len(seeds)} seed{"s" if len(seeds) > 1 else ""})'
    panels = [(loss_axis, compute, losses)]
    for collapse_axis, irreducible_loss in zip(collapse_axes, irreducible_losses):
      normalized = np.array([(run['loss'] - irreducible_loss) / (run['loss'][-1] - irreducible_loss) for run in seeds])
      panels.append((collapse_axis, compute / compute[-1], normalized))
    for axis, time, curves in panels:
      axis.plot(time, curves.mean(0), color=color, lw=1.5, label=label)
      axis.fill_between(time, curves.min(0), curves.max(0), color=color, alpha=0.25, lw=0)
    shown_loss_max = max(shown_loss_max, losses.mean(0)[compute >= SHOWN_FROM * compute[-1]][0])
  compute_grid = np.logspace(np.log10(SHOWN_FROM * final_compute.min()), np.log10(3 * final_compute.max()), 200)
  loss_axis.plot(compute_grid, power_law([np.log(fit['scale']), fit['exponent'], fit['offset']], compute_grid), 'k--',
                 label=f"$L_0 + a c^{{-b}}$: a={fit['scale']:.3f}, b={fit['exponent']:.3f}, $L_0$={fit['offset']:.3f}")
  loss_axis.plot(final_compute, final_loss, 'o', color='red', zorder=5)
  loss_axis.set(xscale='log', xlabel='compute (petaflops)', ylabel=metric, xlim=(compute_grid[0], compute_grid[-1]),
                ylim=(final_loss.min() - 0.1 * (shown_loss_max - final_loss.min()), shown_loss_max))
  for collapse_axis, irreducible_loss in zip(collapse_axes, irreducible_losses):
    collapse_axis.set(xlabel='normalized compute', ylabel=f'normalized {metric}', xlim=(0, 1), ylim=(1, 2),
                      title=f'$L_0$ = {irreducible_loss:.3f}')
  for axis in (loss_axis, *collapse_axes):
    axis.grid(alpha=0.3)
    axis.legend(title=None if axis is loss_axis else 'width', fontsize=9)
  figure.tight_layout()
  figure.savefig(path, dpi=120)
  return fit


if __name__ == '__main__':
  results_dir = sys.argv[1]
  metric = sys.argv[2] if len(sys.argv) > 2 else 'test_loss'
  runs = load_finished_runs(results_dir, metric)
  fit = plot_collapse(runs, metric, [float(value) for value in sys.argv[3:]], f'{results_dir}/collapse_{metric}.png')
  print({width: sorted(run['seed'] for run in seeds) for width, seeds in runs.items()}, fit)

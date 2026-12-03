"""Collapse plot (as fig.png) of the finished learning-rate-decay runs logged with `log_path`.

usage: python plot_collapse.py RESULTS_DIR [METRIC] [L0 ...] [--without WIDTH ...]
Reads RESULTS_DIR/*.jsonl, writes collapse_METRIC.png and .txt; one normalized panel per given L0 (default: fitted to the final losses).
--without also writes collapse_METRIC_noWIDTH.png and .txt, from the runs of the other widths.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fit_horizon import fit_power_law, format_table, power_law

VARIATION_FROM, VARIATION_POINTS = 0.01, 400  # grid of normalized compute for the collapse deviation
SHOWN_FROM = 0.1  # every panel is zoomed on the part of each run after this fraction of its compute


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
    train_times = np.array([row['time'] for row in rows[1:] if 'train_loss' in row and 'time' in row])
    gpu_path = path.replace('.jsonl', '.gpu')  # one nvidia-smi utilization sample per line
    runs[config['D']].append(dict(
        seed=config['seed'], params=config['num_params'], steps=planned_steps,
        ms_per_step=float(np.median(np.diff(train_times)) * 1e3) if len(train_times) > 1 else float('nan'),
        train_seconds=float(train_times[-1]) if len(train_times) else float('nan'),
        gpu_util=float(np.median(np.loadtxt(gpu_path, ndmin=1)[-max(planned_steps // 2000, 1):])) if os.path.exists(gpu_path) else float('nan'),
        compute=np.array([row['compute'] for row in evals]) / 1e15,
        loss=np.array([row[metric] for row in evals])))
  return dict(sorted(runs.items()))


def plot_variation(axis, runs, irreducible_loss):
  """Collapse deviation (relative spread of the normalized loss over widths and seeds) against each width's seed noise floor."""
  normalized_grid = np.linspace(VARIATION_FROM, 1, VARIATION_POINTS)
  normalized_curves = []
  for (width, seeds), color in zip(runs.items(), plt.cm.plasma(np.linspace(0, 0.9, len(runs)))):
    normalized_compute = seeds[0]['compute'] / seeds[0]['compute'][-1]
    losses = np.array([run['loss'] for run in seeds])
    normalized_curves += [np.interp(normalized_grid, normalized_compute, (loss - irreducible_loss) / (loss[-1] - irreducible_loss))
                          for loss in losses]
    if len(seeds) > 1:
      axis.plot(normalized_compute, losses.std(0, ddof=1) / (losses.mean(0) - irreducible_loss), color=color, ls='--', lw=1)
  normalized_curves = np.array(normalized_curves)
  axis.plot([], [], color='gray', ls='--', lw=1, label=r'noise floor $\sigma$ of each width (over its seeds)')
  axis.plot(normalized_grid, normalized_curves.std(0, ddof=1) / normalized_curves.mean(0), color='tab:blue', lw=2,
            label=r'collapse deviation $\Delta$ (over widths and seeds)')
  axis.set(yscale='log', xlabel='normalized compute', ylabel='relative variation', xlim=(0, 1), ylim=(1e-4, 1e-1),
           title=f'$L_0$ = {irreducible_loss:.3f}')
  axis.grid(alpha=0.3)
  axis.legend(fontsize=9)


def plot_collapse(runs, metric, irreducible_losses, path):
  """Loss against compute with the fit of the final losses; for each L0, the curves normalized to end at (1, 1) and their variation."""
  final_compute = np.array([seeds[0]['compute'][-1] for seeds in runs.values()])
  final_loss = np.array([np.mean([run['loss'][-1] for run in seeds]) for seeds in runs.values()])
  fit = fit_power_law(final_compute, final_loss)
  irreducible_losses = irreducible_losses or [fit['offset']]
  with_variation = any(len(seeds) > 1 for seeds in runs.values())  # the noise floor needs several seeds
  panel_count = 1 + len(irreducible_losses) * (2 if with_variation else 1)
  figure, (loss_axis, *other_axes) = plt.subplots(1, panel_count, figsize=(7.5 * panel_count, 5.5))
  collapse_axes, variation_axes = other_axes[:len(irreducible_losses)], other_axes[len(irreducible_losses):]
  shown_loss_max, shown_normalized_max = 0, [1.0] * len(irreducible_losses)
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
    shown = compute >= SHOWN_FROM * compute[-1]
    shown_loss_max = max(shown_loss_max, losses.mean(0)[shown][0])
    for index, (_, _, curves) in enumerate(panels[1:]):
      shown_normalized_max[index] = max(shown_normalized_max[index], curves.max(0)[shown][0])
  compute_grid = np.logspace(np.log10(SHOWN_FROM * final_compute.min()), np.log10(3 * final_compute.max()), 200)
  loss_axis.plot(compute_grid, power_law([np.log(fit['scale']), fit['exponent'], fit['offset']], compute_grid), 'k--',
                 label=f"$L_0 + a c^{{-b}}$: a={fit['scale']:.3f}, b={fit['exponent']:.3f}, $L_0$={fit['offset']:.3f}")
  loss_axis.plot(final_compute, final_loss, 'o', color='red', zorder=5)
  loss_axis.set(xscale='log', xlabel='compute (petaflops)', ylabel=metric, xlim=(compute_grid[0], compute_grid[-1]),
                ylim=(final_loss.min() - 0.1 * (shown_loss_max - final_loss.min()), shown_loss_max))
  for collapse_axis, irreducible_loss, normalized_max in zip(collapse_axes, irreducible_losses, shown_normalized_max):
    collapse_axis.set(xlabel='normalized compute', ylabel=f'normalized {metric}', xlim=(SHOWN_FROM, 1),
                      ylim=(1 - 0.02 * (normalized_max - 1), normalized_max), title=f'$L_0$ = {irreducible_loss:.3f}')
  for variation_axis, irreducible_loss in zip(variation_axes, irreducible_losses):
    plot_variation(variation_axis, runs, irreducible_loss)
  for axis in (loss_axis, *collapse_axes):
    axis.grid(alpha=0.3)
    axis.legend(title=None if axis is loss_axis else 'width', fontsize=9)
  figure.tight_layout()
  figure.savefig(path, dpi=120)
  return fit


def format_runs(runs, metric, fit):
  """A row per width (final loss, its spread over the seeds, timing) and the fit of the final losses."""
  rows = []
  for width, seeds in runs.items():
    final_losses = [run['loss'][-1] for run in seeds]
    rows.append(dict(
        width=width, params=seeds[0]['params'], seeds=len(seeds), steps=seeds[0]['steps'], compute=float(seeds[0]['compute'][-1]),
        final_loss=float(np.mean(final_losses)), seed_std=float(np.std(final_losses, ddof=1)) if len(seeds) > 1 else float('nan'),
        ms_per_step=float(np.mean([run['ms_per_step'] for run in seeds])),
        train_seconds=float(np.mean([run['train_seconds'] for run in seeds])),
        gpu_util=float(np.nanmean([run['gpu_util'] for run in seeds]))))
  return '\n\n'.join([
      format_table(f'Finished runs: final {metric} (mean over the seeds), compute in petaflops, timing as the mean over the seeds', rows,
                   ['width', 'params', 'seeds', 'steps', 'compute', 'final_loss', 'seed_std', 'ms_per_step', 'train_seconds', 'gpu_util']),
      format_table('Final loss = offset + scale * compute^-exponent', [fit], ['offset', 'scale', 'exponent', 'rms_log_residual'])])


if __name__ == '__main__':
  arguments = sys.argv[1:]
  excluded_widths = []
  if '--without' in arguments:
    excluded_widths = [int(width) for width in arguments[arguments.index('--without') + 1:]]
    arguments = arguments[:arguments.index('--without')]
  results_dir = arguments[0]
  metric = arguments[1] if len(arguments) > 1 else 'test_loss'
  runs = load_finished_runs(results_dir, metric)
  variants = {'': runs}
  if excluded_widths:
    variants['_no' + '_'.join(map(str, excluded_widths))] = {width: seeds for width, seeds in runs.items() if width not in excluded_widths}
  for suffix, kept_runs in variants.items():
    fit = plot_collapse(kept_runs, metric, [float(value) for value in arguments[2:]], f'{results_dir}/collapse_{metric}{suffix}.png')
    summary = format_runs(kept_runs, metric, fit)
    with open(f'{results_dir}/collapse_{metric}{suffix}.txt', 'w') as summary_file: summary_file.write(summary + '\n')
    print(summary)

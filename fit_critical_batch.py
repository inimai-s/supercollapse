"""Fit the best learning rate, the critical batch size and the minimum number of steps to constant-lr runs of several batch sizes.

usage: python fit_critical_batch.py RESULTS_DIR HORIZON_FITS_JSON
(reads RESULTS_DIR/D{width}_B{images}_lr{lr}.jsonl, writes critical_batch.json, critical_batch.txt, critical_batch_D{width}.png and critical_batch_D{width}_summary.png for widths with enough batch sizes)
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.optimize import least_squares

METRIC = 'ema_test_loss'
HORIZON_START_TOKENS = 2e6  # which fit of fit_horizon.py gives the optimal training length of each width
REFERENCE_BATCH = 64  # images; its best loss after the target tokens is the target loss
HORIZON_FRACTIONS = [0.5, 1, 1.5]  # the target tokens are these multiples of the horizon
PLOT_FRACTION = 1  # the figure of each width shows this multiple (and the best lr of the others)
TOKEN_OVERHEAD = 1.1  # the critical batch size costs this factor in tokens over the small-batch limit
MIN_BATCHES = 3  # batch sizes that must reach the target loss to fit the steps law
MIN_PLOT_BATCHES = 5  # widths with fewer batch sizes get no figure


def load_runs(results_dir):
  """The eval curve of every run."""
  runs = []
  for path in sorted(glob.glob(f'{results_dir}/D*_B*_lr*.jsonl')):
    match = re.fullmatch(r'D(\d+)_B(\d+)_lr([0-9.e-]+)', os.path.basename(path)[:-len('.jsonl')])
    if match is None: continue
    with open(path) as log_file:
      rows = [json.loads(line) for line in log_file if line.endswith('\n')]
    evals = [row for row in rows[1:] if METRIC in row and row['step'] > 0]
    if len(evals) < 5: continue
    tokens = np.array([row['tokens'] for row in evals])
    runs.append(dict(width=int(match[1]), batch_images=int(match[2]), lr=float(match[3]), tokens=tokens,
                     step=np.array([row['step'] for row in evals]), loss=np.array([row[METRIC] for row in evals]),
                     tokens_per_step=tokens[-1] / evals[-1]['step']))
  return runs


def loss_at(run, tokens):
  """The loss after `tokens` training tokens (nan beyond the end of the run)."""
  if tokens > run['tokens'][-1] * 1.001 or tokens < run['tokens'][0]: return np.nan
  return float(np.interp(np.log(tokens), np.log(run['tokens']), run['loss']))


def tokens_to_reach(run, target_loss):
  """The training tokens at which the loss first falls to `target_loss` (inf if it never does)."""
  below = np.flatnonzero(run['loss'] <= target_loss)
  if len(below) == 0: return np.inf
  first = below[0]
  if first == 0: return float(run['tokens'][0])
  loss_before, loss_after = run['loss'][first - 1], run['loss'][first]
  if not np.isfinite(loss_before): return float(run['tokens'][first])
  fraction = (loss_before - target_loss) / (loss_before - loss_after)
  return float(np.exp(np.log(run['tokens'][first - 1]) * (1 - fraction) + np.log(run['tokens'][first]) * fraction))


def parabola_minimum(log_lrs, losses):
  """The lr at the vertex of the parabola through the best lr and its two neighbours (the best lr itself at an edge)."""
  best = int(np.nanargmin(losses))
  if best == 0 or best == len(losses) - 1 or not np.isfinite(losses[best - 1:best + 2]).all(): return float(np.exp(log_lrs[best]))
  curvature, slope, _ = np.polyfit(log_lrs[best - 1:best + 2], losses[best - 1:best + 2], 2)
  return float(np.exp(-slope / (2 * curvature))) if curvature > 0 else float(np.exp(log_lrs[best]))


def fit_steps_law(batch_images, tokens_to_target, tokens_per_image):
  """Fit tokens = min_tokens + min_steps * batch tokens (so steps = min_steps + min_tokens / batch tokens) in log space."""
  batch_tokens = np.array(batch_images) * tokens_per_image
  log_tokens = np.log(tokens_to_target)
  residual = lambda theta: np.log(np.exp(theta[0]) + np.exp(theta[1]) * batch_tokens) - log_tokens
  init = [np.log(min(tokens_to_target)), np.log(max(tokens_to_target) / max(batch_tokens))]
  solution = least_squares(residual, init)
  min_tokens, min_steps = np.exp(solution.x)
  return dict(min_tokens=float(min_tokens), min_steps=float(min_steps),
              doubling_batch_images=float(min_tokens / min_steps / tokens_per_image),
              critical_batch_images=float((TOKEN_OVERHEAD - 1) * min_tokens / min_steps / tokens_per_image),
              rms_log_residual=float(np.sqrt(np.mean(solution.fun ** 2))), points=len(batch_tokens))


def analyse(runs, horizon_tokens, horizon_fraction):
  """The best lr of each batch size after the target tokens, what each batch size needs for the target loss, and the steps law."""
  target_tokens = horizon_fraction * horizon_tokens
  tokens_per_image = min(run['tokens_per_step'] / run['batch_images'] for run in runs)
  result = dict(width=runs[0]['width'], horizon_fraction=horizon_fraction, target_tokens=target_tokens,
                tokens_per_image=tokens_per_image, lr_rows=[], batch_rows=[])
  for batch_images in sorted({run['batch_images'] for run in runs}):
    batch_runs = sorted([run for run in runs if run['batch_images'] == batch_images], key=lambda run: run['lr'])
    losses = np.array([loss_at(run, target_tokens) for run in batch_runs])
    result['lr_rows'] += [dict(batch_images=batch_images, lr=run['lr'], steps=target_tokens / run['tokens_per_step'], loss=loss)
                          for run, loss in zip(batch_runs, losses)]
    if not np.isfinite(losses).any(): continue
    best = int(np.nanargmin(losses))
    result['batch_rows'].append(dict(
        batch_images=batch_images, lrs=int(np.isfinite(losses).sum()), best_lr=batch_runs[best]['lr'],
        fitted_lr=parabola_minimum(np.log([run['lr'] for run in batch_runs]), losses),
        best_lr_is_edge=best in (0, len(batch_runs) - 1), loss=float(losses[best])))
  reference = next((row for row in result['batch_rows'] if row['batch_images'] == REFERENCE_BATCH), None)
  if reference is None: return result
  result['target_loss'] = target_loss = reference['loss']
  for row in result['batch_rows']:
    reached = [(tokens_to_reach(run, target_loss), run['lr']) for run in runs if run['batch_images'] == row['batch_images']]
    tokens_to_target, fastest_lr = min(reached)
    row |= dict(excess_loss=row['loss'] - target_loss, fastest_lr=fastest_lr, tokens_to_target=tokens_to_target,
                steps_to_target=tokens_to_target / (row['batch_images'] * tokens_per_image),
                token_ratio=tokens_to_target / target_tokens)
  reached_rows = [row for row in result['batch_rows'] if np.isfinite(row['tokens_to_target'])]
  if len(reached_rows) >= MIN_BATCHES:
    result['steps_law'] = fit_steps_law([row['batch_images'] for row in reached_rows],
                                        [row['tokens_to_target'] for row in reached_rows], tokens_per_image)
  return result


def format_table(title, rows, columns):
  """A fixed-width text table."""
  def cell(value):
    if isinstance(value, (bool, np.bool_)): return str(bool(value))
    if isinstance(value, float): return f'{value:.5g}'
    return str(value)
  lines = [title, '  '.join(f'{column:>20}' for column in columns)]
  lines += ['  '.join(f'{cell(row.get(column, "")):>20}' for column in columns) for row in rows]
  return '\n'.join(lines)


def format_result(result):
  """One analysis as text."""
  parts = [
      f"===== D={result['width']}: {result['horizon_fraction']:g}x the horizon = {result['target_tokens']:.4g} tokens =====",
      format_table(f'{METRIC} after the target tokens', result['lr_rows'], ['batch_images', 'lr', 'steps', 'loss']),
  ]
  title = 'Best lr per batch size (fitted_lr: vertex of a parabola in log lr)'
  if 'target_loss' in result:
    title += f"; target loss {result['target_loss']:.5f} is batch {REFERENCE_BATCH} after the target tokens"
  parts.append(format_table(title, result['batch_rows'], [
      'batch_images', 'lrs', 'best_lr', 'fitted_lr', 'best_lr_is_edge', 'loss', 'excess_loss', 'fastest_lr',
      'tokens_to_target', 'steps_to_target', 'token_ratio']))
  if 'steps_law' in result:
    parts.append(format_table(
        f'steps = min_steps + min_tokens / batch tokens (critical batch: {TOKEN_OVERHEAD:g}x the min tokens; doubling batch: 2x)',
        [result['steps_law']], ['min_steps', 'min_tokens', 'critical_batch_images', 'doubling_batch_images', 'rms_log_residual', 'points']))
  return '\n\n'.join(parts)


def plot_result(runs, result, same_width_results, path, summary=False):
  """Three pairs of panels: loss against lr and best lr; loss against tokens and tokens to target; loss against steps and steps to target."""
  if summary:  # only the right panel of each pair, side by side
    figure, right_axes = plt.subplots(1, 3, figsize=(21, 5.5))
    axes = np.array([[None, axis] for axis in right_axes], dtype=object)
  else:
    figure, axes = plt.subplots(3, 2, figsize=(15, 16))
  batches = sorted({row['batch_images'] for row in result['batch_rows']})
  colors = dict(zip(batches, plt.cm.viridis(np.linspace(0, 0.92, len(batches)))))
  target_loss = result.get('target_loss')
  title = f"D={result['width']}, {result['horizon_fraction']:g}x the horizon ({result['target_tokens']:.3g} tokens)"

  lr_axis, best_lr_axis = axes[0]
  for batch_images in batches if lr_axis is not None else []:
    rows = [row for row in result['lr_rows'] if row['batch_images'] == batch_images and np.isfinite(row['loss'])]
    lr_axis.plot([row['lr'] for row in rows], [row['loss'] for row in rows], 'o-', color=colors[batch_images], label=f'B={batch_images}')
  if lr_axis is not None:
    lr_axis.set(xscale='log', xlabel='learning rate', ylabel=f'{METRIC} after the target tokens', title=f'{title}: loss against lr')
    if target_loss is not None: lr_axis.set_ylim(target_loss - 0.01, target_loss + 0.1)
  for other in same_width_results:
    current = other is result
    rows = other['batch_rows']
    best_lr_axis.plot([row['batch_images'] for row in rows], [row['fitted_lr'] for row in rows], 'o-' if current else 's--',
                      color='k' if current else 'gray', lw=2 if current else 1, alpha=1 if current else 0.6,
                      label=f"{other['horizon_fraction']:g}x the horizon" + (' (this figure)' if current else ''))
    edge_rows = [row for row in rows if row['best_lr_is_edge']]
    if current and edge_rows:
      best_lr_axis.scatter([row['batch_images'] for row in edge_rows], [row['fitted_lr'] for row in edge_rows], s=120,
                           facecolors='none', edgecolors='r', zorder=3, label='best lr at the edge of its grid')
  best_lr_axis.set(xscale='log', yscale='log', xlabel='batch size (images)', ylabel='best lr (vertex of a parabola in log lr)',
                   title=f'{title}: best lr against batch size' if summary else 'best lr against batch size')

  if target_loss is not None:
    reached = [row for row in result['batch_rows'] if np.isfinite(row['tokens_to_target'])]
    batch_grid = np.geomspace(min(batches) / 1.5, max(batches) * 1.5, 200)
    for (curve_axis, target_axis), unit, name in zip(axes[1:], ['tokens', 'steps'], ['tokens_to_target', 'steps_to_target']):
      for row in result['batch_rows'] if curve_axis is not None else []:
        run = next(run for run in runs if run['batch_images'] == row['batch_images'] and run['lr'] == row['fastest_lr'])
        shown = run['tokens'] >= 0.1 * result['target_tokens']
        curve_axis.plot((run['tokens'] if unit == 'tokens' else run['step'])[shown], run['loss'][shown],
                        color=colors[row['batch_images']], label=f"B={row['batch_images']}, lr={row['fastest_lr']:g}")
      if curve_axis is not None:
        curve_axis.axhline(target_loss, color='k', ls=':', lw=1)
        if unit == 'tokens': curve_axis.axvline(result['target_tokens'], color='k', ls=':', lw=1)
        curve_axis.set(xscale='log', xlabel=f'training {unit}', ylabel=METRIC, ylim=(target_loss - 0.04, target_loss + 0.12),
                       title=f'loss against {unit}, at the lr that reaches the target loss first')
      target_axis.scatter([row['batch_images'] for row in reached], [row[name] for row in reached],
                          c=[colors[row['batch_images']] for row in reached], edgecolors='k', zorder=3)
      target_axis.set(xscale='log', yscale='log', xlabel='batch size (images)', ylabel=f'{unit} to the target loss',
                      title=f'{unit} to the target loss {target_loss:.4f}')
      if 'steps_law' in result:
        law = result['steps_law']
        fitted_tokens = law['min_tokens'] + law['min_steps'] * batch_grid * result['tokens_per_image']
        fitted = fitted_tokens if unit == 'tokens' else fitted_tokens / (batch_grid * result['tokens_per_image'])
        target_axis.plot(batch_grid, fitted, 'k--', lw=1, label=(
            f"steps = {law['min_steps']:.0f} + {law['min_tokens']:.3g} / batch tokens\n"
            f"{TOKEN_OVERHEAD:g}x tokens at {law['critical_batch_images']:.0f} images, 2x at {law['doubling_batch_images']:.0f}"))
        if unit == 'tokens': target_axis.axvline(law['critical_batch_images'], color='gray', ls=':', lw=1)
        else: target_axis.axhline(law['min_steps'], color='gray', ls=':', lw=1)
  for axis in [axis for axis in axes.flat if axis is not None]:
    axis.grid(alpha=0.3)
    axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if axis.get_legend_handles_labels()[0]: axis.legend(fontsize=8)
  figure.tight_layout()
  figure.savefig(path, dpi=110)
  plt.close(figure)


if __name__ == '__main__':
  results_dir, horizon_fits_path = sys.argv[1], sys.argv[2]
  with open(horizon_fits_path) as fits_file:
    horizons = {row.get('size', row.get('width')): row['tokens'] for row in json.load(fits_file)[METRIC]['optimal']
                if row['start_tokens'] == HORIZON_START_TOKENS}
  all_runs = load_runs(results_dir)
  results = []
  for width in sorted({run['width'] for run in all_runs}):
    width_runs = [run for run in all_runs if run['width'] == width]
    width_results = [analyse(width_runs, horizons[width], fraction) for fraction in HORIZON_FRACTIONS]
    width_results = [result for result in width_results if result['batch_rows']]
    for result in width_results:
      if result['horizon_fraction'] != PLOT_FRACTION or len(result['batch_rows']) < MIN_PLOT_BATCHES: continue
      plot_result(width_runs, result, width_results, f'{results_dir}/critical_batch_D{width}.png')
      plot_result(width_runs, result, width_results, f'{results_dir}/critical_batch_D{width}_summary.png', summary=True)
    results += width_results
  summary = '\n\n\n'.join(format_result(result) for result in results)
  summary += '\n\n\n' + format_table('Steps law of every width and target', [
      dict(width=result['width'], horizon_fraction=result['horizon_fraction'], target_tokens=result['target_tokens'],
           target_loss=result['target_loss'], **result['steps_law']) for result in results if 'steps_law' in result],
      ['width', 'horizon_fraction', 'target_tokens', 'target_loss', 'min_steps', 'min_tokens', 'critical_batch_images',
       'doubling_batch_images', 'rms_log_residual', 'points'])
  with open(f'{results_dir}/critical_batch.json', 'w') as results_file: json.dump(results, results_file, indent=1)
  with open(f'{results_dir}/critical_batch.txt', 'w') as summary_file: summary_file.write(summary + '\n')
  print(summary)

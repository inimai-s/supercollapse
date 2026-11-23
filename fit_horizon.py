"""Fit loss scaling laws and the compute-optimal frontier to the local logs (`log_path`) of constant-lr runs.

usage: python fit_horizon.py RESULTS_DIR   (reads RESULTS_DIR/*.jsonl, writes fits.json, fits.txt, frontier.png, widths.png)
"""
import glob
import json
import sys
from itertools import product

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.optimize import least_squares

START_STEPS = [0, 30, 100, 300, 1000, 3000]  # fits ignore the evals before these steps
MIN_POINTS = 10
FRONTIER_POINTS = 1000
PLOT_START_STEP = 1000  # the plots show the evals from this step on, with the fits that start there


def load_runs(results_dir, metric):
  """The eval curves of `metric` of every run, sorted by number of parameters."""
  runs = []
  for path in glob.glob(f'{results_dir}/*.jsonl'):
    with open(path) as log_file:
      rows = [json.loads(line) for line in log_file if line.endswith('\n')]
    evals = [row for row in rows[1:] if metric in row and row['step'] > 0]
    if len(evals) < MIN_POINTS: continue
    config = rows[0]['config']
    runs.append(dict(
        width=config['D'], params=config['num_params'],
        step=np.array([row['step'] for row in evals]), tokens=np.array([row['tokens'] for row in evals]),
        compute=np.array([row['compute'] for row in evals]) / 1e15,  # petaflops, as in the paper's fits
        loss=np.array([row[metric] for row in evals])))
  return sorted(runs, key=lambda run: run['params'])


def fit_log_least_squares(predict, inits, lower, upper, inputs, loss):
  """Least squares on log(loss) from several initial points; returns (parameters, rms log residual)."""
  best = None
  for init in inits:
    init = np.clip(init, np.array(lower) + 1e-9, np.array(upper) - 1e-9)
    result = least_squares(lambda theta: np.log(np.maximum(predict(theta, *inputs), 1e-30)) - np.log(loss),
                           init, bounds=(lower, upper), x_scale='jac')
    if best is None or result.cost < best.cost: best = result
  return best.x, float(np.sqrt(2 * best.cost / len(loss)))


def power_law(theta, time):
  """offset + scale * time^-exponent, theta = (log scale, exponent, offset)."""
  return theta[2] + np.exp(theta[0]) * time ** -theta[1]


def fit_power_law(time, loss):
  """Fit loss = offset + scale * time^-exponent."""
  inits = []
  for exponent, offset_fraction in product([0.05, 0.2, 0.5, 1.0], [0.0, 0.5, 0.9, 0.99]):
    offset = offset_fraction * loss.min()
    inits.append([np.log((loss[0] - offset) * time[0] ** exponent), exponent, offset])
  theta, residual = fit_log_least_squares(power_law, inits, [-50, 0, 0], [100, 5, loss.min()], (time,), loss)
  return dict(scale=float(np.exp(theta[0])), exponent=float(theta[1]), offset=float(theta[2]), rms_log_residual=residual)


def joint_law(theta, tokens, params):
  """L0 + a * tokens^-alpha + b * params^-beta, theta = (log a, alpha, log b, beta, L0)."""
  return theta[4] + np.exp(theta[0]) * tokens ** -theta[1] + np.exp(theta[2]) * params ** -theta[3]


def fit_joint_law(tokens, params, loss):
  """Fit loss = L0 + a * tokens^-alpha + b * params^-beta over all the runs at once."""
  inits = []
  for alpha, beta, offset_fraction in product([0.1, 0.3, 0.7], [0.1, 0.3, 1.0], [0.0, 0.5, 0.9]):
    offset = offset_fraction * loss.min()
    inits.append([np.log((loss.max() - loss.min()) * tokens.min() ** alpha), alpha,
                  np.log(max(loss.min() - offset, 1e-3) * np.median(params) ** beta), beta, offset])
  theta, residual = fit_log_least_squares(joint_law, inits, [-50, 0, -50, 0, 0], [100, 5, 100, 5, loss.min()],
                                          (tokens, params), loss)
  return dict(a=float(np.exp(theta[0])), alpha=float(theta[1]), b=float(np.exp(theta[2])), beta=float(theta[3]),
              L0=float(theta[4]), rms_log_residual=residual)


def compute_frontier(runs, start_step):
  """The lowest loss over the runs on a log grid of compute, and the parameter count that reaches it."""
  curves = [(run, run['step'] >= start_step) for run in runs]
  curves = [(run, kept) for run, kept in curves if kept.sum() >= 2]
  if not curves: return np.array([]), np.array([]), np.array([])
  compute_grid = np.logspace(np.log10(min(run['compute'][kept].min() for run, kept in curves)),
                             np.log10(max(run['compute'][kept].max() for run, kept in curves)), FRONTIER_POINTS)
  best_loss, best_params = np.full(FRONTIER_POINTS, np.inf), np.full(FRONTIER_POINTS, np.nan)
  for run, kept in curves:
    log_loss = np.interp(np.log(compute_grid), np.log(run['compute'][kept]), np.log(run['loss'][kept]),
                         left=np.inf, right=np.inf)
    with np.errstate(over='ignore'): better = np.exp(log_loss) < best_loss
    best_loss[better], best_params[better] = np.exp(log_loss[better]), run['params']
  covered = np.isfinite(best_loss)
  return compute_grid[covered], best_loss[covered], best_params[covered]


def fit_all(runs):
  """Every fit, for every start step."""
  fits = dict(per_model=[], joint=[], frontier=[], horizon=[])
  for start_step in START_STEPS:
    kept_runs = []
    for run in runs:
      kept = run['step'] >= start_step
      if kept.sum() < MIN_POINTS: continue
      kept_runs.append((run, kept))
      fits['per_model'].append(dict(start_step=start_step, width=run['width'], points=int(kept.sum()),
                                    **fit_power_law(run['tokens'][kept], run['loss'][kept])))
    if len(kept_runs) >= 3:
      tokens = np.concatenate([run['tokens'][kept] for run, kept in kept_runs])
      params = np.concatenate([np.full(kept.sum(), float(run['params'])) for run, kept in kept_runs])
      loss = np.concatenate([run['loss'][kept] for run, kept in kept_runs])
      fits['joint'].append(dict(start_step=start_step, widths=[run['width'] for run, _ in kept_runs],
                                points=len(loss), **fit_joint_law(tokens, params, loss)))
    compute_grid, frontier_loss, frontier_params = compute_frontier(runs, start_step)
    if len(compute_grid) == 0: continue
    widths_on_frontier = sorted({run['width'] for run in runs if run['params'] in frontier_params})
    fits['frontier'].append(dict(start_step=start_step, widths=widths_on_frontier,
                                 **fit_power_law(compute_grid, frontier_loss)))
    if len(widths_on_frontier) >= 2:
      # compute = (params / scale)^exponent, as `scale` and `exponent` of the experiment configs
      slope, intercept = np.polyfit(np.log(frontier_params), np.log(compute_grid), 1)
      fits['horizon'].append(dict(start_step=start_step, widths=widths_on_frontier,
                                  scale=float(np.exp(-intercept / slope)), exponent=float(slope)))
  return fits


def format_table(title, rows, columns):
  lines = [title, '  ' + '  '.join(f'{column:>12}' for column in columns)]
  for row in rows:
    cells = [f'{row[column]:>12.5g}' if isinstance(row[column], float) else f'{str(row[column]):>12}' for column in columns]
    lines.append('  ' + '  '.join(cells))
  return '\n'.join(lines)


def format_fits(runs, fits):
  run_rows = [dict(width=run['width'], params=run['params'], last_step=int(run['step'][-1]),
                   evals=len(run['step']), last_loss=float(run['loss'][-1]))
              for run in runs]
  return '\n\n'.join([
      format_table('Runs', run_rows, ['width', 'params', 'last_step', 'evals', 'last_loss']),
      format_table('Per model: loss = offset + scale * tokens^-exponent', fits['per_model'],
                   ['start_step', 'width', 'points', 'offset', 'scale', 'exponent', 'rms_log_residual']),
      format_table('Joint: loss = L0 + a * tokens^-alpha + b * params^-beta', fits['joint'],
                   ['start_step', 'widths', 'L0', 'a', 'alpha', 'b', 'beta', 'rms_log_residual']),
      format_table('Frontier: loss = offset + scale * compute^-exponent (compute in petaflops)', fits['frontier'],
                   ['start_step', 'widths', 'offset', 'scale', 'exponent', 'rms_log_residual']),
      format_table('Horizon: compute = (params / scale)^exponent', fits['horizon'],
                   ['start_step', 'widths', 'scale', 'exponent']),
  ])


def find_fit(fits, **key):
  """The fit whose entries match `key`, or None."""
  return next((fit for fit in fits if all(fit[name] == value for name, value in key.items())), None)


def describe_joint_fit(fits):
  """The joint fit from PLOT_START_STEP as text."""
  fit = find_fit(fits['joint'], start_step=PLOT_START_STEP)
  if fit is None: return 'joint fit'
  return (f"joint fit: L0 + a t^-alpha + b p^-beta\nL0={fit['L0']:.3f}, a={fit['a']:.4g}, alpha={fit['alpha']:.3f}, "
          f"b={fit['b']:.4g}, beta={fit['beta']:.3f}")


def plot_joint_fit(axis, run, fits, **style):
  """Draw the joint fit from PLOT_START_STEP for one run, against compute."""
  fit = find_fit(fits['joint'], start_step=PLOT_START_STEP)
  if fit is None: return
  shown = run['step'] >= PLOT_START_STEP
  theta = [np.log(fit['a']), fit['alpha'], np.log(fit['b']), fit['beta'], fit['L0']]
  axis.plot(run['compute'][shown], joint_law(theta, run['tokens'][shown], float(run['params'])), **style)


def plot_frontier(all_runs, all_fits, path):
  """Loss against compute from PLOT_START_STEP on, one panel per metric, with the joint and frontier fits."""
  figure, axes = plt.subplots(1, len(all_fits), figsize=(7.5 * len(all_fits), 6), sharey=True, squeeze=False)
  for axis, (metric, fits) in zip(axes[0], all_fits.items()):
    runs = all_runs[metric]
    for run, color in zip(runs, plt.cm.plasma(np.linspace(0, 0.9, len(runs)))):
      shown = run['step'] >= PLOT_START_STEP
      axis.plot(run['compute'][shown], run['loss'][shown], color=color, label=f"D={run['width']}")
      plot_joint_fit(axis, run, fits, color=color, ls='--', lw=1)
    axis.plot([], [], 'gray', ls='--', lw=1, label=describe_joint_fit(fits))
    fit = find_fit(fits['frontier'], start_step=PLOT_START_STEP)
    if fit is not None:
      compute_grid, _, _ = compute_frontier(runs, PLOT_START_STEP)
      axis.plot(compute_grid, power_law([np.log(fit['scale']), fit['exponent'], fit['offset']], compute_grid),
                'k:', lw=2, label=f"frontier fit: {fit['offset']:.3f} + {fit['scale']:.3f} c^-{fit['exponent']:.3f}")
    axis.set(xscale='log', xlabel='compute (petaflops)', ylabel=metric, title=f'{metric} from step {PLOT_START_STEP}')
    axis.tick_params(labelleft=True)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=9)
  figure.tight_layout()
  figure.savefig(path, dpi=120)
  plt.close(figure)


def plot_widths(all_runs, all_fits, path):
  """Each width's loss against compute from PLOT_START_STEP on with the joint fit: a row per metric, a column per width."""
  columns = max(len(runs) for runs in all_runs.values())
  figure, axes = plt.subplots(len(all_fits), columns, figsize=(4.5 * columns, 4 * len(all_fits)), squeeze=False)
  for row_axes, (metric, fits) in zip(axes, all_fits.items()):
    for axis, run in zip(row_axes, all_runs[metric]):
      shown = run['step'] >= PLOT_START_STEP
      axis.plot(run['compute'][shown], run['loss'][shown], 'k', lw=2.5, alpha=0.35, label=metric)
      plot_joint_fit(axis, run, fits, color='r', ls='--', lw=1.5, label='joint fit')
      axis.set(xscale='log', xlabel='compute (petaflops)', title=f"D={run['width']}")
      axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
      axis.grid(alpha=0.3)
      axis.legend(fontsize=8)
  figure.suptitle('\n'.join([f'from step {PLOT_START_STEP}'] + [
      f'{metric} ' + describe_joint_fit(fits).replace('\n', ': ') for metric, fits in all_fits.items()]), fontsize=10)
  figure.tight_layout()
  figure.savefig(path, dpi=120)
  plt.close(figure)


if __name__ == '__main__':
  results_dir = sys.argv[1]
  all_runs, all_fits, summaries = {}, {}, []
  for metric in ['test_loss', 'ema_test_loss']:
    runs = load_runs(results_dir, metric)
    if not runs: continue
    all_runs[metric], all_fits[metric] = runs, fit_all(runs)
    summaries.append(f'===== {metric} =====\n\n' + format_fits(runs, all_fits[metric]))
  plot_frontier(all_runs, all_fits, f'{results_dir}/frontier.png')
  plot_widths(all_runs, all_fits, f'{results_dir}/widths.png')
  with open(f'{results_dir}/fits.json', 'w') as fits_file: json.dump(all_fits, fits_file, indent=1)
  with open(f'{results_dir}/fits.txt', 'w') as summary_file: summary_file.write('\n\n'.join(summaries) + '\n')
  print('\n\n'.join(summaries))

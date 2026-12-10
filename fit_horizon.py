"""Fit loss scaling laws and the compute-optimal frontier to the local logs (`log_path`) of constant-lr runs.

usage: python fit_horizon.py RESULTS_DIR [--by D|N]   (reads RESULTS_DIR/*.jsonl, writes fits.json, fits.txt, frontier.png, sizes.png)
--by names the config field the runs are scaled in: D (width, default) or N (depth)
"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.optimize import least_squares

START_TOKENS = [0, 1e5, 3e5, 1e6, 2e6, 3e6, 4e6, 5e6, 1e7]  # fits ignore the evals before this many training tokens
MIN_POINTS = 10
FRONTIER_POINTS = 1000
PLOT_START_TOKENS = 2e6  # the plots show the evals from this many tokens on, with the fits that start there
PETAFLOP = 1e15 / 6  # tokens * params per petaflop of compute
SIZE = 'D'  # the config field the runs differ in: D (width) or N (depth); runs are grouped by it


def load_runs(results_dir, metric):
  """The eval curves of `metric` of every size (mean over its seeds), sorted by number of parameters."""
  seed_runs = {}
  for path in glob.glob(f'{results_dir}/*.jsonl'):
    with open(path) as log_file:
      rows = [json.loads(line) for line in log_file if line.endswith('\n')]
    evals = [row for row in rows[1:] if metric in row and row['step'] > 0]
    if len(evals) < MIN_POINTS: continue
    config = rows[0]['config']
    train_times = np.array([row['time'] for row in rows[1:] if 'train_loss' in row and 'time' in row])
    train_seconds = float(train_times[-1]) if len(train_times) else float('nan')
    gpu_path = path.replace('.jsonl', '.gpu')  # one nvidia-smi utilization sample per line
    seed_runs.setdefault(config[SIZE], []).append(dict(
        size=config[SIZE], params=config['num_params'], seed=config['seed'],
        ms_per_step=float(np.median(np.diff(train_times)) * 1e3) if len(train_times) > 1 else float('nan'),
        train_seconds=train_seconds,
        gpu_util=float(np.median(np.loadtxt(gpu_path, ndmin=1)[-max(int(train_seconds) // 2, 1):])) if os.path.exists(gpu_path) else float('nan'),
        step=np.array([row['step'] for row in evals]), tokens=np.array([row['tokens'] for row in evals]),
        compute=np.array([row['compute'] for row in evals]) / 1e15,  # petaflops, as in the paper's fits
        loss=np.array([row[metric] for row in evals])))
  runs = []
  for seeds in seed_runs.values():  # the seeds of a size share their eval steps up to the shortest run
    evals = min(len(seed['loss']) for seed in seeds)
    runs.append({name: seeds[0][name] for name in ['size', 'params']} | dict(
        seeds=sorted(seeds, key=lambda seed: seed['seed']), loss=np.mean([seed['loss'][:evals] for seed in seeds], axis=0),
        **{name: seeds[0][name][:evals] for name in ['step', 'tokens', 'compute']}))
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
  error = joint_law(theta, tokens, params) - loss
  return dict(a=float(np.exp(theta[0])), alpha=float(theta[1]), b=float(np.exp(theta[2])), beta=float(theta[3]),
              L0=float(theta[4]), rms_log_residual=residual, r2=float(1 - error.var() / loss.var()),
              rms_error=float(np.sqrt(np.mean(error ** 2))), max_error=float(np.abs(error).max()))


def joint_frontier(fit):
  """The compute-optimal frontier of a joint fit: the lowest loss over params at fixed compute = 6 * tokens * params."""
  alpha, beta, total = fit['alpha'], fit['beta'], fit['alpha'] + fit['beta']
  ratio = fit['b'] * beta / (fit['a'] * alpha)  # at the optimum, params^beta = ratio * tokens^alpha
  loss_scale = fit['a'] * ratio ** (alpha / total) + fit['b'] * ratio ** (-beta / total)
  tokens_scale, tokens_exponent = ratio ** (-1 / alpha), beta / alpha  # optimal tokens = tokens_scale * params^tokens_exponent
  horizon_exponent = total / alpha
  return dict(
      frontier=dict(offset=fit['L0'], scale=loss_scale * PETAFLOP ** (-alpha * beta / total), exponent=alpha * beta / total),
      # compute = (params / scale)^exponent, as `scale` and `exponent` of the experiment configs
      horizon=dict(scale=(tokens_scale / PETAFLOP) ** (-1 / horizon_exponent), exponent=horizon_exponent),
      tokens=dict(scale=tokens_scale, exponent=tokens_exponent))


def empirical_frontier(runs):
  """The lowest loss over the sizes on a log grid of compute, with the index of the winning run (as in the paper)."""
  compute_min = min(run['compute'][run['tokens'] >= PLOT_START_TOKENS][0] for run in runs)
  compute_grid = np.logspace(np.log10(compute_min), np.log10(max(run['compute'][-1] for run in runs)), FRONTIER_POINTS)
  losses = np.array([np.interp(np.log(compute_grid), np.log(run['compute']), run['loss'], left=np.inf, right=np.inf)
                     for run in runs])
  reached = np.isfinite(losses.min(0))
  return compute_grid[reached], losses.min(0)[reached], losses.argmin(0)[reached]


def fit_empirical_horizon(runs):
  """The paper's fit: compute = (params / scale)^exponent through the frontier points won by an interior size."""
  compute_grid, frontier_loss, winner = empirical_frontier(runs)
  fits = dict(ranges=[], horizon=[], optimal=[])
  for index, run in enumerate(runs):
    won = compute_grid[winner == index]
    if len(won) == 0: continue
    tokens_per_step, tokens_per_compute = run['tokens'][0] / run['step'][0], PETAFLOP / run['params']
    fits['ranges'].append(dict(
        size=run['size'], params=run['params'], compute_from=float(won.min()), compute_to=float(won.max()),
        steps_from=float(won.min() * tokens_per_compute / tokens_per_step),
        steps_to=float(won.max() * tokens_per_compute / tokens_per_step), trained_steps=int(run['step'][-1]),
        cut_off=index in (0, len(runs) - 1)))  # the smallest and largest sizes' ranges are not complete
  interior = (winner > 0) & (winner < len(runs) - 1)
  interior_sizes = len(np.unique(winner[interior]))
  if interior_sizes < 2: return fits
  log_params = np.log10(np.array([float(run['params']) for run in runs])[winner[interior]])
  log_compute = np.log10(compute_grid[interior])
  exponent, intercept = np.polyfit(log_params, log_compute, 1)
  fits['horizon'].append(dict(scale=float(10 ** (-intercept / exponent)), exponent=float(exponent),
                              r2=float(np.corrcoef(log_params, log_compute)[0, 1] ** 2), interior_sizes=interior_sizes))
  for run in runs:
    compute = (run['params'] / fits['horizon'][0]['scale']) ** exponent
    tokens = compute * PETAFLOP / run['params']
    fits['optimal'].append(dict(
        size=run['size'], params=run['params'], compute=float(compute), tokens=float(tokens),
        steps=float(tokens * run['step'][0] / run['tokens'][0]), trained_tokens=float(run['tokens'][-1]),
        loss=float(np.interp(np.log(compute), np.log(run['compute']), run['loss'], right=np.nan))))
  return fits


def fit_start(runs, start_tokens):
  """Every fit that ignores the evals before `start_tokens`."""
  fits = dict(per_model=[], joint=[], frontier=[], horizon=[], optimal=[])
  kept_runs = []
  for run in runs:
    kept = run['tokens'] >= start_tokens
    if kept.sum() < MIN_POINTS: continue
    kept_runs.append((run, kept))
    fits['per_model'].append(dict(start_tokens=start_tokens, size=run['size'], points=int(kept.sum()),
                                  **fit_power_law(run['tokens'][kept], run['loss'][kept])))
  if len(kept_runs) < 3: return fits
  tokens = np.concatenate([run['tokens'][kept] for run, kept in kept_runs])
  params = np.concatenate([np.full(kept.sum(), float(run['params'])) for run, kept in kept_runs])
  loss = np.concatenate([run['loss'][kept] for run, kept in kept_runs])
  joint = fit_joint_law(tokens, params, loss)
  fits['joint'].append(dict(start_tokens=start_tokens, sizes=[run['size'] for run, _ in kept_runs],
                            points=len(loss), **joint))
  if min(joint['alpha'], joint['beta']) < 1e-6: return fits  # no finite optimum
  derived = joint_frontier(joint)
  fits['frontier'].append(dict(start_tokens=start_tokens, **derived['frontier']))
  fits['horizon'].append(dict(start_tokens=start_tokens, **derived['horizon']))
  for run, _ in kept_runs:
    optimal_tokens = derived['tokens']['scale'] * run['params'] ** derived['tokens']['exponent']
    fits['optimal'].append(dict(
        start_tokens=start_tokens, size=run['size'], params=run['params'], tokens=float(optimal_tokens),
        steps=float(optimal_tokens * run['step'][0] / run['tokens'][0]),
        compute=float(optimal_tokens * run['params'] / PETAFLOP),
        trained_tokens=float(run['tokens'][-1])))
  return fits


def fit_all(runs):
  """Every fit, for every start (one process per start)."""
  with ProcessPoolExecutor() as pool:
    start_fits = list(pool.map(partial(fit_start, runs), START_TOKENS))
  empirical = fit_empirical_horizon(runs)
  return {name: sum((fits[name] for fits in start_fits), []) for name in start_fits[0]} | {
      f'empirical_{name}': rows for name, rows in empirical.items()}


def format_table(title, rows, columns):
  lines = [title, '  ' + '  '.join(f'{column:>12}' for column in columns)]
  for row in rows:
    cells = [f'{row[column]:>12.5g}' if isinstance(row[column], float) else f'{str(row[column]):>12}' for column in columns]
    lines.append('  ' + '  '.join(cells))
  return '\n'.join(lines)


def format_fits(runs, fits):
  run_rows = [dict(size=run['size'], seed=seed['seed'], params=run['params'], last_step=int(seed['step'][-1]),
                   evals=len(seed['step']), last_loss=float(seed['loss'][-1]), ms_per_step=seed['ms_per_step'],
                   train_seconds=seed['train_seconds'], gpu_util=seed['gpu_util'])
              for run in runs for seed in run['seeds']]
  return '\n\n'.join([
      format_table('Runs; every fit uses the mean loss over the seeds of a size (ms_per_step: median over the train steps; gpu_util: median % over the second half of training)', run_rows,
                   ['size', 'seed', 'params', 'last_step', 'evals', 'last_loss', 'ms_per_step', 'train_seconds', 'gpu_util']),
      format_table('Empirical frontier: the compute range (petaflops) where each size has the lowest loss', fits['empirical_ranges'],
                   ['size', 'params', 'compute_from', 'compute_to', 'steps_from', 'steps_to', 'trained_steps', 'cut_off']),
      format_table('Horizon (paper method): compute = (params / scale)^exponent, fit to the frontier of the interior sizes',
                   fits['empirical_horizon'], ['scale', 'exponent', 'r2', 'interior_sizes']),
      format_table('Optimal training length of the horizon (compute in petaflops; loss: of the run there)',
                   fits['empirical_optimal'], ['size', 'params', 'compute', 'tokens', 'steps', 'trained_tokens', 'loss']),
      '----- diagnostics: parametric fits (not used for the horizon) -----',
      format_table('Per model: loss = offset + scale * tokens^-exponent', fits['per_model'],
                   ['start_tokens', 'size', 'points', 'offset', 'scale', 'exponent', 'rms_log_residual']),
      format_table('Joint: loss = L0 + a * tokens^-alpha + b * params^-beta (errors in loss units)', fits['joint'],
                   ['start_tokens', 'points', 'L0', 'a', 'alpha', 'b', 'beta', 'r2', 'rms_error', 'max_error']),
      format_table('Frontier of the joint fit: loss = offset + scale * compute^-exponent (compute in petaflops)',
                   fits['frontier'], ['start_tokens', 'offset', 'scale', 'exponent']),
      format_table('Horizon of the joint fit (diagnostic): compute = (params / scale)^exponent', fits['horizon'],
                   ['start_tokens', 'scale', 'exponent']),
      format_table('Optimal training length of the joint fit (compute in petaflops)', fits['optimal'],
                   ['start_tokens', 'size', 'params', 'tokens', 'steps', 'compute', 'trained_tokens']),
  ])


def find_fit(fits, **key):
  """The fit whose entries match `key`, or None."""
  return next((fit for fit in fits if all(fit[name] == value for name, value in key.items())), None)


def describe_joint_fit(fits):
  """The joint fit from PLOT_START_TOKENS as text."""
  fit = find_fit(fits['joint'], start_tokens=PLOT_START_TOKENS)
  if fit is None: return 'joint fit'
  return (f"joint fit: L0 + a t^-alpha + b p^-beta\nL0={fit['L0']:.3f}, a={fit['a']:.4g}, alpha={fit['alpha']:.3f}, "
          f"b={fit['b']:.4g}, beta={fit['beta']:.3f}")


def plot_joint_fit(axis, run, fits, **style):
  """Draw the joint fit from PLOT_START_TOKENS for one run, against compute."""
  fit = find_fit(fits['joint'], start_tokens=PLOT_START_TOKENS)
  if fit is None: return
  shown = run['tokens'] >= PLOT_START_TOKENS
  theta = [np.log(fit['a']), fit['alpha'], np.log(fit['b']), fit['beta'], fit['L0']]
  axis.plot(run['compute'][shown], joint_law(theta, run['tokens'][shown], float(run['params'])), **style)


def plot_frontier(all_runs, all_fits, path):
  """Per metric: loss against compute with the empirical frontier, and the winning size's params against compute with the horizon fit."""
  figure, axes = plt.subplots(2, len(all_fits), figsize=(7.5 * len(all_fits), 11), squeeze=False)
  for (loss_axis, horizon_axis), (metric, fits) in zip(axes.T, all_fits.items()):
    runs = all_runs[metric]
    colors = plt.cm.plasma(np.linspace(0, 0.9, len(runs)))
    compute_grid, frontier_loss, winner = empirical_frontier(runs)
    for run, color in zip(runs, colors):
      shown = run['tokens'] >= PLOT_START_TOKENS
      loss_axis.plot(run['compute'][shown], run['loss'][shown], color=color, label=f"{SIZE}={run['size']}" + (f" ({len(run['seeds'])} seeds)" if len(run['seeds']) > 1 else ''))
    loss_axis.plot(compute_grid, frontier_loss, 'k:', lw=2, label='empirical frontier (lowest loss over the sizes)')
    params = np.array([float(run['params']) for run in runs])
    horizon_axis.scatter(compute_grid, params[winner], c=colors[winner], s=8)
    horizon_axis.plot([], [], 'o', color='gray', label='size with the lowest loss')
    if fits['empirical_horizon']:
      horizon, optimal = fits['empirical_horizon'][0], fits['empirical_optimal']
      loss_axis.scatter([row['compute'] for row in optimal], [row['loss'] for row in optimal], c=colors, edgecolors='k',
                        zorder=3, label='optimal training length of each size')
      horizon_axis.plot((params / horizon['scale']) ** horizon['exponent'], params, 'k--',
                        label=f"compute = (params / {horizon['scale']:.4g})^{horizon['exponent']:.3f}\n"
                              f"fit to the {horizon['interior_sizes']} interior sizes, R2={horizon['r2']:.3f}")
    loss_axis.set(xscale='log', xlabel='compute (petaflops)', ylabel=metric, title=f'{metric} from {PLOT_START_TOKENS:g} tokens')
    horizon_axis.set(xscale='log', yscale='log', xlabel='compute (petaflops)', ylabel='parameters',
                     title=f'{metric}: compute-optimal {SIZE}')
    for axis in (loss_axis, horizon_axis):
      axis.grid(alpha=0.3)
      axis.legend(fontsize=9)
  figure.tight_layout()
  figure.savefig(path, dpi=120)
  plt.close(figure)


def plot_sizes(all_runs, all_fits, path):
  """Each size's loss against compute from PLOT_START_TOKENS on with the joint fit: a row per metric, a column per size."""
  columns = max(len(runs) for runs in all_runs.values())
  figure, axes = plt.subplots(len(all_fits), columns, figsize=(4.5 * columns, 4 * len(all_fits)), squeeze=False)
  for row_axes, (metric, fits) in zip(axes, all_fits.items()):
    for axis, run in zip(row_axes, all_runs[metric]):
      shown = run['tokens'] >= PLOT_START_TOKENS
      axis.plot(run['compute'][shown], run['loss'][shown], 'k', lw=2.5, alpha=0.35, label=metric)
      plot_joint_fit(axis, run, fits, color='r', ls='--', lw=1.5, label='joint fit')
      axis.set(xscale='log', xlabel='compute (petaflops)', title=f"{SIZE}={run['size']}")
      axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
      axis.grid(alpha=0.3)
      axis.legend(fontsize=8)
  figure.suptitle('\n'.join([f'from {PLOT_START_TOKENS:g} tokens'] + [
      f'{metric} ' + describe_joint_fit(fits).replace('\n', ': ') for metric, fits in all_fits.items()]), fontsize=10)
  figure.tight_layout()
  figure.savefig(path, dpi=120)
  plt.close(figure)


if __name__ == '__main__':
  results_dir = sys.argv[1]
  if len(sys.argv) > 3 and sys.argv[2] == '--by': SIZE = sys.argv[3]
  all_runs, all_fits, summaries = {}, {}, []
  for metric in ['test_loss', 'ema_test_loss']:
    runs = load_runs(results_dir, metric)
    if not runs: continue
    all_runs[metric], all_fits[metric] = runs, fit_all(runs)
    summaries.append(f'===== {metric} =====\n\n' + format_fits(runs, all_fits[metric]))
  plot_frontier(all_runs, all_fits, f'{results_dir}/frontier.png')
  plot_sizes(all_runs, all_fits, f'{results_dir}/sizes.png')
  with open(f'{results_dir}/fits.json', 'w') as fits_file: json.dump(all_fits, fits_file, indent=1)
  with open(f'{results_dir}/fits.txt', 'w') as summary_file: summary_file.write('\n\n'.join(summaries) + '\n')
  print('\n\n'.join(summaries))

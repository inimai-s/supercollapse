import os
import time
import jax
import jax.numpy as jnp
import optax
import wandb
import data, utils
import transformer
import mlp
from flax import nnx
from tqdm.auto import tqdm
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from omegaconf.dictconfig import DictConfig
import pickle
import json
from math import prod
from functools import partial
from optax import scale_by_adam
from optax._src import base
from optax import tree_utils as otu
from utils import eval_step_fn

def scale_by_sqrt_adam_preconditioner(b2: float = 0.95, eps: float = 1e-8):
  def init_fn(_):
    return None
  def update_fn(updates, state, params=None):
    del params
    nu_hat = otu.tree_bias_correction(state.nu, b2, state.count)
    updates = jax.tree.map(
        lambda m, v: None if m is None else m / (jnp.sqrt(v) + eps) ** 0.5,
        updates,
        nu_hat,
        is_leaf=lambda x: x is None,
    )
    return updates, None
  return base.GradientTransformation(init_fn, update_fn)

@nnx.jit
def eval_features_and_logits(features, logits, prev_features, prev_logits):
  delta_features = features - prev_features
  delta_logits = logits - prev_logits
  return {'h': jnp.sqrt(jnp.mean(features**2)), 'dh': jnp.sqrt(jnp.mean(delta_features**2)),
          'f': jnp.sqrt(jnp.mean(logits**2)), 'df': jnp.sqrt(jnp.mean(delta_logits**2))}

def setup_precision(cfg: DictConfig):
  """Apply cfg.precision. Must run before anything is traced."""
  assert cfg.precision in ('tf32', 'bf16'), f'unknown precision: {cfg.precision}'
  # tf32 needs no setup: float32 matmuls already run in TensorFloat-32 by default
  # in JAX on NVIDIA GPUs (and in plain float32 on CPU).
  if cfg.precision == 'bf16':
    assert cfg.arch == 'transformer', 'precision=bf16 is only implemented for the transformer'
    cfg.model.dtype = 'bfloat16'

def train_and_evaluate(cfg: DictConfig):
  setup_precision(cfg)
  tokens_per_step = cfg.opt.B * cfg.model.L
  if cfg.opt.B_max is None:
    B_micro = cfg.opt.B
  else:
    B_micro = min(cfg.opt.B, cfg.opt.B_max)
    assert cfg.opt.B % B_micro == 0, \
        "`cfg.opt.B` must be an integer multiple of `cfg.opt.B_max`"
  accum_steps = cfg.opt.B // B_micro
  B_eval = B_micro; tokens_per_step_eval = B_eval * cfg.model.L
  patch_size = cfg.model.patch_size if cfg.arch == 'transformer' else 1
  data_seq_len = cfg.model.L * patch_size ** 2  # dataset tokens per sequence; each model token is one patch
  get_batch_train, total_train_tokens = data.make_loader(cfg.ds_path, data_seq_len, B_micro, 'train', cfg.seed if cfg.shuffle else None)
  try:
    get_batch_test, total_test_tokens = data.make_loader(cfg.ds_path, data_seq_len, B_eval, 'test', None)
  except:
    get_batch_test, total_test_tokens = data.make_loader(cfg.ds_path, data_seq_len, B_eval, 'val', None)
  if cfg.data_on_gpu:
    train_sequences = jax.device_put(data.load_sequences(cfg.ds_path, 'train', data_seq_len))
    shuffle_rng = jax.random.PRNGKey(cfg.seed) if cfg.shuffle else None
  print(f"Total train tokens: {total_train_tokens/1e9:.2f}B")
  print(f"Total test tokens: {total_test_tokens/1e9:.2f}B")

  if os.path.exists(f'{cfg.ds_path}/meta.pkl'):
    # find vocab size
    with open(f'{cfg.ds_path}/meta.pkl', 'rb') as f:
      meta = pickle.load(f)
      cfg.model.V = int(jnp.ceil(meta['vocab_size'] / 32)) * 32

  # model
  mesh = Mesh(mesh_utils.create_device_mesh((jax.device_count(),)), ('data',))
  # Create the base model and extract its shapes
  if cfg.arch == 'transformer':
    create_model_fn = transformer.create_sharded_model
  elif cfg.arch == 'mlp':
    create_model_fn = mlp.create_sharded_model
  else:
    raise ValueError(f'Unknown model type: {cfg.model.type}')
  base_model_cfg = cfg.model.copy(); base_model_cfg.D = cfg.model.base_D
  base_model = create_model_fn(base_model_cfg, mesh, cfg.seed)
  base_shapes = jax.tree.map(lambda x: jnp.array(x.shape), nnx.state(base_model))
  del base_model
  model = create_model_fn(cfg.model, mesh, cfg.seed)
  shapes = jax.tree.map(lambda x: jnp.array(x.shape), nnx.state(model))
  param_names = jax.tree_util.tree_map_with_path(lambda path, p: '.'.join(str(x) for x in path), nnx.state(model))
  # for ablating mup: match lrs to µP at match_mup_at_D (opt.mup should still be set to true)
  if cfg.model.match_mup_at_D is not None:
    ref_model_cfg = cfg.model.copy(); ref_model_cfg.D = cfg.model.match_mup_at_D
    ref_model = create_model_fn(ref_model_cfg, mesh, cfg.seed)
    # prentend shapes are what they would be at match_mup_at_D
    shapes = jax.tree.map(lambda x: jnp.array(x.shape), nnx.state(ref_model))
    del ref_model
  num_params = sum(prod(p.shape) for p in jax.tree_util.tree_leaves(nnx.state(model)))
  print(f'Number of parameters: {num_params:.2g}')

  # possibly auto-set training horizon (tokens T)
  assert cfg.T is not None or cfg.token_per_param is not None or (cfg.scale is not None and cfg.exponent is not None), \
      "Either T or token_per_param or scale and exponent must be provided."
  if cfg.token_per_param is not None:
    cfg.T = round(cfg.token_per_param * num_params)
    print(f"Setting T to {cfg.T:.2g} from {cfg.token_per_param} toks/param")
  elif cfg.scale is not None and cfg.exponent is not None:
    C = 1e15 * ((num_params / cfg.scale) ** cfg.exponent) # assume compute is measured in petaflops during the fit
    cfg.T = round(C / (6 * num_params))
    print(f"Setting T to {cfg.T} from scale and exponent")
  num_train_steps = cfg.T // tokens_per_step
  num_valid_steps = cfg.T_eval // tokens_per_step_eval
  print(f"Number of train steps: {num_train_steps}")
  print(f"Number of valid steps: {num_valid_steps}")
  
  data_sharding = NamedSharding(mesh, P('data'))
  with mesh: ds_valid = jnp.stack([jax.device_put(next(get_batch_test), data_sharding) for i in range(num_valid_steps)])

  def assign_lr(base_shape, shape, param_name):
      base_lr                   = cfg.opt.lr
      base_din, base_dout       = base_shape
      din, dout                 = shape
      din, dout                 = din / base_din, dout / base_dout
      if   'embed'   in param_name: 
        base_lr *= cfg.opt.embed_lr_mult
      elif 'readout' in param_name: 
        base_lr *= cfg.opt.readout_lr_mult
      elif cfg.arch == 'transformer' and cfg.model.residual_mult == 'depth_mup' and 'blocks' in param_name:
        base_lr *= (cfg.model.base_N / cfg.model.N) ** 0.5  # Depth-muP with Adam: the block weights' lr also scales as 1 / sqrt(N)
      if not cfg.opt.mup:
        return base_lr
      mult = 1 / din
      return base_lr * mult

  peak_lrs = jax.tree.map(assign_lr, base_shapes, shapes, param_names)

  # in principle, you should scale eps with 1/dout in µP,
  # but eps is small enough in our experiments so we don't do that.
  # if you keep scaling width, scaling eps may be necessary
  scale_by_optim = scale_by_adam(b1=cfg.opt.b1, b2=cfg.opt.b2, eps=cfg.opt.eps)
  scale_by_peak_lr = optax.GradientTransformation(
      init   = lambda _: None,
      update = lambda upd, state, _: (jax.tree.map(
          lambda g, lr: g * lr, upd, peak_lrs), state)
  )
  scale_by_sqrt_peak_lr = optax.GradientTransformation(
      init   = lambda _: None,
      update = lambda upd, state, _: (jax.tree.map(
          lambda g, lr: g * jnp.sqrt(lr), upd, peak_lrs), state)
  )
  scale_by_adam_and_peak_lr = optax.chain(scale_by_optim, scale_by_peak_lr)
  # Implements P^{-1/2} = diag(peak_lr / (sqrt(v^2) + eps))
  scale_by_sqrt_preconditioner = optax.chain(scale_by_sqrt_adam_preconditioner(b2=cfg.opt.b2, eps=cfg.opt.eps), scale_by_sqrt_peak_lr)

  def scale_by_sqrt_preconditioner_fn(x, opt_state):
     # return (px, new_opt_state). Only want the latter
     return scale_by_sqrt_preconditioner.update(x, opt_state, None)[0]

  schedule_fn = utils.get_scheduler(
      cfg.opt.schedule,
      cfg.opt.decay_frac,
      cfg.opt.warmup_tokens // tokens_per_step,
      num_train_steps
  )

  tx = optax.chain(
      scale_by_adam_and_peak_lr,
      optax.scale_by_schedule(schedule_fn),
      optax.scale(-1.0)
  )

  # the training state is plain pytrees, so that a train step is a single jax.jit call
  graphdef, params = nnx.split(model, nnx.Param)
  opt_state = tx.init(params)  # structure: ((optimizer, lr), lr_schedule, -1)

  del base_shapes, shapes

  get_in_out = partial(data.get_in_out, task='regression' if cfg.ds_path == 'fourier' else 'ntp', patch_size=patch_size)
  loss_fn = optax.l2_loss if cfg.ds_path == 'fourier' else optax.softmax_cross_entropy_with_integer_labels

  @nnx.jit
  def batch_loss_fn(model, batch):
    x, y, weights = get_in_out(batch)
    logits = model(x)
    losses = loss_fn(logits, y).mean()
    mean_loss = jnp.sum(losses * weights) / (weights.sum() + 1e-6)
    return mean_loss

  # Build preconditioned grad_fn
  def grad_fn(param, batch):
    model = nnx.merge(graphdef, param)
    return nnx.grad(batch_loss_fn)(model, batch)

  def loss_and_grad_fn(param, batch):
    model = nnx.merge(graphdef, param)
    return nnx.value_and_grad(batch_loss_fn)(model, batch)
  
  eval_step = nnx.jit(partial(eval_step_fn, sqrt_P_inv=scale_by_sqrt_preconditioner_fn, loss_and_grad_fn=loss_and_grad_fn))

  @jax.jit
  def test_loss_fn(param, dataset):
    """Mean loss over the validation batches, without the gradient statistics of eval_step."""
    return jax.lax.map(lambda batch: batch_loss_fn(nnx.merge(graphdef, param), batch), dataset).mean()

  def ema_update(ema_param, param, step):
    """Power-function EMA (Karras et al. 2024): the average of step t weights step s like (s / t)^ema_gamma."""
    beta = (1 - 1 / (step + 1)) ** (cfg.ema_gamma + 1)
    return jax.tree.map(lambda ema_leaf, leaf: ema_leaf + (1 - beta) * (leaf - ema_leaf), ema_param, param)

  use_ema = cfg.ema_gamma is not None

  @jax.jit
  def train_step(params, opt_state, ema_params, step, micro_batches):
    """One optimizer step on the mean gradient of the micro batches, followed by the EMA update."""
    if cfg.data_on_gpu:  # micro_batches is the whole training set; slice this step's batches out of it
      micro_batches = [data.device_batch(micro_batches, step * accum_steps + micro_step, B_micro, shuffle_rng)
                       for micro_step in range(accum_steps)]
    loss_sum, grads_sum = 0.0, None
    for batch in micro_batches:
      loss, grads = loss_and_grad_fn(params, batch)
      loss_sum += loss
      grads_sum = grads if grads_sum is None else jax.tree.map(jnp.add, grads_sum, grads)
    grads_mean = jax.tree.map(lambda g: g / accum_steps, grads_sum)
    updates, opt_state = tx.update(grads_mean, opt_state, params)
    params = optax.apply_updates(params, updates)
    if use_ema: ema_params = ema_update(ema_params, params, step)
    return params, opt_state, ema_params, {'train_loss': loss_sum / accum_steps}

  start_step, tau = 0, 0
  ema_params = params if use_ema else None
  if cfg.resume_path is not None:  # continue a finished run for more steps (same config, larger T)
    with open(cfg.resume_path, 'rb') as ckpt_file: ckpt = pickle.load(ckpt_file)
    params, opt_state, ema_params = jax.device_put((ckpt['params'], ckpt['opt_state'], ckpt['ema_params']))
    start_step, tau = ckpt['step'] + 1, ckpt['tau']
    print(f"Resuming from step {start_step} of {cfg.resume_path}")

  # start wandb and the local log
  config = utils.flatten_dict(cfg)
  config['num_params'] = num_params
  config = {k.split('/')[-1]: v for k, v in config.items()}
  if cfg.wandb_project is not None:
    wandb.init(project=cfg.wandb_project, config=config, mode=cfg.wandb_mode, tags=[cfg.wandb_tag])
  log_file = None
  start_time = time.perf_counter()
  if cfg.log_path is not None:
    os.makedirs(os.path.dirname(cfg.log_path) or '.', exist_ok=True)
    if cfg.resume_path is not None:  # append to the log of the run being continued, keeping its clock
      with open(cfg.log_path) as old_log: start_time -= json.loads(old_log.readlines()[-1])['time']
      log_file = open(cfg.log_path, 'a')
    else:
      log_file = open(cfg.log_path, 'w')
      log_file.write(json.dumps({'config': config}) + '\n')

  def log_metrics(metrics):
    """Log a row of metrics to wandb and to the local JSON-lines file."""
    if cfg.wandb_project is not None: wandb.log(metrics)
    if log_file is not None:
      row = {name: float(value) for name, value in metrics.items()}  # float() waits for the step to finish
      row['time'] = time.perf_counter() - start_time
      log_file.write(json.dumps(row) + '\n')
      log_file.flush()

  # training loop
  pending_train_metrics = None
  pending_eval_metrics = None
  prev_features = None
  prev_logits = None
  pbar = tqdm(range(start_step, num_train_steps))
  
  eval_steps = set(
      [int(i) for i in jnp.linspace(0, num_train_steps-1, cfg.num_evals//2)] + 
      [int(i) for i in jnp.geomspace(1, num_train_steps-1, cfg.num_evals//2)]
  )
  eval_steps.add(0)

  with mesh:
    for step in pbar:
      lr_t = cfg.opt.lr * schedule_fn(step)
      tokens_seen = step*tokens_per_step
      compute_spent = 6 * tokens_seen * num_params
      if pending_eval_metrics is not None:
        log_metrics(pending_eval_metrics)
        pending_eval_metrics = None

      # eval step at linearly spaced intervals
      if step in eval_steps or ((step+1) == num_train_steps):
        if cfg.eval_grad_stats:
          pending_eval_metrics = eval_step(params, ds_valid, opt_state[0])  # (optimizer, lr) state
        else:
          pending_eval_metrics = {'test_loss': test_loss_fn(params, ds_valid)}
        if use_ema:
          pending_eval_metrics['ema_test_loss'] = test_loss_fn(ema_params, ds_valid)
        nnx.update(model, params)
        features, logits = model.get_features_and_logits(get_in_out(ds_valid[0])[0])
        if prev_features is not None and prev_logits is not None:
          pending_feature_metrics = eval_features_and_logits(features, logits, prev_features, prev_logits)
        else:
          pending_feature_metrics = {'h': jnp.sqrt(jnp.mean(features**2)), 'f': jnp.sqrt(jnp.mean(logits**2))}
        pending_eval_metrics |= pending_feature_metrics
        prev_features = features
        prev_logits = logits
        pending_eval_metrics |= {'step': step, 'tokens': tokens_seen, 'compute': compute_spent, 'tau': tau, 'lr': lr_t}

      # training step
      if cfg.data_on_gpu:
        micro_batches = train_sequences
      else:
        micro_batches = [jax.device_put(next(get_batch_train), data_sharding)
                        for _ in range(accum_steps)]
      params, opt_state, ema_params, train_metrics = train_step(params, opt_state, ema_params, step, micro_batches)
      train_metrics |= {'step': step, 'tokens': tokens_seen,
                        'compute': compute_spent, 'tau': tau, 'lr': lr_t}
      tau += lr_t

      # async logging
      if pending_train_metrics is not None:
        pbar.set_postfix_str(f'L={pending_train_metrics["train_loss"]:.2f}')
        log_metrics(pending_train_metrics)
      pending_train_metrics = train_metrics

    log_metrics(pending_train_metrics)
    log_metrics(pending_eval_metrics)
    if cfg.ckpt_path is not None:  # the final state, so that the run can be continued with resume_path
      os.makedirs(os.path.dirname(cfg.ckpt_path) or '.', exist_ok=True)
      with open(cfg.ckpt_path, 'wb') as ckpt_file:
        pickle.dump(dict(params=jax.device_get(params), opt_state=jax.device_get(opt_state), ema_params=jax.device_get(ema_params),
                         step=num_train_steps - 1, tau=tau), ckpt_file)
    if cfg.wandb_project is not None: wandb.finish()
    if log_file is not None: log_file.close()
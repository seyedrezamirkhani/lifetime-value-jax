# Copyright 2019 The Lifetime Value Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Flax models and Optax training for the lifetime value notebooks."""

from functools import partial
import math
from time import perf_counter
from typing import NamedTuple

from flax import linen as nn
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .zero_inflated_lognormal import zero_inflated_lognormal_loss


def resolve_device(name):
  """Select a CPU or CUDA device and fail if the requested backend is absent."""
  platform, delimiter, index = name.partition(':')
  if platform not in {'cpu', 'cuda'} or (delimiter and not index.isdecimal()):
    raise ValueError(f'Expected cpu or cuda[:index], got {name!r}.')
  index = int(index or 0)
  try:
    devices = jax.devices(platform)
  except RuntimeError as error:
    raise RuntimeError(f'Cannot use {name}. Select the matching JAX kernel.') from error
  if index >= len(devices):
    raise RuntimeError(f'Cannot use {name}. JAX detected {len(devices)} {platform} devices.')
  return devices[index]


def _embedding_init(key, shape, dtype):
  return jax.random.uniform(key, shape, dtype, minval=-0.05, maxval=0.05)


class EmbeddingDNN(nn.Module):
  """Combine numeric features and categorical embeddings in a dense network."""

  vocab_sizes: tuple[int, ...]
  hidden_dims: tuple[int, ...]
  output_units: int
  numeric_first: bool = True
  pad_unknown: bool = False

  @nn.compact
  def __call__(self, numeric, categorical):
    embedded = []
    for index, size in enumerate(self.vocab_sizes):
      codes = categorical[:, index]
      values = nn.Embed(size + int(self.pad_unknown), int(size**0.25) + 1,
                        embedding_init=_embedding_init)(codes)
      if self.pad_unknown:
        values = jnp.where(codes[:, None] == size, 0.0, values)
      embedded.append(values)
    features = [numeric, *embedded] if self.numeric_first else [*embedded, numeric]
    hidden = jnp.concatenate(features, axis=-1)
    for width in self.hidden_dims:
      hidden = nn.relu(nn.Dense(width, kernel_init=nn.initializers.glorot_uniform())(hidden))
    return nn.Dense(self.output_units, kernel_init=nn.initializers.glorot_uniform())(hidden)


def linear_model(output_units):
  """Build the single-layer model used by the linear notebook option."""
  return nn.Dense(output_units, kernel_init=nn.initializers.glorot_uniform())


def objective(name):
  """Return an elementwise loss callable and the model output width."""
  if name == 'mse':
    return optax.squared_error, 1
  if name == 'bce':
    return optax.sigmoid_binary_cross_entropy, 1
  if name == 'ziln':
    return _ziln_objective, 3
  raise ValueError(f'Unknown loss: {name}')


def _ziln_objective(logits, labels):
  return zero_inflated_lognormal_loss(labels, logits)


class _NadamState(NamedTuple):
  count: jax.Array
  momentum_product: jax.Array
  first_moment: optax.Updates
  second_moment: optax.Updates


def scale_by_scheduled_nadam(b1=0.9, b2=0.999, eps=1e-7):
  """Return Nadam updates with the KDD reference's 0.96**step momentum schedule."""
  def init(params):
    return _NadamState(jnp.zeros((), dtype=jnp.int32), jnp.ones((), dtype=jnp.float32),
                       optax.tree.zeros_like(params), optax.tree.zeros_like(params))

  def update(grads, state, params=None):
    del params
    count = optax.safe_increment(state.count)
    decay = 0.96**count
    momentum = b1 * (1 - 0.5 * decay)
    next_momentum = b1 * (1 - 0.5 * decay * 0.96)
    product = state.momentum_product * momentum
    next_product = product * next_momentum
    first = optax.tree.update_moment(grads, state.first_moment, b1, 1)
    second = optax.tree.update_moment(grads, state.second_moment, b2, 2)
    corrected_second = optax.tree.bias_correction(second, b2, count)

    def rescale(gradient, first_moment, second_moment):
      nesterov = (next_momentum * first_moment / (1 - next_product)
                 + (1 - momentum) * gradient / (1 - product))
      return nesterov / (jnp.sqrt(second_moment) + eps)

    updates = jax.tree.map(rescale, grads, first, corrected_second)
    return updates, _NadamState(count, product, first, second)

  return optax.GradientTransformation(init, update)


def model_inputs(features, categorical_features, device):
  """Transfer a linear design matrix or DNN features to a JAX device."""
  if isinstance(features, dict):
    categorical = np.column_stack([features[key] for key in categorical_features])
    return jax.device_put(
        (np.asarray(features['numeric'], dtype=np.float32),
         categorical.astype(np.int32, copy=False)), device)
  return (jax.device_put(np.asarray(features, dtype=np.float32), device),)


def initialize(model, optimizer, features, seed):
  """Initialize the parameters on CPU so device comparisons share the same weights."""
  cpu = jax.devices('cpu')[0]
  device = features[0].device
  sample = jax.device_put(tuple(feature[:1] for feature in features), cpu)
  with jax.default_device(cpu):
    params = model.init(jax.random.key(seed), *sample)['params']
    state = TrainState.create(apply_fn=model.apply, params=params, tx=optimizer)
  return jax.device_put(state, device)


def _batches(order, batch_size, device):
  # Pad the final batch to the same shape and exclude padding from both losses.
  padded_size = math.ceil(order.size / batch_size) * batch_size
  valid = np.arange(padded_size) < order.size
  order = np.pad(order, (0, padded_size - order.size))
  return jax.device_put((order.reshape(-1, batch_size), valid.reshape(-1, batch_size)), device)


def _batch_loss(apply_fn, params, features, labels, indices, valid, loss_fn):
  logits = apply_fn({'params': params}, *(feature[indices] for feature in features))
  losses = loss_fn(logits, labels[indices]).reshape(-1)
  return jnp.where(valid, losses, 0.0).sum() / valid.sum()


@partial(jax.jit, static_argnames=('loss_fn',))
def _train_epoch(state, data, batches, learning_rate, loss_fn):
  features, labels = data

  def step(state, batch):
    indices, valid = batch

    def loss(params):
      return _batch_loss(state.apply_fn, params, features, labels, indices, valid, loss_fn)

    value, grads = jax.value_and_grad(loss)(state.params)
    updates, opt_state = state.tx.update(grads, state.opt_state, state.params)
    updates = jax.tree.map(lambda update: -learning_rate * update, updates)
    params = optax.apply_updates(state.params, updates)
    state = state.replace(step=state.step + 1, params=params, opt_state=opt_state)
    return state, value * valid.sum()

  state, losses = jax.lax.scan(step, state, batches)
  return state, losses.sum() / len(labels)


@partial(jax.jit, static_argnames=('apply_fn', 'loss_fn'))
def _evaluate(apply_fn, params, data, batches, loss_fn):
  features, labels = data

  def loss(batch):
    indices, valid = batch
    return _batch_loss(apply_fn, params, features, labels, indices, valid, loss_fn) * valid.sum()

  return jax.lax.map(loss, batches).sum() / len(labels)


def run_epoch(state, loss_fn, data, batch_size):
  """Evaluate example-weighted loss in input order."""
  labels = data[1]
  batches = _batches(np.arange(len(labels), dtype=np.int32), batch_size, labels.device)
  return float(_evaluate(state.apply_fn, state.params, data, batches, loss_fn))


def fit(state, loss_fn, train, validation, *, batch_size, epochs, seed, learning_rate,
        restore_best=False, early_stopping=True):
  """Fit with validation-loss scheduling and optional best-state restoration."""
  rng = np.random.default_rng(seed)
  train_rows = np.arange(len(train[1]), dtype=np.int32)
  val_labels = validation[1]
  val_batches = _batches(np.arange(len(val_labels), dtype=np.int32), batch_size, val_labels.device)
  history = {'loss': [], 'val_loss': []}
  best_val_loss = scheduler_best = float('inf')
  best_state = state
  bad_epochs = plateau_epochs = 0

  jax.block_until_ready((state, train, validation, val_batches))
  started = perf_counter()
  for epoch in range(1, epochs + 1):
    batches = _batches(rng.permutation(train_rows), batch_size, train[1].device)
    rate = jax.device_put(np.float32(learning_rate), train[1].device)
    state, train_loss = _train_epoch(state, train, batches, rate, loss_fn)
    val_loss = _evaluate(state.apply_fn, state.params, validation, val_batches, loss_fn)
    train_loss, val_loss = float(train_loss), float(val_loss)
    if epoch == 1:
      history['first_epoch_wall_seconds'] = perf_counter() - started
    if not math.isfinite(train_loss) or not math.isfinite(val_loss):
      raise FloatingPointError(f'Non-finite loss at epoch {epoch}')
    history['loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    print(f'Epoch {epoch:3d}/{epochs} - loss: {train_loss:.6f} - val_loss: {val_loss:.6f}')

    if val_loss < scheduler_best - 1e-4:
      scheduler_best = val_loss
      plateau_epochs = 0
    else:
      plateau_epochs += 1
      if plateau_epochs == 10:
        learning_rate = max(1e-6, learning_rate * 0.1)
        plateau_epochs = 0

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      bad_epochs = 0
      if restore_best:
        best_state = state
    else:
      bad_epochs += 1
      if early_stopping and bad_epochs >= 10:
        print(f'Early stopping at epoch {epoch}.')
        break

  if restore_best:
    state = best_state
  jax.block_until_ready(state)
  history['training_wall_seconds'] = perf_counter() - started
  return state, history


def predict(state, features, batch_size, transform=None):
  """Predict in input order and return a NumPy array."""
  @jax.jit
  def predict_batch(params, batch):
    logits = state.apply_fn({'params': params}, *batch)
    return logits if transform is None else transform(logits)

  return np.concatenate([
      np.asarray(predict_batch(state.params, tuple(feature[start:start + batch_size]
                                                  for feature in features)))
      for start in range(0, len(features[0]), batch_size)
  ])

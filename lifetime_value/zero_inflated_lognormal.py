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
# ============================================================================
# Lint as: python3
"""Zero-inflated lognormal loss and mean for lifetime value prediction."""
import math

import jax
import jax.numpy as jnp

__all__ = ['zero_inflated_lognormal_loss', 'zero_inflated_lognormal_pred']

# Preserve the likelihood floor from the TensorFlow 2.22 reference.
_MIN_SCALE = math.sqrt(1e-7)


def zero_inflated_lognormal_pred(logits):
  """Returns expected spend as a float32 tensor of shape (..., 1).

  The last axis of logits contains the positive-spend logit, lognormal
  location, and unconstrained scale. The mean uses the softplus scale.
  """
  logits = jnp.asarray(logits, dtype=jnp.float32)
  if logits.ndim == 0 or logits.shape[-1] != 3:
    raise ValueError(f'Expected logits of shape (..., 3). Got {logits.shape}.')
  positive_probs = jax.nn.sigmoid(logits[..., :1])
  loc = logits[..., 1:2]
  scale = jax.nn.softplus(logits[..., 2:])
  return positive_probs * jnp.exp(loc + 0.5 * jnp.square(scale))


def zero_inflated_lognormal_loss(labels, logits):
  """Returns the per-example float32 negative log likelihood.

  Labels have shape (..., 1) and logits have shape (..., 3) with matching
  leading dimensions. The lognormal term applies only to positive labels.
  """
  labels = jnp.asarray(labels, dtype=jnp.float32)
  logits = jnp.asarray(logits, dtype=jnp.float32)
  if (labels.ndim == 0 or labels.ndim != logits.ndim
      or labels.shape[-1] != 1 or logits.shape[-1] != 3
      or labels.shape[:-1] != logits.shape[:-1]):
    raise ValueError(
        'Expected labels of shape (..., 1) and logits of shape (..., 3) '
        f'with matching leading dimensions. Got {labels.shape} and {logits.shape}.')

  positive = labels > 0
  positive_logits = logits[..., :1]
  classification_loss = jax.nn.softplus(
      jnp.where(positive, -positive_logits, positive_logits))

  # Mask unused regression inputs before evaluating the likelihood or its gradient.
  loc = jnp.where(positive, logits[..., 1:2], 0.0)
  raw_scale = jnp.where(positive, logits[..., 2:], 0.0)
  scale = jnp.maximum(jax.nn.softplus(raw_scale), _MIN_SCALE)
  log_labels = jnp.log(jnp.where(positive, labels, 1.0))
  standardized = (log_labels - loc) / scale
  regression_loss = (0.5 * jnp.square(standardized) + jnp.log(scale)
                     + 0.5 * math.log(2.0 * math.pi) + log_labels)
  loss = classification_loss + jnp.where(positive, regression_loss, 0.0)
  return jnp.squeeze(loss, axis=-1)

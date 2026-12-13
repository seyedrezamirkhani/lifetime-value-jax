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

from keras import backend
from keras import ops

__all__ = ['zero_inflated_lognormal_loss', 'zero_inflated_lognormal_pred']


def zero_inflated_lognormal_pred(logits):
  """Returns expected spend as a float32 tensor of shape (..., 1).

  The last axis of logits contains the positive-spend logit, lognormal
  location, and unconstrained scale. The mean uses the softplus scale.
  """
  logits = ops.convert_to_tensor(logits, dtype='float32')
  positive_probs = ops.sigmoid(logits[..., :1])
  loc = logits[..., 1:2]
  scale = ops.softplus(logits[..., 2:])
  return positive_probs * ops.exp(loc + 0.5 * ops.square(scale))


def zero_inflated_lognormal_loss(labels, logits):
  """Returns the per-example negative log likelihood for Keras model.compile.

  Labels have shape (..., 1) and logits have shape (..., 3) with matching
  leading dimensions. The lognormal term applies only to positive labels.
  """
  labels = ops.convert_to_tensor(labels, dtype='float32')
  logits = ops.convert_to_tensor(logits, dtype='float32')
  if (not labels.shape or len(labels.shape) != len(logits.shape)
      or labels.shape[-1] != 1 or logits.shape[-1] != 3
      or any(a is not None and b is not None and a != b
             for a, b in zip(labels.shape[:-1], logits.shape[:-1]))):
    raise ValueError(
        'Expected labels of shape (..., 1) and logits of shape (..., 3) '
        f'with matching leading dimensions. Got {labels.shape} and {logits.shape}.')

  positive = labels > 0
  positive_logits = logits[..., :1]
  classification_loss = ops.softplus(
      ops.where(positive, -positive_logits, positive_logits))

  loc = logits[..., 1:2]
  # Keep the reference scale floor in the likelihood for numerical stability.
  scale = ops.maximum(ops.softplus(logits[..., 2:]), math.sqrt(backend.epsilon()))
  log_labels = ops.log(ops.where(positive, labels, 1.0))
  standardized = (log_labels - loc) / scale
  regression_loss = (0.5 * ops.square(standardized) + ops.log(scale)
                     + 0.5 * math.log(2.0 * math.pi) + log_labels)
  loss = classification_loss + ops.where(positive, regression_loss, 0.0)
  return ops.squeeze(loss, axis=-1)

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
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from lifetime_value.zero_inflated_lognormal import zero_inflated_lognormal_loss
from lifetime_value.zero_inflated_lognormal import zero_inflated_lognormal_pred


# Evaluated with TensorFlow 2.22.0 at reference commit 5464946, on CPU.
# Raw scales -8.5 and -8.0 straddle the default likelihood scale floor.
REFERENCE_LABELS = np.array([[0.], [1.5], [0.], [1.], [1.], [2.], [0.]],
                            dtype='float32')
REFERENCE_LOGITS = np.array([
    [.1, .2, .3], [.4, .5, .6], [30., 80., -100.], [-2., .0005, -8.5],
    [3., -.0005, -8.], [-5., .2, -25.], [-80., 0., -25.],
], dtype='float32')
REFERENCE_LOSS = np.array([
    0.7443966865539551, 1.8783726692199707, 30., -3.76318097114563,
    -5.921505451202393, 1215969.25, 1.8048513285848406e-35,
], dtype='float32')
REFERENCE_PRED = np.array([
    [0.923637866973877], [1.6907553672790527], [5.540622484676759e34],
    [0.11926254630088806], [0.95209801197052], [0.008174666203558445],
    [1.8048513285848406e-35],
], dtype='float32')


class ZeroInflatedLognormalTest(unittest.TestCase):

  def test_loss_matches_tensorflow(self):
    loss = jax.jit(zero_inflated_lognormal_loss)(REFERENCE_LABELS, REFERENCE_LOGITS)
    self.assertEqual(loss.dtype, jnp.float32)
    np.testing.assert_allclose(loss, REFERENCE_LOSS, rtol=1e-6, atol=0)

  def test_prediction_matches_tensorflow(self):
    pred = jax.jit(zero_inflated_lognormal_pred)(REFERENCE_LOGITS)
    self.assertEqual(pred.dtype, jnp.float32)
    np.testing.assert_allclose(pred, REFERENCE_PRED, rtol=1e-6, atol=0)

  def test_scale_floor_applies_only_to_loss(self):
    labels = jnp.array([[1.]])
    logits = jnp.array([[0., 0., -25.]])
    loss = zero_inflated_lognormal_loss(labels, logits)
    np.testing.assert_allclose(loss, [-6.446962], rtol=1e-6)
    loss_grad = jax.grad(lambda x: zero_inflated_lognormal_loss(labels, x).sum())(logits)
    pred_grad = jax.grad(lambda x: zero_inflated_lognormal_pred(x).sum())(logits)
    self.assertEqual(loss_grad[0, 2].item(), 0.0)
    self.assertGreater(pred_grad[0, 2].item(), 0.0)

  def test_reference_cases_have_finite_gradients(self):
    logits = jnp.asarray(REFERENCE_LOGITS)
    loss_grad = jax.jit(jax.grad(
        lambda x: zero_inflated_lognormal_loss(REFERENCE_LABELS, x).mean()))(logits)
    pred_grad = jax.jit(jax.grad(lambda x: zero_inflated_lognormal_pred(x).sum()))(logits)
    self.assertEqual(loss_grad.device, logits.device)
    self.assertEqual(pred_grad.device, logits.device)
    self.assertTrue(np.isfinite(loss_grad).all())
    self.assertTrue(np.isfinite(pred_grad).all())

  def test_gradient_masks_zero_spend_regression(self):
    labels = jnp.array([[[0.], [1.5]]])
    logits = jnp.array([[[0., 1e20, -25.], [0., .5, .6]]])
    loss = zero_inflated_lognormal_loss(labels, logits)
    self.assertEqual(loss.shape, (1, 2))
    grad = jax.grad(lambda x: zero_inflated_lognormal_loss(labels, x).mean())(logits)
    self.assertTrue(np.isfinite(grad).all())
    np.testing.assert_array_equal(grad[0, 0], [.25, 0., 0.])

  def test_loss_rejects_incompatible_shapes(self):
    with self.assertRaises(ValueError):
      zero_inflated_lognormal_loss(REFERENCE_LABELS[:1], REFERENCE_LOGITS)


if __name__ == '__main__':
  unittest.main()

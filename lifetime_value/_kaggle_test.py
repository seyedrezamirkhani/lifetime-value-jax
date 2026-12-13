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

import unittest

import numpy as np
import pandas as pd

from lifetime_value._kaggle import fit_feature_encoder


class KaggleEncodingTest(unittest.TestCase):

  def test_unseen_categories_use_training_vocabulary(self):
    train = pd.DataFrame({
        'category': pd.Categorical(['a', 'b'], categories=['a', 'b', 'c']),
        'numeric': [1., 2.],
    })
    held_out = pd.DataFrame({'category': ['b', 'c', None], 'numeric': [3., 4., 5.]})
    encode, sizes = fit_feature_encoder(train, 'dnn', ['category'], ['numeric'])
    self.assertEqual(sizes, [2])
    np.testing.assert_array_equal(encode(held_out)['category'], [1, 2, 2])

    encode, sizes = fit_feature_encoder(train, 'linear', ['category'], ['numeric'])
    self.assertEqual(sizes, [2])
    np.testing.assert_array_equal(encode(train), [[1., 0.], [2., 1.]])
    np.testing.assert_array_equal(encode(held_out), [[3., 1.], [4., 0.], [5., 0.]])

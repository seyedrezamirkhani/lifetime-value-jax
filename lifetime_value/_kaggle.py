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
"""Training-only feature encoding for the held-out Kaggle notebooks."""

import pandas as pd


def fit_feature_encoder(train, model, categorical_features, numeric_features):
  """Return a feature transform and vocabulary sizes learned from training rows."""
  vocab = {
      key: train[key].astype('category').cat.remove_unused_categories().dtype
      for key in categorical_features
  }
  vocab_sizes = [len(dtype.categories) for dtype in vocab.values()]

  def encode(frame):
    categories = pd.DataFrame({
        key: pd.Categorical.from_codes(dtype.categories.get_indexer(frame[key]), dtype=dtype)
        for key, dtype in vocab.items()
    }, index=frame.index)
    if model == 'linear':
      # Unknown categories have no active dummy column; numeric inputs stay first.
      features = pd.concat([categories, frame[numeric_features]], axis=1)
      return pd.get_dummies(features, drop_first=True).to_numpy(dtype='float32')

    features = {'numeric': frame[numeric_features].to_numpy(dtype='float32')}
    for key, size in zip(categorical_features, vocab_sizes):
      # Embeddings use their final, zero-valued padding row for unseen categories.
      codes = categories[key].cat.codes
      features[key] = codes.where(codes >= 0, size).to_numpy(dtype='int32')
    return features

  return encode, vocab_sizes

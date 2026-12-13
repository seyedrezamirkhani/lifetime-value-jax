# Customer Lifetime Value with Keras 3

This is a standalone Keras 3 port of [Google's Customer Lifetime Value project](https://github.com/google/lifetime_value). The first milestone covers the zero-inflated lognormal (ZILN) loss, its expected-spend prediction, and the Kaggle regression notebook on the PyTorch backend.

The ZILN model combines a point mass at zero with a lognormal distribution for positive spend. Its three outputs are the positive-spend logit, the lognormal location, and the unconstrained scale. The loss and expected-spend prediction use `keras.ops`.

Wang, Xiaojing, Liu, Tianqi, and Miao, Jingang (2019). [A Deep Probabilistic Model for Customer Lifetime Value Prediction](https://arxiv.org/abs/1912.07753).

## Installation

From the repository root, create a fresh Python 3.12 environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export KERAS_BACKEND=torch
```

On Linux, to use the CPU-only PyTorch wheel, run `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu` before installing `requirements.txt`. For Conda, run `conda env create -f environment.yml` and `conda activate lifetime-value-keras`.

Set `KERAS_BACKEND` before importing Keras or `lifetime_value`. Compile a model with `loss=ltv.zero_inflated_lognormal_loss` and pass labels shaped `(batch_size, 1)`. Convert the three model outputs to expected spend with `keras.ops.convert_to_numpy(ltv.zero_inflated_lognormal_pred(logits))`.

Run the unit tests from the repository root. The ZILN tests use fixed TensorFlow 2.22.0 outputs from reference commit `5464946`.

```bash
KERAS_BACKEND=torch python -m unittest discover -s lifetime_value -p '*_test.py' -v
```

## Kaggle regression

The [regression notebook](./notebooks/kaggle_acquire_valued_shoppers_challenge/regression.ipynb) uses the [Kaggle Acquire Valued Shoppers Challenge](https://www.kaggle.com/c/acquire-valued-shoppers-challenge/data). It defaults to company `103600030`, a DNN with ZILN loss, and the reference 80/20 split with `random_state=123`.

Work from the notebook directory. To reuse the prepared company dataset, copy `customer_level_data_company_103600030.csv` from the reference notebook's `tmp/acquire-valued-shoppers-challenge/` to the same relative location here. You can also set `DATA_FOLDER` in the notebook to point to an existing cache. The notebook uses the company cache when available. To download the raw transactions, configure the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) and accept the competition rules.

With the environment activated, run the notebook and save an executed copy.

```bash
cd notebooks/kaggle_acquire_valued_shoppers_challenge
KERAS_BACKEND=torch jupyter nbconvert --to notebook --execute regression.ipynb \
  --output-dir=tmp/executed --ExecutePreprocessor.timeout=1800
```

The notebook writes its metrics to `tmp/executed/metrics/regression/103600030/dnn_regression_ziln.csv`. The other notebooks in this repository still follow their inherited TensorFlow workflows.

## Authors

The original package was created by Xiaojing Wang, Tianqi Liu, and Jingang Miao.

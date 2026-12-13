# Customer Lifetime Value with Keras 3

This is a standalone Keras 3 port of [Google's Customer Lifetime Value project](https://github.com/google/lifetime_value). The Kaggle notebooks run in the PyTorch environment, and the Kaggle regression notebook also runs on JAX from the same source. KDD regression is verified on PyTorch with both MSE and ZILN.

The ZILN model combines a point mass at zero with a lognormal distribution for positive spend. Its three outputs are the positive-spend logit, the lognormal location, and the unconstrained scale. The loss and expected-spend prediction use `keras.ops`.

Wang, Xiaojing, Liu, Tianqi, and Miao, Jingang (2019). [A Deep Probabilistic Model for Customer Lifetime Value Prediction](https://arxiv.org/abs/1912.07753).

## Installation

From the repository root, create a Python 3.12 environment for PyTorch.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export KERAS_BACKEND=torch
```

On Linux, to use the CPU-only PyTorch wheel, run `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu` before installing `requirements.txt`. For Conda, run `conda env create -f environment.yml` and `conda activate lifetime-value-keras`.

For a separate JAX CPU environment, run these commands from the repository root.

```bash
python3.12 -m venv .venv-jax
.venv-jax/bin/python -m pip install -r requirements-jax.txt
```

Set `KERAS_BACKEND` before importing Keras or `lifetime_value`. Compile a model with `loss=ltv.zero_inflated_lognormal_loss` and pass labels shaped `(batch_size, 1)`. Convert the three model outputs to expected spend with `keras.ops.convert_to_numpy(ltv.zero_inflated_lognormal_pred(logits))`.

Run the unit tests from the repository root. The ZILN tests use fixed TensorFlow 2.22.0 outputs from reference commit `5464946`.

```bash
KERAS_BACKEND=torch .venv/bin/python -m unittest discover -s lifetime_value -p '*_test.py' -v
KERAS_BACKEND=jax .venv-jax/bin/python -m unittest discover -s lifetime_value -p '*_test.py' -v
```

## Notebook runs

Run each notebook from its own directory. For the Kaggle models, place the cached `customer_level_data_company_103600030.csv` and `customer_level_data_company_104900040.csv` in `tmp/acquire-valued-shoppers-challenge/`, or point `KAGGLE_DATA_DIR` to the prepared cache. The [Kaggle preprocessing notebook](./notebooks/kaggle_acquire_valued_shoppers_challenge/preprocess_data.ipynb) accepts the 20 cached `transactions_company_*.csv` files in the same input location. To download the raw transactions, configure the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) and accept the competition rules.

For KDD, place `cup98LRN.txt`, `cup98VAL.txt`, and `valtargt.txt` in `notebooks/kdd_cup_98/tmp/kdd_cup_98/`.

From either dataset's notebook directory, set `KERAS_BACKEND` and use the corresponding environment. For example, these commands run the Kaggle regression notebook on both backends and save separate results.

```bash
KERAS_BACKEND=torch ../../.venv/bin/python -m nbconvert --to notebook \
  --execute regression.ipynb --output-dir=tmp/executed/torch --ExecutePreprocessor.timeout=3600
KERAS_BACKEND=jax ../../.venv-jax/bin/python -m nbconvert --to notebook \
  --execute regression.ipynb --output-dir=tmp/executed/jax --ExecutePreprocessor.timeout=3600
```

The model notebooks save metrics under `tmp/executed/<backend>/metrics/`. To reproduce the two Kaggle data runs, set `KAGGLE_PREPROCESS_OUTPUT_DIR=./tmp/executed/torch/prepared` for `preprocess_data.ipynb`, then set `KAGGLE_DATA_DIR=./tmp/executed/torch/prepared` for `post_processing.ipynb`. Both data notebooks use pandas. The export writes to the `postgres-clv/` subdirectory of its input folder.

## Verified results

All six tests passed on Keras 3.16.0 with PyTorch 2.10.0 CPU and with JAX 0.12.1 CPU in separate Python 3.12 environments. Across seven fixed cases with zero and positive labels and small scales, the maximum relative difference from TensorFlow 2.22.0 was `2.06e-7` for ZILN loss and `7.05e-8` for expected spend on each backend.

The Kaggle splits use `random_state=123`. The held-out notebooks reserve 20% of the full sample for test and 20% of the remainder for validation. Those notebooks report metrics on test. The other model notebooks report metrics on validation. KDD uses the official learning split for training and the official validation split for both checkpoint selection and scoring. The KDD rows report three-seed means from the restored checkpoints.

| Notebook | Environment | Train / validation / test | Result | TensorFlow 2.22.0 reference |
| --- | --- | --- | --- | --- |
| [Kaggle preprocessing](./notebooks/kaggle_acquire_valued_shoppers_challenge/preprocess_data.ipynb) | PyTorch, pandas only | 20 cached transaction files | 20 customer CSVs, 5,041,007 rows | All 20 CSVs byte-identical |
| [Kaggle post-processing](./notebooks/kaggle_acquire_valued_shoppers_challenge/post_processing.ipynb) | PyTorch, pandas only | 20 prepared customer CSVs | 20 export CSVs, 5,041,007 rows | All 20 CSVs byte-identical |
| [Kaggle classification](./notebooks/kaggle_acquire_valued_shoppers_challenge/classification.ipynb) | PyTorch | 199,428 / 49,857 / — | ROC AUC 0.66047, average precision 0.90757 | 0.66167, 0.90795 |
| [Kaggle classification with test data](./notebooks/kaggle_acquire_valued_shoppers_challenge/classification_with_test_data.ipynb) | PyTorch | 159,542 / 39,886 / 49,857 | ROC AUC 0.66014, average precision 0.90737 | 0.65990, 0.90757 |
| [Kaggle regression](./notebooks/kaggle_acquire_valued_shoppers_challenge/regression.ipynb) | PyTorch | 180,145 / 45,037 / — | Normalized Gini 0.45884, decile MAPE 5.28% | 0.46169, 5.70% |
| [Kaggle regression with test data](./notebooks/kaggle_acquire_valued_shoppers_challenge/regression_with_test_data.ipynb) | PyTorch | 144,116 / 36,029 / 45,037 | Normalized Gini 0.45605, decile MAPE 5.03% | 0.45752, 5.73% |
| [KDD regression with MSE](#kdd-restored-checkpoint-comparison) | PyTorch | 95,412 / 96,367 / — | Prediction MSE 22.16012, normalized Gini 0.17463, decile MAPE 8.08% | 22.22711, 0.19158, 10.46% |
| [KDD regression with ZILN](#kdd-restored-checkpoint-comparison) | PyTorch | 95,412 / 96,367 / — | Prediction MSE 22.29526, normalized Gini 0.13969, decile MAPE 5.85% | 22.27215, 0.17145, 7.73% |
| [Kaggle regression](./notebooks/kaggle_acquire_valued_shoppers_challenge/regression.ipynb) | JAX | 180,145 / 45,037 / — | Normalized Gini 0.45575, decile MAPE 4.97% | 0.46169, 5.70% |

On Kaggle regression, validation ZILN loss finished at 4.1715 after 97 epochs on PyTorch and 4.1733 after 47 epochs on JAX. The saved TensorFlow run finished at 4.1708 after 187 epochs. Mean predicted spend was 41.32 on PyTorch, 40.86 on JAX, and 41.50 on TensorFlow. The PyTorch and JAX runs used training seed 123. The saved TensorFlow Kaggle regression run used unseeded training.

## KDD restored-checkpoint comparison

The KDD notebook ran with MSE and ZILN on the PyTorch CPU backend for seeds 123, 124, and 125. The six trials reuse the cached official split of 95,412 training and 96,367 validation donors. They match the TensorFlow comparison's preprocessing, embedding and dense architecture, Nadam at 0.001, batch size 2,048, 200-epoch cap, and validation-loss learning-rate callback. Early stopping uses `patience=10` and `restore_best_weights=True`. [KDD regression notebook](./notebooks/kdd_cup_98/regression.ipynb)

The notebook records training and validation loss at the best and final epochs. It evaluates the restored model on both splits and checks that the restored validation loss matches the best epoch. Prediction MSE is computed from the donations predicted by each restored model, including the ZILN expected donations.

From the repository root, run the six trials with the CPU-only PyTorch installation described above.

```bash
cd notebooks/kdd_cup_98
run_root=$(mktemp -d tmp/checkpoint-comparison.XXXXXX)
for objective in mse ziln; do
  for seed in 123 124 125; do
    run_dir="$run_root/$objective/seed-$seed"
    mkdir -p "$run_dir"
    KERAS_BACKEND=torch LTV_KDD_LOSS="$objective" LTV_KDD_SEED="$seed" \
      LTV_KDD_OUTPUT_DIR="$run_dir" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      OPENBLAS_NUM_THREADS=2 ../../.venv/bin/python -m nbconvert --to notebook \
      --execute regression.ipynb --output-dir="$run_dir" --ExecutePreprocessor.timeout=3600
  done
done
```

All six restored validation losses matched the best epoch exactly. The table shows the mean and sample standard deviation across the three seeds for each objective. The reference is the six-run TensorFlow 2.22.0 checkpoint comparison.

| Training objective | Backend | Restored validation loss | Prediction MSE | Normalized Gini | Decile MAPE | Mean predicted donation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MSE | PyTorch | 22.16012 ± 0.00655 | 22.16012 ± 0.00655 | 0.17463 ± 0.00348 | 8.08% ± 2.09 pp | 0.77370 ± 0.01891 |
| MSE | TensorFlow | 22.22711 ± 0.00312 | 22.22711 ± 0.00312 | 0.19158 ± 0.00164 | 10.46% ± 0.89 pp | 0.84670 ± 0.00399 |
| ZILN | PyTorch | 0.35117 ± 0.00029 | 22.29526 ± 0.04397 | 0.13969 ± 0.06272 | 5.85% ± 2.28 pp | 0.76813 ± 0.02128 |
| ZILN | TensorFlow | 0.34983 ± 0.00035 | 22.27215 ± 0.05100 | 0.17145 ± 0.02802 | 7.73% ± 3.61 pp | 0.74180 ± 0.03922 |

With MSE, PyTorch averaged 8.08% decile MAPE versus 10.46% for TensorFlow. PyTorch's normalized Gini was lower on all three seeds.

With ZILN, PyTorch seed 124 had 3.23% decile MAPE and a normalized Gini of 0.069, below the calibration-spend baseline of 0.129. Decile MAPE measures how closely predicted and observed donations agree on average within each decile. Normalized Gini measures how well the model ranks donors by spend.

The historical single-seed PyTorch MSE run reported 36.30% decile MAPE at the final epoch.

The executed notebooks and individual metrics CSVs are under `notebooks/kdd_cup_98/tmp/checkpoint-comparison/`. That directory also contains `runs.csv` with the full PyTorch results, `comparison.csv` with the paired TensorFlow results and differences, and `summary.csv` with group statistics.

## GPU verification on the RTX A5000

**Use CPU by default for the workloads tested on this machine.** It was faster for both Kaggle runs, and the A5000 saved about two seconds of KDD training in the seed 123 run. The instructions below reproduce the verified GPU setup.

Use separate Python 3.12 environments for the GPU wheels. The commands below pin Keras 3.16.0 through the shared `constraints.txt` and use the existing NVIDIA driver with CUDA libraries supplied by the wheels. Run one GPU environment at a time. [PyTorch wheel index instructions](https://pytorch.org/get-started/previous-versions/) · [JAX CUDA pip installation](https://docs.jax.dev/en/latest/installation.html)

```bash
python3.12 -m venv .venv-torch-gpu
.venv-torch-gpu/bin/python -m pip install 'torch==2.10.0+cu128' \
  --index-url https://download.pytorch.org/whl/cu128
.venv-torch-gpu/bin/python -m pip install -r requirements.txt
.venv-torch-gpu/bin/python -m pip check

python3.12 -m venv .venv-jax-gpu
.venv-jax-gpu/bin/python -m pip install -r requirements-jax.txt 'jax[cuda12]==0.12.1'
.venv-jax-gpu/bin/python -m pip check
```

Run the test suites from the repository root, with the backend selected before Keras imports. `JAX_PLATFORMS=cuda` makes the JAX run require CUDA. The commands clear `LD_LIBRARY_PATH` for the GPU processes so they use the wheel-provided CUDA libraries. [JAX CUDA library selection](https://docs.jax.dev/en/latest/installation.html)

```bash
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=torch \
  .venv-torch-gpu/bin/python -m unittest discover -s lifetime_value -p '*_test.py' -v
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=jax JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  .venv-jax-gpu/bin/python -m unittest discover -s lifetime_value -p '*_test.py' -v
```

Run the Kaggle regression notebook on each GPU backend with its existing seed 123, split, and batch size of 1,024. From the Kaggle notebook directory, use separate output directories for the executed notebook and metrics.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

run_dir=tmp/executed/torch-gpu
mkdir -p "$run_dir"
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=torch \
  LTV_KAGGLE_OUTPUT_DIR="$run_dir/metrics/regression" \
  /usr/bin/time -f '%e' -o "$run_dir/elapsed-seconds.txt" \
  ../../.venv-torch-gpu/bin/python -m nbconvert --to notebook --execute regression.ipynb \
  --output-dir="$run_dir" --ExecutePreprocessor.timeout=3600

run_dir=tmp/executed/jax-gpu
mkdir -p "$run_dir"
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=jax JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_LOG_COMPILES=1 JAX_ENABLE_COMPILATION_CACHE=false \
  LTV_KAGGLE_OUTPUT_DIR="$run_dir/metrics/regression" \
  /usr/bin/time -f '%e' -o "$run_dir/elapsed-seconds.txt" \
  ../../.venv-jax-gpu/bin/python -m nbconvert --to notebook --execute regression.ipynb \
  --output-dir="$run_dir" --ExecutePreprocessor.timeout=3600
```

From the KDD notebook directory, run the matching PyTorch MSE checkpoint trial with seed 123 and batch size 2,048. The notebook restores the best weights before evaluation and checks the restored validation loss.

```bash
run_dir=tmp/executed/torch-gpu/mse/seed-123
mkdir -p "$run_dir"
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=torch \
  LTV_KDD_LOSS=mse LTV_KDD_SEED=123 LTV_KDD_OUTPUT_DIR="$run_dir" \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  /usr/bin/time -f '%e' -o "$run_dir/elapsed-seconds.txt" \
  ../../.venv-torch-gpu/bin/python -m nbconvert --to notebook --execute regression.ipynb \
  --output-dir="$run_dir" --ExecutePreprocessor.timeout=3600
```

### Verified workloads and timing method

Both GPU environments passed `pip check` and all six unit tests with Keras 3.16.0 and Python 3.12.3. A Keras dense model completed a training step and forward pass with its weights and outputs on `cuda:0`, the RTX A5000 running NVIDIA driver `580.178.04`. PyTorch reported CUDA 12.8, and JAX used the 0.12.1 CUDA plugin with the 12.9.79 CUDA runtime wheel.

GPU coverage comprises Kaggle ZILN regression on PyTorch and JAX, and KDD MSE regression with restored weights on PyTorch for seed 123. Fresh timings from the original CPU environments reproduced the saved CPU metrics. Training time is the `model.fit` cell wall time, including validation, callbacks, and first-use compilation. Total notebook time is the `nbconvert` command's wall time, including kernel startup, data preparation, training, scoring, and saving the executed notebook. [Kaggle regression](./notebooks/kaggle_acquire_valued_shoppers_challenge/regression.ipynb) · [KDD regression](./notebooks/kdd_cup_98/regression.ipynb)

| Workload | Epochs on each device | Training seconds, CPU / GPU | Total notebook seconds, CPU / GPU |
| --- | ---: | ---: | ---: |
| Kaggle ZILN, PyTorch | 97 | 136.97 / 197.41 | 145.16 / 206.21 |
| Kaggle ZILN, JAX | 47 | 16.73 / 24.51 | 27.06 / 34.74 |
| KDD MSE, PyTorch, seed 123 | 18 | 47.64 / 45.62 | 68.47 / 66.85 |

PyTorch used Keras's eager execution. For JAX Kaggle, the first XLA training-step compilation took 0.28 s on CPU and 1.99 s on GPU. Logged compilation for all training and validation step variants within `fit` totaled 0.73 s on CPU and 6.04 s on GPU, accounting for 5.31 s of the 7.78 s GPU training gap. After subtracting the logged compilation times, CPU training was still faster at 15.99 s versus 18.46 s on GPU. [JAX compilation logging](https://docs.jax.dev/en/latest/config_options.html#log-compiles)

| Workload | Validation loss, CPU / GPU | Normalized Gini, CPU / GPU | Decile MAPE, CPU / GPU | Mean prediction, CPU / GPU |
| --- | ---: | ---: | ---: | ---: |
| Kaggle ZILN, PyTorch | 4.1715 / 4.1721 | 0.45884 / 0.45802 | 5.28% / 5.89% | 41.3199 / 41.3502 |
| Kaggle ZILN, JAX | 4.1733 / 4.1733 | 0.45575 / 0.45576 | 4.97% / 5.06% | 40.8551 / 40.8487 |
| KDD MSE, PyTorch, seed 123 | 22.16761 / 22.13984 | 0.17696 / 0.18303 | 9.25% / 7.35% | 0.7564 / 0.7891 |

The Kaggle rows use final logged validation loss. For KDD seed 123, both runs restored epoch 8 and exactly reproduced its validation loss. In that seed's comparison, restored prediction MSE was 22.16761 on CPU and 22.13984 on GPU.

The executed notebooks and metric CSVs are in `tmp/executed/torch-gpu/` and `tmp/executed/jax-gpu/` under the Kaggle notebook directory, and in `tmp/executed/torch-gpu/mse/seed-123/` under the KDD notebook directory. The Kaggle `tmp/executed/gpu-comparison.csv` contains the CPU and GPU timings, metrics, and measured XLA compilation durations.

## Authors

The original package was created by Xiaojing Wang, Tianqi Liu, and Jingang Miao.

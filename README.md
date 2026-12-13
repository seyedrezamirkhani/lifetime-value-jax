# Customer Lifetime Value with JAX

This repository implements zero-inflated lognormal (ZILN) loss and expected-spend prediction in native JAX. Flax provides the linear and embedding DNN models, and Optax provides optimizer updates. The notebooks cover returning-customer classification and spend regression on Kaggle and donation regression on KDD Cup 98.

ZILN combines a point mass at zero with a lognormal distribution for positive spend. The model outputs a positive-spend logit, a lognormal location, and an unconstrained scale. [A Deep Probabilistic Model for Customer Lifetime Value Prediction](https://arxiv.org/abs/1912.07753)

This standalone port starts at Keras commit `9ab495e` and retains the project's Apache 2.0 license and Git history. The original package was created by Xiaojing Wang, Tianqi Liu, and Jingang Miao. [Apache 2.0 license](LICENSE) · [Google implementation](https://github.com/google/lifetime_value) · [TensorFlow 2.22 port](https://github.com/seyedrezamirkhani/lifetime_value) · [Keras 3 port](https://github.com/seyedrezamirkhani/lifetime-value-keras) · [Native PyTorch port](https://github.com/seyedrezamirkhani/lifetime-value-pytorch)

## Setup

Run from the repository root with Python 3.12. CPU is the notebook default. The constraints pin JAX and jaxlib 0.12.1, Flax 0.12.12, Optax 0.2.9, and the shared data stack.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --sys-prefix \
  --name lifetime-value-jax --display-name "Python (Lifetime Value JAX)"
.venv/bin/python -m pip check
JAX_PLATFORMS=cpu .venv/bin/python -m unittest discover -s lifetime_value -p '*_test.py' -v
```

For an NVIDIA GPU, use a separate environment and the pip-provided CUDA 12 libraries. Start Jupyter from the corresponding environment so it can find its kernel. The GPU kernel also exposes CPU for model initialization. Set `LTV_DEVICE=cuda:0` in the environment of the Kaggle or KDD regression notebook to request CUDA. [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)

```bash
python3.12 -m venv .venv-jax-gpu
.venv-jax-gpu/bin/python -m pip install -c constraints.txt -e '.[notebooks,cuda]'
.venv-jax-gpu/bin/python -m ipykernel install --sys-prefix \
  --name lifetime-value-jax-gpu --display-name "Python (Lifetime Value JAX CUDA)"
.venv-jax-gpu/bin/python -m pip check
env -u LD_LIBRARY_PATH JAX_PLATFORMS=cuda,cpu \
  .venv-jax-gpu/bin/python -m unittest discover -s lifetime_value -p '*_test.py' -v
git diff --check
```

## Numerical verification

The parity tests share the seven fixed float32 cases evaluated with TensorFlow 2.22.0 at reference commit `5464946` and carried over from the native PyTorch tests. They check the JIT-compiled loss and expected spend at relative tolerance `1e-6` and zero absolute tolerance, finite gradients, the likelihood scale floor, and masking of lognormal gradients for zero-spend labels.

| Device | Maximum relative loss error | Maximum relative expected-spend error |
| --- | ---: | ---: |
| CPU | 2.06e-7 | 7.05e-8 |
| RTX A5000 | 2.06e-7 | 7.95e-8 |

The RTX A5000 ran a Flax embedding model forward pass, ZILN gradient calculation, and Optax update on `cuda:0` with JAX 0.12.1 and the CUDA 12.9 runtime. All nine unit tests and `pip check` passed in both Python 3.12.3 environments.

```python
import jax
from lifetime_value import zero_inflated_lognormal_loss, zero_inflated_lognormal_pred

# logits_fn(params) returns one row of three logits per example.
def loss(params):
    return zero_inflated_lognormal_loss(labels, logits_fn(params)).mean()

value, gradient = jax.value_and_grad(loss)(params)
expected_spend = zero_inflated_lognormal_pred(logits_fn(params))
```

## Kaggle notebooks

Place the staged CSVs under `notebooks/kaggle_acquire_valued_shoppers_challenge/tmp/acquire-valued-shoppers-challenge/` or set `KAGGLE_DATA_DIR`. Classification uses company `104900040` and regression uses `103600030`. The default is a DNN with ZILN. Configuration cells also offer a linear model, BCE for classification, and MSE for regression.

The notebooks use split seed 123. The two 80/20 notebooks score on validation. The held-out notebooks reserve 20% for testing, then use 20% of the remaining rows for validation. Their categorical vocabularies come from training rows. An unseen category produces a zero embedding in the DNN and no active dummy column in the linear model. All four Kaggle notebooks score the final weights at early stopping, following the reference.

Run from the repository root.

```bash
(
  cd notebooks/kaggle_acquire_valued_shoppers_challenge
  export JAX_PLATFORMS=cpu LTV_DEVICE=cpu OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
  export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
  for name in classification classification_with_test_data regression regression_with_test_data; do
    run_dir=tmp/executed/jax-native
    LTV_KAGGLE_OUTPUT_DIR="$run_dir/metrics/$name" \
      ../../.venv/bin/python -m nbconvert --to notebook --execute "$name.ipynb" \
      --output "$name.executed.ipynb" --output-dir "$run_dir" \
      --ExecutePreprocessor.kernel_name=lifetime-value-jax --ExecutePreprocessor.timeout=3600
  done
)
```

| Notebook | Train | Validation | Test | Best / final epoch | Final validation loss | Scoring metrics |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Classification](notebooks/kaggle_acquire_valued_shoppers_challenge/classification.ipynb) | 199,428 | 49,857 | — | 127 / 137 | 4.612462 | ROC AUC 0.65982, average precision 0.90742 |
| [Classification with test data](notebooks/kaggle_acquire_valued_shoppers_challenge/classification_with_test_data.ipynb) | 159,542 | 39,886 | 49,857 | 87 / 97 | 4.593719 | ROC AUC 0.65927, average precision 0.90710 |
| [Regression](notebooks/kaggle_acquire_valued_shoppers_challenge/regression.ipynb) | 180,145 | 45,037 | — | 108 / 118 | 4.171575 | Normalized Gini 0.45955, decile MAPE 6.19% |
| [Regression with test data](notebooks/kaggle_acquire_valued_shoppers_challenge/regression_with_test_data.ipynb) | 144,116 | 36,029 | 45,037 | 78 / 88 | 4.150162 | Normalized Gini 0.45548, decile MAPE 6.78% |

Executed notebooks, full scoring metrics, and `runs.csv` are under `tmp/executed/jax-native/` in the Kaggle notebook directory. One-epoch smoke runs of held-out linear BCE and linear MSE are in `options-smoke/`.

### Pandas data notebooks

Both data notebooks reproduced 20 reference CSVs and 5,041,007 customer rows each. All 40 files matched the saved TensorFlow outputs byte-for-byte. The generated CSVs, executed notebooks, and a SHA-256 and row-count manifest are in `tmp/executed/jax-native/data/` under the Kaggle notebook directory. [Preprocessing](notebooks/kaggle_acquire_valued_shoppers_challenge/preprocess_data.ipynb) · [Post-processing](notebooks/kaggle_acquire_valued_shoppers_challenge/post_processing.ipynb)

```bash
(
  cd notebooks/kaggle_acquire_valued_shoppers_challenge
  run_dir=tmp/executed/jax-native/data
  KAGGLE_PREPROCESS_OUTPUT_DIR="$run_dir/prepared" \
    ../../.venv/bin/python -m nbconvert --to notebook --execute preprocess_data.ipynb \
    --output preprocess_data.executed.ipynb --output-dir "$run_dir/preprocess" \
    --ExecutePreprocessor.kernel_name=lifetime-value-jax --ExecutePreprocessor.timeout=3600
  KAGGLE_DATA_DIR="$run_dir/prepared" \
    ../../.venv/bin/python -m nbconvert --to notebook --execute post_processing.ipynb \
    --output post_processing.executed.ipynb --output-dir "$run_dir/post-process" \
    --ExecutePreprocessor.kernel_name=lifetime-value-jax --ExecutePreprocessor.timeout=3600
)
```

## KDD Cup 98 regression

Place `cup98LRN.txt`, `cup98VAL.txt`, and `valtargt.txt` in `notebooks/kdd_cup_98/tmp/kdd_cup_98/`. The official split contains 95,412 training donors and 96,367 validation donors. **The official validation split is used for both checkpoint selection and scoring.**

The model uses embedding inputs, dense widths of 128/128/64/64, batch size 2,048, and Nadam at 0.001 with the reference `0.96 ** step` momentum schedule. The notebook caps training at 200 epochs and applies validation-loss learning-rate scheduling and ten-epoch early stopping. Each run restores the best state in memory and reevaluates its validation loss before scoring. The six CPU runs reproduced the logged minimum exactly. [KDD regression notebook](notebooks/kdd_cup_98/regression.ipynb)

```bash
(
  cd notebooks/kdd_cup_98
  export JAX_PLATFORMS=cpu LTV_DEVICE=cpu OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
  export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
  for objective in mse ziln; do
    for seed in 123 124 125; do
      run_dir="tmp/executed/jax-native/$objective/seed-$seed"
      LTV_KDD_LOSS="$objective" LTV_KDD_SEED="$seed" LTV_KDD_OUTPUT_DIR="$run_dir/metrics" \
        ../../.venv/bin/python -m nbconvert --to notebook --execute regression.ipynb \
        --output regression.executed.ipynb --output-dir "$run_dir" \
        --ExecutePreprocessor.kernel_name=lifetime-value-jax --ExecutePreprocessor.timeout=3600
    done
  done
)
```

### Per-seed CPU results

| Loss | Seed | Best / final epoch | Best / restored val loss | Final val loss | Prediction MSE | Normalized Gini | Decile MAPE | Mean prediction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MSE | 123 | 9 / 19 | 22.130632 | 24.155178 | 22.13063 | 0.16944 | 12.77% | 0.73110 |
| MSE | 124 | 10 / 20 | 22.147961 | 24.796404 | 22.14796 | 0.16499 | 6.27% | 0.81773 |
| MSE | 125 | 6 / 16 | 22.192179 | 24.430920 | 22.19218 | 0.18362 | 11.74% | 0.72680 |
| ZILN | 123 | 3 / 13 | 0.351372 | 0.365465 | 22.35225 | 0.00663 | 10.88% | 0.73628 |
| ZILN | 124 | 5 / 15 | 0.349052 | 0.362631 | 22.29283 | 0.16485 | 5.70% | 0.75461 |
| ZILN | 125 | 6 / 16 | 0.351501 | 0.367591 | 22.29220 | 0.14379 | 5.51% | 0.75263 |

### Three-seed comparison

Values show mean ± sample standard deviation. The observed validation mean was 0.78958. All prediction metrics use the restored weights.

| Loss | Implementation | Restored val loss | Prediction MSE | Normalized Gini | Decile MAPE | Mean prediction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MSE | Native JAX | 22.15692 ± 0.03174 | 22.15693 ± 0.03174 | 0.17268 ± 0.00973 | 10.26% ± 3.50 pp | 0.75854 ± 0.05130 |
| MSE | Native PyTorch | 22.16355 ± 0.02036 | 22.16355 ± 0.02036 | 0.17574 ± 0.00471 | 13.18% ± 9.07 pp | 0.74056 ± 0.06055 |
| MSE | TensorFlow 2.22 | 22.22711 ± 0.00312 | 22.22711 ± 0.00312 | 0.19158 ± 0.00164 | 10.46% ± 0.89 pp | 0.84670 ± 0.00399 |
| MSE | Keras 3 / PyTorch | 22.16012 ± 0.00655 | 22.16012 ± 0.00655 | 0.17463 ± 0.00348 | 8.08% ± 2.09 pp | 0.77370 ± 0.01891 |
| ZILN | Native JAX | 0.35064 ± 0.00138 | 22.31242 ± 0.03449 | 0.10509 ± 0.08592 | 7.36% ± 3.05 pp | 0.74784 ± 0.01006 |
| ZILN | Native PyTorch | 0.35071 ± 0.00071 | 22.29420 ± 0.04637 | 0.13313 ± 0.05798 | 6.87% ± 1.51 pp | 0.73590 ± 0.01678 |
| ZILN | TensorFlow 2.22 | 0.34983 ± 0.00035 | 22.27215 ± 0.05100 | 0.17145 ± 0.02802 | 7.73% ± 3.61 pp | 0.74180 ± 0.03922 |
| ZILN | Keras 3 / PyTorch | 0.35117 ± 0.00029 | 22.29526 ± 0.04397 | 0.13969 ± 0.06272 | 5.85% ± 2.28 pp | 0.76813 ± 0.02128 |

In the KDD notebook directory, `tmp/executed/jax-native/` contains the executed notebooks, full metrics, `runs.csv`, `reference-runs.csv`, `comparison.csv`, and `summary.csv`. The comparison includes individual seeds for all four implementations. The summary includes best and final epoch and final validation loss as well as the scores shown here.

## CPU and RTX A5000 benchmark

Each workload used one sequential run per device on an Intel Xeon W-2255 and an NVIDIA RTX A5000 with driver 580.178.04. Kaggle ZILN used 167 epochs at batch size 1,024 and KDD MSE used 17 epochs at batch size 2,048, matching the fixed PyTorch benchmark configuration. Each pair uses the same split, CPU-initialized Flax parameters, seed 123, and CPU-generated NumPy permutations. The notebooks use float32 with JAX matmul precision set to `highest`. JAX and the reference frameworks have different initialization and shuffle sequences, and device kernels can round and reduce in different orders.

Fixed-epoch mode keeps validation-loss scheduling active. Kaggle scores the final weights, and KDD scores its restored best state. Training time includes the fit loop, validation, scheduling, and KDD restoration. JAX computations are synchronized at the timing boundaries. First epoch time includes JIT compilation and warm-up inside the training time. End-to-end time measures the `nbconvert` process, including kernel startup, data preparation, training, scoring, and writing the executed notebook. Persistent compilation caching was disabled and input files and font discovery were warmed before timing.

Run from the repository root with the staged inputs and both environments.

```bash
repo_root=$PWD
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export JAX_ENABLE_COMPILATION_CACHE=false JAX_LOG_COMPILES=1 PYTHONDONTWRITEBYTECODE=1
for target in cpu cuda; do
  (
    if [ "$target" = cuda ]; then
      venv=.venv-jax-gpu
      kernel=lifetime-value-jax-gpu
      export JAX_PLATFORMS=cuda,cpu LTV_DEVICE=cuda:0 XLA_PYTHON_CLIENT_PREALLOCATE=false
      unset LD_LIBRARY_PATH
    else
      venv=.venv
      kernel=lifetime-value-jax
      export JAX_PLATFORMS=cpu LTV_DEVICE=cpu
    fi
    python="$repo_root/$venv/bin/python"
    "$python" -c 'import matplotlib.font_manager'
    for dataset in kaggle_acquire_valued_shoppers_challenge kdd_cup_98; do
      cd "$repo_root/notebooks/$dataset"
      run_dir="tmp/executed/jax-benchmark/$target"
      mkdir -p "$run_dir"
      if [ "$dataset" = kdd_cup_98 ]; then
        cat tmp/kdd_cup_98/{cup98LRN.txt,cup98VAL.txt,valtargt.txt} > /dev/null
        export LTV_BENCHMARK_EPOCHS=17 LTV_KDD_LOSS=mse LTV_KDD_SEED=123
        export LTV_KDD_OUTPUT_DIR="$run_dir/metrics"
      else
        cat tmp/acquire-valued-shoppers-challenge/customer_level_data_company_103600030.csv > /dev/null
        export LTV_BENCHMARK_EPOCHS=167
        export LTV_KAGGLE_OUTPUT_DIR="$run_dir/metrics"
      fi
      /usr/bin/time -f '%e' -o "$run_dir/elapsed-seconds.txt" \
        "$python" -m nbconvert --to notebook --execute regression.ipynb \
        --output regression.executed.ipynb --output-dir "$run_dir" \
        --ExecutePreprocessor.kernel_name="$kernel" --ExecutePreprocessor.timeout=3600 \
        2>"$run_dir/compile.log"
    done
  )
done
```

### Benchmark results

XLA compile time is the sum of the first training and validation executable compilations, recorded in the executed notebook output. It is included in first epoch time and in training time.

| Workload | Device | Batch | Epochs | XLA compile (s) | First epoch (s) | Training (s) | End to end (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kaggle ZILN | CPU | 1,024 | 167 | 0.412 | 0.71 | 39.25 | 50.74 |
| Kaggle ZILN | RTX A5000 | 1,024 | 167 | 4.209 | 4.55 | 9.44 | 22.19 |
| KDD MSE | CPU | 2,048 | 17 | 0.683 | 1.35 | 7.57 | 33.61 |
| KDD MSE | RTX A5000 | 2,048 | 17 | 21.180 | 21.77 | 22.23 | 62.61 |

The A5000 ran Kaggle training 4.16× as fast as CPU and the full notebook 2.29× as fast. For the 17-epoch KDD run, the first GPU epoch took 21.77 of the 22.23 training seconds, and CPU finished the full notebook sooner.

| Workload | Device | Best epoch | Scored val loss | Prediction MSE | Normalized Gini | Decile MAPE | Mean prediction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kaggle ZILN | CPU | 108 | 4.171572 | — | 0.45956 | 6.07% | 41.32857 |
| Kaggle ZILN | RTX A5000 | 108 | 4.171569 | — | 0.45951 | 5.83% | 41.33662 |
| KDD MSE | CPU | 9 | 22.130632 | 22.13063 | 0.16944 | 12.77% | 0.73110 |
| KDD MSE | RTX A5000 | 9 | 22.157007 | 22.15701 | 0.16531 | 20.84% | 0.67113 |

KDD reevaluation matched the best logged loss exactly on both devices. Each notebook directory has `tmp/executed/jax-benchmark/cpu/` and `tmp/executed/jax-benchmark/cuda/` with the executed notebook, compile logs, metrics, and elapsed time. The Kaggle benchmark directory also contains `cpu-gpu-comparison.csv`, the CPU and CUDA verification logs, and each environment's installed package versions.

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
"""Setup for lifetime value package."""

from setuptools import find_packages
from setuptools import setup

setup(
    name='lifetime_value',
    version='0.3.0',
    description='Customer lifetime value models for JAX',
    author='Google LLC',
    author_email='no-reply@google.com',
    url='https://github.com/seyedrezamirkhani/lifetime-value-jax',
    license='Apache 2.0',
    packages=find_packages(),
    python_requires='>=3.12,<3.15',
    install_requires=[
        'jax>=0.12.1,<0.13',
        'flax>=0.12.12,<0.13',
        'optax>=0.2.9,<0.3',
        'numpy>=2',
        'pandas>=2.2.3',
        'scikit-learn>=1.5.2',
    ],
    extras_require={
        'cuda': ['jax[cuda12]>=0.12.1,<0.13'],
        'notebooks': [
            'ipykernel',
            'jupyterlab',
            'kaggle',
            'matplotlib',
            'nbconvert',
            'scipy',
            'seaborn',
            'tqdm',
        ],
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: Apache Software License',
        'Topic :: Scientific/Engineering :: Mathematics',
        'Programming Language :: Python :: 3.12',
    ],
)

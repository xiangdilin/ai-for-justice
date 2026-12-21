# Follow-up experiments by Anshuman Singh

[Analyzing Exonerations Using Large Language Models](../reports/analyzing_exonerations.pdf) · [2024 team project](../reu_2024/) · [Project overview](../README.md)

Anshuman Singh conducted these additional experiments after the 2024 REU. The revised report is coauthored by Anshuman Singh, Xiangdi Lin, Shreya Balaji, and Kyle Torres. The code here adapts Singh’s experiment files for local use.

## Implementation

In [factorization.py](factorization.py), both variants use the same update routine. With a training Gram matrix $K$ and one-hot labels $Y$, the routine factors a representation governed by $K + \lambda YY^\top$. Rank controls the number of components. A larger $\lambda$ gives the training labels more weight. We project held-out cases into the learned representation and fit an SVM on the training coefficients for classification.

## Experiment guide

| Report | Notebook | Inputs |
| --- | --- | --- |
| §5.1 | [Benchmark classification and clustering](notebooks/01_benchmarks.ipynb) | Two Moons, Digits, and Breast Cancer from scikit-learn |
| §5.2 · Figs. 10–12 | [Original names](notebooks/02_original_names.ipynb) | Three `correct_*.csv` files |
| §5.3 · Figs. 13–15 | [Substituted names](notebooks/03_replaced_names.ipynb) | Three `fake_*.csv` files |

Run each notebook from the top in a fresh kernel. Plots are written to `outputs/` by experiment. The benchmark sweeps can be slow, especially on Digits. Some historical benchmark cells standardize the full dataset before splitting. Use a train-only pipeline and separate validation splits for new performance estimates.

The legal experiments start with precomputed vectors. The [six embedding tables](data/README.md), source opinions, and upstream summary-generation pipeline are outside this distribution. The report calls the substitution experiment “demographic mislabelling.” The outcome labels stay fixed. The PDF is preserved as supplied, including unresolved figure references in §5.2.

## Repository changes

The notebooks import the local module, parse embedding lists with `literal_eval`, and save plots by experiment. The evidence and testimony cosine plots now reference their corresponding cosine baselines. The original PDF is unchanged.

The [demo](demo.py) and [tests](test_factorization.py) are repository examples. The demo uses a single split and independent settings. See the [root instructions](../README.md) for setup. For notebooks, start in this directory or its notebooks subfolder.

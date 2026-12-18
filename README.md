# AI for Justice · Analyzing Exonerations Using Large Language Models

[Research report](reports/analyzing_exonerations.pdf) · [Two Moons demo](demo.py) · [Experiments](notebooks/) · [Data guide](data/README.md)

If two summaries describe the same court opinion, how much does it matter whether the prompt asks about eyewitness testimony or the evidence as a whole? We studied this question using **138 murder cases** and asked a second one. What changes when we substitute names in the summaries before embedding them?

This project began in the 2024 UCLA Computational and Applied Mathematics REU. We worked with Mike Semanchik at The Innocence Center and Marissa Bluestine at the University of Pennsylvania’s Quattrone Center.

## Study design

We paired 69 exoneration cases from the National Registry of Exonerations with 69 non-exoneration cases drawn from the same states. For each court opinion, we asked GPT-4 for three summaries focused on evidence, eyewitness testimony, and information relevant to an exoneration decision. We encoded each summary as a 1,536-dimensional vector using OpenAI’s `text-embedding-3-small`.

We developed two variants of semi-supervised nonnegative matrix factorization (SSNMF). **Convex SSNMF** builds a basis from weighted combinations of training examples. **Kernel SSNMF** works with pairwise similarities, so we can change how we measure similarity without changing the factorization procedure.

In [factorization.py](factorization.py), both variants use the same update routine. With a training Gram matrix $K$ and one-hot labels $Y$, the routine factors a representation governed by $K + \lambda YY^\top$. Rank controls the number of components. A larger $\lambda$ gives the training labels more weight. We project held-out cases into the learned representation and fit an SVM on the training coefficients for classification.

## What we found

- The report describes comparable performance to direct SVM baselines across several settings. The relative performance varied by prompt, kernel, and rank.
- Name substitution also affected the baseline. For the outcome-focused summaries, mean linear SVM accuracy rose from **62.5% to 66.79%** across ten splits (Figures 10a and 13a). The change alone cannot establish that the model became fairer.
- Figures 12 and 15 explore how cases group in the learned space. The plots illustrate individual runs. The repeated-split comparisons give a broader picture of variability.

The study measures recorded exoneration status in a small, selected sample. A person without a recorded exoneration may still have been wrongfully convicted. These experiments cannot determine guilt, innocence, or which cases deserve legal review. The same repeated splits informed hyperparameter comparisons, so the reported scores are exploratory estimates.

## Run a small example

Use Python 3.11 or 3.12 from the repository root. The demo generates Two Moons data locally, fits a scaler on the training split, and compares an RBF SVM with an SVM trained on Kernel SSNMF features. No API key or court records are needed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest
jupyter lab
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The demo uses one fixed split and its own settings. For the report grids, use the notebooks below.

## Experiment guide

| Report | Notebook | Inputs |
| --- | --- | --- |
| §5.1 | [Benchmark classification and clustering](notebooks/01_benchmarks.ipynb) | Two Moons, Digits, and Breast Cancer from scikit-learn |
| §5.2 · Figs. 10–12 | [Original names](notebooks/02_original_names.ipynb) | Three `correct_*.csv` files |
| §5.3 · Figs. 13–15 | [Substituted names](notebooks/03_replaced_names.ipynb) | Three `fake_*.csv` files |

Run each notebook from the top in a fresh kernel. Plots are written to `outputs/` by experiment. The benchmark sweeps can be slow, especially on Digits. Some historical benchmark cells standardize the full dataset before splitting. Use a train-only pipeline and separate validation splits for new performance estimates.

The legal experiments start with precomputed vectors. The [six embedding tables](data/README.md), source opinions, and upstream summary-generation pipeline are outside this distribution. The report calls the substitution experiment “demographic mislabelling.” The outcome labels stay fixed. The PDF is preserved as supplied, including unresolved figure references in §5.2.

## Project history and credit

**Report authors** · Anshuman Singh, Xiangdi Lin, Shreya Balaji, Kyle Torres  
**Advisors** · Dr. Deanna Needell and Dr. Minxin Zhang

The current notebooks and factorization routines are adapted from Anshuman Singh’s revised experiment files. The [2024 experiments](legacy/) preserve the team’s earlier work separately. The revised report acknowledges UCLA CAM REU, Harvey Mudd College, and NSF grant DMS-2011140.

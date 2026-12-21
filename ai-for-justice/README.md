# AI for Justice

[2024 UCLA REU final report](reports/reu_2024.pdf) · [Revised research report](reports/analyzing_exonerations.pdf)

How much does the way we summarize a court opinion affect what a model learns about exoneration? During the 2024 UCLA Computational and Applied Mathematics REU, our team studied this question using language model embeddings and semi-supervised nonnegative matrix factorization (SSNMF).

**Anshuman Singh conducted the additional experiments after the REU.** The revised report builds on the team's original methods and includes his follow-up results. Both reports are coauthored. The names below follow each title page.

| Research stage | Authors in report order | Materials |
| --- | --- | --- |
| 2024 UCLA REU | Shreya Balaji, Dakota Lin, Anshuman Singh, Kyle Torres | [Final report](reports/reu_2024.pdf) · [Team code](reu_2024/) |
| Follow-up study | Anshuman Singh, Xiangdi Lin, Shreya Balaji, Kyle Torres | [Revised report](reports/analyzing_exonerations.pdf) · [Follow-up code](follow_up/) |

## 2024 REU · The team project

We collected **140 murder cases from 39 states**, split evenly between people with and without a recorded exoneration. For each court opinion, we asked for three summaries, each emphasizing a different aspect of the case. We converted the summaries into 1,536-dimensional embeddings and compared how well the resulting features supported classification.

**The prompt mattered.** In the original Convex NMF comparison, the report gives the following approximate median SVM accuracies across five train–test splits and varying topic counts ([Figure 4](reports/reu_2024.pdf#page=15)).

| Summary focus | Approximate median accuracy |
| --- | ---: |
| Information relevant to an exoneration decision | 70% |
| Evidence | 60% |
| Eyewitness testimony | 45% |

We then used the outcome-focused summaries to compare factorization methods. Our team developed **Kernel SSNMF** to incorporate label information while working with mixed-sign embeddings. The original report presents the update rules, convergence analysis, and comparisons with Convex NMF and SSNMF on legal embeddings and gene expression datasets. Polynomial kernels performed particularly well in the team's experiments (Tables 1–2 and Figures 5–6).

## After the REU · Anshuman Singh’s additional experiments

Anshuman extended the evaluation to Two Moons, Digits, and Breast Cancer, comparing classification and clustering performance. He also examined how replacing names in the summaries affected the learned representations and classification accuracy.

The revised report describes **138 cases**, 69 in each group. It does not explain the difference in sample size. Each result here uses the sample and evaluation procedure of its own report.

For the outcome-focused summaries, mean linear SVM baseline accuracy rose from **62.5% to 66.79%** after name substitution across ten splits (Figures 10a and 13a). Convex SSNMF results varied by rank. The baseline increase alone cannot establish that the substitution made the model fairer.

Both studies examine recorded exoneration status. Someone without a recorded exoneration may still have been wrongfully convicted. These models cannot determine guilt or innocence.

## Explore the code

- [2024 team experiments](reu_2024/) include the original implementation and notebooks for the legal and gene expression analyses.
- [Follow-up experiments](follow_up/) include the revised implementation, benchmark comparisons, and paired legal embedding notebooks.
- [Two Moons demo](follow_up/demo.py) runs a small example without legal data or an API key. The demo and numerical tests were added for this repository.

From the repository root, use Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python follow_up/demo.py
python -m unittest discover -s follow_up
jupyter lab
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Each folder lists its own inputs. The case-level datasets are excluded from this distribution.

## Research partners and acknowledgments

Prof. Deanna Needell was the REU principal investigator and Dr. Minxin Zhang mentored the team. Mike Semanchik of The Innocence Center and Marissa Bluestine of the University of Pennsylvania’s Quattrone Center advised the project. The revised report acknowledges support from UCLA CAM REU, Harvey Mudd College, and the National Science Foundation (DMS-2011140).

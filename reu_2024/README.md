# 2024 REU experiments

[2024 REU final report](../reports/reu_2024.pdf) · [Project overview](../README.md)

Shreya Balaji, Dakota Lin, Anshuman Singh, and Kyle Torres completed this project during the 2024 UCLA CAM REU. Tables 1–2 cover gene expression benchmarks. Figures 4–6 cover summary prompts and legal classification. The available notebooks preserve parts of this workflow. They use the local `functions.py` and have different conventions from the revised report. Start Jupyter in this folder after installing the root requirements.

| Original notebook | Current file | Expected local inputs |
| --- | --- | --- |
| AP_Colon_Kidney.ipynb | [colon_kidney.ipynb](colon_kidney.ipynb) | AP_Colon_Kidney.arff |
| UCI Gene.ipynb | [uci_gene.ipynb](uci_gene.ipynb) | data.csv and labels.csv |
| Sample Testing & Visuals 25-30.ipynb | [legal_visuals.ipynb](legal_visuals.ipynb) | matrixRecommendationJusticeProcessed_df.csv |

The original notebooks imported modules named `functions1` and `functions_Anshuman`. The available module exports the named routines, so the imports now point to it. Equivalence to those historical versions has not been verified. Cached outputs and case-level files are omitted.

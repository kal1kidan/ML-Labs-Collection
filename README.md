# Lab 07 – Decision Tree, Random Forest and Gradient Boosting

**Name:** Kalkidan Asdesach
**ID:** UGR/5481/16
**Department:** Software Stream, 4th Year
**Course:** ML and Big Data

## Overview
Comparison of a decision tree, a random forest and a gradient boosting classifier on 1,000 synthetic service tickets (target `escalated`, 28.6% positive). Leakage-safe scikit-learn pipelines, stratified 80/20 split, 5-fold stratified CV (F1 and ROC-AUC), hyperparameter tuning on training data only, and one final test-set evaluation.

## Results
| Model (tuned) | CV F1 | CV ROC-AUC | Train–CV gap |
|---|---|---|---|
| Decision tree (depth 8, leaf 1) | 0.436 ± 0.029 | 0.634 ± 0.023 | 0.346 |
| Random forest (100 trees, depth None, leaf 5) | 0.425 ± 0.084 | 0.694 ± 0.026 | 0.237 |
| Gradient boosting (100 trees, lr 0.1, depth 2) | 0.404 ± 0.059 | 0.707 ± 0.022 | 0.179 |

**Selected (by CV F1):** decision tree. **Test set (once):** F1 0.454, precision 0.550, recall 0.386, ROC-AUC 0.624; confusion matrix [[125, 18], [35, 22]].

## Files
- `lab7_tree_ensembles.ipynb` – notebook with executed outputs, recommendation and reflection answers
- `data/_classification_escalation.csv` – dataset

## How to run
1. `python -m pip install pandas scikit-learn ipykernel`
2. Open the notebook in VS Code (keep `data/` next to it), select a Python kernel, Run All.
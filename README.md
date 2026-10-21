name kalkidan asdesach 
id: ugr/5481/16
4th year software stream 
# Estimating Software Ticket Resolution Time

Lab project comparing linear, polynomial, Ridge and Lasso regression for predicting how long a software support ticket takes to resolve. The dataset is **synthetic**, so the goal is to practise model selection, error metrics, regularization and a reliable evaluation workflow, not to describe a real organisation.

**Notebook:** [`Lab2_Ticket_Resolution.ipynb`](Lab2_Ticket_Resolution.ipynb) (all code, outputs, plots and written answers)

## Dataset

`lab_ticket_resolution.csv`: 240 tickets, no missing values.

| Column | Meaning | Used? |
|---|---|---|
| `ticket_id` | Unique row identifier | No (identifier) |
| `complexity_score` | Estimated complexity, 1–10, set at triage | **Yes** |
| `team_experience_years` | Approximate experience of the assigned team | **Yes** |
| `lines_changed` | Code lines changed during the fix | No (leakage: known only after the fix) |
| `reopened` | Whether the ticket was reopened (0/1) | No (leakage: known only after resolution) |
| `resolution_hours` | Time to resolve | **Target (y)** |

The model is meant to predict when a ticket arrives, so only features known at that moment are used.

## Method

1. Load and inspect the data (shape, dtypes, statistics, missing values).
2. Choose features by *availability at prediction time* and document the leakage exclusions.
3. Reproducible 80/20 train/test split (`random_state=42`): 192 train, 48 test. The test set is **not** used to choose any model settings.
4. Mean baseline (`DummyRegressor`).
5. Linear regression.
6. Polynomial features (degrees 2 and 3) with scaling, compared using 5-fold cross-validation on the training set.
7. Ridge and Lasso in scaled pipelines, with alpha selected by 5-fold cross-validation. Also applied to the degree-3 polynomial to show their effect on an overfit model.
8. Observed-vs-predicted and residual plots for two models.
9. Recommendation and written answers to the analysis questions.

## Results (test set)

| Model | MAE (h) | RMSE (h) | R² |
|---|---|---|---|
| Mean baseline | 9.114 | 10.598 | -0.021 |
| **Linear regression** | **2.906** | **3.572** | **0.884** |
| Polynomial (degree 2) | 3.020 | 3.741 | 0.873 |
| Polynomial (degree 3) | 3.140 | 3.949 | 0.858 |
| Ridge (alpha = 0.1) | 2.906 | 3.572 | 0.884 |
| Lasso (alpha = 0.001) | 2.906 | 3.572 | 0.884 |
| Ridge, degree 3 (alpha = 1) | 3.009 | 3.732 | 0.873 |
| Lasso, degree 3 (alpha = 0.1) | 2.942 | 3.644 | 0.879 |

## Key findings

- **Linear regression is the recommended model.** It cuts the average error from 9.1 hours (baseline) to 2.9 hours, and it explains about 88% of the variation in resolution time.
- **Polynomial features did not help.** Degree 2 gave a negligible cross-validation gain, and degree 3 was worse (a sign of overfitting). The residual plots show no curvature.
- **Regularization only mattered for the flexible model.** On the degree-3 polynomial, Ridge shrank the largest coefficient from 19.3 to 5.6, and Lasso set 5 of 9 coefficients to zero. Both improved test error, but neither beat the simple linear model.
- **Leakage was avoided.** `lines_changed` and `reopened` are only known after the work is done, so they were excluded.

## Limitations and risks

- The data is synthetic, so results do not describe real tickets.
- The test set is small (48 tickets), so small differences between models are not meaningful.
- The model depends heavily on `complexity_score`, a subjective estimate that may be inconsistent.
- A random split was used. With real tickets collected over time or from repeated teams, a time-based or group-based split would be more appropriate.
- Some long tickets are under-predicted by 7–9 hours, so the model should not be used for hard deadlines.

## How to run

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
jupyter notebook Lab2_Ticket_Resolution.ipynb
```

Run the notebook from the repository folder so it can find `lab_ticket_resolution.csv`.

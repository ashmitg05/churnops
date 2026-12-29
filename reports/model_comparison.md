| family | imbalance | val ROC-AUC | val PR-AUC | val F1 | val Brier | threshold | val cost/cust | MLflow run |
|---|---|---|---|---|---|---|---|---|
| logreg | class_weight | 0.8352 | 0.6439 | 0.5206 | 0.1659 | 0.13 | 40.40 | `4a405502` |
| logreg | smote | 0.8344 | 0.6437 | 0.5399 | 0.1641 | 0.16 | 40.11 | `51263861` |
| random_forest | smote | 0.8317 | 0.6202 | 0.5141 | 0.1526 | 0.10 | 40.73 | `d682af5c` |
| xgboost | smote | 0.8305 | 0.6292 | 0.5156 | 0.1432 | 0.04 | 40.87 | `3a6d7a05` |
| random_forest | class_weight | 0.8303 | 0.6267 | 0.5131 | 0.1601 | 0.12 | 40.54 | `70186363` |
| lightgbm | class_weight | 0.8244 | 0.6165 | 0.5524 | 0.1618 | 0.11 | 39.36 | `4fadffe1` |
| xgboost | class_weight | 0.8231 | 0.6167 | 0.5489 | 0.1631 | 0.12 | 40.26 | `1c9dd2f8` |
| lightgbm | smote | 0.8228 | 0.6184 | 0.5423 | 0.1466 | 0.06 | 40.21 | `8661bfc8` |

Tuned candidate (logreg/class_weight, run `a9e6e612`) on the **test** set:

| ROC-AUC | PR-AUC | precision | recall | F1 | Brier | threshold | cost/cust |
|---|---|---|---|---|---|---|---|
| 0.8541 | 0.6683 | 0.3596 | 0.9929 | 0.5280 | 0.1627 | 0.13 | 37.51 |

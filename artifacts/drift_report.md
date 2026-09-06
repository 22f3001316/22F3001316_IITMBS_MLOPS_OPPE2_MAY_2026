# Input Drift Report

## Dataset comparison

- Training rows: **293**
- Generated prediction rows: **100**
- Features checked: **13**

## Detection thresholds

- Numeric features: KS test, drift when p-value < 0.05
- Categorical/integer features: total variation distance, drift when > 0.20

## Results


| Feature | Test | Statistic | p-value | Drift |
|---|---|---:|---:|---|
| age | KS_test | 0.0615 | 0.9196 | NO |
| gender | distribution_difference | 0.1106 | - | NO |
| cp | distribution_difference | 0.0194 | - | NO |
| trestbps | KS_test | 0.0682 | 0.8494 | NO |
| chol | KS_test | 0.0792 | 0.7004 | NO |
| fbs | distribution_difference | 0.0132 | - | NO |
| restecg | distribution_difference | 0.0515 | - | NO |
| thalach | KS_test | 0.0844 | 0.6252 | NO |
| exang | distribution_difference | 0.0611 | - | NO |
| oldpeak | KS_test | 0.0558 | 0.9616 | NO |
| slope | distribution_difference | 0.0442 | - | NO |
| ca | distribution_difference | 0.0713 | - | NO |
| thal | distribution_difference | 0.0825 | - | NO |

## Summary

**0 of 13 features were flagged for input drift.**
The generated prediction inputs are statistically consistent with the training-data distributions under the selected thresholds.
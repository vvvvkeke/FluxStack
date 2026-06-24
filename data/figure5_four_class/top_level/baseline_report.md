# 4-class baseline results

Class mapping: LIE=Constitutively essential, HLE=High-light essential, LLE=Low-light essential, LINE=Condition-neutral.

FluxStack reference accuracy provided by user: 0.606.

## full_322_ec_flux

Class counts: LIE=107, HLE=45, LLE=105, LINE=65

| method | n_genes | n_folds | accuracy | balanced_accuracy | macro_f1 | weighted_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| EC-FCL RandomForest | 322 | 5 | 0.4534 | 0.3975 | 0.3968 | 0.4343 |
| EC-FCL ExtraTrees | 322 | 5 | 0.4130 | 0.3751 | 0.3779 | 0.4027 |
| EC-FCL Dummy-majority | 322 | 5 | 0.3323 | 0.2500 | 0.1247 | 0.1658 |
| EC-FCL LogisticRegression | 322 | 5 | 0.3323 | 0.3058 | 0.3009 | 0.3274 |
| EC-FCL Dummy-stratified | 322 | 5 | 0.2857 | 0.2623 | 0.2585 | 0.2836 |

## common_323_fba_fcl

Class counts: LIE=107, HLE=45, LLE=106, LINE=65

| method | n_genes | n_folds | accuracy | balanced_accuracy | macro_f1 | weighted_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| NoEC-FCL LogisticRegression | 323 | 5 | 0.3932 | 0.3905 | 0.3860 | 0.3927 |
| NoEC-FCL RandomForest | 323 | 5 | 0.3808 | 0.3433 | 0.3537 | 0.3701 |
| NoEC-FCL ExtraTrees | 323 | 5 | 0.3653 | 0.3444 | 0.3497 | 0.3633 |
| NoEC-FCL Dummy-majority | 323 | 5 | 0.3313 | 0.2500 | 0.1244 | 0.1649 |
| FBA binary KO mapped to LIE/LINE | 323 | NA | 0.3282 | 0.3081 | 0.2115 | 0.2291 |
| NoEC-FCL Dummy-stratified | 323 | 5 | 0.2508 | 0.2280 | 0.2225 | 0.2473 |

## Best pooled classification report

Best by accuracy: full_322_ec_flux / EC-FCL RandomForest

```text
              precision    recall  f1-score   support

         LIE       0.47      0.70      0.56       107
         HLE       0.47      0.18      0.26        45
         LLE       0.50      0.42      0.46       105
        LINE       0.33      0.29      0.31        65

    accuracy                           0.45       322
   macro avg       0.44      0.40      0.40       322
weighted avg       0.45      0.45      0.43       322

```

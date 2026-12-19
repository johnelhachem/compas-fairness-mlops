# Model Card — COMPAS Fairness Analysis

## 1. Model Details

**Project:** F1 — The Impossibility Result in Practice

**Institution:** Saint Joseph University of Beirut — ESIB

**Course:** Machine Learning Operations — Fall 2026

**Project team:** John El Hachem (230315), Samir Jabara (233780), Joe Arid (232420).

**Task:** Binary classification of recorded two-year recidivism.

**Frameworks:** scikit-learn, Fairlearn and MLflow.

| Model | Registered name |
|---|---|
| Logistic Regression | compas-logistic-regression |
| Equalized Odds Mitigation | compas-equalized-odds |

Both models were initially registered as Version 1 in MLflow.

The original COMPAS risk scores are used as an external
reference system. The proprietary COMPAS model itself
is not available or registered in this project.

## 2. Intended Use

### Intended applications

- Educational analysis of algorithmic fairness.
- Comparison of competing fairness definitions.
- Evaluation of fairness mitigation techniques.
- Demonstration of reproducible MLOps practices.
- Investigation of the fairness impossibility result.

### Out-of-scope applications

- Real judicial decision-making.
- Bail, sentencing or detention recommendations.
- Operational criminal risk assessment.
- Automated decisions affecting individual defendants.

The models are research and educational artifacts.
They are not validated for real-world judicial deployment.

## 3. Training and Evaluation Data

### Dataset

ProPublica COMPAS two-year recidivism dataset.

Source:
https://github.com/propublica/compas-analysis

File: `compas-scores-two-years.csv`

Standard COMPAS filtering criteria were applied.

The analysis is restricted to African-American and
Caucasian defendants.

| Dataset | Number of records |
|---|---:|
| Original dataset | 7,214 |
| Standard filtering | 6,172 |
| Final filtered dataset | 5,278 |
| Training set | 3,694 |
| Test set | 1,584 |

### Data splitting

- Training: 70%.
- Testing: 30%.
- Random seed: 42.
- Stratification based on race and target.
- Model fitting and mitigation fitting use training data.
- Final performance is measured on the held-out test set.

### Test-set demographic distribution

| Group | Samples | Positive outcomes | Base rate |
|---|---:|---:|---:|
| African-American | 953 | 499 | 52.36% |
| Caucasian | 631 | 247 | 39.14% |

The difference in observed base rates is central
to the fairness trade-off investigated in this project.

These observed rates should not be interpreted as
inherent characteristics of demographic groups.

## 4. Model Inputs and Outputs

### Logistic regression baseline

Input features:

- `age`
- `priors_count`
- `c_charge_degree`

Numerical features are standardized.

Charge degree is transformed using one-hot encoding.

The sensitive attribute `race` is not used as a
baseline model input.

### Mitigated model

Input features:

- `age`
- `priors_count`
- `c_charge_degree`
- `race`

The sensitive attribute is required by ThresholdOptimizer
during fairness-aware post-processing.

### Target and outputs

Target: `two_year_recid`

The logistic regression model generates probabilities.

The baseline classification threshold is 0.5.

Binary predictions:

- 0: Predicted negative outcome.
- 1: Predicted positive outcome.

The original COMPAS audit uses a decile score
threshold of 5 to define a positive prediction.

The registered MLflow wrappers return binary predictions.

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| Numerical preprocessing | StandardScaler |
| Categorical preprocessing | OneHotEncoder |
| Maximum iterations | 1000 |
| Random seed | 42 |
| Baseline threshold | 0.5 |
| Mitigation method | ThresholdOptimizer |
| Fairness constraint | Equalized odds |
| Mitigation objective | Accuracy |
| Mitigation stage | Post-processing |

ThresholdOptimizer is fitted using the training set
and the already trained logistic regression model.

The underlying logistic regression probabilities
are not modified by post-processing.

## 6. Evaluation Metrics

### Performance metrics

- Accuracy.
- ROC-AUC.
- Brier score for logistic regression probabilities.

### Fairness metrics

- Selection rate.
- True positive rate (TPR).
- False positive rate (FPR).
- False negative rate (FNR).
- Positive predictive value (PPV).
- Equalized odds difference.
- Per-group calibration.

All per-group metrics are accompanied by group sizes.

## 7. Overall Performance

All three systems are evaluated on the same test set
of 1,584 records.

| Metric | COMPAS | Baseline | Mitigated |
|---|---:|---:|---:|
| Accuracy | 65.72% | 67.93% | 63.76% |
| Balanced accuracy | 65.63% | 67.58% | 63.69% |
| ROC-AUC | 0.7050 | 0.7223 | 0.7223 |
| Brier score | N/A | 0.2143 | 0.2143 |
| Equalized odds difference | 0.2020 | 0.2117 | 0.0103 |
| FPR gap | 20.20 pp | 19.84 pp | 0.61 pp |
| TPR gap | 14.08 pp | 21.17 pp | 1.03 pp |
| FNR gap | 14.08 pp | 21.17 pp | 1.03 pp |
| PPV gap | 2.59 pp | 1.89 pp | 12.81 pp |
| Selection rate gap | 21.33 pp | 24.73 pp | 2.83 pp |

pp = percentage points.

The AUC and Brier score of the mitigated system refer
to the unchanged underlying logistic regression
probabilities, not the post-processed binary decisions.

## 8. Fairness Analysis

### 8.1 Chosen Fairness Definition

The selected mitigation criterion is equalized odds.

Equalized odds requires comparable true positive rates
and false positive rates across sensitive groups.

Formally:

P(Y_hat = 1 | Y = y, A = a)

should be independent of the sensitive group A
for both target values y = 0 and y = 1.

The equalized odds difference is calculated as the
maximum absolute disparity in TPR or FPR across groups.

A value closer to zero indicates smaller disparities.

### 8.2 Why Equalized Odds?

False positive predictions are particularly concerning
in a pre-trial release context because people who would
not reoffend could be incorrectly classified as high-risk.

Unequal false negative rates also indicate differences
in classification errors between demographic groups.

Equalized odds is selected for this experiment because
it directly addresses both types of error disparity.

This choice does not imply that equalized odds is
universally the best fairness definition.

### 8.3 Original COMPAS Results

| Metric | African-American | Caucasian |
|---|---:|---:|
| Group size | 953 | 631 |
| Base rate | 52.36% | 39.14% |
| Accuracy | 63.59% | 68.94% |
| Selection rate | 56.03% | 34.71% |
| TPR | 68.74% | 54.66% |
| FPR | 42.07% | 21.88% |
| FNR | 31.26% | 45.34% |
| PPV | 64.23% | 61.64% |

The false positive rate for African-American defendants
is approximately 1.92 times the rate for Caucasian
defendants on the test set.

The full filtered dataset also reproduces a similar
disparity, with false positive rates of 42.34%
and 22.01%, respectively.

### 8.4 Logistic Regression Before Mitigation

| Metric | African-American | Caucasian |
|---|---:|---:|
| Group size | 953 | 631 |
| Base rate | 52.36% | 39.14% |
| Accuracy | 66.63% | 69.89% |
| Selection rate | 52.78% | 28.05% |
| TPR | 68.54% | 47.37% |
| FPR | 35.46% | 15.62% |
| FNR | 31.46% | 52.63% |
| PPV | 67.99% | 66.10% |

Despite excluding race from the model inputs,
substantial group disparities remain.

Removing the sensitive attribute does not automatically
ensure fairness.

### 8.5 Logistic Regression After Mitigation

| Metric | African-American | Caucasian |
|---|---:|---:|
| Group size | 953 | 631 |
| Base rate | 52.36% | 39.14% |
| Accuracy | 63.59% | 64.03% |
| Selection rate | 49.11% | 46.28% |
| TPR | 62.12% | 63.16% |
| FPR | 34.80% | 35.42% |
| FNR | 37.88% | 36.84% |
| PPV | 66.24% | 53.42% |

ThresholdOptimizer substantially reduces the
differences in true positive and false positive rates.

However, the mitigation does not eliminate all forms
of unfairness.

### 8.6 Mitigation Cost

| Metric | Before | After |
|---|---:|---:|
| Accuracy | 67.93% | 63.76% |
| Equalized odds difference | 0.2117 | 0.0103 |
| FPR gap | 19.84 pp | 0.61 pp |
| TPR gap | 21.17 pp | 1.03 pp |
| PPV gap | 1.89 pp | 12.81 pp |
| Selection rate gap | 24.73 pp | 2.83 pp |

Main trade-offs:

- Equalized odds disparity decreased by 95.12%.
- Accuracy decreased by 4.17 percentage points.
- PPV disparity increased by 10.92 percentage points.
- Selection rate disparity decreased substantially.

The reduction in FPR disparity is achieved partly
by increasing the Caucasian group's false positive
rate from 15.62% to 35.42%.

Therefore, reducing a fairness gap does not necessarily
mean improving outcomes for every group.

## 9. Calibration and the Impossibility Result

### COMPAS calibration

Calibration is examined by calculating observed
recidivism rates for each COMPAS decile score
and demographic group.

The mean absolute difference between the group
observed rates across score bins is:

- Full filtered dataset: 3.99 percentage points.
- Held-out test set: 7.46 percentage points.

These results show approximate agreement between
groups, but not perfect calibration.

Some score bins contain relatively few observations.

### Logistic regression calibration

Probability calibration is evaluated using ten
probability bins and comparing the mean predicted
probability with the observed positive outcome rate
within each demographic group.

### Calibration after mitigation

ThresholdOptimizer modifies binary decisions
rather than the original probability estimates.

Consequently, the underlying probability calibration
curves remain unchanged.

However, the observed positive outcome rates among
individuals classified as high-risk change after
post-processing.

The PPV gap increases from 1.89 to 12.81
percentage points.

Probability calibration and predictive parity are
related but distinct fairness concepts.

The unchanged score calibration must not be
interpreted as proof that the post-processed binary
decisions satisfy predictive parity.

### Interpretation

For imperfect, non-degenerate classifiers with
different group base rates, equalized odds and
predictive parity generally cannot both hold exactly.

Our experiment illustrates this trade-off.

The mitigation improves equalized odds while reducing
accuracy and increasing predictive parity disparity.

The experiment does not claim that every possible
definition of fairness is mathematically incompatible.

## 10. Ethical Considerations

The selection of a fairness criterion is not purely
a technical optimization problem.

For pre-trial release systems, decisions about
acceptable error rates and fairness requirements
should involve:

- Affected individuals and communities.
- Legal experts.
- Judges and policymakers.
- Civil rights representatives.
- Independent technical and ethics experts.

Engineers can measure fairness trade-offs, but they
should not determine acceptable societal outcomes alone.

## 11. Limitations

- Historical data may reflect institutional bias.
- Recorded recidivism is an imperfect outcome measure.
- Only two demographic groups are examined.
- Other protected attributes and intersectional
  disparities are not evaluated.
- Evaluation uses one fixed train/test split.
- Some calibration bins contain few observations.
- Statistical uncertainty is not quantified.
- The mitigation requires race during post-processing.
- ThresholdOptimizer can use randomized decisions.
- Fixed-seed evaluation provides reproducibility
  but does not remove statistical uncertainty.
- Equalized odds is approximated on the held-out
  test set rather than satisfied perfectly.
- The model has not been externally or prospectively
  validated for real judicial applications.

## 12. MLOps and Reproducibility

### Experiment tracking

All three systems are tracked in MLflow under:

`compas-fairness-f1`

Each run contains:

- Model configuration.
- Dataset hashes.
- Overall performance metrics.
- Per-group fairness metrics and sample sizes.
- Confusion matrices.
- Calibration plots.
- Evaluation artifacts.

### Model versioning

The baseline and mitigated models are registered
in the MLflow Model Registry.

Registry predictions are compared against the
original saved models on all 1,584 test records.

Both initial model registrations passed
prediction consistency verification.

### Automated validation

The project includes:

- 30 automated tests.
- Ruff code quality checks.
- Dataset validation.
- A nine-stage automated ML pipeline.
- Docker Compose orchestration.
- GitHub Actions CI/CD.
- Versioned Docker image delivery through GHCR.

The experiment was successfully reproduced
in Windows and Linux Docker environments.

The complete pipeline was also verified in
GitHub Actions and using the published GHCR image.

### Deployment restrictions

The Docker image is distributed to reproduce the
educational experiment.

No production inference service for judicial
decision-making is deployed.

## 13. Conclusion

The mitigated model substantially reduces disparities
in false positive and true positive rates.

However, this improvement comes with lower accuracy,
a larger predictive parity gap and different impacts
across demographic groups.

The results demonstrate why fairness must be evaluated
using multiple metrics rather than a single score.

Choosing a fairness definition requires consideration
of the application, affected populations and
ethical consequences.

## 14. Supplementary Diagnostics

Balanced accuracy decreases from 67.58% to 63.69% after mitigation.
On the same 1,584 test records, false positives increase from 221 to
294, false negatives decrease from 287 to 280, and total errors increase
from 508 to 574.

| Group | Error | Before | After | Net change |
|---|---|---:|---:|---:|
| African-American | FP | 161 | 158 | -3 |
| African-American | FN | 157 | 189 | +32 |
| Caucasian | FP | 60 | 136 | +76 |
| Caucasian | FN | 130 | 91 | -39 |

The high-risk share decreases from 52.78% to 49.11% for African-American
records and increases from 28.05% to 46.28% for Caucasian records.
The original probability calibration is unchanged, but observed outcomes
conditional on binary decisions change. These are distinct measurements.

Calibration coverage is examined using bin counts. Bins with fewer than
20 observations are flagged for caution; this is not a confidence interval
or significance test. The supplementary analysis uses existing evaluation
CSVs and does not alter the fitted models or their predictions.

See the [scientific report](reports/report.pdf) and [figures](reports/figures/).

## 15. References

- ProPublica COMPAS Analysis:
  https://github.com/propublica/compas-analysis

- Fairlearn:
  https://fairlearn.org/

- scikit-learn:
  https://scikit-learn.org/

- MLflow:
  https://mlflow.org/

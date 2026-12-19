# COMPAS Fairness — MLOps

![CI/CD](https://github.com/johnelhachem/compas-fairness-mlops/actions/workflows/ci.yml/badge.svg)

**MLOps Final Project — F1: The Impossibility Result in Practice**

Saint Joseph University of Beirut (USJ) — ESIB
Machine Learning Operations — Fall 2026

**Project team:** John El Hachem (230315), Samir Jabara (233780), Joe Arid (232420).

## 1. Project Overview

This project investigates the trade-off between different
fairness definitions using the COMPAS recidivism dataset.

We compare three systems:

- Original COMPAS risk scores.
- A logistic regression baseline.
- A fairness-mitigated model using Fairlearn ThresholdOptimizer
  with an equalized odds constraint.

The objective is to demonstrate that different fairness criteria
can conflict when demographic groups have different base rates.

The experiment is supported by a complete, reproducible
MLOps pipeline.

## 2. Dataset

Source: ProPublica COMPAS Analysis

https://github.com/propublica/compas-analysis

Dataset: `compas-scores-two-years.csv`

The dataset is downloaded automatically during pipeline execution.

### Data preparation

- Original records: 7,214
- Records after standard COMPAS filters: 6,172
- Final dataset: 5,278
- Training records: 3,694
- Testing records: 1,584
- Stratified train/test split: 70/30
- Random seed: 42

The analysis focuses on African-American and Caucasian groups.

### Model inputs

- Age
- Prior offences count (`priors_count`)
- Charge degree (`c_charge_degree`)

Target: `two_year_recid`

Sensitive attribute: `race`

Race is excluded from baseline model training but is used
for fairness evaluation and equalized odds post-processing.

## 3. Methodology

### COMPAS Audit

The original COMPAS decile scores are evaluated using a
high-risk threshold of 5.

### Logistic Regression

The baseline uses numerical standardization, categorical
one-hot encoding and logistic regression.

The classification threshold is 0.5.

### Fairness Mitigation

Fairlearn ThresholdOptimizer is fitted on the training data
using an equalized odds constraint and an accuracy objective.

The mitigation changes classification decisions without
modifying the underlying logistic regression probabilities.

### Evaluation Metrics

- Accuracy
- ROC-AUC
- Brier score for logistic regression probabilities
- False positive rate (FPR)
- False negative rate (FNR)
- True positive rate (TPR)
- Positive predictive value (PPV)
- Selection rate
- Equalized odds difference
- Per-group calibration

## 4. Experimental Results

All three systems are compared on the same 1,584 test records.

| Metric | COMPAS | Baseline | Mitigated |
|---|---:|---:|---:|
| Accuracy | 65.72% | 67.93% | 63.76% |
| Balanced accuracy | 65.63% | 67.58% | 63.69% |
| ROC-AUC | 0.7050 | 0.7223 | 0.7223 |
| Equalized odds difference | 0.2020 | 0.2117 | 0.0103 |
| FPR gap | 20.20 pp | 19.84 pp | 0.61 pp |
| TPR gap | 14.08 pp | 21.17 pp | 1.03 pp |
| PPV gap | 2.59 pp | 1.89 pp | 12.81 pp |
| Selection rate gap | 21.33 pp | 24.73 pp | 2.83 pp |

### Main Findings

- Equalized odds disparity decreased by 95.12%.
- Classification accuracy decreased by 4.17 percentage points.
- Predictive parity disparity increased by 10.92 percentage points.
- The underlying probability calibration remained unchanged.

These results illustrate the conflict between equalized odds
and predictive parity when group base rates differ.

The mitigation does not improve every fairness metric or every
demographic group's outcomes.

The reported AUC of the mitigated system refers to the unchanged
underlying logistic regression probabilities.

## 5. MLOps Architecture

```mermaid
flowchart TD
    A[GitHub Repository] --> B[GitHub Actions CI/CD]
    B --> C[Ruff and Pytest]
    C --> D[Docker Build]
    D --> E[End-to-End Pipeline]
    E --> F[MLflow Verification]
    F --> G[GitHub Container Registry]

    H[Docker Compose] --> I[Pipeline Container]
    H --> J[MLflow Container]
    I --> J
    I --> K[(Dataset and Pipeline Volumes)]
    J --> L[(Persistent MLflow Storage)]
    J --> M[MLflow Dashboard]
```

### Technology Stack

| Technology | Purpose |
|---|---|
| Python | ML pipeline implementation |
| pandas and NumPy | Data processing |
| scikit-learn | Logistic regression and evaluation |
| Fairlearn | Fairness measurement and mitigation |
| Matplotlib | Scientific visualizations |
| MLflow | Experiment tracking and model registry |
| uv | Dependency management |
| Ruff | Code quality |
| Pytest | Automated testing |
| Docker | Environment isolation |
| Docker Compose | Service orchestration |
| GitHub Actions | Continuous integration and delivery |
| GHCR | Container image distribution |

## 6. Project Structure

```text
compas-fairness-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml
├── src/
│   ├── prepare_data.py
│   ├── validate_data.py
│   ├── fairness_metrics.py
│   ├── audit_compas.py
│   ├── visualizations.py
│   ├── train.py
│   ├── evaluate.py
│   ├── mitigate.py
│   ├── compare.py
│   ├── tracking.py
│   ├── register_models.py
│   ├── pipeline.py
│   └── report_diagnostics.py
├── tests/
│   ├── test_data.py
│   ├── test_fairness.py
│   ├── test_model.py
│   └── test_mitigation.py
├── data/
├── artifacts/
├── reports/
│   ├── figures/
│   └── MLOps_F1_Project_Report.pdf
├── Dockerfile
├── compose.yaml
├── compose.release.yaml
├── .dockerignore
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
├── MODEL_CARD.md
└── README.md
```

Data and artifact directories are generated during execution
and are excluded from source control.

## 7. Running the Project

### Prerequisites

- Git
- Docker with Docker Compose
- Internet connection for the first build and dataset download
- Access to this private GitHub repository

No GPU is required.

### Clone the Repository

```bash
git clone https://github.com/johnelhachem/compas-fairness-mlops.git
cd compas-fairness-mlops
```

### Option A — Build from Source

```bash
docker compose up --build -d
```

Follow the pipeline execution:

```bash
docker compose logs -f pipeline
```

Verify container status:

```bash
docker compose ps -a
```

Expected final status:

- MLflow: running and healthy.
- Pipeline: exited with code 0.

### Option B — Use the Published Docker Image

The project is also available through GitHub Container Registry.

Image:

```text
ghcr.io/johnelhachem/compas-fairness-mlops:latest
```

The package is private. Authorized users must authenticate
using a GitHub personal access token (classic) with
the `read:packages` permission.

```bash
docker login ghcr.io -u YOUR_GITHUB_USERNAME
docker pull ghcr.io/johnelhachem/compas-fairness-mlops:latest
```

Use the token when Docker requests a password.

Never commit or share authentication tokens.

Start the published image:

```bash
docker compose -f compose.yaml -f compose.release.yaml up -d --no-build
```

Follow the execution:

```bash
docker compose -f compose.yaml -f compose.release.yaml logs -f pipeline
```

Use only one execution mode at a time because both use port 5000.

For a specific release, the corresponding Git commit SHA tag
can be used instead of `latest` in the release configuration.

## 8. MLflow Dashboard

After starting the project, open:

http://127.0.0.1:5000

Select Model training and the experiment:

`compas-fairness-f1`

The experiment contains three runs:

- COMPAS Vendor Audit
- Logistic Regression Baseline
- Equalized Odds Mitigation

Each run records:

- Experiment parameters.
- Overall evaluation metrics.
- Per-group fairness metrics and group sizes.
- Dataset SHA-256 hashes.
- Calibration curves.
- Confusion matrices.
- Scientific figures and comparison tables.

### Model Registry

The two trained models are registered as:

- `compas-logistic-regression`
- `compas-equalized-odds`

Registered model predictions are verified against the
original saved models on all test records.

## 9. Automated Pipeline

The pipeline executes nine stages sequentially:

1. Data preparation
2. Data validation
3. COMPAS audit
4. Model training
5. Baseline evaluation
6. Fairness mitigation
7. Scientific comparison
8. MLflow tracking
9. Model registration and verification

If any stage fails, the pipeline stops immediately.

## 10. Testing and Code Quality

For local development, install uv and run:

```bash
uv sync --locked
```

Run the automated tests:

```bash
uv run python -m pytest -q
```

Run the code quality checks:

```bash
uv run ruff check src tests
```

The project contains 30 automated tests covering data
preparation, fairness metrics, model training and mitigation.

## 11. Continuous Integration and Delivery

GitHub Actions automatically executes the CI/CD workflow.

### Continuous Integration

- Install locked dependencies.
- Run Ruff and Pytest.
- Validate Docker Compose.
- Build Docker images.
- Execute the entire experiment.
- Verify MLflow runs, fairness metrics and registered models.
- Associate CI experiment runs with the Git commit SHA.
- Upload comparison figures, CSV files and pipeline logs.

### Continuous Delivery

After successful CI on a push to the main branch,
the tested Docker image is published to GHCR with:

- A `latest` tag.
- A Git commit SHA tag.

CI artifacts are retained for 14 days.

The workflow does not deploy a production judicial system.

## 12. Persistent Storage

Docker Compose uses three named volumes:

| Volume | Content |
|---|---|
| dataset_storage | Raw and processed data |
| pipeline_artifacts | Saved models and evaluation results |
| mlflow_storage | MLflow database and logged artifacts |

Stop development containers:

```bash
docker compose down
```

Stop release containers:

```bash
docker compose -f compose.yaml -f compose.release.yaml down
```

Do not add `-v` unless you intentionally want to delete
the stored experiment data.

To reopen the existing MLflow dashboard without rerunning
the pipeline, start only the MLflow service:

```bash
docker compose up -d mlflow
```

For release mode:

```bash
docker compose -f compose.yaml -f compose.release.yaml up -d --no-build mlflow
```

Rerunning the full pipeline creates new experiment runs
and registered model versions.

## 13. Reproducibility

Reproducibility is supported by:

- Fixed random seed.
- Stratified data splitting.
- Locked Python dependencies.
- Dataset SHA-256 hashes.
- Docker containerization.
- Automated testing.
- CI source-code traceability.
- Model and image versioning.

The project was successfully executed in local Windows,
local Linux containers, GitHub Actions runners and using
the published GHCR image.

The local Windows and Docker experiments produced matching
reported scientific metrics.

## 14. Ethical Considerations and Limitations

This project is strictly intended for educational fairness
analysis of historical data.

It is not intended for real judicial decisions.

The observed recidivism labels may reflect historical and
institutional biases.

The analysis considers two demographic groups and one fixed
train/test split. Some calibration bins contain few observations.

Equalized odds mitigation requires the sensitive attribute
during post-processing and does not guarantee fairness under
every definition.

Fairness requirements should be determined through ethical,
legal and societal considerations rather than by technical
metrics alone.

## 15. Supplementary Scientific Diagnostics

The report includes additional analysis of the same held-out predictions.
No retraining is required.

| Error count | COMPAS | Baseline | Mitigated |
|---|---:|---:|---:|
| False positives | 275 | 221 | 294 |
| False negatives | 268 | 287 | 280 |
| Total incorrect predictions | 543 | 508 | 574 |

After mitigation, false positives change by -3 and +76 for the
African-American and Caucasian groups, respectively. False negatives
change by +32 and -39. These are net count changes, not individual
prediction switches.

The calibration coverage heatmap marks bins with fewer than 20 records
as a descriptive caution, not a statistical significance test.
Decision-category outcome rates are distinct from probability calibration.

After the core pipeline has generated the evaluation CSVs locally, run:

```bash
uv run python -m src.report_diagnostics
```

If the results are stored in the Docker pipeline volume instead, run from
the source checkout using the existing Compose configuration:

```bash
docker compose run --rm --no-deps pipeline python -m src.report_diagnostics
```

The Docker image must include the diagnostics script (rebuild with
`docker compose build` if needed). Outputs are written to
`artifacts/diagnostics/`: two CSV summaries and three PNG figures.
This is a separate reporting step, not a tenth automated pipeline stage.

See [the report](reports/MLOps_F1_Project_Report.pdf),
[figures](reports/figures/) and [model card](MODEL_CARD.md).

## 16. References

- ProPublica COMPAS Analysis:
  https://github.com/propublica/compas-analysis

- Fairlearn:
  https://fairlearn.org/

- MLflow:
  https://mlflow.org/

- scikit-learn:
  https://scikit-learn.org/

- Docker:
  https://docs.docker.com/

- GitHub Actions:
  https://docs.github.com/en/actions

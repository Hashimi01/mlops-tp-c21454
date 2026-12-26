# From a notebook to a monitored ML service

[![ML Tests](https://github.com/Hashimi01/mlops-tp-c21454/actions/workflows/ml-tests.yml/badge.svg)](https://github.com/Hashimi01/mlops-tp-c21454/actions/workflows/ml-tests.yml)
[![Full Stack](https://github.com/Hashimi01/mlops-tp-c21454/actions/workflows/stack.yml/badge.svg)](https://github.com/Hashimi01/mlops-tp-c21454/actions/workflows/stack.yml)

The seven labs of **Data Engineering & MLOps** (Master MLDS, University of Nouakchott, 2026–2027), built as one
system: each lab adds a brick to the same project.

| | |
|---|---|
| **Student** | Hashimi |
| **Student number** | C21454 |
| **Use case** | Tell malignant from benign tumours, Breast Cancer Wisconsin (569 rows, 30 features) |
| **Report (in French)** | **[docs/RAPPORT.md](docs/RAPPORT.md)**: choices, results, answers to the questions, limits |

> Teaching project. The model is **not a medical device**.

![Grafana dashboard during a simulated drift](docs/evidence/tp6_grafana.png)

## Architecture

```mermaid
flowchart LR
    subgraph PIPE["Reproducible pipeline (DVC)"]
        A["ingest"] --> B{{"quality gate"}} --> C["prepare"] --> D["train"] --> E["evaluate"]
    end
    E --> F[("MLflow registry")]
    F --> G{{"acceptance policy"}}
    G -->|"candidate, then approval"| H["champion"]
    G -->|"rejected"| X["no alias"]
    H --> I["FastAPI in Docker"]
    I --> J["Prometheus"] --> K["Grafana"]
    J --> L["alerts, data drift included"]
    L -.->|"retraining decided by a person"| A
```

## The seven labs

| Lab | What was built | Code | Evidence |
|---|---|---|---|
| **TP 1** | Project structure, six models compared and tracked with MLflow | [src/experiments.py](src/experiments.py) | [scores](docs/evidence/tp1_experiments.txt) |
| **TP 2** | [Notebook](notebooks/01_experiment.ipynb) turned into a five-stage DVC pipeline | [dvc.yaml](dvc.yaml), [params.yaml](params.yaml), [src/](src) | [three reproducibility runs](docs/evidence/tp2_reproducibility.txt) |
| **TP 3** | Tests of the data, model, registry, API and drift; blocking CI; controlled retraining | [tests/](tests), [workflows](.github/workflows) | [CI runs](https://github.com/Hashimi01/mlops-tp-c21454/actions), [a change caught by the CI](https://github.com/Hashimi01/mlops-tp-c21454/pull/1) |
| **TP 4** | Versions, acceptance policy, `candidate` and `champion` aliases, rollback | [registry/](registry) | [full scenario](docs/evidence/tp4_registry.txt), [MLflow](docs/evidence/tp4_mlflow_model.png) |
| **TP 5** | FastAPI service, Docker image, Compose stack | [app/](app), [Dockerfile](Dockerfile), [compose.yaml](compose.yaml) | [endpoint tests](docs/evidence/tp5_smoke_tests.md), [latency](docs/evidence/tp5_latency.json), [Swagger](docs/evidence/tp5_swagger.png) |
| **TP 6** | Structured logs, metrics, live drift detection, alerts | [monitoring/](monitoring), [src/drift.py](src/drift.py) | [drift results](docs/evidence/tp6_drift_summary.json), [alert](docs/evidence/tp6_prometheus_alerts.png) |
| **TP 7** | The whole chain in one command, with automatic rollback | [pipeline.py](pipeline.py) | [execution](docs/evidence/tp7_pipeline.txt) |

Everything in `docs/evidence/` was produced by the [Full Stack](.github/workflows/stack.yml) workflow, with the real containers.

## Results

| Metric (114 test rows) | Value | Required |
|---|---|---|
| Accuracy | 0.982 | 0.90 |
| F1 | 0.986 | 0.90 |
| Malignant tumours found | 41 of 42 (0.976) | 0.90 |

## Run it

### Without Docker (Python 3.11)

```bash
git clone https://github.com/Hashimi01/mlops-tp-c21454.git
cd mlops-tp-c21454
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

dvc repro                            # data, quality gate, training, evaluation
pytest                               # all the tests
python pipeline.py --approved-by "your name"   # the whole chain, API included
```

### With Docker

```bash
docker compose up --build -d         # no configuration needed, there is no secret
docker compose ps                    # wait until "api" is healthy
```

| Service | Address |
|---|---|
| API and its documentation | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus alerts | http://localhost:9090/alerts |
| Grafana dashboard | http://localhost:3000/d/ml-api |

```bash
python -m scripts.smoke_test                                              # valid and invalid inputs
python -m scripts.measure_latency                                         # mean, median, P95, P99
python -m scripts.simulate_traffic --prometheus http://localhost:9090     # drift, then the alert
docker compose down                                                       # add -v to delete the data too
```

### Step by step

```bash
python -m src.experiments                                  # TP 1
mlflow ui --backend-store-uri sqlite:///mlflow.db          # browse the runs
dvc dag && dvc metrics show                                # TP 2
python -m registry.train_register --C 0.1                  # TP 4: a new version
python -m registry.validate_model                          # exit code 1 if rejected
python -m registry.promote_model --approved-by "your name"
python -m registry.promote_model --rollback --approved-by "your name"
python -m monitoring.detect_drift --evidently              # TP 6: reports/
```

To use these registry commands with the Compose stack, set `MLFLOW_TRACKING_URI=http://localhost:5000`
first, and run `docker compose restart api` after a promotion: the API loads its model at start-up.

## Repository

```text
├── src/                 pipeline stages, model, metrics, drift detection
├── registry/            register, validate, promote, roll back
├── app/                 inference API and its metrics
├── monitoring/          Prometheus, alert rules, Grafana, drift simulation
├── scripts/             smoke tests, latency, traffic simulation
├── tests/               data, model, performance, registry, API, drift
├── notebooks/           the starting point of TP 2
├── docs/                report, model card, data card, alert procedure, security, evidence
├── .github/workflows/   ML Tests, Full Stack, Continuous Training
├── params.yaml          every setting, acceptance policy included
├── dvc.yaml, dvc.lock   pipeline and fingerprints of data and models
├── Dockerfile, compose.yaml
└── pipeline.py          the whole chain
```

## Documentation

[Report](docs/RAPPORT.md) · [Model card](docs/MODEL_CARD.md) · [Data card and quality checks](docs/DATA_CARD.md) ·
[Alert procedure](docs/alert_procedure.md) · [Security and traceability](docs/SECURITY.md)

## Data licence

Breast Cancer Wisconsin (Diagnostic), W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine
Learning Repository, [doi.org/10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B), CC BY 4.0.

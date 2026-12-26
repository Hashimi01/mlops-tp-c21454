# MLOps labs: from a notebook to a monitored service

Labs of the module **Data Engineering & MLOps** (Master MLDS, University of Nouakchott, 2026–2027).
Seven labs, one system: each lab adds a brick to the same project.

| | |
|---|---|
| **Student** | Hashimi |
| **Student number** | C21454 |
| **Use case** | Binary classification, Breast Cancer Wisconsin (569 rows, 30 features) |

> **Status: work in progress.** The code of the labs is here; tests, evidence and reports are being added.

| Lab | Subject | Where |
|---|---|---|
| TP 1 | Project structure, MLflow tracking | `src/experiments.py` |
| TP 2 | Reproducible pipeline with DVC | `dvc.yaml`, `params.yaml`, `src/` |
| TP 3 | Automated tests, CI | `tests/`, `.github/workflows/` |
| TP 4 | Model registry, validation, promotion | `registry/` |
| TP 5 | FastAPI, Docker, Compose | `app/`, `Dockerfile`, `compose.yaml` |
| TP 6 | Monitoring and drift | `monitoring/`, `src/drift.py` |
| TP 7 | End-to-end pipeline | `pipeline.py` |

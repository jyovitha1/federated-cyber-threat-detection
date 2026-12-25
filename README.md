# FEDSHIELD — Federated Learning Based Collaborative Cyber Threat Detection for Distributed Networks

[![Tests](https://github.com/jyovitha1/federated-cyber-threat-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/jyovitha1/federated-cyber-threat-detection/actions/workflows/tests.yml)

A complete B.Tech AIML mini project that trains one intrusion-detection model across three
independent organizations **without moving their raw network traffic**. Each organization trains
locally with PyTorch; a Flower (gRPC) server combines the model updates with **Federated Averaging
(FedAvg)**; the resulting global model is served through a FastAPI + SQLite dashboard with live
training telemetry, detection, performance comparison and security alerts.

> **Privacy invariant:** raw flows stay inside the organization's process and folder. Only model
> parameter tensors and scalar metrics cross the federated boundary.

---

## 1. What is included

| Module | What it does |
|---|---|
| **Data silos** | Three simulated organizations (bank, hospital, cloud provider) with private, non-IID datasets |
| **Preprocessing** | Canonical 32-feature schema, missing-value imputation, infinite/duplicate cleanup, log1p + standard scaling, class-weighted training |
| **Local training** | PyTorch MLP (32 → 128 → 64 → 7) trained inside each silo |
| **Federated learning** | Real Flower gRPC server + 3 client subprocesses, weighted FedAvg, round-by-round metrics |
| **Central audit** | Disjoint 2,600-flow public reference set for server-side evaluation (never used for training) |
| **Detection** | Global model classifies flows, produces severity, threat score and alerts |
| **Dashboard** | 7 responsive pages: command center, organizations, training, detection, performance, security, architecture |
| **Persistence & export** | SQLite run history, model checkpoints, JSON result export |
| **Documentation** | Architecture, dataset guide, full project report, PPT content, viva Q&A |

Supported public datasets: **CICIDS2017** and **UNSW-NB15** (CSV import). The project also ships a
CICIDS-style synthetic generator so it runs immediately without downloads.

---

## 2. Quick start (Windows / Linux / macOS)

```bash
cd federated-cyber-threat-detection
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# CPU-only PyTorch (recommended for laptops)
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

python run.py
```

`python run.py` opens <http://127.0.0.1:8000>. On first start the app creates the database, three
synthetic silos and the audit holdout automatically.

### Run the complete demo

1. Open **Federated Learning → Run full demo** (local baseline, then 5 FedAvg rounds).
2. Wait for the round telemetry to finish (about 45–60 seconds on a normal laptop).
3. Open **Threat Detection**, choose a sample size and click **Analyze traffic**.
4. Review **Performance Analysis** and **Security Dashboard**.

### Headless / CLI alternative

```bash
python scripts/prepare_datasets.py --force   # regenerate the three silos + audit set
python scripts/run_federation.py --baseline  # 8-epoch local baselines + 5-round FedAvg
```

Other useful commands:

```bash
python run.py --port 8080 --no-browser
python scripts/import_dataset.py --org 1 --source cicids2017 --file "C:\data\Wednesday-workingHours.pcap_ISCX.csv"
python -m unittest discover -s tests -v
```

---

## 3. Results from the bundled run

Configuration: 3 organizations, 18,400 private flows, 5 FedAvg rounds × 3 local epochs,
batch size 128, Adam, lr = 0.001. Evaluation is on the **disjoint server audit holdout**
(2,600 flows, never used for training).

| Round | Global accuracy | Global F1 |
|---:|---:|---:|
| 1 | 99.46% | 99.41% |
| 2 | 99.77% | 99.77% |
| 3 | 99.81% | 99.80% |
| 4 | 99.96% | 99.96% |
| 5 | 99.96% | 99.96% |

Final global model on the audit holdout:

| Metric | Value |
|---|---:|
| Accuracy | **99.96%** |
| Macro precision | 99.93% |
| Macro recall | 99.99% |
| Macro F1 | **99.96%** |
| ROC-AUC (macro, OvR) | 100.00% |
| Attack recall | 100.00% |
| Cross-entropy loss | 0.0012 |

Local-only baselines versus the federated model, both scored on each organization's own held-out split:

| Organization | Local accuracy | Federated accuracy | Delta |
|---|---:|---:|---:|
| Aegis National Bank | 99.76% | 100.00% | +0.24 pp |
| MediTrust Health Network | 99.44% | 100.00% | +0.56 pp |
| Nexora Cloud Systems | 99.85% | 99.93% | +0.07 pp |

Detection demo: 720 flows analysed, 337 attacks, 383 benign, all seven classes present,
9 severity-graded alerts.

> The synthetic benchmark is intentionally well-separated, so metrics saturate near 100%. That is
> useful for demonstrating the FL pipeline but not a claim about real-world accuracy. Importing
> CICIDS2017/UNSW-NB15 gives realistic 95–99% figures — see `docs/DATASET_SETUP.md`.

---

## 4. Architecture at a glance

```text
┌────────────────────┐   ┌────────────────────┐   ┌────────────────────┐
│ Aegis National Bank│   │ MediTrust Health   │   │ Nexora Cloud       │
│ private flows      │   │ private flows      │   │ private flows      │
│ local PyTorch      │   │ local PyTorch      │   │ local PyTorch      │
└─────────┬──────────┘   └─────────┬──────────┘   └─────────┬──────────┘
          │  model weights + metrics only (gRPC)            │
          └───────────────┬────────┴───────────────┬────────┘
                          ▼                        ▼
                 ┌──────────────────────────────────────┐
                 │  Flower server — weighted FedAvg     │
                 │  global model + audit evaluation     │
                 └──────────────────┬───────────────────┘
                                    ▼
                 ┌──────────────────────────────────────┐
                 │ FastAPI + SQLite + Jinja dashboard   │
                 │ detection · metrics · alerts · export│
                 └──────────────────────────────────────┘
```

Detailed diagrams, protocol sequence and module descriptions are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); the in-app page is `/architecture`.

---

## 5. Project structure

```text
federated-cyber-threat-detection/
├── run.py                       # dashboard launcher
├── requirements.txt
├── fl_core/                     # framework-independent ML + FL core
│   ├── schema.py                # 32 features, 7 classes, label maps, severity
│   ├── data.py                  # synthetic generator, CICIDS/UNSW loaders, preprocessing
│   ├── model.py                 # ThreatMLP, training/evaluation utilities
│   ├── client.py                # Flower NumPyClient (local training)
│   └── strategy.py              # TrackingFedAvg, audit evaluation, checkpoints
├── app/
│   ├── main.py                  # FastAPI pages + REST API
│   ├── database.py              # SQLite schema and connections
│   ├── repository.py            # all SQL queries and dashboard payloads
│   ├── schemas.py               # request models
│   ├── config.py                # paths and defaults
│   ├── services/
│   │   ├── datasets.py          # bootstrap/prepare/import orchestration
│   │   ├── training.py          # baseline + Flower subprocess orchestration
│   │   └── detection.py         # inference, severity, alerts
│   ├── templates/               # 7 Jinja page shells
│   └── static/                  # CSS design system, page JS, vendor assets, SVG diagram
├── scripts/
│   ├── prepare_datasets.py
│   ├── import_dataset.py
│   ├── run_federation.py
│   ├── fl_server.py
│   ├── fl_client.py
│   └── train_local.py
├── tests/                       # unit + integration tests
├── docs/                        # report, architecture, dataset guide, PPT, viva
├── data/                        # raw / processed / audit (generated at runtime)
└── storage/                     # SQLite DB, models, run artifacts, logs
```

---

## 6. How federated learning is implemented

1. The dashboard starts a **real Flower server subprocess** on a free localhost port.
2. One **client subprocess per organization** connects over gRPC and loads only its own dataset.
3. The server sends the current global weights; each client runs 3 local epochs and returns
   updated weights plus its sample count.
4. `TrackingFedAvg` computes a **sample-weighted average** of client weights and writes the round
   metrics to SQLite.
5. After aggregation the server evaluates the new global model on the audit holdout.
6. At the final round the global checkpoint (`storage/models/global_model.pt`) is saved and the
   detection service consumes it.

This is genuine federated learning, not a single-process simulation: three OS processes own the
three datasets, and the server never reads a client CSV.

---

## 7. REST API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | liveness/version |
| `GET /api/overview` | dashboard aggregate payload |
| `GET /api/organizations` · `/api/organizations/{id}` | silos and dataset details |
| `POST /api/organizations/{id}/prepare` | regenerate/import a silo dataset |
| `POST /api/training/baseline` | local-only baselines |
| `POST /api/training/federated` | federated run (`rounds`, `local_epochs`, …) |
| `POST /api/training/quickstart` | baseline + federated demo |
| `GET /api/training/active` | live stage, processes, events |
| `GET /api/training/runs` · `/api/training/runs/{id}` | run history and details |
| `POST /api/detection/run` | classify flows with the global model |
| `GET /api/detection/summary` · `/results` | detection aggregates and rows |
| `GET /api/performance` | audit metrics, comparison, rounds |
| `GET /api/security` · `/api/alerts` | threat analytics and alerts |
| `GET /api/export/results` | downloadable JSON of all results |

Interactive docs: <http://127.0.0.1:8000/docs>.

---

## 8. Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — diagrams, protocol, module responsibilities, privacy analysis
- [`docs/DATASET_SETUP.md`](docs/DATASET_SETUP.md) — synthetic data, CICIDS2017/UNSW-NB15 import, label mapping
- [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) — full report with methodology and measured results
- [`docs/PPT_CONTENT.md`](docs/PPT_CONTENT.md) — slide-by-slide presentation content and speaker notes
- [`docs/VIVA_QA.md`](docs/VIVA_QA.md) — 60 viva questions with concise answers

The same files are served in-app at `/documentation/<file>`.

---

## 9. Notes and troubleshooting

- **No internet required at demo time.** Bootstrap, Chart.js and fonts are vendored locally.
- **Port already in use:** `python run.py --port 8010`.
- **Training stuck / laptop slept:** restart the app; `recover_stale_runs()` marks orphaned runs as
  failed and the demo can be relaunched.
- **Reset everything:** `python scripts/prepare_datasets.py --reset --force`.
- **Slow CPU:** reduce rounds/epochs in the training form; results remain reproducible.
- **Real dataset import:** put the CSV anywhere and pass its path; do not copy it into the repo.
- **Windows PowerShell** blocks `pip.exe` in some labs; use `python -m pip` as shown above.

---

## 10. Sharing the demo (LAN / internet)

By default `python run.py` binds to `127.0.0.1`, which only accepts connections from this computer.
To let other devices (another laptop, a projector PC, phones) open the dashboard:

```bash
python run.py --public
```

The launcher binds to `0.0.0.0` and prints URLs such as `http://192.168.0.6:8000`. Open that on any
device on the same Wi-Fi/LAN. If it does not load remotely:

- allow Python through **Windows Defender Firewall → Private networks**, or add an inbound TCP rule
  for the chosen port;
- confirm both devices are on the same subnet and client isolation is off on the router.

For a temporary public URL (e.g. a reviewer on another network), use a tunnel instead of exposing
your machine:

```bash
cloudflared tunnel --url http://127.0.0.1:8000
# or: ngrok http 8000
```

**Security note:** the dashboard has no authentication (it is a single-user academic demo). Anyone
with the URL can start training, run detection and acknowledge alerts. Use LAN access or a short-lived
tunnel during the presentation only, and close it afterwards. Flower traffic itself stays on
localhost; only the web UI is exposed.

---

## 11. Academic use

This repository is intended as a B.Tech 3rd-year AIML mini-project submission. You may reuse the
code and documents for your own coursework with attribution (MIT License — see `LICENSE`). The
synthetic benchmark is for demonstration; always report real-dataset metrics separately and never
present them as production accuracy.

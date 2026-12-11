# Federated Learning-Based Collaborative Cyber Threat Detection for Distributed Networks

**Project Report — B.Tech (AI & ML), 3rd Year Mini Project**

| | |
|---|---|
| **Project title** | Federated Learning-Based Collaborative Cyber Threat Detection for Distributed Networks |
| **System name** | FEDSHIELD v1.0.0 |
| **Domain** | Artificial Intelligence & Machine Learning, Cyber Security |
| **Student name** | _<fill in>_ |
| **Roll number** | _<fill in>_ |
| **Guide** | _<fill in>_ |
| **Department / College** | _<fill in>_ |
| **Academic year** | 2026–27 |

---

## Abstract

Network intrusion detection models improve when they are trained on diverse attack traffic, but
organizations cannot share raw packet captures because they contain personal data, internal
addresses and regulated records. This project implements **FEDSHIELD**, a privacy-preserving
collaborative intrusion-detection prototype based on **federated learning (FL)**. Three simulated
organizations hold separate, non-identically distributed flow datasets. A real **Flower gRPC server**
coordinates a **PyTorch** multi-layer perceptron across three client processes; only model parameters
and scalar metrics leave a silo, and the server combines them with **Federated Averaging (FedAvg)**.
The aggregated model is evaluated on a disjoint 2,600-flow audit holdout and served through a FastAPI
+ SQLite dashboard with live round telemetry, detection, per-class performance, security alerts and
JSON export.

On the bundled synthetic benchmark, the global model reached **99.96% accuracy** and **99.96% macro
F1** after five rounds, with **100% attack recall**. Compared with stand-alone local models on each
silo's own held-out split, federation improved accuracy for all three organizations (+0.07 to +0.56
percentage points). The system also supports importing the real **CICIDS2017** and **UNSW-NB15**
datasets through a unified 32-feature, seven-class schema. The result is a complete, reproducible
academic prototype that demonstrates the full FL lifecycle — private local training, secure
aggregation, global evaluation and operational threat reporting — on a single laptop without a
cloud account.

**Keywords:** federated learning, FedAvg, Flower, PyTorch, intrusion detection, CICIDS2017,
UNSW-NB15, privacy-preserving machine learning, cyber threat intelligence.

---

## Table of Contents

1. Introduction
2. Literature Survey
3. Problem Statement and Objectives
4. System Requirements and Technology Stack
5. System Design and Architecture
6. Implementation
7. Dataset Preparation and Preprocessing
8. Experiments and Results
9. Testing and Validation
10. Discussion, Limitations and Future Work
11. Conclusion
12. References
Appendix A — Run Commands
Appendix B — API Summary
Appendix C — Measured Run Artifacts

---

## 1. Introduction

### 1.1 Background

Modern organizations operate distributed networks that generate millions of flow records per day.
Machine-learning-based intrusion detection systems (IDS) can recognise known and unknown attacks from
these records, but their quality depends on the diversity of the training data. A bank sees payment
fraud and credential attacks; a hospital sees infected clinical workstations; a cloud provider sees
scanning and botnet traffic. A model trained in only one silo has a narrow view and generalises
poorly to attacks it has never observed.

The obvious solution — upload all data to a central server — is usually impossible. Traffic captures
contain source and destination IP addresses, internal hostnames, user behaviour and sometimes
credentials. Regulations such as GDPR, HIPAA and India's DPDP Act restrict such sharing, and
organizations are commercially unwilling to reveal their network topology to competitors.

### 1.2 Federated learning as a solution

Federated learning turns the problem around: instead of moving data to the model, it moves the model
to the data. Each participant trains locally and sends only a model update. A server averages the
updates and returns the improved global model. The raw records never leave the participant.

FEDSHIELD applies this idea to multi-class network threat detection. It simulates three independent
organizations on one machine, but uses **separate operating-system processes and a real gRPC server**,
so the privacy boundary is genuine rather than a software fiction.

### 1.3 Scope of the project

The project covers:

- three simulated data silos with non-IID class distributions;
- a canonical feature and label schema shared by CICIDS2017 and UNSW-NB15;
- local PyTorch training with class-imbalance handling;
- real Flower-based FedAvg with sample-weighted aggregation;
- server-side evaluation on a disjoint audit holdout;
- a detection service that classifies flows and raises severity-graded alerts;
- a seven-page responsive dashboard with charts, tables, live polling and export;
- documentation for architecture, datasets, report, presentation and viva.

Out of scope: production authentication, secure aggregation, differential privacy, real packet
capture, and deployment to multiple physical machines (the design supports it, but the demo runs on
localhost).

---

## 2. Literature Survey

**McMahan et al. (2017)** introduced Federated Averaging, showing that averaging locally trained
weights can match centralised training while keeping data on devices. FEDSHIELD uses the same
sample-weighted update rule.

**Bonawitz et al. (2019)** described Google's production FL system and highlighted challenges in
communication, stragglers and privacy. The present prototype addresses orchestration and
observability, while leaving secure aggregation for future work.

**Sharafaldin et al. (2018)** published CICIDS2017, a flow-based IDS benchmark with benign traffic
and attacks such as DoS, DDoS, port scanning, brute force, web attacks, botnet and infiltration.
Its flow statistics match the feature family used here.

**Moustafa and Slay (2015)** introduced UNSW-NB15, which provides modern mixed attack traffic and a
different feature set. Supporting both datasets required a canonical mapping layer.

**Flower (Beutel et al., 2020–)** is a framework-agnostic FL library. Its `NumPyClient` abstraction
allows any ML framework to participate; FEDSHIELD uses PyTorch inside Flower clients.

**Related FL-IDS work** often reports that collaboration improves rare-attack detection, but many
student projects only simulate averaging in a single process. A key contribution of this project is
an honest, inspectable implementation with real subprocesses, real gRPC and persisted per-round
evidence.

---

## 3. Problem Statement and Objectives

### 3.1 Problem statement

Design and implement a working system that allows multiple organizations to collaboratively train a
cyber-threat detection model **without sharing raw network data**, and present the training process,
global model quality and resulting detections in an understandable dashboard suitable for academic
evaluation.

### 3.2 Objectives

1. Simulate at least three independent organizations with private, non-IID datasets.
2. Preprocess heterogeneous IDS data into a common feature space with missing-value and
   class-imbalance handling.
3. Train a local deep-learning classifier inside each silo.
4. Aggregate local updates with FedAvg using a real FL framework.
5. Evaluate the global model on data that no participant trained on.
6. Detect and prioritise threats with severity and alerting.
7. Visualise training, performance and security information in a responsive dashboard.
8. Provide reproducible commands, documentation and test evidence.

### 3.3 Functional requirements

- Register and prepare organizations; show dataset statistics.
- Start a baseline or federated training job and follow it live.
- Persist runs, rounds, client metrics and evaluations.
- Run detection with the latest global model.
- Filter detections and acknowledge alerts.
- Export results as JSON.
- Recover gracefully from crashes and prevent concurrent jobs.

### 3.4 Non-functional requirements

- Runs offline on CPU.
- One-command start, no Docker or cloud dependency.
- Deterministic seeds for reproducible experiments.
- Clear modular code suitable for viva explanation.
- Responsive UI usable on a projector and a phone.

---

## 4. System Requirements and Technology Stack

### 4.1 Hardware

| Component | Minimum | Recommended |
|---|---|---|
| CPU | 2 cores | 4+ cores |
| RAM | 4 GB | 8 GB |
| Disk | 2 GB free | 5 GB free |
| GPU | not required | not required (CPU build) |

### 4.2 Software

| Layer | Technology | Version |
|---|---|---|
| Language | Python | 3.12 (3.10+) |
| Deep learning | PyTorch (CPU) | 2.6.0 |
| Federated learning | Flower | 1.13.0 |
| ML utilities | scikit-learn | 1.5.0 |
| Data | NumPy, pandas | 1.26.4 / 2.2.2 |
| Backend | FastAPI, Uvicorn | 0.111.0 / 0.29.0 |
| Templates | Jinja2 | 3.1.6 |
| Database | SQLite (stdlib) | 3 |
| Frontend | HTML5, CSS3, vanilla JS, Bootstrap 5.3.3, Chart.js 4.4.4 | vendored |

No Node.js build step is required; the browser loads static assets directly.

---

## 5. System Design and Architecture

### 5.1 Layered view

```text
Presentation   Jinja pages + CSS design system + Chart.js + polling JS
API            FastAPI routes, request validation, JSON payloads
Services       dataset bootstrap, training orchestration, detection
FL core        Flower client/strategy, FedAvg, audit evaluation
ML core        PyTorch MLP, training loop, metrics
Data core      loaders, synthetic generator, preprocessor, schema
Persistence    SQLite + model/run artifacts on disk
```

### 5.2 Deployment view

Three client processes and one server process run on localhost. Each client is started with an
organization id and reads only that organization's prepared tensors. The server is started on a free
port chosen at runtime. A background thread in the FastAPI process supervises the subprocesses and
streams their logs to disk. The dashboard reads training state from SQLite rather than from process
memory, so it survives page reloads.

### 5.3 Data flow

1. Raw CSV or synthetic generator produces organization-specific flows.
2. Labels are mapped to the seven-class taxonomy.
3. Numeric cleaning, median imputation, duplicate removal and derived features are applied.
4. A shared preprocessor (fit on a public reference set) transforms features.
5. Data is split into train/test tensors inside the silo.
6. Clients train locally and send weights to the server.
7. FedAvg produces a global model; the server evaluates it on the audit set.
8. The checkpoint is saved; the detection service loads it and classifies flows.
9. Detections and alerts are written to SQLite and rendered by the dashboard.

### 5.4 Unified schema

Thirty raw features cover duration, packet/byte counts, rates, inter-arrival statistics, packet-size
statistics, TCP flags, ratios, active/idle time and sub-flow bytes. Two engineered features —
`bytes_per_packet` and `fwd_bwd_packet_ratio` — complete a 32-dimensional input vector. Seven output
classes are used: Normal, DoS/DDoS, Port Scan, Brute Force, Web Attack, Bot, Infiltration.

Mapping both public datasets into this schema is what allows a hospital using UNSW-NB15 and a bank
using CICIDS2017 to contribute to one model.

### 5.5 Model

```text
32 → Dense(128) → LayerNorm → ReLU → Dropout(0.15)
   → Dense(64)  → LayerNorm → ReLU → Dropout(0.075)
   → Dense(7)   → softmax (at inference)
```

Class-weighted cross-entropy compensates for rare attacks. Adam with learning rate 0.001 and gradient
clipping is used. The network has roughly 13,000 parameters, which trains in seconds on a laptop CPU.

### 5.6 FedAvg

Each client *k* returns weights *wₖ* and sample count *nₖ*. The server computes:

```text
w(t+1) = Σₖ (nₖ / Σⱼ nⱼ) · wₖ
```

The subclass `TrackingFedAvg` wraps Flower's strategy to persist round metrics, patch per-round rows
and run the audit evaluation. The aggregation formula itself is unchanged.

### 5.7 Database design

Nine tables model the domain: organizations, datasets, training_runs, rounds, org_rounds, model_evals,
detections, alerts and run_events. JSON columns store per-class metrics and confusion matrices.
Foreign keys cascade, WAL mode allows concurrent reads, and indexes cover run/batch/status lookups.

### 5.8 Privacy boundary

The server has no dataset path for any client. Client processes load private tensors, train, and send
only parameter arrays and scalar metrics. The audit holdout is a separate public-reference set. This
is the core privacy property demonstrated by the project.

---

## 6. Implementation

### 6.1 Module 1 — Organization and dataset management

`ORG_CATALOG` defines three silos with distinct priors:

| Organization | Sector | Flows | Dominant attacks |
|---|---|---:|---|
| Aegis National Bank | Banking | 6,200 | DoS, Brute Force, Web |
| MediTrust Health Network | Healthcare | 5,400 | Infiltration, Bot, Web |
| Nexora Cloud Systems | Cloud | 6,800 | Port Scan, DoS, Bot |

Each is generated with a fixed seed, missing values and realistic overlap. The dashboard can
regenerate a silo, switch it to a real CSV, or delete it (minimum two silos enforced).

### 6.2 Module 2 — Preprocessing

The `FlowPreprocessor` performs median imputation, log1p transformation of heavy-tailed features and
standardisation. It is fit once on a public reference sample and serialized. Training and audit data
use the same object, preventing feature-space drift.

### 6.3 Module 3 — Local training

`ThreatClient` implements `fit` and `evaluate`. `fit` trains for the requested epochs and returns
weights, sample count and local metrics. `evaluate` scores the received global weights on the silo's
test split and returns loss, accuracy and macro F1. A separate `train_local.py` produces the
stand-alone baseline with the same model and training function.

### 6.4 Module 4 — Federated aggregation

The training manager starts `fl_server.py` and three `fl_client.py` processes. The server uses a
custom strategy with `fraction_fit = 1.0` (all three silos participate) and minimum clients equal to
the number of prepared organizations. Round timing, client metrics and events are written to SQLite.

### 6.5 Module 5 — Global evaluation

After each aggregation, the server evaluates the global model on the audit holdout: accuracy, macro
precision/recall/F1, ROC-AUC (one-vs-rest), attack-only precision/recall/F1, per-class metrics and a
confusion matrix. The final evaluation is stored as `global_audit`; per-silo evaluations are stored as
`global` and `local`.

### 6.6 Module 6 — Detection and alerting

The detection service loads `global_model.pt`, samples flows from each selected silo's test split,
applies the shared preprocessor and predicts a class and confidence. Severity is derived from the
class risk weight and confidence (Critical/High/Medium/Low/Info), and a 0–100 threat score is
computed. Detections are stored individually; aggregated alerts are created for serious categories.
Analysts can acknowledge alerts from the security page.

### 6.7 Module 7 — Dashboard and reporting

Seven pages share a dark security-operations design system:

1. **Command Center** — KPIs, convergence chart, threat mix, organization cards, recent detections,
   alerts and event feed.
2. **Organizations** — dataset composition, readiness, source switching.
3. **Federated Learning** — run form, live stage/processes, round telemetry, run history.
4. **Threat Detection** — analysis controls, class/severity/org charts, filterable result table.
5. **Performance** — audit scorecard, local-vs-global comparison, round curves, per-class metrics,
   confusion matrix.
6. **Security** — alert queue, severity mix, timeline, top sources, class distribution.
7. **Architecture** — diagrams, module explanations, formulas, documentation links, runtime panel.

Charts use Chart.js with graceful empty states that preserve the canvas, so a page can start empty
and recover when polling later returns data.

---

## 7. Dataset Preparation and Preprocessing

### 7.1 Default synthetic benchmark

A CICIDS-style generator produces correlated flow statistics per class using log-normal noise,
class-specific protocol/port mixes and organization-specific class priors. Packet metadata (flow id,
source/destination IP, protocol, timestamps, ground-truth label) is added for the detection table.
About 1.2% of numeric values are dropped to simulate missing data; the preprocessor imputes them.

The synthetic set is deliberately separable, which is why the demo reaches near-perfect scores. It
is a pipeline benchmark, not a claim about production detection.

### 7.2 Real datasets

CICIDS2017 CSVs are read with tolerant encoding and malformed-line skipping. Column names are
normalised and mapped to canonical features. Labels are mapped from sub-attacks
(FTP-Patator, SSH-Patator, DoS Hulk, DDoS, PortScan, Bot, Web Attack variants, Infiltration) to the
seven classes. UNSW-NB15 is mapped from `attack_cat`, with seconds converted to microseconds and
missing rate/interval features derived.

### 7.3 Missing values and imbalance

- `inf` and `-inf` become missing.
- Numeric coercion failures become missing.
- Median imputation per feature.
- Duplicate rows removed.
- Inverse-frequency class weights in the loss.
- Stratified splits when possible.

### 7.4 Audit holdout

A separate 2,600-flow set is generated and transformed with the shared preprocessor. It is never used
for training or aggregation. Server-side metrics therefore measure generalisation to unseen flows
from the same public distribution.

---

## 8. Experiments and Results

### 8.1 Experimental setup

| Parameter | Value |
|---|---|
| Organizations | 3 |
| Private training flows | 14,720 (80% of 18,400) |
| Audit holdout | 2,600 flows |
| FedAvg rounds | 5 |
| Local epochs per round | 3 |
| Batch size | 128 |
| Optimizer / LR | Adam / 0.001 |
| Baseline epochs | 8 |
| Hardware | CPU-only laptop |
| Random seeds | fixed (data, model, split) |

### 8.2 Convergence

| Round | Global accuracy | Global F1 | Global loss | Round time |
|---:|---:|---:|---:|---:|
| 1 | 99.46% | 99.41% | 0.0529 | 12.6 s |
| 2 | 99.77% | 99.77% | 0.0085 | 2.1 s |
| 3 | 99.81% | 99.80% | 0.0056 | 2.0 s |
| 4 | 99.96% | 99.96% | 0.0020 | 2.0 s |
| 5 | 99.96% | 99.96% | 0.0012 | 2.0 s |

Round 1 includes model initialisation and client startup, hence the longer duration. Loss falls by
more than an order of magnitude, and accuracy stabilises by round 4.

### 8.3 Final audit metrics

| Metric | Value |
|---|---:|
| Accuracy | 99.9615% |
| Macro precision | 99.9323% |
| Macro recall | 99.9871% |
| Macro F1 | 99.9596% |
| ROC-AUC (macro, OvR) | 100.0000% |
| Attack precision | 99.9330% |
| Attack recall | 100.0000% |
| Attack F1 | 99.9665% |
| Cross-entropy loss | 0.001195 |
| Audit flows | 2,600 |

### 8.4 Per-class audit performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 100.00% | 99.91% | 99.95% | 1,109 |
| DoS/DDoS | 100.00% | 100.00% | 100.00% | 266 |
| Port Scan | 100.00% | 100.00% | 100.00% | 238 |
| Brute Force | 100.00% | 100.00% | 100.00% | 226 |
| Web Attack | 100.00% | 100.00% | 100.00% | 273 |
| Bot | 99.53% | 100.00% | 99.76% | 210 |
| Infiltration | 100.00% | 100.00% | 100.00% | 278 |

The only confusion is one benign flow predicted as Bot (Normal recall 99.91%). All attack classes are
fully recalled on this benchmark.

### 8.5 Local-only baseline versus federated model

Both models are scored on the same silo-specific held-out split. The baseline is trained for eight
epochs on one silo; the federated model is the shared global model after five rounds.

| Organization | Local baseline acc. | Local baseline F1 | Federated acc. | Federated F1 | Delta acc. |
|---|---:|---:|---:|---:|---:|
| Aegis National Bank | 99.7581% | 99.5236% | 100.0000% | 100.0000% | +0.2419 pp |
| MediTrust Health Network | 99.4444% | 99.3699% | 100.0000% | 100.0000% | +0.5556 pp |
| Nexora Cloud Systems | 99.8529% | 99.6387% | 99.9265% | 99.7104% | +0.0736 pp |

Federation helps every silo, with the largest gain for the hospital, whose local data is dominated by
Infiltration and Bot and lacks some attack variety. The gain is small because the synthetic
benchmark is already easy; on harder real data the collaboration effect is expected to be larger.

### 8.6 Detection demonstration

A detection batch analysed 720 flows (240 per organization):

| Item | Value |
|---|---:|
| Flows analysed | 720 |
| Attacks | 337 |
| Benign | 383 |
| Alerts created | 9 |
| Classes present | 7 |

| Class | Flows |
|---|---:|
| Normal | 383 |
| DoS/DDoS | 71 |
| Bot | 61 |
| Web Attack | 59 |
| Port Scan | 52 |
| Brute Force | 50 |
| Infiltration | 44 |

Severity distribution: 115 Critical, 170 High, 52 Medium, 383 Info. The console exposes every
detection with source/destination IP, protocol, predicted class, confidence, severity and threat
score.

### 8.7 Interpretation

The results confirm that the FL pipeline learns a single coherent model from heterogeneous silos:
the audit loss decreases monotonically, the model generalises to unseen flows, and every silo's own
holdout improves or stays equal. Because the synthetic data is well separated, the absolute numbers
are optimistic; the meaningful evidence is the convergence trend, the per-round persistence, the
local-vs-global improvement and the successful multi-process orchestration.

---

## 9. Testing and Validation

### 9.1 Automated tests

`python -m unittest discover -s tests -v` covers:

- schema integrity (32 unique features, 7 classes, label mapping, severity bounds);
- synthetic generation (row count, columns, label validity, missing metadata);
- preprocessing (finite tensors, train/test shapes, shared transform consistency);
- model training (loss decreases, accuracy above chance, parameter round-trip);
- repository payloads on a temporary database (organizations, runs, rounds, overview/performance).

### 9.2 Manual/UI validation

- All seven pages return HTTP 200 and render with zero console errors.
- Charts draw after data arrives and show empty states before training.
- No horizontal overflow at desktop and mobile widths.
- Training subprocesses appear and disappear correctly in the live panel.
- Cancellation marks the run as cancelled; stale runs are recovered after restart.
- Detection filters, alert acknowledgement and JSON export work.
- Architecture SVG and documentation links resolve.

### 9.3 Failure handling

- A busy manager rejects a second training job with HTTP 409.
- Missing dataset triggers bootstrap or a clear import error.
- A crashed server marks the run failed instead of leaving it running forever.
- Database errors return HTTP 500 JSON instead of an HTML stack trace.
- Empty chart data does not destroy the canvas, so later polling can draw normally.

---

## 10. Discussion, Limitations and Future Work

### 10.1 Why the design is appropriate

- **Privacy:** raw records never leave the silo process; the server only sees tensors.
- **Realism:** three OS processes, real gRPC, sample-weighted aggregation, non-IID data.
- **Interpretability:** every round and client metric is persisted and visible, which is essential
  for an academic demo and viva.
- **Portability:** CPU-only, offline assets, one command.

### 10.2 Limitations

1. **Synthetic benchmark saturation.** Near-100% metrics reflect easily separable generated data,
   not real-world performance.
2. **No secure aggregation or differential privacy.** Model updates could leak information under
   sophisticated inversion attacks.
3. **Trusted server.** The aggregator is assumed honest; poisoning and free-riding are not defended.
4. **No authentication.** The dashboard is a single-user demo; production needs RBAC and TLS.
5. **Single machine.** The architecture supports multiple hosts, but the demo runs on localhost.
6. **Tabular MLP only.** Sequence models (LSTM/Transformer) or graph models could capture richer
   temporal structure.
7. **Fixed taxonomy.** Novel attacks outside the seven classes are forced into the closest class.

### 10.3 Future work

- Add DP-SGD or update-level noise with a privacy budget.
- Implement secure aggregation (masking/shamir) and robust aggregation (median, trimmed mean, Krum).
- Add TLS/mTLS, client attestation and signed checkpoints.
- Evaluate on full CICIDS2017 and UNSW-NB15 with cross-dataset transfer.
- Add concept-drift detection and continual learning.
- Add authentication, multi-user alert workflows and email/webhook notifications.
- Package with Docker Compose and deploy clients on separate machines.
- Add explainability (SHAP/feature attribution) to the detection detail view.

---

## 11. Conclusion

FEDSHIELD demonstrates a complete, working federated cyber-threat detection system. Three simulated
organizations train PyTorch models on private, non-IID flow data; a real Flower gRPC server aggregates
them with FedAvg; the global model is evaluated on a disjoint audit set and reaches 99.96% accuracy
and F1 on the bundled benchmark; and a FastAPI + SQLite dashboard makes the whole lifecycle visible,
from round telemetry to severity-graded alerts. The project meets its objectives: it is
privacy-preserving by construction, modular enough for evaluation, reproducible on a laptop and
extensible to real CICIDS2017/UNSW-NB15 data. Its limitations — synthetic saturation, no secure
aggregation and no authentication — are stated explicitly and form a clear roadmap for a larger
project.

---

## 12. References

1. McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. *AISTATS*.
2. Bonawitz, K., et al. (2019). Towards Federated Learning at Scale: System Design. *MLSys*.
3. Beutel, D. J., et al. (2020). Flower: A Friendly Federated Learning Research Framework. *arXiv:2007.14390*.
4. Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. *ICISSP*.
5. Moustafa, N., & Slay, J. (2015). UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems. *MilCIS*.
6. Lashkari, A. H., et al. (2017). Characterization of Tor Traffic using Time-based Features. *ICISSP*.
7. PyTorch documentation — <https://pytorch.org/docs>
8. Flower documentation — <https://flower.ai/docs>
9. FastAPI documentation — <https://fastapi.tiangolo.com>
10. CICIDS2017 dataset — <https://www.unb.ca/cic/datasets/ids-2017.html>
11. UNSW-NB15 dataset — <https://research.unsw.edu.au/projects/unsw-nb15-dataset>

---

## Appendix A — Run Commands

```bash
# install (CPU-only)
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# start dashboard
python run.py

# prepare / reset data
python scripts/prepare_datasets.py --force
python scripts/prepare_datasets.py --reset --force

# full experiment from CLI
python scripts/run_federation.py --baseline --rounds 5 --epochs 3

# import real data
python scripts/import_dataset.py --org 1 --source cicids2017 --file "C:\data\Wednesday-workingHours.pcap_ISCX.csv"

# tests
python -m unittest discover -s tests -v
```

## Appendix B — API Summary

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | health check |
| GET | `/api/overview` | dashboard aggregate |
| GET | `/api/organizations` | list silos |
| GET | `/api/organizations/{id}` | silo detail |
| POST | `/api/organizations/{id}/prepare` | regenerate dataset |
| POST | `/api/organizations/{id}/dataset-source` | import real CSV |
| POST | `/api/training/baseline` | local baselines |
| POST | `/api/training/federated` | federated run |
| POST | `/api/training/quickstart` | baseline + federated |
| GET | `/api/training/active` | live job status |
| GET | `/api/training/runs/{id}` | run detail |
| POST | `/api/training/runs/{id}/cancel` | cancel |
| POST | `/api/detection/run` | run inference |
| GET | `/api/detection/summary` | detection aggregates |
| GET | `/api/detection/results` | detection rows |
| GET | `/api/performance` | comparison + audit |
| GET | `/api/security` | security analytics |
| POST | `/api/alerts/{id}/acknowledge` | acknowledge alert |
| GET | `/api/export/results` | JSON export |

## Appendix C — Measured Run Artifacts

- Federated run: `#2`, 5/5 rounds, completed.
- Baseline run: `#1`, 8 epochs per silo, completed.
- Audit evaluation: `model_evals` id 4, 2,600 flows.
- Detection batch: `82a877a0ef`, 720 flows, 9 alerts.
- Checkpoint: `storage/models/global_model.pt` (+ `.json` metadata).
- Per-run artifacts: `storage/runs/run_2/summary.json`, `history.json`, client JSON files.
- Database: `storage/fedsentinel.db`.
- Export: <http://127.0.0.1:8000/api/export/results>.

> _Replace the placeholder student/guide fields on the title page before submission._

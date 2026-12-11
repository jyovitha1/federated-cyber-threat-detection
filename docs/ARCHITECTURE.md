# FEDSHIELD — System Architecture

**Project:** Federated Learning-Based Collaborative Cyber Threat Detection for Distributed Networks
**Stack:** Python 3.12 · PyTorch 2.6 · Flower 1.13 · FastAPI 0.111 · SQLite · Jinja2 · Chart.js

---

## 1. Problem and design goals

Network intrusion detection works best when it sees many attack types, but organizations cannot
pool raw packet captures: they contain customer IPs, internal topology, credentials and regulated
data. FEDSHIELD resolves this tension with **cross-silo federated learning**: every organization
trains on its own private flows, and only model updates are aggregated centrally.

Design goals:

1. **Privacy by construction** — raw flows never leave the client process or silo folder.
2. **Real federation** — separate OS processes and a real Flower gRPC server, not a loop in one script.
3. **Heterogeneous data** — a canonical 32-feature schema lets CICIDS2017 and UNSW-NB15 silos contribute to the same model.
4. **Non-IID realism** — each organization has a different class distribution and sample count.
5. **Observability** — every round, client metric, detection and alert is persisted and visible in the dashboard.
6. **Lab-friendly** — CPU-only, offline assets, one command to start, no Docker or cloud account.

---

## 2. High-level architecture

```mermaid
flowchart LR
    subgraph S1["Silo 1 — Aegis National Bank"]
        D1[(Private flows<br/>6,200)] --> P1[Preprocessor<br/>32 features]
        P1 --> C1[PyTorch client<br/>3 local epochs]
    end
    subgraph S2["Silo 2 — MediTrust Health"]
        D2[(Private flows<br/>5,400)] --> P2[Preprocessor]
        P2 --> C2[PyTorch client]
    end
    subgraph S3["Silo 3 — Nexora Cloud"]
        D3[(Private flows<br/>6,800)] --> P3[Preprocessor]
        P3 --> C3[PyTorch client]
    end

    C1 -- "weights + n" --> AGG
    C2 -- "weights + n" --> AGG
    C3 -- "weights + n" --> AGG
    AGG["Flower gRPC server<br/>weighted FedAvg<br/>round tracking"]
    AGG -- "global weights" --> C1
    AGG -- "global weights" --> C2
    AGG -- "global weights" --> C3

    AGG --> AUDIT["Audit evaluation<br/>2,600 disjoint flows"]
    AGG --> CKPT[(global_model.pt)]
    CKPT --> API["FastAPI service<br/>detection + REST"]
    DB[(SQLite<br/>runs, rounds,<br/>detections, alerts)] --- API
    API --> UI["Dashboard<br/>7 pages · Chart.js"]
```

The **privacy boundary** runs between the client boxes and the aggregator. Model weights are the only
high-dimensional objects that cross it; metrics are scalars.

A static, presentation-ready version of this diagram is also available at
`app/static/img/architecture.svg` and on the in-app `/architecture` page.

---

## 3. Component responsibilities

| Layer | Component | Responsibility |
|---|---|---|
| Data | `fl_core/schema.py` | Canonical feature list, class taxonomy, CICIDS/UNSW label maps, severity and threat scoring |
| Data | `fl_core/data.py` | Synthetic non-IID generator, real CSV loaders, cleaning, imputation, shared preprocessor, train/test split, audit set |
| ML | `fl_core/model.py` | `ThreatMLP`, parameter get/set, training loop, full evaluation (accuracy, P/R/F1, ROC-AUC, confusion matrix) |
| FL | `fl_core/client.py` | `ThreatClient(NumPyClient)`: `fit` trains locally, `evaluate` scores the current global weights |
| FL | `fl_core/strategy.py` | `TrackingFedAvg`: weighted aggregation, per-round DB writes, audit evaluation, checkpointing |
| FL runtime | `scripts/fl_server.py`, `scripts/fl_client.py` | Standalone entry points used as subprocesses |
| Orchestration | `app/services/training.py` | Starts/stops server and clients, picks a free port, streams logs, handles cancel/recovery |
| Data service | `app/services/datasets.py` | Bootstrap orgs, prepare/regenerate/import datasets, keep DB metadata in sync |
| Inference | `app/services/detection.py` | Loads global checkpoint, classifies flows, assigns severity/threat score, creates alerts |
| API | `app/main.py` | Page routes, JSON API, export, static/docs mounts |
| Persistence | `app/database.py`, `app/repository.py` | SQLite schema/connection and every query/payload used by the UI |
| UI | `app/templates`, `app/static` | Jinja shells, SOC design system, page controllers, Chart.js visualisations |

---

## 4. Data pipeline

```mermaid
flowchart LR
    RAW[Raw CSV / generator] --> MAP[Map labels to 7 classes]
    MAP --> DER[Add 2 derived features]
    DER --> CLEAN[Replace inf/NaN · drop duplicates]
    CLEAN --> SPLIT[Stratified train/test split]
    SPLIT --> LOG[log1p on heavy-tailed features]
    LOG --> SCALE[StandardScaler fitted on public reference]
    SCALE --> NPZ[org_train.npz / org_test.npz]
    NPZ --> CLIENT[Local PyTorch training]
    CLEAN --> AUDIT[(audit_holdout.csv<br/>public reference)]
```

### 4.1 Canonical feature space (32 dimensions)

30 raw flow statistics (duration, packet/byte counts, rate features, inter-arrival times, packet-size
statistics, TCP flag counts, ratios, active/idle time, sub-flow bytes) plus 2 engineered features:
`bytes_per_packet` and `fwd_bwd_packet_ratio`.

### 4.2 Unified threat taxonomy

| ID | Class | CICIDS2017 examples | UNSW-NB15 examples |
|---:|---|---|---|
| 0 | Normal | BENIGN | Normal |
| 1 | DoS/DDoS | DoS Hulk, DDoS, GoldenEye, Slowloris | DoS |
| 2 | Port Scan | PortScan | Reconnaissance, Analysis |
| 3 | Brute Force | FTP-Patator, SSH-Patator | Password |
| 4 | Web Attack | Brute Force, XSS, SQL Injection | Exploits, Fuzzers, XSS, SQL Injection |
| 5 | Bot | Bot | Generic |
| 6 | Infiltration | Infiltration | Worms, Shellcode, Backdoors |

Labels outside the taxonomy are dropped rather than forced into a wrong class.

### 4.3 Missing values and class imbalance

- `inf`/`-inf` are treated as missing; numeric coercion errors become `NaN`.
- Median imputation is performed per feature by the preprocessor.
- Duplicate rows are removed.
- The training loss uses **inverse-frequency class weights**, so rare Infiltration/Bot flows still
  influence the gradient.
- The train/test split is stratified when every present class has at least two samples.

### 4.4 Shared preprocessor

A single `FlowPreprocessor` is fitted on a public reference sample and serialized to
`data/processed/global_preprocessor.joblib`. Every silo and the audit set apply that same transform.
Without this, each silo would learn a different feature scaling and FedAvg would average
incompatible weights.

---

## 5. Model

```text
Input (32)
  → Linear(32, 128) → LayerNorm → ReLU → Dropout(0.15)
  → Linear(128, 64) → LayerNorm → ReLU → Dropout(0.075)
  → Linear(64, 7)
```

- Loss: class-weighted cross-entropy.
- Optimizer: Adam, lr 1e-3, gradient clipping at norm 5.
- Local training: 3 epochs per round, batch size 128.
- Parameters: roughly 13k — small enough to train on CPU in seconds, large enough to model
  non-linear flow interactions.
- The same `train_model` / `evaluate_model` functions are used for local baselines, client training
  and server audit evaluation, so results are directly comparable.

---

## 6. Federated protocol

```mermaid
sequenceDiagram
    participant UI as Dashboard
    participant M as TrainingManager
    participant S as Flower server
    participant C1 as Client 1
    participant C2 as Client 2
    participant C3 as Client 3
    participant DB as SQLite

    UI->>M: POST /api/training/federated
    M->>DB: create training_run
    M->>S: spawn fl_server.py (free port)
    M->>C1: spawn fl_client.py
    M->>C2: spawn fl_client.py
    M->>C3: spawn fl_client.py
    S->>DB: audit-evaluate initial model (round 0)
    loop each round r = 1..R
        S->>C1: global weights
        S->>C2: global weights
        S->>C3: global weights
        C1->>C1: 3 local epochs
        C2->>C2: 3 local epochs
        C3->>C3: 3 local epochs
        C1-->>S: weights, n1, local metrics
        C2-->>S: weights, n2, local metrics
        C3-->>S: weights, n3, local metrics
        S->>S: weighted FedAvg
        S->>DB: round metrics + per-org metrics
        S->>S: audit evaluation
    end
    S->>S: save global_model.pt
    S-->>M: finished
    M-->>UI: status completed
```

### 6.1 FedAvg update rule

For round *t*, client *k* has *nₖ* training samples and returns weights *wₖ*:

```text
w(t+1) = Σₖ (nₖ / Σⱼ nⱼ) · wₖ
```

Flower's `FedAvg` performs this weighted aggregation; `TrackingFedAvg` subclasses it to persist
metrics and evaluate the audit holdout without changing the aggregation math.

### 6.2 Why a disjoint audit set?

The server must report a number without seeing client data. It evaluates each new global model on a
public-reference holdout that no client trains on. Client-side `evaluate` results are also recorded
but are clearly labelled as local holdout metrics, not server truth.

### 6.3 Runtime management

- A free port is chosen with a temporary socket bind, avoiding collisions on shared lab machines.
- Server and client stdout/stderr are redirected to `storage/logs/run_<id>_<role>.log`.
- Cancellation sends `taskkill /T` on Windows or terminates the process group elsewhere.
- On startup, `recover_stale_runs()` marks runs left `running` by a crash as `failed`, so the UI
  never shows a phantom job.
- Only one training job is allowed at a time; the manager uses a re-entrant lock.

---

## 7. Persistence model

| Table | Rows represent |
|---|---|
| `organizations` | Silo identity, sector, dataset source, readiness |
| `datasets` | Per-org dataset metadata and paths |
| `training_runs` | One baseline or federated job, config and status |
| `rounds` | Global metrics per FedAvg round |
| `org_rounds` | Per-organization local metrics per round |
| `model_evals` | `local`, `global`, `global_audit` evaluation records incl. per-class/confusion JSON |
| `detections` | Individual flow predictions with confidence, severity, threat score |
| `alerts` | Aggregated security alerts with acknowledgement status |
| `run_events` | Human-readable training/event log |

Indexes cover run lookups, batch lookups, organization filters and alert status. Foreign keys cascade
on deletion. WAL mode allows the dashboard to read while the training thread writes.

---

## 8. API surface

Pages: `/`, `/organizations`, `/training`, `/detection`, `/performance`, `/security`, `/architecture`.

JSON API highlights:

- `GET /api/overview` — one aggregate payload for the command center.
- `POST /api/training/quickstart` — baseline + federated demo in one action.
- `GET /api/training/active` — polled every few seconds for stage, elapsed time, processes and events.
- `POST /api/detection/run` — runs inference and returns class/severity/org summaries.
- `GET /api/performance` — audit metrics, local-vs-global comparison, per-round series.
- `GET /api/security` — threat classes, severity, timeline, top sources, alerts.
- `GET /api/export/results` — full JSON export for the report appendix.

The frontend uses polling rather than WebSockets, which is more robust in college labs and survives
page refreshes and proxy restrictions.

---

## 9. Security and privacy analysis

### 9.1 What the design protects

- **Raw records** — never serialized to the server; the server has no dataset path for clients.
- **Local file paths** — stay in client configuration; only scalar metrics are returned.
- **Model ownership** — clients receive global weights but never upload their test data.
- **Audit isolation** — the server's benchmark is a separate generated/public set.

### 9.2 Residual risks (honest limitations)

- Model updates can leak information through **gradient inversion / membership inference**. The
  prototype does not implement secure aggregation, homomorphic encryption or differential privacy.
- The aggregator is trusted to compute the average honestly; a malicious server could probe updates.
- A malicious client could poison the global model (data/model poisoning). Robust aggregation
  (median, trimmed mean, Krum) is future work.
- The dashboard has **no authentication** because it is a single-user academic demo. A deployment
  would add OIDC/RBAC, TLS for gRPC and per-silo API tokens.
- The synthetic generator is not a substitute for real traffic; metrics on it are optimistic.

### 9.3 Future hardening

Differential privacy (DP-SGD or noise on updates), secure multi-party aggregation, update norm
clipping, client attestation, TLS/mTLS for gRPC, signed model checkpoints, and role-based access to
the alert console.

---

## 10. Key design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Flower gRPC subprocesses | Demonstrates real distributed FL and process isolation | More moving parts than an in-process simulation |
| Canonical 32-feature schema | Allows CICIDS and UNSW silos to share one model | Some dataset-specific signals are discarded |
| Shared public preprocessor | Keeps weights numerically compatible | Requires a representative public reference sample |
| Small MLP | CPU-friendly, fast demo, easy to explain | Less expressive than deep sequence models |
| SQLite | Zero setup, single file, easy to submit | Not concurrent at production scale |
| Synthetic default data | Works offline and reproducibly | Metrics saturate; must be labelled as synthetic |
| Polling UI | Robust on restricted networks | Slightly higher request volume than WebSockets |
| Jinja shells + vanilla JS | Understandable for evaluation, no build step | Less component reuse than a SPA framework |

---

## 11. Mapping to the seven project modules

1. **Data collection & silo simulation** — `data.py`, `ORG_CATALOG`, `prepare_datasets.py`.
2. **Preprocessing & feature engineering** — canonical schema, cleaning, imputation, scaling.
3. **Local threat model** — `ThreatMLP`, class-weighted training, local baselines.
4. **Federated aggregation** — Flower server, `TrackingFedAvg`, weighted averaging.
5. **Global evaluation** — audit holdout, per-class metrics, confusion matrix, ROC-AUC.
6. **Detection & alerting** — inference service, severity/threat score, alert generation.
7. **Visualization & reporting** — seven-page dashboard, charts, JSON export, documentation set.

---

## 12. Reproducibility checklist

- Python 3.10–3.12, CPU-only PyTorch, pinned versions in `requirements.txt`.
- Fixed seeds: organization data (1101/2202/3303), audit (9090), reference preprocessor (7777),
  training/client seed 42.
- Dataset bootstrap is deterministic; `--force` regenerates identical silos.
- Every run stores its configuration, round metrics and evaluation records in SQLite, and writes
  `summary.json`, `history.json` and the checkpoint under `storage/runs/run_<id>/`.

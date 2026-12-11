# FEDSHIELD — Presentation Content

**Federated Learning-Based Collaborative Cyber Threat Detection for Distributed Networks**

> 15 slides · target duration 10–12 minutes · demo cues included.
> Replace `<student name>`, `<roll number>`, `<guide>` and `<college>` before presenting.

---

## Slide 1 — Title

**Federated Learning-Based Collaborative Cyber Threat Detection for Distributed Networks**

- FEDSHIELD: Privacy-preserving collaborative IDS
- B.Tech (AI & ML) — 3rd Year Mini Project
- Presented by: `<student name>` (`<roll number>`)
- Guide: `<guide>` · `<college>` · 2026–27

**Speaker note:** "Our project lets banks, hospitals and cloud providers train one intrusion-detection
model together without sharing a single raw network flow."

---

## Slide 2 — The problem

**Cyber threat data is valuable but cannot be shared**

- Attacks are diverse; a single organization sees only a slice
- Raw flows contain IPs, internal topology, user behaviour, regulated data
- GDPR / HIPAA / DPDP restrict sharing
- Centralised data lakes create a single point of failure and trust
- Result: isolated models that miss attacks seen by peers

**Visual:** three isolated silos with a red "no raw data" barrier between them.

**Speaker note:** "The obvious fix — upload everything to one server — is exactly what compliance
teams forbid."

---

## Slide 3 — Why federated learning

**Move the model to the data, not the data to the model**

- Each organization trains locally on its private data
- Only model weights and scalar metrics are shared
- A server averages the updates (FedAvg)
- Everyone receives a stronger global model
- Raw records never leave the silo

**Formula:**

```text
w(t+1) = Σₖ (nₖ / Σⱼ nⱼ) · wₖ
```

**Speaker note:** "The server only sees numbers that describe the model, not the traffic."

---

## Slide 4 — Objectives

1. Simulate three independent, non-IID organizations
2. Build a shared 32-feature, 7-class data schema
3. Train local PyTorch threat models
4. Aggregate with real Flower gRPC + FedAvg
5. Evaluate on a disjoint audit holdout
6. Detect threats, assign severity and raise alerts
7. Present everything in a live dashboard
8. Keep it reproducible on a normal laptop

**Speaker note:** "Each objective maps to one module in the implementation."

---

## Slide 5 — System architecture

**Three silos → Flower server → global model → dashboard**

```text
Aegis Bank ─┐
MediTrust  ─┼─ gRPC ─→ Flower FedAvg ─→ global_model.pt ─→ FastAPI + SQLite ─→ Dashboard
Nexora     ─┘             │
                          └─ audit holdout (2,600 flows)
```

- Client processes own their datasets
- Server owns no organization data
- SQLite stores runs, rounds, detections, alerts
- Seven-page UI with Chart.js

**Visual:** use `app/static/img/architecture.svg` or the in-app `/architecture` page.

**Speaker note:** "This is not one script pretending to be federated; there are three client
processes and a real Flower server."

---

## Slide 6 — Data pipeline

**From raw flows to model-ready tensors**

1. Load synthetic flows or CICIDS2017 / UNSW-NB15 CSV
2. Map labels to 7 classes
3. Add 2 engineered features (32 total)
4. Replace inf/NaN, drop duplicates
5. Median imputation + log1p + standard scaling
6. Stratified train/test split per silo
7. Shared preprocessor keeps all silos compatible

| Dataset | Role |
|---|---|
| Synthetic CICIDS-style | default offline demo |
| CICIDS2017 | real flow benchmark |
| UNSW-NB15 | second real benchmark |

**Speaker note:** "A hospital on UNSW and a bank on CICIDS can still contribute to the same model."

---

## Slide 7 — Threat taxonomy

**Seven operational classes**

| Class | Example attacks |
|---|---|
| Normal | benign traffic |
| DoS/DDoS | Hulk, DDoS, Slowloris |
| Port Scan | reconnaissance |
| Brute Force | FTP/SSH password guessing |
| Web Attack | XSS, SQL injection |
| Bot | botnet C2 |
| Infiltration | internal spread, exfiltration |

- Class-weighted loss handles rare attacks
- Severity + 0–100 threat score for alerts

**Speaker note:** "We intentionally use a coarse taxonomy so labels from different datasets line up."

---

## Slide 8 — Local model

**Compact PyTorch MLP**

```text
Input 32 → 128 → 64 → 7
LayerNorm + ReLU + Dropout
Class-weighted cross-entropy
Adam, lr 0.001, gradient clipping
~13k parameters · CPU friendly
```

- 3 local epochs per federated round
- 8 epochs for the stand-alone baseline
- Same train/eval code for baseline, client and server → fair comparison

**Visual:** simple network diagram with 32/128/64/7 nodes.

---

## Slide 9 — Federated training flow

**One click launches a real deployment**

1. Choose rounds, local epochs, batch size, learning rate
2. Manager picks a free port
3. Spawns Flower server + 3 client subprocesses
4. Server sends global weights
5. Each client trains locally and returns weights + sample count
6. Weighted FedAvg produces the next global model
7. Server audits on 2,600 unseen flows
8. Final checkpoint saved for detection

**Speaker note:** "Every round and every client metric is written to SQLite, so the dashboard can
show live progress and we can audit the experiment later."

---

## Slide 10 — Dashboard tour (demo)

**Seven pages, one security-operations console**

- **Command Center** — KPIs, convergence, threat mix, alerts, events
- **Organizations** — silos, dataset composition, source switching
- **Federated Learning** — run form, live processes, telemetry, history
- **Threat Detection** — analyze flows, filters, result table
- **Performance** — audit scorecard, local vs global, confusion matrix
- **Security** — alert queue, severity, timeline, top sources
- **Architecture** — diagrams, modules, docs, runtime info

**Demo cue:** open the dashboard, run the full demo, switch to Training, then Detection, then
Performance.

---

## Slide 11 — Results: convergence

**Five FedAvg rounds, 2,600-flow audit holdout**

| Round | Accuracy | F1 |
|---:|---:|---:|
| 1 | 99.46% | 99.41% |
| 2 | 99.77% | 99.77% |
| 3 | 99.81% | 99.80% |
| 4 | 99.96% | 99.96% |
| 5 | 99.96% | 99.96% |

- Loss: 0.0529 → 0.0012
- Attack recall: 100%
- ROC-AUC: 100%

**Visual:** line chart from the dashboard's Performance page.

**Speaker note:** "Round 1 is slower because it includes startup; later rounds take about two
seconds."

---

## Slide 12 — Results: collaboration helps

**Local-only vs federated, same silo holdout**

| Organization | Local | Federated | Gain |
|---|---:|---:|---:|
| Aegis Bank | 99.76% | 100.00% | +0.24 pp |
| MediTrust Health | 99.44% | 100.00% | +0.56 pp |
| Nexora Cloud | 99.85% | 99.93% | +0.07 pp |

- Every silo improves or stays equal
- Largest gain for the most data-limited silo
- Detection demo: 720 flows, 337 attacks, 7 classes, 9 alerts

**Speaker note:** "The synthetic benchmark is easy, so gains look small. The important point is
that collaboration never hurts and helps the weaker silo most."

---

## Slide 13 — Privacy and security

**What is protected**

- Raw flows stay in the client process and silo folder
- Server has no client dataset path
- Audit set is separate and never trained on
- Only weights + scalar metrics cross the boundary

**Honest limitations**

- No secure aggregation or differential privacy yet
- Trusted aggregator; poisoning not defended
- No dashboard authentication (academic demo)
- Synthetic metrics are optimistic

**Future:** DP-SGD, secure aggregation, robust aggregation, TLS/mTLS, RBAC.

**Speaker note:** "We deliberately list the residual risks instead of overclaiming privacy."

---

## Slide 14 — Testing and reproducibility

**Validated end to end**

- Unit tests: schema, data, preprocessing, model, repository
- UI: 7 pages, zero console errors, responsive, empty-state recovery
- Failure handling: busy job, crash recovery, cancel, missing data
- Fixed seeds and pinned requirements
- One command: `python run.py`
- CLI experiment: `python scripts/run_federation.py --baseline`

**Speaker note:** "Everything in the demo can be reproduced with the commands in the README."

---

## Slide 15 — Conclusion and future work

**Conclusion**

- Built a complete privacy-preserving FL IDS prototype
- Real Flower gRPC + FedAvg across three OS processes
- 99.96% accuracy / F1 on the bundled audit benchmark
- Improved every silo over local-only training
- Full dashboard, database, tests and documentation

**Future work**

- Real full-scale CICIDS/UNSW evaluation
- Differential privacy + secure aggregation
- Robust aggregation against poisoning
- Authentication, TLS and multi-host deployment
- Explainable detections (SHAP)

**Closing:** "Thank you — questions?"

---

## Backup slides (optional)

### B1 — Database schema
organizations · datasets · training_runs · rounds · org_rounds · model_evals · detections · alerts ·
run_events.

### B2 — API endpoints
`/api/overview`, `/api/training/*`, `/api/detection/*`, `/api/performance`, `/api/security`,
`/api/export/results`.

### B3 — Why a shared preprocessor?
Different scaling per silo would make averaged weights incompatible. One public-reference transform
keeps the feature space identical.

### B4 — Why a disjoint audit set?
The server must report accuracy without touching client data; the audit set is a public benchmark
that no client trains on.

### B5 — Failure recovery
Stale runs are marked failed on startup; only one job runs at a time; subprocess logs are persisted.

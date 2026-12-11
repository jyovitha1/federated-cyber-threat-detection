# Viva Questions and Answers

**Project:** Federated Learning-Based Collaborative Cyber Threat Detection for Distributed Networks
**System:** FEDSHIELD

Answers are written to be spoken in 20–60 seconds. The code file that backs each answer is shown in
parentheses.

---

## A. Fundamentals of federated learning

**1. What is federated learning?**
A distributed machine-learning paradigm where participants train a model locally on private data and
share only model updates. A server aggregates the updates, so raw data never leaves its owner.
(`fl_core/strategy.py`, `fl_core/client.py`)

**2. How is FedAvg different from ordinary distributed training?**
Ordinary distributed training usually assumes a central dataset and synchronises gradients. FedAvg
sends whole model weights, performs several local epochs between communication rounds, and averages
the resulting weights weighted by each client's sample count. It tolerates heterogeneous data and
reduces communication.

**3. What is the FedAvg formula?**
`w(t+1) = Σₖ (nₖ / Σⱼ nⱼ) · wₖ`, where `nₖ` is the number of training samples on client `k`. Flower's
`FedAvg` implements this; our `TrackingFedAvg` subclass adds persistence and audit evaluation without
changing the math.

**4. Why weight by sample count and not average equally?**
A client with 6,000 flows should influence the global model more than one with 500; equal averaging
would bias the model toward small or noisy silos. Weighting approximates centralised training on the
union of the data.

**5. What is non-IID data and how does your project handle it?**
Non-IID means clients have different label or feature distributions. Our three silos have different
attack priors (e.g., the hospital has many Infiltration/Bot flows; the cloud provider has many Port
Scans). FedAvg handles this naturally, and the performance page shows each silo's local result.

**6. Does federated learning guarantee privacy?**
No. It prevents raw-data sharing, but model updates can leak information through inversion or
membership-inference attacks. Strong guarantees need secure aggregation, differential privacy or
encryption. Our report lists these as future work.

**7. What is the difference between cross-device and cross-silo FL?**
Cross-device involves many unreliable client devices (phones); cross-silo involves a few reliable
organizations (banks, hospitals). This project is cross-silo: three stable organizations, all
participating in every round.

**8. Why do all three clients participate in every round?**
`fraction_fit = 1.0` and the minimum client count equals the number of prepared organizations. With
only three silos, full participation is stable and makes the demo deterministic. At production scale
you would sample a subset per round.

---

## B. Architecture and implementation

**9. Walk us through the system architecture.**
Three client subprocesses each load one silo's tensors and train a PyTorch MLP. A Flower gRPC server
runs FedAvg, evaluates the audit holdout, and saves the global checkpoint. FastAPI serves the
dashboard and REST API; SQLite stores runs, rounds, metrics, detections and alerts. (`app/main.py`,
`app/services/training.py`)

**10. Is this real federated learning or a simulation inside one process?**
Real. The manager spawns `fl_server.py` plus one `fl_client.py` process per organization on a free
localhost port. Each client reads only its own files; the server never opens a client CSV. The
dashboard only observes through SQLite.

**11. Why Flower?**
Flower is framework-agnostic, has a clean `NumPyClient` abstraction, supports gRPC transport and
provides a `FedAvg` strategy that can be subclassed. It let us focus on the IDS and dashboard instead
of writing serialization and networking.

**12. Why FastAPI and not Flask?**
FastAPI gives typed request models (Pydantic), automatic OpenAPI docs at `/docs`, async support and
clean JSON responses. The workload is simple enough that either would work, but validation and
generated docs were useful for evaluation.

**13. Why SQLite?**
Zero installation, single-file portability, enough concurrency for one training job and a dashboard,
and easy to submit. WAL mode lets the UI read while training writes. Production would use PostgreSQL.

**14. Why Jinja templates plus vanilla JS instead of React?**
No build step, no Node dependency, and the code is easy to explain in a viva. Chart.js is vendored
locally so the demo works offline.

**15. How does the dashboard get live training updates?**
The browser polls `/api/training/active` every few seconds. The endpoint reads the manager's in-memory
stage plus persisted run events from SQLite. Polling is more robust than WebSockets on restrictive
college networks.

**16. What happens if the page is refreshed during training?**
Training continues in the FastAPI background thread and the subprocesses. On reload, the page reads
the active run from SQLite and resumes showing progress. (`app/services/training.py`)

**17. What happens if the app crashes mid-training?**
On next startup `recover_stale_runs()` marks runs that are still `running` as `failed`, so the UI
never shows a phantom job. The demo can be relaunched safely.

**18. How do you cancel a run?**
`POST /api/training/runs/{id}/cancel` sets a cancel event and terminates the server and client
process trees. The run is marked cancelled and the manager returns to idle.

**19. Why choose a free port at runtime?**
The default 9095 can collide on a shared lab machine. The manager binds a temporary socket to port 0,
reads the assigned port, closes it, and passes that port to the server and clients.

---

## C. Data and preprocessing

**20. Which datasets are supported?**
CICIDS2017 and UNSW-NB15, plus a built-in CICIDS-style synthetic generator for offline demos. All are
mapped into a common 32-feature, seven-class schema. (`fl_core/data.py`, `fl_core/schema.py`)

**21. Why 32 features and seven classes?**
Thirty raw flow statistics cover duration, packet/byte counts, rates, inter-arrival times, packet
sizes, TCP flags, ratios and active/idle time; two engineered ratios complete the vector. Seven
classes are coarse enough to align labels across datasets while still being operationally useful.

**22. How do you handle missing values?**
`inf`/`-inf` and failed numeric conversions become `NaN`; the preprocessor imputes the median per
feature. This is robust for skewed network features and avoids dropping many rows.

**23. How do you handle class imbalance?**
The loss uses inverse-frequency class weights, so rare classes such as Infiltration and Bot still
contribute. We also stratify the train/test split when every present class has at least two samples.

**24. Why log1p and standardisation?**
Flow durations, byte counts and rates are heavy-tailed. `log1p` compresses the tail; standardisation
puts every feature on a comparable scale, which stabilises MLP training.

**25. What is the shared preprocessor and why is it necessary?**
A single `FlowPreprocessor` fit on a public reference sample and saved as
`global_preprocessor.joblib`. If each silo scaled features differently, FedAvg would average weights
that refer to different input spaces. The shared transform keeps them compatible.

**26. How is the audit holdout created and why?**
A 2,600-flow public-reference set generated separately from all silos and transformed with the same
preprocessor. The server evaluates on it, so reported accuracy is on data no client trained on.

**27. Why not evaluate the server on client test data?**
That would violate the privacy model and let the server see client records. The disjoint audit set
provides a legitimate server-side measurement.

**28. How are CICIDS labels mapped?**
Sub-attacks map to seven classes: BENIGN → Normal; DoS Hulk/GoldenEye/Slowloris/DDoS → DoS/DDoS;
PortScan → Port Scan; FTP/SSH-Patator → Brute Force; Web Attack variants → Web Attack; Bot → Bot;
Infiltration → Infiltration. Unknown labels are dropped. (`fl_core/schema.py`)

**29. How are UNSW labels mapped?**
`attack_cat` values map similarly: Normal → Normal; DoS → DoS/DDoS; Reconnaissance/Analysis → Port
Scan; Password → Brute Force; Exploits/Fuzzers/XSS/SQL Injection → Web Attack; Generic → Bot;
Worms/Shellcode/Backdoors → Infiltration.

---

## D. Model and training

**30. Why an MLP instead of a CNN or LSTM?**
The input is a fixed-length tabular feature vector, not a packet sequence or image. An MLP with
LayerNorm and dropout is appropriate, fast on CPU and easy to explain. Sequence models are future
work for raw packet streams.

**31. How many parameters does the model have?**
About 13,000. That is deliberately small: training a round takes seconds on a laptop CPU, which keeps
the demo reliable in a lab.

**32. What does LayerNorm contribute?**
It normalises activations per sample, stabilising training when feature scales differ and when
clients have heterogeneous distributions.

**33. What regularisation is used?**
Dropout (0.15 then 0.075), gradient clipping at norm 5, and class-weighted loss. Weight decay is
available but set to zero by default.

**34. What is the local training configuration?**
Three epochs per federated round, batch size 128, Adam with learning rate 0.001. The baseline uses
eight epochs to give the local-only model a fair chance.

**35. How do you know the model is learning?**
Round loss decreases from 0.0529 to 0.0012 while accuracy and F1 rise; per-class metrics and the
confusion matrix are persisted for every final evaluation. Automated tests also assert that loss
decreases on a small sample.

**36. What is macro F1 and why report it?**
Macro F1 averages per-class F1 without weighting by support, so rare attacks matter as much as Normal
traffic. It is a stricter and more security-relevant summary than plain accuracy on imbalanced data.

**37. What is ROC-AUC here?**
The area under the one-vs-rest ROC curve, macro-averaged over the seven classes. It measures ranking
quality independent of a decision threshold; 1.0 means perfect separation on the audit set.

---

## E. Results and evaluation

**38. What accuracy did you achieve?**
99.96% accuracy and 99.96% macro F1 on the 2,600-flow audit holdout after five rounds, with 100%
attack recall and ROC-AUC 1.0.

**39. Isn't 99.96% suspiciously high?**
Yes, and we say so explicitly. The bundled data is a separable synthetic benchmark, so it validates
the pipeline, not real-world performance. Real CICIDS/UNSW imports produce more realistic 95–99%
numbers. We report the dataset honestly instead of hiding it.

**40. Did federation actually help?**
Yes, on each silo's own held-out split: +0.24 pp (Aegis), +0.56 pp (MediTrust), +0.07 pp (Nexora).
MediTrust, the most data-limited silo, gained the most. Gains are small because the synthetic task is
easy.

**41. Why compare local and global on the silo holdout and not the audit set?**
To answer "does the shared model serve this organization better than its own model?" both must be
scored on the same silo-specific holdout. The audit set answers a different question — global
generalisation — and is reported separately.

**42. How long does training take?**
About 25 seconds for five rounds on a modern CPU: the first round includes startup (~12 s), later
rounds take ~2 s each. The baseline takes about 20 seconds for three silos.

---

## F. Detection and security

**43. How does detection work?**
The service loads `global_model.pt`, samples flows from each silo's test split, applies the shared
preprocessor, predicts class probabilities, and stores class, confidence, severity, threat score and
metadata in SQLite. (`app/services/detection.py`)

**44. How is severity calculated?**
Each class has a risk weight (Infiltration 0.96, DoS 0.88, Bot 0.74, Web 0.68, Brute Force 0.62,
Port Scan 0.45, Normal 0). Severity = confidence × risk weight, thresholded into Critical/High/
Medium/Low; Normal is Info. Threat score scales that value to 0–100. (`fl_core/schema.py`)

**45. Does it analyse live packets?**
No. It classifies flow records (CSV rows or held-out test flows). Live deployment would add a flow
exporter (Zeek/nfcapd) that converts packets into the same 32 features and posts them to the API.

**46. How are alerts generated?**
Attack predictions with sufficient severity are aggregated per batch into alerts with a category,
title, message, severity and status. Analysts can acknowledge them from the security page.

**47. Why can't a novel attack be labelled correctly?**
The model is a closed-set seven-class classifier. An unknown attack is forced into the closest known
class; detecting novelty needs open-set methods or an "unknown" class.

**48. Can an attacker poison the global model?**
Yes. A malicious client could send harmful updates. Our prototype assumes honest participants;
robust aggregation (median, trimmed mean, Krum) and update-norm clipping are future work.

---

## G. Engineering and project management

**49. How is the project structured?**
`fl_core` contains framework-independent ML/FL logic; `app` contains the API, database, services,
templates and static assets; `scripts` contains CLI entry points; `tests` contains unit/integration
tests; `docs` contains the report and guides.

**50. How do you ensure reproducibility?**
Fixed seeds for data generation, the audit set, the reference preprocessor and training; pinned
dependency versions; deterministic bootstrap; every run stores its configuration and metrics in
SQLite and under `storage/runs/run_<id>/`.

**51. How did you test it?**
Unit tests for schema, data, preprocessing, model and repository payloads; manual UI checks on all
seven pages; API smoke tests; failure tests for busy jobs, cancellation and stale-run recovery. The
browser console showed no errors and the layout has no horizontal overflow.

**52. What was the hardest part?**
Making the three separate processes agree on one feature space and recovering gracefully from
subprocess/timing failures. The shared preprocessor and the free-port + log-file orchestration solved
most of it.

**53. What would you do differently with more time?**
Add real secure aggregation and differential privacy, evaluate on full CICIDS/UNSW, deploy clients on
separate machines, and add explainability to the detection view.

**54. What are the limitations of the project?**
Synthetic metric saturation, no secure aggregation/DP, trusted server, no authentication, single-host
demo, closed-set taxonomy and a tabular-only model. Each is documented with a mitigation path.

**55. Why is this project relevant to AIML?**
It combines deep learning, imbalanced tabular classification, distributed optimisation
(FedAvg), evaluation methodology and an end-to-end deployed ML application — the full AIML lifecycle
rather than a notebook-only model.

---

## H. Quick “trap” questions

**56. If the server never sees data, how does it compute accuracy?**
It evaluates the aggregated model on a separate public audit set that no client trains on. That is a
legitimate server-side benchmark, not client data.

**57. Could a client reconstruct another client's data from weights?**
In principle, gradient/weight inversion attacks exist, especially with small models and many rounds.
We do not claim resistance; secure aggregation and DP are required.

**58. Why not just share a model trained by one big organization?**
That model reflects one network's biases and may miss attacks seen only elsewhere. Federation lets
every participant contribute while keeping data private.

**59. What happens if one organization has no samples of a class?**
The global model can still learn that class from other silos; the local model cannot. This is exactly
the non-IID benefit demonstrated by the hospital/cloud split.

**60. Is the demo dependent on internet?**
No. Bootstrap, Chart.js, Bootstrap CSS/JS and the architecture SVG are local. Only installing
dependencies needs internet.

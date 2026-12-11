# Dataset Setup Guide

FEDSHIELD runs immediately on **synthetic CICIDS-style flows**, so no download is required for the
demo. For a stronger evaluation, import the real **CICIDS2017** or **UNSW-NB15** datasets into one or
more organizations. This guide covers both paths.

---

## 1. Default: synthetic CICIDS-style data

On first start (or when you run the bootstrap script) the app creates:

| Artifact | Location | Size |
|---|---|---|
| Aegis National Bank silo | `data/raw/synthetic/aegis-bank.csv` | 6,200 flows |
| MediTrust Health Network silo | `data/raw/synthetic/meditrust-health.csv` | 5,400 flows |
| Nexora Cloud Systems silo | `data/raw/synthetic/nexora-cloud.csv` | 6,800 flows |
| Server audit holdout | `data/audit/audit_holdout.csv` | 2,600 flows |
| Shared preprocessor | `data/processed/global_preprocessor.joblib` | — |
| Per-org tensors | `data/processed/<slug>_{train,test}.npz` | — |

Each organization has a deliberately different class mix (non-IID):

| Class | Aegis | MediTrust | Nexora |
|---|---:|---:|---:|
| Normal | 3,441 | 2,608 | 3,435 |
| DoS/DDoS | 883 | 289 | 733 |
| Port Scan | 228 | 200 | 1,114 |
| Brute Force | 755 | 256 | 437 |
| Web Attack | 508 | 541 | 330 |
| Bot | 253 | 637 | 581 |
| Infiltration | 132 | 869 | 170 |

Regenerate or reset:

```bash
python scripts/prepare_datasets.py            # keep existing prepared data
python scripts/prepare_datasets.py --force    # regenerate synthetic silos
python scripts/prepare_datasets.py --reset    # wipe DB + storage, start clean
```

> The synthetic data is intentionally separable, which is why the demo reaches ~99.96% accuracy.
> It validates the pipeline, not real-world detection quality. Report real-dataset numbers
> separately.

---

## 2. Real CICIDS2017

### 2.1 Download

Official page: <https://www.unb.ca/cic/datasets/ids-2017.html>

The "MachineLearningCSV" archive contains eight files:

```text
Monday-WorkingHours.pcap_ISCX.csv
Tuesday-WorkingHours.pcap_ISCX.csv
Wednesday-workingHours.pcap_ISCX.csv
Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
Friday-WorkingHours-Morning.pcap_ISCX.csv
Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
```

Kaggle mirrors exist (search "CICIDS2017 machine learning CSV") if the university host is slow.

### 2.2 Option A — one day per organization (recommended for non-IID)

This is the most realistic federation setup: each silo sees different attacks.

```bash
python scripts/import_dataset.py --org 1 --source cicids2017 --file "C:\data\Monday-WorkingHours.pcap_ISCX.csv"
python scripts/import_dataset.py --org 2 --source cicids2017 --file "C:\data\Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"
python scripts/import_dataset.py --org 3 --source cicids2017 --file "C:\data\Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
```

### 2.3 Option B — concatenate the full dataset

A small memory-safe concatenation script (run it once):

```python
# save as combine_cicids.py and run: python combine_cicids.py C:\data\cicids_raw C:\data\cicids_all.csv
import sys
from pathlib import Path
import pandas as pd

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
first = True
for csv in sorted(src.glob("*.csv")):
    for chunk in pd.read_csv(csv, chunksize=200_000, low_memory=False,
                             encoding="utf-8", encoding_errors="ignore"):
        chunk.columns = [c.strip() for c in chunk.columns]
        chunk.to_csv(dst, mode="w" if first else "a", header=first, index=False)
        first = False
        print(f"  appended {len(chunk):,} rows from {csv.name}")
print("done ->", dst)
```

Then import the combined file into one organization and keep synthetic data in the other two:

```bash
python scripts/import_dataset.py --org 1 --source cicids2017 --file "C:\data\cicids_all.csv"
```

The loader skips malformed lines, strips column whitespace, removes duplicate column names and maps
every label into the seven-class taxonomy. Rows whose label is outside the taxonomy are dropped.

### 2.4 Expected columns

The loader maps the standard CICIDS column names (case-insensitive) into the canonical schema, for
example:

| CICIDS column | Canonical feature |
|---|---|
| `Flow Duration` | `flow_duration` |
| `Total Fwd Packets` | `total_fwd_packets` |
| `Total Backward Packets` | `total_bwd_packets` |
| `Total Length of Fwd Packets` | `total_length_fwd_packets` |
| `Flow Bytes/s` | `flow_bytes_per_sec` |
| `Flow Packets/s` | `flow_packets_per_sec` |
| `Flow IAT Mean` | `flow_iat_mean` |
| `SYN Flag Count` | `syn_flag_count` |
| `Active Mean` | `active_mean` |
| `Label` | target class |

Any missing canonical column is created as `NaN` and median-imputed, so slightly different CSV
variants still load.

---

## 3. Real UNSW-NB15

### 3.1 Download

Official page: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>

You need the training/testing CSV with the `attack_cat` column (often named
`UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`). Concatenate them if you want one file.

### 3.2 Import

```bash
python scripts/import_dataset.py --org 2 --source unsw-nb15 --file "C:\data\UNSW_NB15_training-set.csv"
```

UNSW durations are in seconds and are converted to microseconds. Missing rate/interval features are
computed from packet counts and durations; fields that do not exist in UNSW are imputed.

### 3.3 Label mapping

| UNSW `attack_cat` | Canonical class |
|---|---|
| Normal | Normal |
| DoS | DoS/DDoS |
| Reconnaissance, Analysis | Port Scan |
| Password | Brute Force |
| Exploits, Fuzzers, XSS, SQL Injection | Web Attack |
| Generic | Bot |
| Worms, Shellcode, Backdoors | Infiltration |

---

## 4. Importing through the dashboard

1. Open **Organizations**.
2. On an organization card choose **Change source** (or the dataset action menu).
3. Select `cicids2017` / `unsw-nb15` and paste the absolute CSV path.
4. Confirm; preprocessing runs in the background request and the card refreshes with the new class
   distribution.

The API equivalent:

```bash
curl -X POST http://127.0.0.1:8000/api/organizations/1/dataset-source \
  -H "Content-Type: application/json" \
  -d "{\"source_type\":\"cicids2017\",\"file_path\":\"C:/data/Wednesday-workingHours.pcap_ISCX.csv\"}"
```

---

## 5. Verification

Run these checks after an import:

```bash
python -c "from app import repository; from app.database import init_db; init_db(); import json; [print(o['name'], json.dumps(o['class_distribution'])) for o in repository.list_organizations()]"
```

Expected: each organization shows its own distribution, `feature_count` is 32, and the organization
status becomes `ready`.

Then launch a federated run. The server audit metric is measured on the synthetic audit holdout, so
for a fully real evaluation you should also replace the audit set. The simplest way is to put a
held-out real CSV at `data/audit/audit_holdout.csv` with the same canonical columns and rerun
`python scripts/prepare_datasets.py` (the bootstrap leaves an existing audit file untouched).

For a clean real-data comparison, use one day/file as the audit holdout and never import that file
into any organization.

---

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `CSV file not found` | Use an absolute path; quote paths containing spaces |
| `Import failed: missing a Label column` | CICIDS needs `Label`; UNSW needs `attack_cat` |
| Very few rows after import | Labels were outside the taxonomy or the CSV encoding is broken |
| Extremely slow import | Use `max_rows`/chunking or import one day at a time |
| Accuracy collapses after import | A silo may be missing classes; this is expected non-IID behavior |
| `feature_count` is not 32 | The CSV lacked canonical columns; they are imputed but check warnings |
| Memory error on full CICIDS | Import per day instead of concatenating all 2.8M rows |

---

## 7. Citation

- Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion
  Detection Dataset and Intrusion Traffic Characterization.* ICISSP.
- Moustafa, N., & Slay, J. (2015). *UNSW-NB15: A Comprehensive Data Set for Network Intrusion
  Detection Systems.* MilCIS.

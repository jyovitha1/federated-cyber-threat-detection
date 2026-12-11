"""
Dataset generation, loading and preprocessing.

Two modes are supported:

1. ``synthetic`` (default, no download required) -- generates realistic,
   non-IID flow records with the same schema as the canonical feature space.
2. ``cicids2017`` / ``unsw-nb15`` -- imports real CSV files placed under
   ``data/raw`` and maps them into the canonical schema.

All preprocessing statistics (median imputation, log1p scaling, standard
scaling) are fitted **only on the training split of one organization** and
saved next to that organization's data.  They are never sent to the server.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .schema import (
    CLASSES,
    CLASS_INDEX,
    CICIDS_COLUMN_MAP,
    DERIVED_FEATURES,
    FEATURE_COLUMNS,
    LOG_FEATURES,
    NUM_CLASSES,
    PROTOCOLS,
    RAW_FEATURES,
    UNSW_COLUMN_MAP,
    map_label,
)

META_COLUMNS = [
    "flow_id",
    "source_ip",
    "destination_ip",
    "source_port",
    "destination_port",
    "protocol",
    "timestamp",
    "Label",
]

# ---------------------------------------------------------------------------
# Organization catalog (the three simulated silos)
# ---------------------------------------------------------------------------

ORG_CATALOG: List[dict] = [
    {
        "slug": "aegis-bank",
        "name": "Aegis National Bank",
        "sector": "Banking & Finance",
        "description": "Retail banking core network with internet-facing payment gateways.",
        "color": "#38bdf8",
        "samples": 6200,
        "seed": 1101,
        "priors": {
            "Normal": 0.56,
            "DoS/DDoS": 0.14,
            "Brute Force": 0.12,
            "Web Attack": 0.08,
            "Bot": 0.045,
            "Port Scan": 0.035,
            "Infiltration": 0.02,
        },
    },
    {
        "slug": "meditrust-health",
        "name": "MediTrust Health Network",
        "sector": "Healthcare",
        "description": "Hospital group connecting clinical workstations, imaging and EMR systems.",
        "color": "#34d399",
        "samples": 5400,
        "seed": 2202,
        "priors": {
            "Normal": 0.48,
            "Infiltration": 0.16,
            "Bot": 0.12,
            "Web Attack": 0.10,
            "DoS/DDoS": 0.055,
            "Brute Force": 0.05,
            "Port Scan": 0.035,
        },
    },
    {
        "slug": "nexora-cloud",
        "name": "Nexora Cloud Systems",
        "sector": "IT & Cloud Infrastructure",
        "description": "Multi-tenant cloud provider exposing APIs, VPN and bastion hosts.",
        "color": "#a78bfa",
        "samples": 6800,
        "seed": 3303,
        "priors": {
            "Normal": 0.51,
            "Port Scan": 0.16,
            "DoS/DDoS": 0.105,
            "Bot": 0.09,
            "Brute Force": 0.065,
            "Web Attack": 0.045,
            "Infiltration": 0.025,
        },
    },
]

DEFAULT_PRIORS = {
    "Normal": 0.50,
    "DoS/DDoS": 0.10,
    "Port Scan": 0.10,
    "Brute Force": 0.08,
    "Web Attack": 0.08,
    "Bot": 0.07,
    "Infiltration": 0.07,
}

# ---------------------------------------------------------------------------
# Synthetic flow profiles
# ---------------------------------------------------------------------------
# Each profile is expressed as typical values; log-normal noise is applied so
# classes overlap realistically.  Values are aligned with CICIDS2017 units
# (durations in microseconds, byte counts, rates in per-second units).
_PROFILES: Dict[str, dict] = {
    "Normal": dict(
        duration=180_000, fwd_pkts=9, bwd_pkts=11, fwd_size=120, bwd_size=420,
        syn=1, ack=9, fin=1, rst=0.2, psh=4,
        active=120_000, idle=600_000, proto=["HTTPS", "HTTP", "TCP", "DNS"],
        proto_w=[0.45, 0.2, 0.25, 0.1], ports=[443, 80, 53, 8080],
    ),
    "DoS/DDoS": dict(
        duration=30_000, fwd_pkts=75, bwd_pkts=3, fwd_size=60, bwd_size=48,
        syn=45, ack=4, fin=0.2, rst=1.5, psh=2,
        active=22_000, idle=4_000, proto=["TCP", "UDP", "HTTP"],
        proto_w=[0.55, 0.35, 0.10], ports=[80, 443, 53],
    ),
    "Port Scan": dict(
        duration=450, fwd_pkts=2, bwd_pkts=1, fwd_size=40, bwd_size=34,
        syn=1.6, ack=0.15, fin=0.05, rst=0.9, psh=0.1,
        active=350, idle=1_200, proto=["TCP", "UDP"],
        proto_w=[0.9, 0.1], ports=[22, 23, 445, 3389, 8080],
    ),
    "Brute Force": dict(
        duration=380_000, fwd_pkts=28, bwd_pkts=24, fwd_size=95, bwd_size=80,
        syn=2, ack=22, fin=1.2, rst=2.5, psh=16,
        active=300_000, idle=180_000, proto=["TCP", "HTTP", "HTTPS"],
        proto_w=[0.45, 0.25, 0.3], ports=[21, 22, 3389, 443],
    ),
    "Web Attack": dict(
        duration=900_000, fwd_pkts=32, bwd_pkts=27, fwd_size=280, bwd_size=1_100,
        syn=2, ack=26, fin=1, rst=0.9, psh=19,
        active=650_000, idle=120_000, proto=["HTTP", "HTTPS"],
        proto_w=[0.55, 0.45], ports=[80, 443, 8080],
    ),
    "Bot": dict(
        duration=3_200_000, fwd_pkts=12, bwd_pkts=13, fwd_size=110, bwd_size=95,
        syn=1, ack=11, fin=0.6, rst=0.5, psh=6,
        active=180_000, idle=2_400_000, proto=["TCP", "DNS", "HTTPS"],
        proto_w=[0.5, 0.3, 0.2], ports=[443, 53, 6667],
    ),
    "Infiltration": dict(
        duration=8_500_000, fwd_pkts=210, bwd_pkts=520, fwd_size=120, bwd_size=1_050,
        syn=3, ack=320, fin=2, rst=1.8, psh=120,
        active=4_200_000, idle=1_800_000, proto=["TCP", "HTTPS"],
        proto_w=[0.4, 0.6], ports=[443, 445, 1433],
    ),
}

_CLASS_NOISE = {
    "Normal": 0.55,
    "DoS/DDoS": 0.55,
    "Port Scan": 0.45,
    "Brute Force": 0.6,
    "Web Attack": 0.65,
    "Bot": 0.55,
    "Infiltration": 0.6,
}

_ATTACKER_PREFIXES = [
    ("45.132", 14), ("103.87", 12), ("185.220", 11), ("91.219", 9),
    ("141.98", 8), ("194.26", 7), ("5.188", 6), ("176.111", 5),
]


def _lognormal(rng: np.random.Generator, median: float, sigma: float, n: int) -> np.ndarray:
    return median * np.exp(rng.normal(0.0, sigma, n))


def _org_ips(rng: np.random.Generator, org_index: int, n: int) -> np.ndarray:
    second = 20 + org_index * 7
    return np.array(
        [f"10.{second}.{rng.integers(1, 6)}.{rng.integers(2, 250)}" for _ in range(n)]
    )


def _attacker_ips(rng: np.random.Generator, n: int) -> np.ndarray:
    prefixes = [p for p, _ in _ATTACKER_PREFIXES]
    weights = np.array([w for _, w in _ATTACKER_PREFIXES], dtype=float)
    weights /= weights.sum()
    picked = rng.choice(len(prefixes), size=n, p=weights)
    return np.array(
        [f"{prefixes[i]}.{rng.integers(1, 255)}.{rng.integers(1, 255)}" for i in picked]
    )


def _make_class_block(
    rng: np.random.Generator,
    label: str,
    n: int,
    org_index: int,
    start_time: pd.Timestamp,
) -> pd.DataFrame:
    """Generate ``n`` correlated flow records for one threat class."""
    p = _PROFILES[label]
    sigma = _CLASS_NOISE[label]
    canon = CLASS_INDEX[label]

    duration = np.clip(_lognormal(rng, p["duration"], sigma, n), 80, 3.6e9)
    fwd_pkts = np.clip(np.round(_lognormal(rng, p["fwd_pkts"], sigma * 0.65, n)), 1, 200_000)
    bwd_pkts = np.clip(np.round(_lognormal(rng, p["bwd_pkts"], sigma * 0.75, n)), 0, 300_000)

    fwd_size = np.clip(_lognormal(rng, p["fwd_size"], 0.35, n), 20, 1_500)
    bwd_size = np.clip(_lognormal(rng, p["bwd_size"], 0.4, n), 0, 1_500)
    fwd_bytes = np.maximum(fwd_size * fwd_pkts, 0)
    bwd_bytes = np.maximum(bwd_size * bwd_pkts, 0)
    total_bytes = fwd_bytes + bwd_bytes
    total_pkts = fwd_pkts + bwd_pkts + 1e-9

    duration_s = np.maximum(duration / 1e6, 1e-4)
    flow_bytes_ps = np.clip(total_bytes / duration_s, 0, 4e9)
    flow_pkts_ps = np.clip(total_pkts / duration_s, 0, 5e6)
    fwd_pkts_ps = np.clip(fwd_pkts / duration_s, 0, 5e6)
    bwd_pkts_ps = np.clip(bwd_pkts / duration_s, 0, 5e6)

    iat_scale = np.maximum(duration / np.maximum(total_pkts, 2), 1.0)
    flow_iat_mean = np.clip(_lognormal(rng, 1.0, 0.5, n) * iat_scale, 1, 1e9)
    flow_iat_std = np.clip(_lognormal(rng, 1.2, 0.6, n) * flow_iat_mean, 0, 1e9)
    fwd_iat_mean = np.clip(_lognormal(rng, 1.05, 0.55, n) * iat_scale, 1, 1e9)
    bwd_iat_mean = np.clip(_lognormal(rng, 0.95, 0.65, n) * iat_scale, 0, 1e9)

    size_mix = (fwd_bytes + bwd_bytes) / total_pkts
    packet_length_mean = np.clip(size_mix * _lognormal(rng, 1.0, 0.18, n), 20, 1_500)
    packet_length_std = np.clip(packet_length_mean * rng.uniform(0.15, 0.8, n), 0, 800)
    min_packet_length = np.clip(fwd_size * rng.uniform(0.3, 0.9, n), 20, 1_000)
    max_packet_length = np.clip(np.maximum(fwd_size, bwd_size) * rng.uniform(1.05, 1.8, n), 40, 1_500)

    flags = {}
    for key in ("syn", "ack", "fin", "rst", "psh"):
        mean = p[key]
        lam = np.maximum(mean * _lognormal(rng, 1.0, 0.35, n), 0.01)
        flags[key] = np.clip(np.round(rng.poisson(lam)), 0, 500)

    down_up = bwd_pkts / (fwd_pkts + 1.0)
    avg_packet = total_bytes / total_pkts
    fwd_header = np.clip(_lognormal(rng, 32, 0.18, n), 20, 128)
    active = np.clip(_lognormal(rng, p["active"], 0.5, n), 1, 3.6e9)
    idle = np.clip(_lognormal(rng, p["idle"], 0.55, n), 0, 3.6e9)
    subflow_fwd = fwd_bytes * rng.uniform(0.45, 1.0, n)

    proto_codes = rng.choice(len(p["proto"]), size=n, p=np.array(p["proto_w"], dtype=float))
    protocol = np.array(p["proto"], dtype=object)[proto_codes]
    sport = rng.integers(1024, 65535, n)
    dport = np.array(p["ports"], dtype=int)[rng.integers(0, len(p["ports"]), n)]

    is_attack = label != "Normal"
    src = _org_ips(rng, org_index, n) if not is_attack else _attacker_ips(rng, n)
    dst = _org_ips(rng, org_index + 1, n)
    # Exfiltration-style infiltration flows leave from an internal host.
    if label == "Infiltration":
        internal = rng.random(n) < 0.55
        src = np.where(internal, _org_ips(rng, org_index, n), src)

    ts = start_time + pd.to_timedelta(rng.integers(0, 14 * 24 * 3600, n), unit="s")

    df = pd.DataFrame(
        {
            "flow_duration": duration,
            "total_fwd_packets": fwd_pkts,
            "total_bwd_packets": bwd_pkts,
            "total_length_fwd_packets": fwd_bytes,
            "total_length_bwd_packets": bwd_bytes,
            "fwd_packet_length_mean": fwd_size,
            "bwd_packet_length_mean": bwd_size,
            "flow_bytes_per_sec": flow_bytes_ps,
            "flow_packets_per_sec": flow_pkts_ps,
            "fwd_packets_per_sec": fwd_pkts_ps,
            "bwd_packets_per_sec": bwd_pkts_ps,
            "flow_iat_mean": flow_iat_mean,
            "flow_iat_std": flow_iat_std,
            "fwd_iat_mean": fwd_iat_mean,
            "bwd_iat_mean": bwd_iat_mean,
            "min_packet_length": min_packet_length,
            "max_packet_length": max_packet_length,
            "packet_length_mean": packet_length_mean,
            "packet_length_std": packet_length_std,
            "syn_flag_count": flags["syn"],
            "ack_flag_count": flags["ack"],
            "fin_flag_count": flags["fin"],
            "rst_flag_count": flags["rst"],
            "psh_flag_count": flags["psh"],
            "down_up_ratio": down_up,
            "average_packet_size": avg_packet,
            "fwd_header_length": fwd_header,
            "active_mean": active,
            "idle_mean": idle,
            "subflow_fwd_bytes": subflow_fwd,
        }
    )
    df = add_derived_features(df)

    flow_ids = [
        f"{rng.integers(0, 2**31):08x}{rng.integers(0, 2**32):08x}"[:16] for _ in range(n)
    ]
    df["flow_id"] = flow_ids
    df["source_ip"] = src
    df["destination_ip"] = dst
    df["source_port"] = sport
    df["destination_port"] = dport
    df["protocol"] = protocol
    df["timestamp"] = ts.strftime("%Y-%m-%d %H:%M:%S")
    df["Label"] = label
    df["label_id"] = canon
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic engineered features, tolerating missing inputs."""
    fwd = pd.to_numeric(df.get("total_fwd_packets"), errors="coerce")
    bwd = pd.to_numeric(df.get("total_bwd_packets"), errors="coerce")
    fbytes = pd.to_numeric(df.get("total_length_fwd_packets"), errors="coerce")
    bbytes = pd.to_numeric(df.get("total_length_bwd_packets"), errors="coerce")
    if fwd is None or bwd is None:
        return df
    total_pkts = (fwd.fillna(0) + bwd.fillna(0)).clip(lower=1.0)
    total_bytes = fbytes.fillna(0) + bbytes.fillna(0)
    df["bytes_per_packet"] = total_bytes / total_pkts
    df["fwd_bwd_packet_ratio"] = fwd.fillna(0) / (bwd.fillna(0) + 1.0)
    return df


def generate_synthetic_dataset(
    org_slug: str,
    n_samples: int,
    seed: int,
    priors: Optional[Dict[str, float]] = None,
    org_index: int = 0,
    missing_rate: float = 0.012,
) -> pd.DataFrame:
    """Generate a non-IID synthetic dataset for one organization."""
    rng = np.random.default_rng(seed)
    priors = dict(priors or DEFAULT_PRIORS)
    priors = {k: v for k, v in priors.items() if v > 0}
    total = sum(priors.values())
    labels = list(priors.keys())
    probs = np.array([priors[k] / total for k in labels])
    counts = rng.multinomial(n_samples, probs)
    start = pd.Timestamp("2026-11-25 00:00:00")

    blocks: List[pd.DataFrame] = []
    for label, count in zip(labels, counts):
        if count <= 0:
            continue
        blocks.append(_make_class_block(rng, label, int(count), org_index, start))
    df = pd.concat(blocks, ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if missing_rate > 0:
        cols = [c for c in FEATURE_COLUMNS if c in df.columns]
        mask = rng.random((len(df), len(cols))) < missing_rate
        df[cols] = df[cols].mask(mask)

    df["org_slug"] = org_slug
    return df


def load_raw_dataset(
    csv_path: Path,
    dataset: str = "synthetic",
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Load a synthetic CSV or a real CICIDS2017 / UNSW-NB15 CSV."""
    dataset = dataset.lower()
    read_kwargs = dict(low_memory=False)
    if dataset.startswith("cicids"):
        # CICIDS files contain a few malformed rows and mixed encodings.
        df = pd.read_csv(
            csv_path, encoding="utf-8", encoding_errors="ignore",
            on_bad_lines="skip", nrows=max_rows, **read_kwargs,
        )
        df.columns = [str(c).strip() for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()].copy()
        lower = {c.lower().strip(): c for c in df.columns}
        rename = {}
        for raw_name, canonical in CICIDS_COLUMN_MAP.items():
            if raw_name in lower:
                rename[lower[raw_name]] = canonical
        df = df.rename(columns=rename)
        label_col = "Label"
        if label_col not in df.columns:
            raise ValueError("CICIDS CSV is missing a Label column")
        df["Label"] = df[label_col].map(lambda x: map_label(x, "cicids2017"))
        df = df[df["Label"].notna()].copy()
        for col in FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        df = add_derived_features(df)
        df = _ensure_metadata(df)
    elif dataset.startswith("unsw"):
        df = pd.read_csv(
            csv_path, encoding="utf-8", encoding_errors="ignore",
            on_bad_lines="skip", nrows=max_rows, **read_kwargs,
        )
        df.columns = [str(c).strip() for c in df.columns]
        lower = {c.lower(): c for c in df.columns}
        rename = {}
        for raw_name, canonical in UNSW_COLUMN_MAP.items():
            if raw_name in lower:
                rename[lower[raw_name]] = canonical
        df = df.rename(columns=rename)
        if "Label" not in df.columns:
            raise ValueError("UNSW-NB15 CSV must contain attack_cat (mapped to Label)")
        df["Label"] = df["Label"].map(lambda x: map_label(x, "unsw-nb15"))
        df = df[df["Label"].notna()].copy()
        # UNSW durations are seconds; convert to microseconds.
        if "flow_duration" in df.columns:
            df["flow_duration"] = pd.to_numeric(df["flow_duration"], errors="coerce") * 1e6
        dur_s = (pd.to_numeric(df.get("flow_duration"), errors="coerce") / 1e6).replace(0, np.nan)
        fwd_p = pd.to_numeric(df.get("total_fwd_packets"), errors="coerce")
        bwd_p = pd.to_numeric(df.get("total_bwd_packets"), errors="coerce")
        fwd_b = pd.to_numeric(df.get("total_length_fwd_packets"), errors="coerce")
        bwd_b = pd.to_numeric(df.get("total_length_bwd_packets"), errors="coerce")
        df["flow_bytes_per_sec"] = (fwd_b + bwd_b) / dur_s
        df["flow_packets_per_sec"] = (fwd_p + bwd_p) / dur_s
        df["fwd_packets_per_sec"] = fwd_p / dur_s
        df["bwd_packets_per_sec"] = bwd_p / dur_s
        df["flow_iat_mean"] = pd.to_numeric(df.get("fwd_iat_mean"), errors="coerce") * 1000
        df["flow_iat_std"] = pd.to_numeric(df.get("sjit"), errors="coerce") * 1000
        df["fwd_iat_mean"] = pd.to_numeric(df.get("sinpkt"), errors="coerce") * 1000
        df["bwd_iat_mean"] = pd.to_numeric(df.get("dinpkt"), errors="coerce") * 1000
        df["down_up_ratio"] = bwd_p / (fwd_p + 1.0)
        df["average_packet_size"] = (fwd_b + bwd_b) / (fwd_p + bwd_p + 1.0)
        df["min_packet_length"] = np.nan
        df["max_packet_length"] = np.nan
        df["packet_length_mean"] = df["average_packet_size"]
        df["packet_length_std"] = np.nan
        df["fwd_header_length"] = np.nan
        df["active_mean"] = df["fwd_iat_mean"]
        df["idle_mean"] = np.nan
        df["subflow_fwd_bytes"] = np.nan
        df["syn_flag_count"] = np.nan
        df["ack_flag_count"] = np.nan
        df["fin_flag_count"] = np.nan
        df["rst_flag_count"] = np.nan
        df["psh_flag_count"] = np.nan
        for col in FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        df = add_derived_features(df)
        df = _ensure_metadata(df)
    else:
        df = pd.read_csv(csv_path, nrows=max_rows, **read_kwargs)
        for col in FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        df = add_derived_features(df)
        if "Label" not in df.columns:
            raise ValueError("Synthetic CSV is missing a Label column")
        df["Label"] = df["Label"].map(lambda x: map_label(x, "cicids2017"))
        df = df[df["Label"].notna()].copy()
        df = _ensure_metadata(df)
        df = _clean_numeric(df)

    if "org_slug" not in df.columns:
        df["org_slug"] = csv_path.stem
    return df.reset_index(drop=True)


def _ensure_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Fill absent packet metadata deterministically (demo-safe, no leakage)."""
    n = len(df)
    rng = np.random.default_rng(42)
    if "flow_id" not in df.columns or df["flow_id"].isna().all():
        df["flow_id"] = [f"{i:016x}" for i in range(n)]
    for col in ("source_ip", "destination_ip"):
        if col not in df.columns or df[col].isna().any():
            df[col] = df[col].fillna(pd.Series(_org_ips(rng, 0, n)))
    if "source_port" not in df.columns:
        df["source_port"] = rng.integers(1024, 65535, n)
    if "destination_port" not in df.columns:
        df["destination_port"] = 443
    if "protocol" not in df.columns:
        df["protocol"] = "TCP"
    if "timestamp" not in df.columns:
        base = pd.Timestamp("2026-11-28 00:00:00")
        df["timestamp"] = (
            base + pd.to_timedelta(rng.integers(0, 10 * 24 * 3600, n), unit="s")
        ).strftime("%Y-%m-%d %H:%M:%S")
    return df


def _clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col].replace([np.inf, -np.inf], np.nan), errors="coerce")
        df.loc[df[col] < 0, col] = np.nan
    return df


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------

class FlowPreprocessor:
    """Median imputation -> log1p on skewed columns -> standardisation.

    Fitted on one organization's training split only.  Saved as a joblib file
    next to the organization's processed data so inference uses identical
    statistics without the raw dataset ever leaving the silo.
    """

    def __init__(self) -> None:
        self.features: List[str] = list(FEATURE_COLUMNS)
        self.medians: Dict[str, float] = {}
        self.scaler: Optional[StandardScaler] = None
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "FlowPreprocessor":
        raw = self._raw_matrix(df)
        self.medians = {
            col: float(np.nanmedian(raw[:, i])) if np.isfinite(raw[:, i]).any() else 0.0
            for i, col in enumerate(self.features)
        }
        filled = self._impute(raw)
        transformed = self._log_transform(filled)
        self.scaler = StandardScaler().fit(transformed)
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted or self.scaler is None:
            raise RuntimeError("FlowPreprocessor must be fitted before transform()")
        raw = self._raw_matrix(df)
        filled = self._impute(raw)
        transformed = self._log_transform(filled)
        out = self.scaler.transform(transformed)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _raw_matrix(self, df: pd.DataFrame) -> np.ndarray:
        frame = df.copy()
        if "bytes_per_packet" not in frame.columns or "fwd_bwd_packet_ratio" not in frame.columns:
            frame = add_derived_features(frame)
        matrix = np.empty((len(frame), len(self.features)), dtype=np.float64)
        for i, col in enumerate(self.features):
            series = pd.to_numeric(frame[col], errors="coerce") if col in frame.columns else pd.Series(np.nan, index=frame.index)
            matrix[:, i] = series.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
        # Negatives (malformed CICIDS rows) are clamped before log1p below.
        return matrix

    def _impute(self, matrix: np.ndarray) -> np.ndarray:
        out = matrix.copy()
        for i, col in enumerate(self.features):
            median = self.medians.get(col, 0.0)
            missing = ~np.isfinite(out[:, i])
            out[missing, i] = median
        return out

    def _log_transform(self, matrix: np.ndarray) -> np.ndarray:
        out = matrix.copy()
        for i, col in enumerate(self.features):
            if col in LOG_FEATURES:
                out[:, i] = np.log1p(np.clip(out[:, i], 0.0, None))
        return out

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "FlowPreprocessor":
        obj = joblib.load(path)
        if not isinstance(obj, FlowPreprocessor):
            raise TypeError(f"{path} does not contain a FlowPreprocessor")
        return obj


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

@dataclass
class PreparedDataset:
    org_slug: str
    train_path: Path
    test_path: Path
    meta_path: Path
    preprocessor_path: Path
    train_samples: int
    test_samples: int
    feature_count: int
    class_distribution: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "org_slug": self.org_slug,
            "train_samples": self.train_samples,
            "test_samples": self.test_samples,
            "feature_count": self.feature_count,
            "class_distribution": self.class_distribution,
            "train_path": str(self.train_path),
            "test_path": str(self.test_path),
            "meta_path": str(self.meta_path),
            "preprocessor_path": str(self.preprocessor_path),
        }


def prepare_dataset(
    df: pd.DataFrame,
    org_slug: str,
    processed_dir: Path,
    test_size: float = 0.2,
    seed: int = 42,
    preprocessor: Optional[FlowPreprocessor] = None,
) -> PreparedDataset:
    """Clean, split, fit/apply the preprocessor, and persist tensors for one org.

    When ``preprocessor`` is provided the shared (public-reference) transform is
    applied unchanged, so every silo and the server benchmark share one feature
    space -- required for a single global model.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df = _clean_numeric(df)
    df = df[df["Label"].isin(CLASSES)].reset_index(drop=True)
    if len(df) < 40:
        raise ValueError(f"Dataset for {org_slug} has too few usable rows ({len(df)})")

    y = df["Label"].map(CLASS_INDEX).astype(int).to_numpy()
    indices = np.arange(len(df))
    class_counts = np.bincount(y, minlength=NUM_CLASSES)
    stratify = y if (class_counts[class_counts > 0].min() >= 2) else None
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=stratify
    )

    pre = preprocessor if preprocessor is not None else FlowPreprocessor().fit(df.iloc[train_idx])
    X_train = pre.transform(df.iloc[train_idx])
    X_test = pre.transform(df.iloc[test_idx])

    train_path = processed_dir / f"{org_slug}_train.npz"
    test_path = processed_dir / f"{org_slug}_test.npz"
    meta_path = processed_dir / f"{org_slug}_test_meta.csv"
    pre_path = processed_dir / f"{org_slug}_preprocessor.joblib"

    np.savez_compressed(train_path, X=X_train, y=y[train_idx].astype(np.int64))
    np.savez_compressed(test_path, X=X_test, y=y[test_idx].astype(np.int64))
    df.iloc[test_idx][META_COLUMNS].to_csv(meta_path, index=False)
    pre.save(pre_path)

    distribution = {
        CLASSES[i]: int(c) for i, c in enumerate(np.bincount(y, minlength=NUM_CLASSES))
    }
    manifest = {
        "org_slug": org_slug,
        "features": FEATURE_COLUMNS,
        "classes": CLASSES,
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "class_distribution": distribution,
        "seed": seed,
        "test_size": test_size,
    }
    (processed_dir / f"{org_slug}_manifest.json").write_text(json.dumps(manifest, indent=2))

    return PreparedDataset(
        org_slug=org_slug,
        train_path=train_path,
        test_path=test_path,
        meta_path=meta_path,
        preprocessor_path=pre_path,
        train_samples=int(len(train_idx)),
        test_samples=int(len(test_idx)),
        feature_count=int(X_train.shape[1]),
        class_distribution=distribution,
    )


def load_split(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["X"].astype(np.float32), data["y"].astype(np.int64)


def class_weights(y: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Inverse-frequency weights to counter class imbalance."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return (weights / weights.mean()).astype(np.float32)


def dataset_summary(df: pd.DataFrame) -> dict:
    dist = df["Label"].value_counts().to_dict()
    return {
        "total": int(len(df)),
        "distribution": {c: int(dist.get(c, 0)) for c in CLASSES},
        "attack_ratio": float(1.0 - dist.get("Normal", 0) / max(len(df), 1)),
    }


def ensure_reference_preprocessor(processed_dir: Path, samples: int = 4200, seed: int = 7777) -> Path:
    """Build the shared, public-reference preprocessing specification.

    Every silo standardises with the same public schema statistics (derived from
    a simulator reference set, not from any organization's data).  This keeps
    the feature space identical across clients and the server audit set, which
    is essential for a single federated model.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / "global_preprocessor.joblib"
    if path.exists():
        return path
    df = generate_synthetic_dataset(
        "public-reference", samples, seed, priors=DEFAULT_PRIORS, org_index=5, missing_rate=0.02
    )
    FlowPreprocessor().fit(df).save(path)
    return path


def ensure_audit_set(audit_dir: Path, samples: int = 2600, seed: int = 9090) -> Path:
    """Create the server-side, disjoint audit set used only for evaluation.

    It is generated from the same simulator but with an independent seed and
    never used for training, so aggregating a global model against it does not
    leak any organization's raw traffic.
    """
    audit_dir.mkdir(parents=True, exist_ok=True)
    path = audit_dir / "audit_holdout.csv"
    if path.exists():
        return path
    priors = {
        "Normal": 0.42,
        "DoS/DDoS": 0.10,
        "Port Scan": 0.09,
        "Brute Force": 0.09,
        "Web Attack": 0.10,
        "Bot": 0.09,
        "Infiltration": 0.11,
    }
    df = generate_synthetic_dataset(
        "audit-holdout", samples, seed, priors=priors, org_index=7, missing_rate=0.0
    )
    df[META_COLUMNS + list(FEATURE_COLUMNS)].to_csv(path, index=False)
    return path


def load_audit_arrays(
    path: Path, preprocessor_path: Path
) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, low_memory=False)
    pre = FlowPreprocessor.load(preprocessor_path)
    X = pre.transform(df)
    y = df["Label"].map(CLASS_INDEX).astype(int).to_numpy()
    return X, y

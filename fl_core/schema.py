"""
Canonical schema shared by every module of the platform.

Both supported public datasets (CICIDS2017 and UNSW-NB15) are mapped into a
single 32-dimensional flow-feature space and a coarse, seven-class threat
taxonomy.  Mapping both datasets to one schema means every organization --
whatever data it owns -- can contribute to the same global model, which is a
hard requirement for cross-silo federated learning.
"""

from __future__ import annotations

import re
from typing import Dict, List

# ---------------------------------------------------------------------------
# Feature space
# ---------------------------------------------------------------------------

#: Flow statistics taken directly from the raw dataset (or generated).
RAW_FEATURES: List[str] = [
    "flow_duration",
    "total_fwd_packets",
    "total_bwd_packets",
    "total_length_fwd_packets",
    "total_length_bwd_packets",
    "fwd_packet_length_mean",
    "bwd_packet_length_mean",
    "flow_bytes_per_sec",
    "flow_packets_per_sec",
    "fwd_packets_per_sec",
    "bwd_packets_per_sec",
    "flow_iat_mean",
    "flow_iat_std",
    "fwd_iat_mean",
    "bwd_iat_mean",
    "min_packet_length",
    "max_packet_length",
    "packet_length_mean",
    "packet_length_std",
    "syn_flag_count",
    "ack_flag_count",
    "fin_flag_count",
    "rst_flag_count",
    "psh_flag_count",
    "down_up_ratio",
    "average_packet_size",
    "fwd_header_length",
    "active_mean",
    "idle_mean",
    "subflow_fwd_bytes",
]

#: Deterministically engineered features, computed identically for every org.
DERIVED_FEATURES: List[str] = [
    "bytes_per_packet",
    "fwd_bwd_packet_ratio",
]

#: The exact model input vector.  Order matters and is persisted with models.
FEATURE_COLUMNS: List[str] = RAW_FEATURES + DERIVED_FEATURES

FEATURE_LABELS: Dict[str, str] = {
    "flow_duration": "Flow duration (µs)",
    "total_fwd_packets": "Forward packets",
    "total_bwd_packets": "Backward packets",
    "total_length_fwd_packets": "Forward bytes",
    "total_length_bwd_packets": "Backward bytes",
    "fwd_packet_length_mean": "Mean fwd packet size",
    "bwd_packet_length_mean": "Mean bwd packet size",
    "flow_bytes_per_sec": "Flow bytes / sec",
    "flow_packets_per_sec": "Flow packets / sec",
    "fwd_packets_per_sec": "Fwd packets / sec",
    "bwd_packets_per_sec": "Bwd packets / sec",
    "flow_iat_mean": "Flow inter-arrival mean",
    "flow_iat_std": "Flow inter-arrival std",
    "fwd_iat_mean": "Fwd inter-arrival mean",
    "bwd_iat_mean": "Bwd inter-arrival mean",
    "min_packet_length": "Min packet size",
    "max_packet_length": "Max packet size",
    "packet_length_mean": "Mean packet size",
    "packet_length_std": "Packet size std",
    "syn_flag_count": "TCP SYN flags",
    "ack_flag_count": "TCP ACK flags",
    "fin_flag_count": "TCP FIN flags",
    "rst_flag_count": "TCP RST flags",
    "psh_flag_count": "TCP PSH flags",
    "down_up_ratio": "Download / upload ratio",
    "average_packet_size": "Average packet size",
    "fwd_header_length": "Forward header length",
    "active_mean": "Active time mean",
    "idle_mean": "Idle time mean",
    "subflow_fwd_bytes": "Sub-flow fwd bytes",
    "bytes_per_packet": "Bytes per packet (engineered)",
    "fwd_bwd_packet_ratio": "Fwd / bwd packet ratio (engineered)",
}

#: Columns that are positive and heavy-tailed.  They are log1p-transformed
#: before standardisation, which stabilises training on CICIDS-style data.
LOG_FEATURES: List[str] = [
    "flow_duration",
    "total_fwd_packets",
    "total_bwd_packets",
    "total_length_fwd_packets",
    "total_length_bwd_packets",
    "fwd_packet_length_mean",
    "bwd_packet_length_mean",
    "flow_bytes_per_sec",
    "flow_packets_per_sec",
    "fwd_packets_per_sec",
    "bwd_packets_per_sec",
    "flow_iat_mean",
    "flow_iat_std",
    "fwd_iat_mean",
    "bwd_iat_mean",
    "min_packet_length",
    "max_packet_length",
    "packet_length_mean",
    "packet_length_std",
    "average_packet_size",
    "fwd_header_length",
    "active_mean",
    "idle_mean",
    "subflow_fwd_bytes",
    "bytes_per_packet",
]

# ---------------------------------------------------------------------------
# Threat taxonomy
# ---------------------------------------------------------------------------

#: Order defines the label ids used by the model (do not reorder).
CLASSES: List[str] = [
    "Normal",
    "DoS/DDoS",
    "Port Scan",
    "Brute Force",
    "Web Attack",
    "Bot",
    "Infiltration",
]

CLASS_INDEX: Dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
NUM_CLASSES: int = len(CLASSES)

CLASS_COLORS: Dict[str, str] = {
    "Normal": "#34d399",
    "DoS/DDoS": "#f43f5e",
    "Port Scan": "#f59e0b",
    "Brute Force": "#a78bfa",
    "Web Attack": "#38bdf8",
    "Bot": "#fb923c",
    "Infiltration": "#e879f9",
}

CLASS_DESCRIPTIONS: Dict[str, str] = {
    "Normal": "Benign, policy-conformant session.",
    "DoS/DDoS": "Flooding / resource-exhaustion traffic aimed at availability.",
    "Port Scan": "Reconnaissance sweep across ports and hosts.",
    "Brute Force": "Repeated credential-guessing against FTP, SSH or web login.",
    "Web Attack": "Injection, XSS or malicious HTTP payload delivery.",
    "Bot": "Beaconing / command-and-control traffic from an infected host.",
    "Infiltration": "Post-exploitation, lateral movement or data exfiltration.",
}

#: Relative business impact used to turn model confidence into a threat score.
CLASS_RISK_WEIGHT: Dict[str, float] = {
    "Normal": 0.0,
    "Port Scan": 0.45,
    "Brute Force": 0.62,
    "Web Attack": 0.68,
    "Bot": 0.74,
    "DoS/DDoS": 0.88,
    "Infiltration": 0.96,
}

SEVERITY_ORDER: List[str] = ["Critical", "High", "Medium", "Low", "Info"]
SEVERITY_COLORS: Dict[str, str] = {
    "Critical": "#f43f5e",
    "High": "#fb923c",
    "Medium": "#facc15",
    "Low": "#38bdf8",
    "Info": "#64748b",
}

PROTOCOLS: List[str] = ["TCP", "UDP", "HTTP", "HTTPS", "DNS"]

# ---------------------------------------------------------------------------
# Label normalisation
# ---------------------------------------------------------------------------

_CICIDS_LABELS = {
    "benign": "Normal",
    "normal": "Normal",
    "dos hulk": "DoS/DDoS",
    "dos goldeneye": "DoS/DDoS",
    "dos slowloris": "DoS/DDoS",
    "dos slowhttptest": "DoS/DDoS",
    "ddos": "DoS/DDoS",
    "dos": "DoS/DDoS",
    "portscan": "Port Scan",
    "port scan": "Port Scan",
    "ftp-patator": "Brute Force",
    "ssh-patator": "Brute Force",
    "web attack – brute force": "Web Attack",
    "web attack - brute force": "Web Attack",
    "web attack – xss": "Web Attack",
    "web attack - xss": "Web Attack",
    "web attack – sql injection": "Web Attack",
    "web attack - sql injection": "Web Attack",
    "web attack": "Web Attack",
    "bot": "Bot",
    "infiltration": "Infiltration",
    "heartbleed": "Infiltration",
}

_UNSW_LABELS = {
    "normal": "Normal",
    "analysis": "Port Scan",
    "backdoor": "Infiltration",
    "backdoors": "Infiltration",
    "dos": "DoS/DDoS",
    "exploits": "Web Attack",
    "fuzzers": "Web Attack",
    "generic": "Bot",
    "password": "Brute Force",
    "reconnaissance": "Port Scan",
    "shellcode": "Infiltration",
    "worms": "Infiltration",
}


def _norm(text: str) -> str:
    """Lower-case, collapse whitespace and normalise dash variants."""
    text = str(text).strip().lower()
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def map_label(raw_label: str, dataset: str = "cicids2017") -> str | None:
    """Map a dataset-specific label into the canonical taxonomy.

    Returns ``None`` for labels outside the taxonomy (e.g. CICIDS rows that
    were mis-parsed), so callers can drop them safely.
    """
    key = _norm(raw_label)
    # Accept the canonical taxonomy names directly (used by the synthetic
    # generator and by pre-cleaned CSVs).  Without this, labels such as
    # "Brute Force" were dropped because CICIDS only names its sub-attacks
    # ftp-patator / ssh-patator.
    canonical_names = {_norm(name): name for name in CLASSES}
    if key in canonical_names:
        return canonical_names[key]
    table = _UNSW_LABELS if dataset.lower().startswith("unsw") else _CICIDS_LABELS
    if key in table:
        return table[key]
    # Fall back to a substring match, useful for lightly formatted variants.
    for name, canonical in table.items():
        if name in key:
            return canonical
    return None


# ---------------------------------------------------------------------------
# Column aliases used by the real-dataset importer
# ---------------------------------------------------------------------------

CICIDS_COLUMN_MAP: Dict[str, str] = {
    "flow duration": "flow_duration",
    "total fwd packets": "total_fwd_packets",
    "total backward packets": "total_bwd_packets",
    "total length of fwd packets": "total_length_fwd_packets",
    "total length of bwd packets": "total_length_bwd_packets",
    "fwd packet length mean": "fwd_packet_length_mean",
    "bwd packet length mean": "bwd_packet_length_mean",
    "flow bytes/s": "flow_bytes_per_sec",
    "flow packets/s": "flow_packets_per_sec",
    "fwd packets/s": "fwd_packets_per_sec",
    "bwd packets/s": "bwd_packets_per_sec",
    "flow iat mean": "flow_iat_mean",
    "flow iat std": "flow_iat_std",
    "fwd iat mean": "fwd_iat_mean",
    "bwd iat mean": "bwd_iat_mean",
    "min packet length": "min_packet_length",
    "max packet length": "max_packet_length",
    "packet length mean": "packet_length_mean",
    "packet length std": "packet_length_std",
    "syn flag count": "syn_flag_count",
    "ack flag count": "ack_flag_count",
    "fin flag count": "fin_flag_count",
    "rst flag count": "rst_flag_count",
    "psh flag count": "psh_flag_count",
    "down/up ratio": "down_up_ratio",
    "average packet size": "average_packet_size",
    "fwd header length": "fwd_header_length",
    "active mean": "active_mean",
    "idle mean": "idle_mean",
    "subflow fwd bytes": "subflow_fwd_bytes",
    "label": "Label",
    "source ip": "source_ip",
    "destination ip": "destination_ip",
    "destination port": "destination_port",
    "protocol": "protocol",
    "timestamp": "timestamp",
    "flow id": "flow_id",
}

#: UNSW-NB15 -> canonical.  Fields with no reliable counterpart become NaN and
#: are handled by the median imputer (documented in docs/DATASET_SETUP.md).
UNSW_COLUMN_MAP: Dict[str, str] = {
    "dur": "flow_duration",
    "spkts": "total_fwd_packets",
    "dpkts": "total_bwd_packets",
    "sbytes": "total_length_fwd_packets",
    "dbytes": "total_length_bwd_packets",
    "smean": "fwd_packet_length_mean",
    "dmean": "bwd_packet_length_mean",
    "rate": "flow_packets_per_sec",
    "sinpkt": "fwd_iat_mean",
    "dinpkt": "bwd_iat_mean",
    "sjit": "flow_iat_std",
    "djit": "bwd_iat_mean",
    "sloss": "_drop_sloss",
    "dloss": "_drop_dloss",
    "attack_cat": "Label",
    "srcip": "source_ip",
    "dstip": "destination_ip",
    "proto": "protocol",
    "stime": "timestamp",
    "ltime": "_drop_ltime",
}


def severity_for(label: str, confidence: float) -> str:
    """Translate a prediction into an operational severity level."""
    if label == "Normal":
        return "Info"
    score = float(confidence) * CLASS_RISK_WEIGHT.get(label, 0.5)
    if score >= 0.78:
        return "Critical"
    if score >= 0.58:
        return "High"
    if score >= 0.38:
        return "Medium"
    return "Low"


def threat_score(label: str, confidence: float) -> int:
    """0-100 risk score shown in the UI."""
    if label == "Normal":
        return int(round((1 - confidence) * 8))
    return int(round(min(100, confidence * CLASS_RISK_WEIGHT.get(label, 0.5) * 100)))

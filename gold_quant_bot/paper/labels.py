"""Etiquetas legibles compartidas en inglés para figuras y tablas del artículo.

Centraliza la traducción desde identificadores internos del código (con guiones
bajos) hacia rótulos de publicación usados conjuntamente en F1, F3, T01 y T07.
Ninguna función ofrece valores por defecto silenciosos: cualquier identificador no
registrado lanza ``KeyError`` explícitamente.
"""

from __future__ import annotations

SAFEGUARD_LABELS: dict[str, str] = {
    "ablation_correctness": "Ablation correctness",
    "acceptance_criteria": "Acceptance criteria",
    "conservative_fills": "Conservative fills",
    "data_forensics": "Data forensics",
    "forward_only_hmm": "Forward-only HMM",
    "next_open_execution": "Next-open execution",
    "noise_floor_correctness": "Noise-floor statistics",
    "one_position": "One open position",
    "purged_cv": "Purged validation",
    "realistic_costs": "Realistic costs",
    "risk_controls": "Risk controls",
    "sealed_holdout": "Sealed hold-out",
    "signal_spec": "Signal specification",
    "tax_asymmetry": "Tax asymmetry",
    "trial_registry_dsr": "Trial registry and DSR",
    "truncation_invariance": "Truncation invariance",
    "zoneinfo_sessions": "Time-zone sessions",
}

FEATURE_LABELS: dict[str, str] = {
    "atr_pct": "ATR (% of price)",
    "hurst_500": "Hurst exponent (500 bars)",
    "kf_dist_atr": "Distance to Kalman level (ATR)",
    "kf_velocity": "Kalman velocity",
    "kf_zscore": "Kalman innovation z-score",
    "log_ret": "Log return",
    "mom_4": "Momentum, 4 bars",
    "mom_16": "Momentum, 16 bars",
    "rollover": "Rollover hour",
    "sess_london": "London session",
    "sess_new_york": "New York session",
    "sess_overlap": "Overlap session",
}


def safeguard_label(safeguard_id: str) -> str:
    """Devuelve la etiqueta editorial de una salvaguarda; falla si falta en el diccionario."""
    return SAFEGUARD_LABELS[safeguard_id]


def feature_label(feature_id: str) -> str:
    """Devuelve la etiqueta editorial de una feature; falla si falta en el diccionario."""
    return FEATURE_LABELS[feature_id]

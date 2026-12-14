"""cqf_data - shared data-loading facade for TriMED.

Two feature stores are expected under ``TRIMED_DATA_ROOT`` (default
``./data``):

  <root>/<TASK>/aligned_{train,val,test}.npz        (TASK in AF/HF/AHF/CI)
      y (N,) float32            admission-level label
      hadm_id (N,) int64        MIMIC hospital admission id
      subject_id (N,) int64     MIMIC subject id
      X_ehr (N, D_ehr) float32  structured EHR features (TF-IDF/OHE blocks)
      X_cxr (N, D_cxr) float32  global CXR feature (fallback level)
  <root>/<TASK>/vectorizer.pkl                      (optional)
      fitted column transformer; ``train_tri.ehr_block_dims`` reads the
      per-block widths from it when present, else falls back to one block.
  <root>/data/<TASK>/ecg_founder_<TASK>.npz
      tokens (N_ecg, T, C) float32  ECG tokens, indexed by hadm_id
      hadm_id (N_ecg,) int64
      dx_logits (N_ecg, n_cls) float32  (optional; enables the NSR subset)

``load_split`` returns the FULL split; admissions without an ECG are marked
``a_ecg == 0`` and their token rows are zero.  Callers decide how to treat
unavailable modalities (TriMED masks them inside the fusion).
"""
from pathlib import Path

import numpy as np
import torch

DATA_ROOT = Path(__import__("os").environ.get("TRIMED_DATA_ROOT", "./data"))
FW = DATA_ROOT            # <root>/<TASK>/... feature store
PROJ = DATA_ROOT          # kept for backward-compatible imports
TASKS = ("AF", "HF", "AHF", "CI")


def to_dev(d, dev):
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.as_tensor(v).to(dev)
        elif isinstance(v, (list, tuple)):
            out[k] = v          # e.g. cxr_levels: kept numpy; downstream uses torch.from_numpy
        else:
            out[k] = v
    return out


def load_split(task, split, limit=None):
    z = np.load(FW / task / f"aligned_{split}.npz", allow_pickle=False)
    y = z["y"].astype(np.float32)
    hadm = z["hadm_id"].astype(np.int64)
    ehr = z["X_ehr"].astype(np.float32)
    cxr = z["X_cxr"].astype(np.float32)

    ef = np.load(PROJ / "data" / task / f"ecg_founder_{task}.npz",
                 allow_pickle=False)
    pos = {int(h): i for i, h in enumerate(ef["hadm_id"].astype(np.int64).tolist())}
    tok = ef["tokens"].astype(np.float32)
    ecg = np.zeros((len(y), tok.shape[1], tok.shape[2]), dtype=np.float32)
    a_ecg = np.zeros(len(y), dtype=np.float32)
    for i, h in enumerate(hadm.tolist()):
        j = pos.get(int(h), -1)
        if j >= 0:
            ecg[i] = tok[j]
            a_ecg[i] = 1.0

    d = {"y": y, "hadm": hadm, "subject_id": z["subject_id"].astype(np.int64),
         "a_ecg": a_ecg, "ehr": ehr, "ecg": ecg, "cxr": cxr}
    if limit:
        d = {k: v[:limit] for k, v in d.items()}
    return d

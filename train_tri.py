#!/usr/bin/env python
"""Train / evaluate TriMED (or the concat baseline) on one task and seed.

Data
  EHR / labels / ECG : shared feature store via `cqf_data.load_split`
  CXR                : DINOv2-base 4-level pyramid
                       (`aligned_cxr_dinov2_{split}.npz`, built by
                        extract_dinov2_levels.py)
  The concat baseline and TriMED consume the same CXR features (DINOv2 c1
  serves as the global fallback level).

Usage
  python train_tri.py --task AF --arm trimed --seed 42 \
      --run-dir runs/af_s42_trimed
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, f1_score,
                             roc_auc_score)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import ABL, build_model, count_parameters       # noqa: E402
from cqf_data import FW, PROJ, load_split, to_dev           # noqa: E402

BCE = F.binary_cross_entropy_with_logits


# ---------------------------------------------------------------------------
# data: attach the DINOv2 4-level pyramid
# ---------------------------------------------------------------------------
def ehr_block_dims(task: str, ehr_dim: int) -> tuple[int, ...]:
    """Read the per-task TF-IDF/OHE block widths from the fitted vectorizer.

    AF/HF/AHF/CI have different lab/OHE vocabulary sizes (e.g. HF is 3298-d,
    not 3312-d), so the EHR block split must not be hard-coded.
    """
    p = FW / task / "vectorizer.pkl"
    if not p.exists():
        return (ehr_dim,)
    import pickle
    ct = pickle.load(open(p, "rb"))
    want = ("tfidf_hist", "tfidf_surg", "tfidf_lab", "ohe")
    dims = {}
    for name, trans, _cols in ct.transformers_:
        if name in want:
            try:
                dims[name] = len(trans.get_feature_names_out())
            except Exception:
                dims[name] = getattr(trans, "n_features_out_", 0)
    out = tuple(int(dims[n]) for n in want)
    assert sum(out) == ehr_dim, (task, out, ehr_dim)
    return out


def attach_levels(d: dict, task: str, split: str) -> dict:
    p = FW / task / f"aligned_cxr_dinov2_{split}.npz"
    z = np.load(p, allow_pickle=False)
    n = len(d["y"])                      # `--limit` truncates to first n rows
    m = len(z["hadm_id"])
    assert n <= m, (n, m)
    assert np.array_equal(z["hadm_id"][:n], d["hadm"][:n]), \
        "DINOv2 levels are not aligned with the EHR rows"
    levels = [z[k][:n].astype(np.float32) for k in ("c1", "c2", "c3", "c4")]
    d["cxr_levels"] = levels
    d["cxr"] = levels[0]                       # concat / fallback uses c1
    d["a_c"] = (levels[0].reshape(n, -1).sum(1) != 0).astype(np.float32)
    return d


def to_dev_with_levels(d: dict, dev: torch.device) -> dict:
    d = to_dev(d, dev)
    d["cxr_levels"] = [torch.from_numpy(x).to(dev) for x in d["cxr_levels"]]
    return d


def _drop_features(x, p):
    if p <= 0:
        return x
    return x * (torch.rand_like(x) > p).to(x.dtype)


def _drop_tokens(x, p):
    if p <= 0:
        return x
    b, n, _ = x.shape
    mask = (torch.rand(b, n, 1, device=x.device) > p).to(x.dtype)
    return x * mask


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def _safe_auroc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _safe_auprc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def best_threshold(y, s):
    ths = np.linspace(0.02, 0.98, 97)
    f1s = [f1_score(y, (s >= t).astype(int), zero_division=0) for t in ths]
    i = int(np.argmax(f1s))
    return float(ths[i]), float(f1s[i])


def compute_metrics(y, s, th=0.5):
    return {
        "n": int(len(y)),
        "events": int(y.sum()),
        "auroc": _safe_auroc(y, s),
        "auprc": _safe_auprc(y, s),
        "f1": float(f1_score(y, (s >= th).astype(int), zero_division=0)),
        "f1_at_0.5": float(f1_score(y, (s >= 0.5).astype(int),
                                    zero_division=0)),
        "threshold": float(th),
    }


def nsr_prob_for_hadm(task: str) -> dict:
    e = np.load(PROJ / "data" / task / f"ecg_founder_{task}.npz",
                allow_pickle=False)
    dl = e["dx_logits"].astype(np.float32)
    p = 1.0 / (1.0 + np.exp(-dl[:, 1]))
    return {int(h): float(v) for h, v in zip(e["hadm_id"], p)}


# ---------------------------------------------------------------------------
# loss / loop
# ---------------------------------------------------------------------------
def total_loss(out, y, pos_weight, args, a_c, a_g):
    loss = BCE(out["logit"], y, pos_weight=pos_weight)
    if out.get("aux") is not None:
        ax = out["aux"]
        la = BCE(ax["ehr"], y, pos_weight=pos_weight)
        lc = BCE(ax["cxr"], y, pos_weight=pos_weight, reduction="none")
        lg = BCE(ax["ecg"], y, pos_weight=pos_weight, reduction="none")
        la = la + (lc * a_c).sum() / a_c.sum().clamp_min(1.0)
        la = la + (lg * a_g).sum() / a_g.sum().clamp_min(1.0)
        loss = loss + args.w_aux * la
    if out.get("aux_levels") is not None:
        for w, a in zip((0.4, 0.3, 0.2), out["aux_levels"]):
            loss = loss + args.w_deep * w * BCE(a, y, pos_weight=pos_weight)
    return loss


def forward_batch(model, d, idx, args):
    a_c, a_g = d["a_c"][idx], d["a_ecg"][idx]
    levels = [x[idx] for x in d["cxr_levels"]]
    return model(d["ehr"][idx], d["cxr"][idx], d["ecg"][idx],
                 a_c=a_c, a_g=a_g, cxr_levels=levels)


def train_epoch(model, d, opt, args, pos_weight):
    model.train()
    n = len(d["y"])
    perm = torch.randperm(n, device=d["y"].device)
    tot, nb = 0.0, 0
    for i in range(0, n, args.bs):
        idx = perm[i:i + args.bs]
        x_e = _drop_features(d["ehr"][idx], args.feature_dropout)
        x_c = _drop_tokens(d["cxr"][idx], args.cxr_token_dropout)
        x_g = _drop_tokens(d["ecg"][idx].float(), args.ecg_token_dropout)
        levels = [_drop_tokens(x[idx], args.cxr_token_dropout)
                  for x in d["cxr_levels"]]
        out = model(x_e, x_c, x_g, a_c=d["a_c"][idx], a_g=d["a_ecg"][idx],
                    cxr_levels=levels)
        loss = total_loss(out, d["y"][idx], pos_weight, args,
                          d["a_c"][idx], d["a_ecg"][idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += float(loss)
        nb += 1
    return tot / max(nb, 1)


@torch.no_grad()
def predict(model, d, args):
    model.eval()
    n = len(d["y"])
    logits = []
    for i in range(0, n, args.bs * 2):
        idx = torch.arange(i, min(i + args.bs * 2, n), device=d["y"].device)
        out = forward_batch(model, d, idx, args)
        logits.append(out["logit"].float().cpu())
    z = torch.cat(logits).numpy()
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="AF")
    ap.add_argument("--arm", default="trimed", choices=["trimed", "concat"])
    ap.add_argument("--modalities", default="ecg",
                    help="subset of e,c,g to enable (e/c/g/ec/eg/cg/ecg)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--dec-c", default="64,128,192,320",
                    help="decoder widths L1,L2,L3,L4")
    ap.add_argument("--feature-dropout", type=float, default=0.0)
    ap.add_argument("--cxr-token-dropout", type=float, default=0.0)
    ap.add_argument("--ecg-token-dropout", type=float, default=0.0)
    ap.add_argument("--w-aux", type=float, default=0.1)
    ap.add_argument("--w-deep", type=float, default=1.0)
    ap.add_argument("--early-metric", default="auroc",
                    choices=["auroc", "auprc", "combined"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    # [ablation] module switches; defaults reproduce the full TriMED model
    ap.add_argument("--no-seb", action="store_true",
                    help="remove the L4 shared-evidence bottleneck and the "
                         "EHR bottleneck context branch")
    ap.add_argument("--no-ca", action="store_true",
                    help="remove the ContextAggregator stage injection")
    ap.add_argument("--no-rb", action="store_true",
                    help="remove the RefinementBlocks")
    ap.add_argument("--no-sca", action="store_true",
                    help="remove the SCA-Gate skip attention")
    ap.add_argument("--no-ra", action="store_true",
                    help="replace ResidualAttention with Identity")
    ap.add_argument("--md-mode", default="gate",
                    choices=["gate", "guided3", "uniform", "scalar", "attnunet",
                             "concat", "sum", "max", "mult"],
                    help="MD-Gate slot variant: learned gates or classic "
                         "fusion rules (concat/sum/max/mult)")
    ap.add_argument("--msc-mode", default="mn",
                    choices=["mn", "none", "se", "eca"],
                    help="channel-attention variant: MN-MSCA (mn), SE-Net (se), ECA-Net (eca)")
    args = ap.parse_args()

    # [ablation] wire the switches before build_model()
    ABL.seb = not args.no_seb
    ABL.ca = not args.no_ca
    ABL.rb = not args.no_rb
    ABL.sca = not args.no_sca
    ABL.ra = not args.no_ra
    ABL.md = args.md_mode
    ABL.msc = args.msc_mode

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dev = torch.device(args.device)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tr, va, te = [], [], []
    for split, dst in zip(("train", "val", "test"), (tr, va, te)):
        d = attach_levels(load_split(args.task, split, args.limit),
                          args.task, split)
        dst.append(to_dev_with_levels(d, dev))
    tr, va, te = tr[0], va[0], te[0]
    print(f"[tri] arm={args.arm} task={args.task} seed={args.seed} "
          f"rows {len(tr['y'])}/{len(va['y'])}/{len(te['y'])} "
          f"ECG {int(tr['a_ecg'].sum())}/{int(va['a_ecg'].sum())}/"
          f"{int(te['a_ecg'].sum())}", flush=True)

    dec_c = tuple(int(x) for x in args.dec_c.split(","))
    ehr_blocks = ehr_block_dims(args.task, tr["ehr"].shape[1])
    print(f"[tri] ehr_blocks = {ehr_blocks} (sum {sum(ehr_blocks)})",
          flush=True)
    model = build_model(
        args.arm, ehr_dim=tr["ehr"].shape[1], ehr_blocks=ehr_blocks,
        cxr_dim=tr["cxr"].shape[2], ecg_dim=tr["ecg"].shape[2], d=256,
        dropout=args.dropout, dec_c=dec_c, modalities=args.modalities,
    ).to(dev)
    n_par = count_parameters(model)
    print(f"[tri] params = {n_par/1e6:.3f} M | dec_c={dec_c}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)

    def _lr_lambda(ep: int) -> float:
        w = args.warmup
        if w > 0 and ep < w:
            return float(ep + 1) / float(w)
        p = (ep - w) / max(1, args.epochs - w)
        p = min(max(p, 0.0), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ytr = tr["y"]
    pos_weight = torch.tensor(
        [float((len(ytr) - ytr.sum()) / ytr.sum().clamp_min(1.0))],
        device=dev)
    print(f"[tri] pos_weight = {float(pos_weight):.3f}", flush=True)

    best_score, best_val_auc, best_state, best_ep, bad = (
        -1.0, -1.0, None, -1, 0)
    hist = []
    for ep in range(args.epochs):
        te0 = time.time()
        loss = train_epoch(model, tr, opt, args, pos_weight)
        sched.step()
        va_s = predict(model, va, args)
        yv = va["y"].detach().cpu().numpy()
        va_auc, va_ap = _safe_auroc(yv, va_s), _safe_auprc(yv, va_s)
        if args.early_metric == "auroc":
            score = va_auc
        elif args.early_metric == "auprc":
            score = va_ap
        else:
            score = 0.5 * va_auc + 0.5 * va_ap
        rec = {"epoch": ep, "train_loss": loss, "val_auroc": va_auc,
               "val_auprc": va_ap, "score": score,
               "lr": float(opt.param_groups[0]["lr"]),
               "sec": round(time.time() - te0, 1)}
        hist.append(rec)
        print(f"[tri] ep{ep:02d} loss={loss:.4f} val_auroc={va_auc:.4f} "
              f"val_auprc={va_ap:.4f} ({rec['sec']}s)", flush=True)
        if not math.isnan(score) and score > best_score + 1e-5:
            best_score, best_val_auc, best_ep, bad = score, va_auc, ep, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[tri] early stop ep{ep}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    va_s = predict(model, va, args)
    yv = va["y"].detach().cpu().numpy()
    th, th_f1 = best_threshold(yv, va_s)
    te_s = predict(model, te, args)
    yt = te["y"].detach().cpu().numpy()
    a_g = te["a_ecg"].detach().cpu().numpy()
    hadm = te["hadm"].detach().cpu().numpy()

    test = compute_metrics(yt, te_s, th=th)
    test["f1_val_threshold"] = th_f1
    test_ecg = compute_metrics(yt[a_g > 0], te_s[a_g > 0], th=th) \
        if (a_g > 0).sum() > 0 else None
    test_nsr = None
    try:
        nsr_map = nsr_prob_for_hadm(args.task)
        nsr = np.array([nsr_map.get(int(h), 0.0) for h in hadm])
        m = (a_g > 0) & (nsr > 0.5)
        if m.sum() > 0:
            test_nsr = compute_metrics(yt[m], te_s[m], th=th)
            test_nsr["n_ecg_nsr"] = int(m.sum())
    except Exception as exc:  # noqa: BLE001
        print(f"[tri] NSR subset skipped: {exc}", flush=True)

    metrics = {
        "arm": args.arm, "task": args.task, "seed": args.seed,
        "n_train": len(tr["y"]), "n_val": len(va["y"]),
        "n_test": len(te["y"]),
        "n_ecg_train": int(tr["a_ecg"].sum()),
        "n_ecg_val": int(va["a_ecg"].sum()),
        "n_ecg_test": int(a_g.sum()),
        "params": int(n_par), "dec_c": list(dec_c),
        "best_epoch": best_ep, "best_val_auroc": float(best_val_auc),
        "best_score": float(best_score),
        "val_threshold": float(th), "val_f1_at_threshold": float(th_f1),
        "test": test, "test_ecg": test_ecg, "test_nsr": test_nsr,
        "history": hist,
        "args": vars(args) | {"run_dir": str(args.run_dir)},
        "runtime_s": round(time.time() - t0, 1),
    }
    (args.run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str))
    np.savez_compressed(args.run_dir / "preds_val.npz", y=yv, score=va_s,
                        a_ecg=va["a_ecg"].detach().cpu().numpy(),
                        hadm=va["hadm"].detach().cpu().numpy())
    np.savez_compressed(args.run_dir / "preds_test.npz", y=yt, score=te_s,
                        a_ecg=a_g, hadm=hadm)
    torch.save({"model": model.state_dict(), "args": vars(args),
                "metrics": metrics}, args.run_dir / "model.pt")

    print(f"[tri] DONE {args.arm} {args.task} s{args.seed}: "
          f"test AUROC={test['auroc']:.4f} AUPRC={test['auprc']:.4f} "
          f"F1={test['f1']:.4f} (val th={th:.2f}); ECG-subset "
          f"AUROC={test_ecg['auroc'] if test_ecg else float('nan'):.4f}; "
          f"{metrics['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

# TriMED — Tri-modal Multi-granularity Evidence Decoder

TriMED is a tri-modal (EHR + CXR + ECG) admission-level prediction model for
four inpatient outcomes — atrial fibrillation (AF), heart failure (HF),
acute heart failure (AHF), and cerebral ischemia (CI) — on linked
MIMIC-IV / MIMIC-CXR / MIMIC-IV-ECG cohorts. It runs on frozen unimodal
encoders and trains a compact multi-granularity decoder (≈9.82 M parameters)
that preserves each modality's native geometry, decodes the CXR and ECG
streams in parallel around a shared evidence bottleneck, injects EHR context
at every stage, and fuses the two imaging streams with an availability-masked
competition gate under level-wise deep supervision.

## Repository layout

```
TriMED-Model/
├── model.py                   TriMED decoder (modules, ablation switches, concat baseline)
├── train_tri.py               train/evaluate on one task and seed
├── cqf_data.py                data-loading facade over the aligned feature stores
├── extract_dinov2_levels.py   CXR DINOv2-base 4-level pyramid extraction + per-task join
├── smoke_test.py              shape / backward smoke test
├── requirements.txt
├── LICENSE
└── LICENSE-MedCAGD
```

## Environment

```bash
pip install -r requirements.txt        # torch 2.x, transformers, numpy, pandas, scikit-learn, pillow
python smoke_test.py                   # builds both arms, checks shapes and backward (CPU or GPU)
```

## Data

The cohort is built from three public, de-identified databases accessed via
the [PhysioNet](https://physionet.org/) credentialed data-use agreement
(after completing the required training):

- MIMIC-IV (v2.2) — structured EHR: diagnoses, procedures, admission-day laboratories
- MIMIC-CXR — chest radiographs
- MIMIC-IV-ECG — 12-lead ECG recordings

**No data files are distributed with this repository.** You must obtain the
databases yourself under the credentialed access agreement and build the
feature stores described next.

## Feature stores

All paths below are relative to `TRIMED_DATA_ROOT` (default `./data`;
export it to wherever you keep the stores):

```
export TRIMED_DATA_ROOT=/path/to/data
```

| Store | Produced by | Contents |
|---|---|---|
| `<TASK>/aligned_{train,val,test}.npz` | your cohort-alignment step (EHR features, labels, hadm order) | `y`, `hadm_id`, `subject_id`, `X_ehr`, `X_cxr` |
| `<TASK>/vectorizer.pkl` (optional) | your EHR featurization step | fitted TF-IDF/OHE column transformer; used to read per-block widths |
| `data/<TASK>/ecg_founder_<TASK>.npz` | your ECG encoding step (ECGFounder tokens, one row per hadm) | `tokens` (N_ecg, T, C), `hadm_id`, optional `dx_logits` |
| `<TASK>/aligned_cxr_dinov2_{split}.npz` | `extract_dinov2_levels.py` (stage `join`) | 4-level DINOv2 pyramid `c1..c4` (8×8/4×4/2×2/1×1 × 768-d) keyed by `hadm_id` |

For the CXR pyramid, `extract_dinov2_levels.py --stage extract` reads a
manifest CSV at `<root>/shared/cxr_manifest_task.csv` with columns
`jpg_path`, `jpg_exists`, `hadm_id`, `subject_id` (one row per radiograph),
extracts layers {3, 6, 9, 12} of `facebook/dinov2-base` (drop CLS, adaptive
pool to 8×8/4×4/2×2/1×1), and `--stage join` re-orders the pools into each
`aligned_{split}.npz` row order.

## Training

```bash
# one task, one seed (repeat over AF/HF/AHF/CI and seeds 42-46)
python train_tri.py --task AF --arm trimed --seed 42 --run-dir runs/af_s42_trimed

# concat baseline
python train_tri.py --task AF --arm concat --seed 42 --run-dir runs/af_s42_concat
```

Each run writes `metrics.json`, `preds_val.npz`, `preds_test.npz`, and
`model.pt` into `--run-dir`. Reported per-task five-seed means are in the
paper. Ablation switches (`--no-seb/--no-ca/--no-rb/--no-sca/--no-ra`,
`--md-mode`, `--msc-mode`) are wired in `train_tri.py`; defaults reproduce
the full TriMED model.

## Citation

If you use this code, please cite the TriMED paper ( BibTeX entry to be
added upon publication ).

## License

This repository is released under the MIT License; see `LICENSE`.

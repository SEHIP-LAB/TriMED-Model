#!/usr/bin/env python
"""Shape / gradient smoke test for TriMED.  Run on CPU or GPU.

    python smoke_test.py
"""
import torch

from model import build_model, count_parameters, DEC_C, CXR_GRIDS, ECG_GRIDS


def main():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b = 4

    model = build_model("trimed").to(dev)
    n = count_parameters(model)
    print(f"[params] TriMED = {n/1e6:.3f} M")

    x_e = torch.randn(b, 3312, device=dev)
    x_c = torch.randn(b, 64, 768, device=dev)
    x_g = torch.randn(b, 20, 1024, device=dev)
    a_c = torch.ones(b, device=dev)
    a_g = torch.tensor([1.0, 1.0, 0.0, 0.0], device=dev)

    # ---- fallback: pyramid from last-layer tokens ------------------------
    out = model(x_e, x_c, x_g, a_c=a_c, a_g=a_g)
    print("[fallback] logit", tuple(out["logit"].shape),
          "| alpha", tuple(out["alpha"].shape),
          "| aux_levels", len(out["aux_levels"]))
    print("[fallback] alpha rows", out["alpha"][:, 0, :].detach().cpu().numpy())
    assert out["logit"].shape == (b,)
    assert out["alpha"].shape == (b, 4, 2)

    loss = out["logit"].sum() + sum(a.sum() for a in out["aux_levels"])
    loss.backward()
    print("[fallback] backward ok")

    # ---- native multi-level features (re-extracted) ---------------------
    model.zero_grad(set_to_none=True)
    cxr_levels = [torch.randn(b, CXR_GRIDS[l][0] * CXR_GRIDS[l][1], 768,
                              device=dev) for l in range(4)]
    ecg_levels = [torch.randn(b, ECG_GRIDS[l][0] * ECG_GRIDS[l][1], 1024,
                              device=dev) for l in range(4)]
    out2 = model(x_e, x_c, x_g, a_c=a_c, a_g=a_g,
                 cxr_levels=cxr_levels, ecg_levels=ecg_levels)
    print("[native] logit", tuple(out2["logit"].shape),
          "| alpha", tuple(out2["alpha"].shape))
    out2["logit"].sum().backward()
    print("[native] backward ok")

    # ---- per-level dims can differ (real ECGFounder stages) -------------
    model2 = build_model("trimed",
                         cxr_level_dims=[768, 768, 768, 768],
                         ecg_level_dims=[64, 128, 256, 1024]).to(dev)
    ecg_levels2 = [torch.randn(b, ECG_GRIDS[l][0] * ECG_GRIDS[l][1],
                               c, device=dev)
                   for l, c in enumerate([64, 128, 256, 1024])]
    out3 = model2(x_e, x_c, x_g, a_c=a_c, a_g=a_g,
                  cxr_levels=cxr_levels, ecg_levels=ecg_levels2)
    print("[native/diff-dims] logit", tuple(out3["logit"].shape))

    # ---- concat baseline ------------------------------------------------
    base = build_model("concat").to(dev)
    ob = base(x_e, x_c, x_g, a_c=a_c, a_g=a_g)
    print(f"[params] Concat = {count_parameters(base)/1e6:.3f} M",
          "| logit", tuple(ob["logit"].shape))

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()

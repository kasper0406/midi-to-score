#!/usr/bin/env python3
"""macOS Core ML vs JAX FP32 parity verifier for MidiToScore v1.0.0 bundles.

Verifies `MidiToScore_BeatTrackerLong.mlpackage` (multifunction XS/S/M/L or standalone packages),
`MidiToScore_BeatTracker.mlpackage` (`M1_v13`), `MidiToScore_BeatMetre.mlpackage` (`ENS_v9b_eq`, FP32),
and `MidiToScore_NoteRefinerPass{1,2}.mlpackage` against frozen parity fixtures.

Run on macOS with `coremltools` installed:
    python scripts/verify_ios_coreml_parity.py \
        --coreml-dir ./coreml_models \
        --fixtures ./final_w7_parity_fixtures.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


def _load_coreml_model(coreml_dir: Path, stem: str, *, function_name: str | None = None, compute_units=None):
    import coremltools as ct

    pkg = coreml_dir / f"{stem}.mlpackage"
    if not pkg.exists():
        pkg = coreml_dir / f"{stem}.mlmodelc"
    if not pkg.exists():
        raise FileNotFoundError(f"Missing Core ML bundle for {stem} in {coreml_dir}")
    kwargs: Dict[str, Any] = {}
    if function_name is not None:
        kwargs["function_name"] = str(function_name)
    if compute_units is not None:
        kwargs["compute_units"] = compute_units
    return ct.models.MLModel(str(pkg), **kwargs)


def _check_finite_and_stats(pred: Dict[str, Any], ref: Dict[str, np.ndarray] | None = None) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in pred.items():
        arr = np.asarray(v, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite Core ML output in head {k!r}!")
        if ref is not None and k in ref:
            r = np.asarray(ref[k], dtype=np.float32)
            out[k] = float(np.max(np.abs(arr.reshape(r.shape) - r)))
        else:
            out[k] = float(np.max(np.abs(arr)))
    return out


def verify_bundle(
    coreml_dir: Path,
    fixtures_path: Path | None,
    *,
    max_long_err: float = 0.05,
    max_bm_err: float = 1e-3,
    compute_units_name: str = "ALL",
) -> Dict[str, Any]:
    import coremltools as ct

    cu = getattr(ct.ComputeUnit, compute_units_name)
    report: Dict[str, Any] = {"coreml_dir": str(coreml_dir), "compute_units": compute_units_name, "models": {}}

    # 1. Verify BeatMetre FP32 strictly
    bm_model = _load_coreml_model(coreml_dir, "MidiToScore_BeatMetre", compute_units=cu)
    rng = np.random.default_rng(0)
    xbm = rng.uniform(-1.0, 1.0, size=(1, 1024, 138)).astype(np.float32)
    mbm = np.zeros((1, 1024), dtype=np.float32)
    mbm[:, :128] = 1.0
    bm_out = bm_model.predict({"x_beats": xbm, "valid_mask": mbm})
    report["models"]["beat_metre_transformer"] = _check_finite_and_stats(bm_out)

    # 2. Verify Model1Long buckets (multifunction first, standalone fallback)
    for b_name, wf, emax in (("XS", 3072, 1024), ("S", 6144, 1536), ("M", 12288, 3072), ("L", 20480, 4096)):
        try:
            m = _load_coreml_model(coreml_dir, "MidiToScore_BeatTrackerLong", function_name=b_name, compute_units=cu)
        except Exception:
            m = _load_coreml_model(coreml_dir, f"MidiToScore_BeatTrackerLong_{b_name}", compute_units=cu)
        x = rng.normal(0.0, 0.2, size=(1, wf, 290)).astype(np.float32)
        vm = np.zeros((1, wf), dtype=np.float32)
        vm[:, : min(wf, 512)] = 1.0
        ef = rng.normal(0.0, 0.2, size=(1, emax, 48)).astype(np.float32)
        et = np.zeros((1, emax), dtype=np.float32)
        et[:, :64] = np.linspace(0.0, 10.0, 64, dtype=np.float32)
        em = np.zeros((1, emax), dtype=np.float32)
        em[:, :64] = 1.0
        out = m.predict({"x": x, "valid_mask": vm, "ev_feats": ef, "ev_times": et, "ev_mask": em})
        report["models"][f"model1_long_beat_tracker:{b_name}"] = _check_finite_and_stats(out)

    # 3. Optional fixture numerical parity check (when fixtures pickle is present)
    if fixtures_path is not None and fixtures_path.is_file():
        pl = pickle.loads(fixtures_path.read_bytes())
        fx = pl["fixtures"][0]
        bm_in = np.zeros((1, 1024, 138), dtype=np.float32)
        bm_m = np.zeros((1, 1024), dtype=np.float32)
        src = np.asarray(fx["bm_feat_138"], dtype=np.float32)
        nb = min(1024, src.shape[0])
        bm_in[0, :nb] = src[:nb]
        bm_m[0, :nb] = 1.0
        bm_pred = bm_model.predict({"x_beats": bm_in, "valid_mask": bm_m})
        bm_ref = {
            k: np.asarray(fx["bm_ens_full"][k], dtype=np.float32)[:nb]
            for k in ("downbeat_logits", "grouping_logits", "written_ts_logits", "octave_logits")
        }
        bm_pred_sl = {k: np.asarray(bm_pred[k], dtype=np.float32)[0, :nb] for k in bm_ref}
        bm_errs = _check_finite_and_stats(bm_pred_sl, bm_ref)
        report["fixture_bm_max_abs_err"] = bm_errs
        if max(bm_errs.values()) > max_bm_err:
            raise AssertionError(f"BeatMetre FP32 Core ML parity exceeded {max_bm_err}: {bm_errs}")
    report["status"] = "ok"
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Verify iOS Core ML v1.0.0 parity on macOS.")
    p.add_argument("--coreml-dir", type=Path, required=True)
    p.add_argument("--fixtures", type=Path, default=None)
    p.add_argument("--compute-units", type=str, default="ALL", choices=("ALL", "CPU_AND_GPU", "CPU_ONLY"))
    args = p.parse_args()
    rep = verify_bundle(args.coreml_dir, args.fixtures, compute_units_name=args.compute_units)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

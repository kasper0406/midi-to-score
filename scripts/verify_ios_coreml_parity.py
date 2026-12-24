#!/usr/bin/env python3
"""macOS Core ML vs JAX FP32 parity verifier for MidiToScore v2.0.0 (and v1.2.0 / v1.1.0 / v1.0.0) bundles.

Verifies `MidiToScore_BeatTrackerLong.mlpackage` (multifunction XS/S/M/L or standalone packages),
optional `MidiToScore_BeatTracker.mlpackage` (`M1_v13`, present in v1.0.0 bundles),
`MidiToScore_BeatMetre.mlpackage` (`BeatMetreEnsembleV9b`, FP32),
and `MidiToScore_NoteRefinerPass{1,2}.mlpackage`, plus reports on-disk MiB sizes.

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
from typing import Any, Dict

import numpy as np


def _dir_size_mib(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = path.stat().st_size if path.is_file() else sum(
        f.stat().st_size for f in path.rglob("*") if f.is_file()
    )
    return round(total / (1024.0 * 1024.0), 3)


def _find_pkg(coreml_dir: Path, stem: str) -> Path | None:
    for ext in (".mlpackage", ".mlmodelc"):
        p = coreml_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _load_coreml_model(coreml_dir: Path, stem: str, *, function_name: str | None = None, compute_units=None):
    import coremltools as ct

    pkg = _find_pkg(coreml_dir, stem)
    if pkg is None:
        raise FileNotFoundError(f"Missing Core ML bundle for {stem} in {coreml_dir}")
    kwargs: Dict[str, Any] = {}
    if function_name is not None:
        kwargs["function_name"] = str(function_name)
    if compute_units is not None:
        kwargs["compute_units"] = compute_units
    return ct.models.MLModel(str(pkg), **kwargs)


def _check_finite_and_stats(
    pred: Dict[str, Any],
    ref: Dict[str, np.ndarray] | None = None,
    *,
    expected_shapes: Dict[str, list[int]] | None = None,
    model_label: str = "",
) -> Dict[str, float]:
    if expected_shapes is not None:
        got_keys = set(pred.keys())
        exp_keys = set(expected_shapes.keys())
        if got_keys != exp_keys:
            raise AssertionError(
                f"{model_label}: output head mismatch: got {sorted(got_keys)}, expected {sorted(exp_keys)}"
            )
    out: Dict[str, float] = {}
    for k, v in pred.items():
        arr = np.asarray(v, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"{model_label or 'CoreML'}: non-finite output in head {k!r}!")
        if expected_shapes is not None:
            exp_sh = [int(d) for d in expected_shapes[k]]
            if list(arr.shape) != exp_sh:
                raise AssertionError(
                    f"{model_label}: output {k!r} shape {list(arr.shape)} != expected {exp_sh}"
                )
        if ref is not None and k in ref:
            r = np.asarray(ref[k], dtype=np.float32)
            out[k] = float(np.max(np.abs(arr.reshape(r.shape) - r)))
        else:
            out[k] = float(np.max(np.abs(arr)))
    return out


def _expected_shapes_from_cfg(
    rc_models: Dict[str, Any] | None,
    model_key: str,
    fallback: Dict[str, list[int]],
) -> Dict[str, list[int]]:
    if rc_models and model_key in rc_models and isinstance(rc_models[model_key].get("output_shapes"), dict):
        return {str(k): [int(d) for d in v] for k, v in rc_models[model_key]["output_shapes"].items()}
    return fallback


def _default_m1_output_shapes(wf: int) -> Dict[str, list[int]]:
    tw = wf // 2
    return {
        "event_logits": [1, wf, 3],
        "grouping_logits": [1, tw, 10],
        "ibi_logits": [1, wf, 55],
        "phase_sc": [1, wf, 2],
        "subbeat_logits": [1, wf],
        "subframe": [1, wf],
        "ts_change_logits": [1, tw],
        "written_ts_logits": [1, tw, 18],
    }


def _read_input_dim_from_model(model: Any, input_name: str, default_dim: int) -> int:
    try:
        desc = model.get_spec().description.input
        for inp in desc:
            if inp.name == input_name and inp.type.multiArrayType.shape:
                return int(inp.type.multiArrayType.shape[-1])
    except Exception:
        pass
    return default_dim


def verify_bundle(
    coreml_dir: Path,
    fixtures_path: Path | None,
    *,
    runtime_config_path: Path | None = None,
    max_long_err: float = 0.05,
    max_bm_err: float = 1e-3,
    compute_units_name: str = "ALL",
) -> Dict[str, Any]:
    import coremltools as ct

    cu = getattr(ct.ComputeUnit, compute_units_name)
    # Match Swift CoreMLRunner.swift: keep strict-FP32 BeatMetre off the Neural Engine!
    bm_cu = ct.ComputeUnit.CPU_ONLY if compute_units_name == "CPU_ONLY" else ct.ComputeUnit.CPU_AND_GPU

    rc_models: Dict[str, Any] | None = None
    cfg_p = runtime_config_path or (coreml_dir / "runtime_config.json")
    if cfg_p.is_file():
        rc_models = json.loads(cfg_p.read_text(encoding="utf-8")).get("models")

    report: Dict[str, Any] = {
        "coreml_dir": str(coreml_dir),
        "compute_units": compute_units_name,
        "beat_metre_compute_units": "CPU_ONLY" if compute_units_name == "CPU_ONLY" else "CPU_AND_GPU",
        "models": {},
        "package_sizes_mib": {},
    }

    # 1. Verify BeatMetre FP32 strictly (off-ANE, matching Swift CoreMLRunner)
    bm_pkg = _find_pkg(coreml_dir, "MidiToScore_BeatMetre")
    if bm_pkg is not None:
        report["package_sizes_mib"][bm_pkg.name] = _dir_size_mib(bm_pkg)
    bm_model = _load_coreml_model(coreml_dir, "MidiToScore_BeatMetre", compute_units=bm_cu)
    rng = np.random.default_rng(0)
    xbm = rng.uniform(-1.0, 1.0, size=(1, 1024, 138)).astype(np.float32)
    mbm = np.zeros((1, 1024), dtype=np.float32)
    mbm[:, :128] = 1.0
    bm_out = bm_model.predict({"x_beats": xbm, "valid_mask": mbm})
    bm_exp = _expected_shapes_from_cfg(
        rc_models,
        "beat_metre_transformer",
        {
            "downbeat_logits": [1, 1024],
            "grouping_logits": [1, 1024, 10],
            "octave_logits": [1, 1024, 3],
            "written_ts_logits": [1, 1024, 18],
        },
    )
    report["models"]["beat_metre_transformer"] = _check_finite_and_stats(
        bm_out, expected_shapes=bm_exp, model_label="beat_metre_transformer"
    )

    # 2. Verify Model1Long buckets (multifunction first, standalone fallback — avoid double-counting sizes)
    used_multi_long = False
    for b_name, wf, emax in (("XS", 3072, 1024), ("S", 6144, 1536), ("M", 12288, 3072), ("L", 20480, 4096)):
        try:
            m = _load_coreml_model(coreml_dir, "MidiToScore_BeatTrackerLong", function_name=b_name, compute_units=cu)
            used_multi_long = True
        except Exception:
            b_pkg = _find_pkg(coreml_dir, f"MidiToScore_BeatTrackerLong_{b_name}")
            if b_pkg is not None:
                report["package_sizes_mib"][b_pkg.name] = _dir_size_mib(b_pkg)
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
        mk = f"model1_long_beat_tracker:{b_name}"
        report["models"][mk] = _check_finite_and_stats(
            out,
            expected_shapes=_expected_shapes_from_cfg(rc_models, mk, _default_m1_output_shapes(wf)),
            model_label=mk,
        )
    if used_multi_long:
        long_pkg = _find_pkg(coreml_dir, "MidiToScore_BeatTrackerLong")
        if long_pkg is not None:
            report["package_sizes_mib"][long_pkg.name] = _dir_size_mib(long_pkg)
            wb = long_pkg / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
            if wb.is_file():
                report["model1_long_weight_bin_mib"] = _dir_size_mib(wb)

    # 3. Verify optional M1_v13 only when declared in runtime_config (or no runtime_config supplied)
    m1_pkg = _find_pkg(coreml_dir, "MidiToScore_BeatTracker")
    check_m1 = m1_pkg is not None and (rc_models is None or "model1_beat_tracker" in rc_models)
    if check_m1 and m1_pkg is not None:
        report["package_sizes_mib"][m1_pkg.name] = _dir_size_mib(m1_pkg)
        m1 = _load_coreml_model(coreml_dir, "MidiToScore_BeatTracker", compute_units=cu)
        x1 = rng.normal(0.0, 0.2, size=(1, 1536, 290)).astype(np.float32)
        vm1 = np.zeros((1, 1536), dtype=np.float32)
        vm1[:, :256] = 1.0
        xg1 = rng.normal(0.0, 0.2, size=(1, 192, 70)).astype(np.float32)
        gm1 = np.zeros((1, 192), dtype=np.float32)
        gm1[:, 48:144] = 1.0
        ef1 = rng.normal(0.0, 0.2, size=(1, 512, 48)).astype(np.float32)
        et1 = np.zeros((1, 512), dtype=np.float32)
        et1[:, :32] = np.linspace(0.0, 6.0, 32, dtype=np.float32)
        em1 = np.zeros((1, 512), dtype=np.float32)
        em1[:, :32] = 1.0
        m1_out = m1.predict({
            "x": x1, "valid_mask": vm1, "x_global": xg1, "global_mask": gm1,
            "ev_feats": ef1, "ev_times": et1, "ev_mask": em1,
        })
        report["models"]["model1_beat_tracker"] = _check_finite_and_stats(
            m1_out,
            expected_shapes=_expected_shapes_from_cfg(rc_models, "model1_beat_tracker", _default_m1_output_shapes(1536)),
            model_label="model1_beat_tracker",
        )
    elif m1_pkg is not None:
        report.setdefault("warnings", []).append(
            f"Ignored leftover {m1_pkg.name} not declared in runtime_config.json"
        )

    # 4. Verify Model 2 Pass 1 and Pass 2 (shape-checked against runtime_config or canonical v1.1 contract)
    p1_pkg = _find_pkg(coreml_dir, "MidiToScore_NoteRefinerPass1")
    if p1_pkg is not None:
        report["package_sizes_mib"][p1_pkg.name] = _dir_size_mib(p1_pkg)
    p1 = _load_coreml_model(coreml_dir, "MidiToScore_NoteRefinerPass1", compute_units=cu)
    xp1 = rng.uniform(-1.0, 1.0, size=(1, 512, 64)).astype(np.float32)
    mp1 = np.zeros((1, 512), dtype=np.float32)
    mp1[:, :64] = 1.0
    p1_exp = _expected_shapes_from_cfg(
        rc_models,
        "model2_pass1",
        {
            "onset_logits": [1, 512, 29],
            "scale_logits": [1, 3],
            "staff_logits": [1, 512, 2],
        },
    )
    report["models"]["model2_pass1"] = _check_finite_and_stats(
        p1.predict({"x": xp1, "valid_mask": mp1}),
        expected_shapes=p1_exp,
        model_label="model2_pass1",
    )

    p2_pkg = _find_pkg(coreml_dir, "MidiToScore_NoteRefinerPass2")
    if p2_pkg is not None:
        report["package_sizes_mib"][p2_pkg.name] = _dir_size_mib(p2_pkg)
    p2 = _load_coreml_model(coreml_dir, "MidiToScore_NoteRefinerPass2", compute_units=cu)
    p2_in_dim = (
        int(rc_models["model2_pass2"]["input_shapes"]["x"][-1])
        if (rc_models and "model2_pass2" in rc_models and "input_shapes" in rc_models["model2_pass2"])
        else _read_input_dim_from_model(p2, "x", 102)
    )
    xp2 = rng.uniform(-1.0, 1.0, size=(1, 512, p2_in_dim)).astype(np.float32)
    p2_exp = _expected_shapes_from_cfg(
        rc_models,
        "model2_pass2",
        {
            "duration_logits": [1, 512, 25],
            "ottava_logits": [1, 512, 3],
            "voice_logits": [1, 512, 514],
        },
    )
    report["models"]["model2_pass2"] = _check_finite_and_stats(
        p2.predict({"x": xp2, "valid_mask": mp1}),
        expected_shapes=p2_exp,
        model_label="model2_pass2",
    )

    report["total_packages_mib"] = round(sum(report["package_sizes_mib"].values()), 3)

    # 5. Optional fixture numerical parity check (fails closed if path provided but missing)
    if fixtures_path is not None:
        if not fixtures_path.is_file():
            raise FileNotFoundError(f"Parity fixture file not found: {fixtures_path}")
        pl = pickle.loads(fixtures_path.read_bytes())
        fx = pl["fixtures"][0]
        bm_in = np.zeros((1, 1024, 138), dtype=np.float32)
        bm_m = np.zeros((1, 1024), dtype=np.float32)
        src = np.asarray(fx["bm_feat_138"], dtype=np.float32)
        nb = min(1024, src.shape[0])
        bm_in[0, :nb] = src[:nb]
        bm_m[0, :nb] = 1.0
        bm_pred = bm_model.predict({"x_beats": bm_in, "valid_mask": bm_m})
        bm_ref_keys = ["downbeat_logits", "grouping_logits", "written_ts_logits", "octave_logits"]
        if "phase_logits" in bm_exp:
            if "phase_logits" not in fx["bm_ens_full"]:
                raise KeyError("Parity fixture missing required 'phase_logits' for phase-head BeatMetre bundle")
            bm_ref_keys.append("phase_logits")
        bm_ref = {
            k: np.asarray(fx["bm_ens_full"][k], dtype=np.float32)[:nb]
            for k in bm_ref_keys
        }
        bm_pred_sl = {k: np.asarray(bm_pred[k], dtype=np.float32)[0, :nb] for k in bm_ref}
        bm_errs = _check_finite_and_stats(bm_pred_sl, bm_ref, model_label="beat_metre_fixture")
        report["fixture_bm_max_abs_err"] = bm_errs
        if max(bm_errs.values()) > max_bm_err:
            raise AssertionError(f"BeatMetre FP32 Core ML parity exceeded {max_bm_err}: {bm_errs}")
        if "m1_long_xs_inputs" in fx and "m1_long_xs_ref" in fx:
            m_xs = _load_coreml_model(coreml_dir, "MidiToScore_BeatTrackerLong", function_name="XS", compute_units=cu)
            xs_pred = m_xs.predict(fx["m1_long_xs_inputs"])
            xs_errs = _check_finite_and_stats(xs_pred, fx["m1_long_xs_ref"], model_label="m1_long_xs_fixture")
            report["fixture_m1_long_xs_max_abs_err"] = xs_errs
            if max(xs_errs.values()) > max_long_err:
                raise AssertionError(f"Model1Long XS Core ML parity exceeded {max_long_err}: {xs_errs}")
    report["status"] = "ok"
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Verify iOS Core ML v2.0.0/v1.2.0/v1.1.0/v1.0.0 parity and package sizes on macOS.")
    p.add_argument("--coreml-dir", type=Path, required=True)
    p.add_argument("--runtime-config", type=Path, default=None)
    p.add_argument("--fixtures", type=Path, default=None)
    p.add_argument("--strict-fixtures", action="store_true", help="Require --fixtures to be supplied.")
    p.add_argument("--compute-units", type=str, default="ALL", choices=("ALL", "CPU_AND_GPU", "CPU_ONLY"))
    args = p.parse_args()
    if args.strict_fixtures and args.fixtures is None:
        p.error("--strict-fixtures requires --fixtures")
    rep = verify_bundle(
        args.coreml_dir,
        args.fixtures,
        runtime_config_path=args.runtime_config,
        compute_units_name=args.compute_units,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

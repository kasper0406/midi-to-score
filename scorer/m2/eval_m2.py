"""End-to-end Milestone 2 evaluation harness on the exact 120 held-out (n)ASAP pieces + phone-mic examples.

Evaluates:
  - Full M2 pipeline: Flax NNX Model 1 -> Semi-Markov Reconciler -> BeatGridV2 -> Flax NNX Model 2
    -> Deterministic Key/ps13/MusicXML.
  - Reports ALL Milestone 1 metrics (Beat F1, CMLt, AMLt, DB F1, TS Exact/BPB, Key, Onset Sub-beat,
    Onset IOI, Duration Strict/Scale-inv/Dry/Pedal, Staff, Spelling, Voice, MUSTER-proxy MeanER)
    PLUS the 3 Milestone 2 diagnostics (beat-level octave occupancy & flips, metre-segment grouping/
    written-TS/change-boundary F1, bar-preserving strict placement) and work-level 95% bootstrap CIs.
  - Also evaluates Model 2 on oracle BeatGridV2 (proving Model 2 beats M1 rules on duration/staff/voice)
    and Model 1 + Reconciler paired with M1 rule-based quantizer (isolating Model 1 vs Model 2 gains).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from .. import _native
from ..asap_loader import (
    list_asap_entries,
    load_annotations_json,
    load_asap_piece,
)
from ..eval import (
    PieceEvalRecord,
    aggregate_records,
    build_summary_report,
    evaluate_score_result,
    format_markdown_summary,
    select_and_export_examples,
)
from ..musicxml import build_measure_map, estimate_tempo_segments
from ..pitch import (
    estimate_key_segments,
    estimate_key_signature,
    fix_simultaneous_augmented_unisons,
    key_fifths_for_notes,
    spell_pitches_ps13,
)
from ..quantize import quantize_notes, simplify_pedals
from ..silence import (
    DEFAULT_LEAD_MARGIN_SEC,
    DEFAULT_TAIL_MARGIN_SEC,
    restore_score_timestamps,
    sanitize_note_events,
    sanitize_pedal_intervals,
    trim_performance_silence,
)
from ..staff import assign_staves
from ..transcribe import AudioTranscriber, load_cached_transcription
from ..types import AsapPiece, NoteEvent, PedalInterval, PedalLine, QuantizedNote, ScoreResult, TimeSignature
from ..voices import assign_voices_in_staves
from . import beat_metre_nnx as _bm_mod
from . import train_model1 as _train_m1
from . import train_model2 as _train_m2
from .beat_metre_nnx import (
    _m1_timeline_origin_sec,
    load_beat_metre_checkpoint,
    predict_beat_metre,
    refine_grid_with_beat_metre,
    score_candidate_grid_with_beat_metre,
)
from .beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock, shift_user_locks
from .m2_decode import _grid_from_native
from .diagnostics import (
    build_beat_level_confidence,
    classify_piece_tempo_octave,
    compute_bar_preserving_placement_acc,
    compute_beat_octave_diagnostics,
    compute_metre_diagnostics,
    summarize_tempo_octave_breakdown,
    work_level_bootstrap_ci,
)
from .features import encode_piece_frames
from .reconciler import (
    ReconcilerConfig,
    _respects_user_locks,
    prepend_opening_beats_for_notes,
    reconcile_beats_semi_markov,
    reconcile_beats_topk,
    score_beatgrid_under_emissions,
)
from .rerank import (
    CandidateRerankDiagnostic,
    RerankConfig,
    beat_sequence_key,
    make_model2_scorer_fn,
    rerank_beatgrids_with_model2,
)
from .splits import canonical_work_id
from .train_model1 import load_model1_checkpoint, predict_piece_model1
from .train_model2 import (
    build_oracle_beatgrid_v2,
    decode_piece_with_model2,
    load_model2_checkpoint,
)
from .vocab import (
    BM_FEATURE_DIM,
    BM_FEATURE_DIM_RICH_138,
    BM_FEATURE_DIM_V4,
    BM_FEATURE_DIM_V7,
    FRAME_HOP_SEC,
    M1_EVENT_TOKENS_V13,
    M1_GLOBAL_DIM,
    M1_GLOBAL_DIM_V13,
    M1_INPUT_DIM,
    M1_INPUT_DIM_V7,
    M1_INPUT_DIM_V13,
    M2_PASS1_DIM,
    M2_PASS2_EXTRA_DIM,
    M2_PASS2_EXTRA_DIM_V3,
    M2_PASS2_EXTRA_DIM_V4,
    M2_PASS2_EXTRA_DIM_V5,
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
)


def _extract_reconciler_override_map(
    reconciler_cfg: Optional[Union[ReconcilerConfig, Mapping[str, Any]]],
    model1_extra: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Return ONLY explicitly supplied reconciler override keys (preserving Rust defaults for omitted keys)."""
    if isinstance(reconciler_cfg, ReconcilerConfig):
        return asdict(reconciler_cfg)
    if isinstance(reconciler_cfg, Mapping):
        return dict(reconciler_cfg)
    if isinstance(model1_extra, Mapping):
        top_rc = model1_extra.get("reconciler_config")
        if isinstance(top_rc, Mapping):
            return dict(top_rc)
        cal_raw = model1_extra.get("calibration")
        if isinstance(cal_raw, Mapping) and isinstance(cal_raw.get("reconciler_config"), Mapping):
            return dict(cal_raw["reconciler_config"])
    return None


def _resolve_reconciler_config(
    reconciler_cfg: Optional[Union[ReconcilerConfig, Mapping[str, Any]]],
    model1_extra: Optional[Mapping[str, Any]],
) -> ReconcilerConfig:
    """Resolve explicit or calibrated `ReconcilerConfig`, filtering unknown fields safely."""
    if isinstance(reconciler_cfg, ReconcilerConfig):
        return reconciler_cfg
    valid_fields = set(ReconcilerConfig.__dataclass_fields__.keys())
    ov = _extract_reconciler_override_map(reconciler_cfg, model1_extra)
    if ov is not None:
        return ReconcilerConfig(**{k: v for k, v in ov.items() if k in valid_fields})
    return ReconcilerConfig()


def _resolve_rerank_config(
    rerank_cfg: Optional[Union[RerankConfig, Mapping[str, Any]]],
) -> RerankConfig:
    """Resolve `RerankConfig` from dataclass, mapping, or default."""
    if isinstance(rerank_cfg, RerankConfig):
        return rerank_cfg
    if isinstance(rerank_cfg, Mapping):
        valid_fields = set(RerankConfig.__dataclass_fields__.keys())
        return RerankConfig(**{k: v for k, v in rerank_cfg.items() if k in valid_fields})
    return RerankConfig()


def _shift_events_by_origin(
    ordered_notes: List[NoteEvent],
    ordered_pedals: List[PedalInterval],
    origin_sec: float,
    *,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
) -> Tuple[List[NoteEvent], List[PedalInterval]]:
    """Shift and tail-clip sanitized notes/pedals relative to `origin_sec`, matching `trim_performance_silence`."""
    d = float(origin_sec)
    if not math.isfinite(d) or d < 0.0:
        d = 0.0
    tail_m = max(0.0, float(tail_margin_sec))

    if d == 0.0:
        shifted_notes = ordered_notes
    else:
        shifted_notes = [
            NoteEvent(
                onset_sec=max(0.0, float(round(n.onset_sec - d, 12))),
                offset_sec=max(0.0, float(round(n.offset_sec - d, 12))),
                pitch=n.pitch,
                velocity=n.velocity,
                note_id=n.note_id,
            )
            for n in ordered_notes
        ]

    if not ordered_notes:
        return shifted_notes, []

    last_offset = max(max(n.onset_sec, n.offset_sec) for n in ordered_notes)
    span_start = d
    span_end = last_offset + tail_m
    active_dur = max(0.0, float(round(span_end - span_start, 12)))

    shifted_pedals: List[PedalInterval] = []
    for p in ordered_pedals:
        if not (math.isfinite(p.onset_sec) and math.isfinite(p.offset_sec)):
            continue
        if p.offset_sec <= span_start or p.onset_sec >= span_end:
            continue
        if d == 0.0:
            c_on = max(0.0, float(p.onset_sec))
            c_off = min(active_dur, float(p.offset_sec))
        else:
            c_on = max(0.0, float(round(p.onset_sec - d, 12)))
            c_off = min(active_dur, float(round(p.offset_sec - d, 12)))
        if c_off <= c_on + 1e-4:
            continue
        shifted_pedals.append(PedalInterval(onset_sec=c_on, offset_sec=c_off, value=p.value))
    return shifted_notes, shifted_pedals


def _build_short_piece_fallback_grid(
    work_notes: Sequence[NoteEvent],
    work_locks: Sequence[UserOverrideLock],
    *,
    debug: Optional[Dict[str, Any]] = None,
) -> BeatGridV2:
    """Build a lock-consistent fallback BeatGridV2 when an ultra-short piece yields <20 frames."""
    raw_fb = _native.rhythm_build_short_piece_fallback_grid(
        list(work_notes),
        list(work_locks),
    )
    return _grid_from_native(raw_fb, debug=dict(debug or {}))


def _resolve_model2_pass2_extra_dim(model2) -> int:
    """Infer Pass-2 extra feature dimension from a Model 2 checkpoint/object."""
    if model2 is None:
        return M2_PASS2_EXTRA_DIM_V4
    eff_ext = getattr(getattr(model2, "config", None), "effective_extra_dim", None)
    if eff_ext is not None and int(eff_ext) > 0:
        return int(eff_ext)
    p1_cfg = getattr(getattr(model2, "pass1", None), "config", None)
    p2_cfg = getattr(getattr(model2, "pass2", None), "config", None)
    extra_dim = int(getattr(p2_cfg, "pass2_extra_dim", 0) or 0)
    if extra_dim > 0:
        return extra_dim
    p2_in = getattr(p2_cfg, "pass2_input_dim", None)
    if p2_in is not None:
        return int(p2_in) - int(getattr(p1_cfg, "input_dim", M2_PASS1_DIM) or M2_PASS1_DIM)
    return M2_PASS2_EXTRA_DIM_V4


def _is_v1_model1_stack(
    model1=None,
    model1_long=None,
    precomputed_emissions: Optional[Mapping[str, Any]] = None,
) -> bool:
    if model1_long is not None:
        return True
    if model1 is not None:
        cfg1 = getattr(model1, "config", None)
        if int(getattr(cfg1, "input_dim", 0) or 0) == M1_INPUT_DIM_V13:
            return True
    if isinstance(precomputed_emissions, Mapping) and precomputed_emissions.get("ibi_probs_55") is not None:
        return True
    return False


def _is_standard_model_dims(
    *,
    precomputed_emissions: Optional[Mapping[str, Any]],
    model1=None,
    model1_long=None,
    beat_metre_model=None,
    model2=None,
) -> bool:
    """Return True when active models satisfy authoritative `RuntimeConfig` tensor contracts."""
    if precomputed_emissions is None and model1_long is not None:
        cfg_l = getattr(model1_long, "config", None)
        if int(getattr(cfg_l, "input_dim", 0) or 0) != M1_INPUT_DIM_V13:
            return False
    if precomputed_emissions is None and model1 is not None:
        cfg1 = getattr(model1, "config", None)
        in1 = int(getattr(cfg1, "input_dim", M1_INPUT_DIM_V7) or M1_INPUT_DIM_V7)
        g1 = int(getattr(cfg1, "global_dim", M1_GLOBAL_DIM) or M1_GLOBAL_DIM)
        if in1 == M1_INPUT_DIM_V13:
            if g1 != M1_GLOBAL_DIM_V13:
                return False
        elif in1 not in (M1_INPUT_DIM, M1_INPUT_DIM_V7) or g1 != M1_GLOBAL_DIM:
            return False
    if beat_metre_model is not None:
        cfg_bm = getattr(beat_metre_model, "config", None)
        bm_dim = int(getattr(cfg_bm, "feature_dim", 96) or 96)
        if bm_dim not in (BM_FEATURE_DIM, BM_FEATURE_DIM_V4, BM_FEATURE_DIM_V7, BM_FEATURE_DIM_RICH_138):
            return False
    if model2 is not None:
        p1_cfg = getattr(getattr(model2, "pass1", None), "config", None)
        p1_dim = int(getattr(p1_cfg, "input_dim", M2_PASS1_DIM) or M2_PASS1_DIM)
        extra_dim = _resolve_model2_pass2_extra_dim(model2)
        if p1_dim != M2_PASS1_DIM or extra_dim not in (
            M2_PASS2_EXTRA_DIM,
            M2_PASS2_EXTRA_DIM_V3,
            M2_PASS2_EXTRA_DIM_V4,
            M2_PASS2_EXTRA_DIM_V5,
        ):
            return False
    return True


def _overlay_mapping_fields(dst: Dict[str, Any], src: object) -> None:
    if not isinstance(src, Mapping):
        return
    for k, v in src.items():
        if k in dst and v is not None:
            dst[k] = float(v) if isinstance(dst[k], float) else (
                bool(v) if isinstance(dst[k], bool) else (
                    int(v) if isinstance(dst[k], int) else v
                )
            )


def _build_runtime_config_v2(
    *,
    model1=None,
    model1_extra: Optional[Mapping[str, Any]] = None,
    model1_long=None,
    model1_long_extra: Optional[Mapping[str, Any]] = None,
    model2=None,
    model2_extra: Optional[Mapping[str, Any]] = None,
    beat_metre_model=None,
    beat_metre_extra: Optional[Mapping[str, Any]] = None,
    reconciler_cfg: ReconcilerConfig,
    rerank_cfg: RerankConfig,
    offset_semantics: float = 0.0,
    precomputed_emissions: Optional[Mapping[str, Any]] = None,
    explicit_reconciler_override: bool = True,
    reconciler_override: Optional[Mapping[str, Any]] = None,
    runtime_version: Optional[str] = None,
    enable_dn_level_selector: Optional[bool] = None,
    dn_selector_ambig_thresh: Optional[float] = None,
) -> str:
    """Build and validate a `RuntimeConfig` v2 JSON payload matching checkpoints and CLI flags."""
    if runtime_version is not None and runtime_version not in ("v1.0.0", "v1.1.0", "v1.2.0", "v2.0.0"):
        raise ValueError(
            f"Unsupported runtime_version={runtime_version!r}; expected None or one of ('v1.0.0', 'v1.1.0', 'v1.2.0', 'v2.0.0')."
        )
    standalone_v11 = model1 is None and model1_long is not None
    bm_num_phase = int(getattr(getattr(beat_metre_model, "config", None), "num_phase_classes", 0) or 0)
    use_v20 = runtime_version == "v2.0.0" or (
        runtime_version is None and standalone_v11 and beat_metre_model is not None and bm_num_phase > 0
    )
    use_v12 = runtime_version == "v1.2.0"
    if use_v20:
        if model1 is not None:
            raise ValueError("runtime_version='v2.0.0' requires standalone Model1Long (model1 must be None).")
        if beat_metre_model is None:
            raise ValueError("runtime_version='v2.0.0' requires beat_metre_model to be provided.")
        if bm_num_phase != 8:
            raise ValueError(
                f"runtime_version='v2.0.0' requires BeatMetre num_phase_classes == 8, got {bm_num_phase}."
            )
        if model1_long is None and precomputed_emissions is None:
            raise ValueError("runtime_version='v2.0.0' requires model1_long or 55-bin precomputed_emissions.")
        if precomputed_emissions is not None and precomputed_emissions.get("ibi_probs_55") is None:
            raise ValueError("runtime_version='v2.0.0' precomputed_emissions replay requires 'ibi_probs_55'.")
    elif use_v12:
        if model1 is not None:
            raise ValueError("runtime_version='v1.2.0' requires standalone Model1Long (model1 must be None).")
        if beat_metre_model is None:
            raise ValueError("runtime_version='v1.2.0' requires beat_metre_model to be provided.")
        if model1_long is None and precomputed_emissions is None:
            raise ValueError("runtime_version='v1.2.0' requires model1_long or 55-bin precomputed_emissions.")
        if precomputed_emissions is not None and precomputed_emissions.get("ibi_probs_55") is None:
            raise ValueError("runtime_version='v1.2.0' precomputed_emissions replay requires 'ibi_probs_55'.")
    use_v1 = _is_v1_model1_stack(
        model1=model1,
        model1_long=model1_long,
        precomputed_emissions=precomputed_emissions,
    )
    if use_v20:
        cfg = json.loads(_native.default_runtime_config_v2_json())
    elif use_v12:
        cfg = json.loads(_native.default_runtime_config_v1_2_json())
    elif runtime_version == "v1.1.0" or (runtime_version is None and standalone_v11):
        cfg = json.loads(_native.default_runtime_config_v1_1_json())
    elif runtime_version == "v1.0.0" or (runtime_version is None and use_v1):
        cfg = json.loads(_native.default_runtime_config_v1_json())
    else:
        cfg = json.loads(_native.default_runtime_config_json())
    cfg["offset_semantics"] = float(offset_semantics)
    if use_v1 and model1_long is None and runtime_version not in ("v1.1.0", "v1.2.0", "v2.0.0"):
        cfg["model1"]["model1_long_enabled"] = False
        cfg["models"] = {
            k: v for k, v in cfg.get("models", {}).items() if not k.startswith("model1_long_beat_tracker:")
        }

    fs = cfg["feature_schema"]
    models_map = cfg.get("models", {})
    if model1_long is not None and model1 is None and getattr(model1_long, "config", None) is not None:
        cfg_l = model1_long.config
        fs["model1_input_dim"] = int(getattr(cfg_l, "input_dim", fs["model1_input_dim"]))
        fs["model1_ibi_bins"] = int(getattr(cfg_l, "num_ibi_bins", fs["model1_ibi_bins"]))
        fs["model1_event_dim"] = int(getattr(cfg_l, "event_dim", fs["model1_event_dim"]))
    if model1 is not None and getattr(model1, "config", None) is not None:
        fs["model1_input_dim"] = int(getattr(model1.config, "input_dim", fs["model1_input_dim"]))
        fs["model1_global_dim"] = int(getattr(model1.config, "global_dim", fs["model1_global_dim"]))
        m1_gtok = int(getattr(model1.config, "global_tokens", 192))
        if isinstance(models_map.get("model1_beat_tracker"), dict):
            ish = models_map["model1_beat_tracker"].get("input_shapes", {})
            if isinstance(ish.get("x"), list) and len(ish["x"]) == 3:
                ish["x"][2] = fs["model1_input_dim"]
            if isinstance(ish.get("x_global"), list) and len(ish["x_global"]) == 3:
                if m1_gtok > 0:
                    ish["x_global"][1] = m1_gtok
                ish["x_global"][2] = fs["model1_global_dim"]
            if m1_gtok > 0 and isinstance(ish.get("global_mask"), list) and len(ish["global_mask"]) == 2:
                ish["global_mask"][1] = m1_gtok
    if beat_metre_model is not None and getattr(beat_metre_model, "config", None) is not None:
        fs["beat_metre_feature_dim"] = int(
            getattr(beat_metre_model.config, "feature_dim", fs["beat_metre_feature_dim"])
        )
        bm_max_beats = int(getattr(beat_metre_model.config, "max_beats", 1024) or 1024)
        if isinstance(models_map.get("beat_metre_transformer"), dict):
            bm_m = models_map["beat_metre_transformer"]
            ish = bm_m.get("input_shapes", {})
            for in_key in ("x", "x_beats"):
                if isinstance(ish.get(in_key), list) and len(ish[in_key]) == 3:
                    if bm_max_beats > 0:
                        ish[in_key][1] = bm_max_beats
                    ish[in_key][2] = fs["beat_metre_feature_dim"]
            if bm_max_beats > 0 and isinstance(ish.get("valid_mask"), list) and len(ish["valid_mask"]) == 2:
                ish["valid_mask"][1] = bm_max_beats
            if bm_max_beats > 0:
                for sh in bm_m.get("output_shapes", {}).values():
                    if isinstance(sh, list) and len(sh) >= 2:
                        sh[1] = bm_max_beats
            if bm_num_phase > 0:
                out_names = list(bm_m.get("output_names", []))
                if "phase_logits" not in out_names:
                    out_names = sorted((*out_names, "phase_logits"))
                    bm_m["output_names"] = out_names
                bm_m.setdefault("output_shapes", {})["phase_logits"] = [1, bm_max_beats, bm_num_phase]
                bm_m.setdefault("dtypes", {})["phase_logits"] = "float32"
    if model2 is not None:
        m2_cfg = getattr(model2, "config", None)
        p1_cfg = getattr(getattr(model2, "pass1", None), "config", None)
        p2_cfg = getattr(getattr(model2, "pass2", None), "config", None)
        shared_enc = bool(getattr(m2_cfg, "shared_encoder", False))
        d_model = int(getattr(p1_cfg, "d_model", getattr(m2_cfg, "d_model", 192)) or 192)
        if p1_cfg is not None:
            fs["model2_pass1_dim"] = int(getattr(p1_cfg, "input_dim", M2_PASS1_DIM))
        fs["model2_pass2_extra_dim"] = _resolve_model2_pass2_extra_dim(model2)
        if isinstance(models_map.get("model2_pass1"), dict):
            p1_m = models_map["model2_pass1"]
            ish = p1_m.get("input_shapes", {})
            if isinstance(ish.get("x"), list) and len(ish["x"]) == 3:
                ish["x"][2] = fs["model2_pass1_dim"]
            if shared_enc:
                if "hidden" not in p1_m.get("output_names", []):
                    p1_m["output_names"].append("hidden")
                p1_m.setdefault("output_shapes", {})["hidden"] = [1, M2_WINDOW_NOTES, d_model]
                p1_m.setdefault("dtypes", {})["hidden"] = "float32"
        if isinstance(models_map.get("model2_pass2"), dict):
            p2_m = models_map["model2_pass2"]
            ish = p2_m.get("input_shapes", {})
            if isinstance(ish.get("x"), list) and len(ish["x"]) == 3:
                base_dim = d_model if shared_enc else fs["model2_pass1_dim"]
                ish["x"][2] = base_dim + fs["model2_pass2_extra_dim"]
            osh = p2_m.get("output_shapes", {})
            full_vptr = bool(getattr(p2_cfg, "full_window_voice_pointer", True)) if p2_cfg is not None else True
            v_lb = int(getattr(p2_cfg, "voice_lookback", M2_VOICE_LOOKBACK) or M2_VOICE_LOOKBACK)
            v_dim = (M2_WINDOW_NOTES + 2) if full_vptr else (v_lb + 2)
            p2_m["full_window_voice_pointer"] = full_vptr
            if isinstance(osh.get("voice_logits"), list) and len(osh["voice_logits"]) == 3:
                osh["voice_logits"][2] = v_dim
            if m2_cfg is not None and not bool(getattr(m2_cfg, "enable_ottava_head", True)):
                if "ottava_logits" in p2_m.get("output_names", []):
                    p2_m["output_names"] = [k for k in p2_m["output_names"] if k != "ottava_logits"]
                osh.pop("ottava_logits", None)
                p2_m.get("dtypes", {}).pop("ottava_logits", None)

    m1_active_extra = model1_long_extra if standalone_v11 else model1_extra
    m1_ex = m1_active_extra if isinstance(m1_active_extra, Mapping) else {}
    cal = m1_ex.get("calibration") if isinstance(m1_ex.get("calibration"), Mapping) else {}
    raw_ev_cal = m1_ex.get("event_calib")
    if not isinstance(raw_ev_cal, Mapping):
        raw_ev_cal = cal.get("event_calib") if isinstance(cal.get("event_calib"), Mapping) else {}
    default_ev_temp = float(cfg["model1"]["event_calib"]["event_temp"])
    ev_temp = raw_ev_cal.get("event_temp", cal.get("event_temp", m1_ex.get("event_temp")))
    if ev_temp is not None:
        cfg["model1"]["event_calib"]["event_temp"] = float(ev_temp)
    else:
        cfg["model1"]["event_calib"]["event_temp"] = default_ev_temp
    ev_bias = raw_ev_cal.get("event_bias", cal.get("event_bias", m1_ex.get("event_bias")))
    if ev_bias is not None and len(ev_bias) == 3:
        cfg["model1"]["event_calib"]["event_bias"] = [float(x) for x in ev_bias]

    raw_priors = m1_ex.get("prior_logit_offsets")
    if not isinstance(raw_priors, Mapping):
        raw_priors = cal.get("prior_logit_offsets")
    if isinstance(raw_priors, Mapping):
        cfg["model1"]["prior_logit_offsets"] = {
            str(k): [float(x) for x in v] for k, v in raw_priors.items()
        }

    if not use_v1 or explicit_reconciler_override:
        eff_rec_ov = reconciler_override if reconciler_override is not None else asdict(reconciler_cfg)
        _overlay_mapping_fields(cfg["reconciler"], eff_rec_ov)
    # Apply explicit caller selector kwargs LAST so checkpoint/reconciler overlays never clobber them.
    if enable_dn_level_selector is not None:
        cfg["reconciler"]["enable_dn_level_selector"] = bool(enable_dn_level_selector)
    if dn_selector_ambig_thresh is not None:
        cfg["reconciler"]["dn_selector_ambig_thresh"] = float(dn_selector_ambig_thresh)
    _overlay_mapping_fields(cfg["rerank"], asdict(rerank_cfg))

    if (not use_v20) and isinstance(beat_metre_extra, Mapping):
        _overlay_mapping_fields(cfg["beat_metre_refiner"], beat_metre_extra.get("refiner_config"))
        _overlay_mapping_fields(cfg["beat_metre_refiner"], beat_metre_extra.get("beat_metre_refiner"))

    if isinstance(model2_extra, Mapping):
        _overlay_mapping_fields(cfg["ottava"], model2_extra.get("ottava"))
        _overlay_mapping_fields(cfg["ottava"], model2_extra.get("ottava_config"))

    return _native.validate_runtime_config_json(json.dumps(cfg))


def _default_model1_batch_size() -> int:
    """Use batch_size=1 on CPU for higher throughput with exact parity, and 8 on accelerators."""
    try:
        devs = jax.devices()
        if devs and str(getattr(devs[0], "platform", "")).lower() == "cpu":
            return 1
    except Exception:
        pass
    return 8


def _session_model_kwargs(
    *,
    model1=None,
    beat_metre_model=None,
    model2=None,
    topk_rerank: int = 1,
    lead_margin_sec: float = DEFAULT_LEAD_MARGIN_SEC,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
    trim_silence: bool = True,
    title: str = "",
    composer: str = "",
    include_trim_silence: bool = True,
) -> Dict[str, Any]:
    p1_cfg = getattr(getattr(model2, "pass1", None), "config", None) if model2 is not None else None
    p2_cfg = getattr(getattr(model2, "pass2", None), "config", None) if model2 is not None else None
    kwargs: Dict[str, Any] = {
        "topk_rerank": int(topk_rerank),
        "has_beat_metre": bool(beat_metre_model is not None),
        "has_model2": bool(model2 is not None),
        "beat_metre_batch_size": 4,
        "model2_batch_size": 16,
        "model2_shared_encoder": bool(getattr(getattr(model2, "config", None), "shared_encoder", False))
        if model2 is not None
        else False,
        "model2_d_model": int(getattr(p1_cfg, "d_model", 192) or 192),
        "model2_full_window_voice_pointer": bool(getattr(p2_cfg, "full_window_voice_pointer", True))
        if p2_cfg is not None
        else True,
        "model2_voice_lookback": int(getattr(p2_cfg, "voice_lookback", M2_VOICE_LOOKBACK) or M2_VOICE_LOOKBACK),
        "model2_extra_dim": _resolve_model2_pass2_extra_dim(model2),
        "lead_margin_sec": float(lead_margin_sec),
        "tail_margin_sec": float(tail_margin_sec),
        "engrave_musicxml": False,
        "title": str(title),
        "composer": str(composer),
    }
    if include_trim_silence:
        kwargs["model1_batch_size"] = _default_model1_batch_size()
        kwargs["model1_global_tokens"] = (
            int(getattr(getattr(model1, "config", None), "global_tokens", 192))
            if model1 is not None
            else 192
        )
        kwargs["trim_silence"] = bool(trim_silence)
    return kwargs


_CANONICAL_M1_KEYS = (
    "event_logits",
    "grouping_logits",
    "ibi_logits",
    "phase_sc",
    "subbeat_logits",
    "subframe",
    "ts_change_logits",
    "written_ts_logits",
)


@functools.partial(jax.jit, static_argnums=(0, 7, 8))
def _pure_predict_batch_model1_long(gdef, state, x, vm, ef, et, em, rope_extrap: str, export_mode: bool):
    ml = nnx.merge(gdef, state)
    out_raw = ml(
        x,
        vm,
        ef,
        et,
        em,
        deterministic=True,
        rope_extrap=rope_extrap,
        export_mode=export_mode,
    )
    return {k: out_raw[k] for k in _CANONICAL_M1_KEYS if k in out_raw}


@functools.partial(jax.jit, static_argnums=(0, 9))
def _pure_predict_batch_model1_v13(gdef, state, x, vm, xg, gm, ef, et, em, export_mode: bool):
    m13 = nnx.merge(gdef, state)
    out_raw = m13(
        x,
        vm,
        xg,
        gm,
        ef,
        et,
        em,
        deterministic=True,
        export_mode=export_mode,
    )
    return {k: out_raw[k] for k in _CANONICAL_M1_KEYS if k in out_raw}


def _run_native_session_with_jax(
    sess: "_native.NativeSession",
    *,
    model1=None,
    model1_long=None,
    model1_long_extra: Optional[Mapping[str, Any]] = None,
    beat_metre_model=None,
    model2=None,
) -> Dict[str, Any]:
    """Drive a resumable `NativeSession` through JAX/NNX batch forward passes."""
    m1_split = nnx.split(model1) if isinstance(model1, nnx.Module) else None
    m1l_split = nnx.split(model1_long) if isinstance(model1_long, nnx.Module) else None
    m1l_rope = str(
        (model1_long_extra or {}).get("rope_extrap", getattr(model1_long, "rope_extrap", "yarn"))
    )
    m1l_export_mode = bool(getattr(model1_long, "export_mode", False))
    m1_export_mode = bool(getattr(model1, "export_mode", False))
    bm_split = nnx.split(beat_metre_model) if isinstance(beat_metre_model, nnx.Module) else None
    p1_split = (
        nnx.split(model2.pass1)
        if model2 is not None and isinstance(getattr(model2, "pass1", None), nnx.Module)
        else None
    )
    p2_split = (
        nnx.split(model2.pass2)
        if model2 is not None and isinstance(getattr(model2, "pass2", None), nnx.Module)
        else None
    )

    while True:
        req = sess.next()
        if req is None:
            return sess.take_result()
        if req == "cancelled":
            raise RuntimeError("NativeSession was cancelled before completion.")

        req_id = int(req["request_id"])
        kind = str(req["model_kind"])
        x_j = jnp.asarray(req["x"], dtype=jnp.float32)
        m_j = jnp.asarray(req["valid_mask"], dtype=jnp.float32)

        if kind == "model1_long":
            if model1_long is None:
                raise ValueError("model1_long is required for Model1Long stage.")
            ef_j = jnp.asarray(req["ev_feats"], dtype=jnp.float32)
            et_j = jnp.asarray(req["ev_times"], dtype=jnp.float32)
            em_j = jnp.asarray(req["ev_mask"], dtype=jnp.float32)
            if m1l_split is not None:
                out = _pure_predict_batch_model1_long(
                    m1l_split[0],
                    m1l_split[1],
                    x_j,
                    m_j,
                    ef_j,
                    et_j,
                    em_j,
                    m1l_rope,
                    m1l_export_mode,
                )
            else:
                out_raw = model1_long(
                    x_j,
                    m_j,
                    ef_j,
                    et_j,
                    em_j,
                    deterministic=True,
                    rope_extrap=m1l_rope,
                    export_mode=m1l_export_mode,
                )
                out = {k: out_raw[k] for k in _CANONICAL_M1_KEYS if k in out_raw}
        elif kind == "model1":
            if model1 is None:
                raise ValueError("model1 is required when precomputed_emissions is None.")
            xg_raw = req.get("x_global")
            gm_raw = req.get("global_mask")
            ef_raw = req.get("ev_feats")
            et_raw = req.get("ev_times")
            em_raw = req.get("ev_mask")
            if ef_raw is not None and et_raw is not None and em_raw is not None:
                xg_j = jnp.asarray(xg_raw, dtype=jnp.float32)
                gm_j = jnp.asarray(gm_raw, dtype=jnp.float32)
                ef_j = jnp.asarray(ef_raw, dtype=jnp.float32)
                et_j = jnp.asarray(et_raw, dtype=jnp.float32)
                em_j = jnp.asarray(em_raw, dtype=jnp.float32)
                if m1_split is not None:
                    out = _pure_predict_batch_model1_v13(
                        m1_split[0],
                        m1_split[1],
                        x_j,
                        m_j,
                        xg_j,
                        gm_j,
                        ef_j,
                        et_j,
                        em_j,
                        m1_export_mode,
                    )
                else:
                    out_raw = model1(
                        x_j,
                        m_j,
                        xg_j,
                        gm_j,
                        ef_j,
                        et_j,
                        em_j,
                        deterministic=True,
                        export_mode=m1_export_mode,
                    )
                    out = {k: out_raw[k] for k in _CANONICAL_M1_KEYS if k in out_raw}
            elif xg_raw is not None and gm_raw is not None:
                xg_j = jnp.asarray(xg_raw, dtype=jnp.float32)
                gm_j = jnp.asarray(gm_raw, dtype=jnp.float32)
                if (
                    m1_split is not None
                    and _train_m1.predict_batch_model1_global is _train_m1._ORIG_PREDICT_BATCH_MODEL1_GLOBAL
                ):
                    out = _train_m1._pure_predict_batch_model1_global(
                        m1_split[0], m1_split[1], x_j, m_j, xg_j, gm_j
                    )
                elif isinstance(model1, nnx.Module):
                    out = _train_m1.predict_batch_model1_global(model1, x_j, m_j, xg_j, gm_j)
                else:
                    out = model1(x_j, m_j, xg_j, gm_j, deterministic=True)
            else:
                if (
                    m1_split is not None
                    and _train_m1.predict_batch_model1 is _train_m1._ORIG_PREDICT_BATCH_MODEL1
                ):
                    out = _train_m1._pure_predict_batch_model1(m1_split[0], m1_split[1], x_j, m_j)
                elif isinstance(model1, nnx.Module):
                    out = _train_m1.predict_batch_model1(model1, x_j, m_j)
                else:
                    out = model1(x_j, m_j, deterministic=True)
        elif kind == "beat_metre":
            if beat_metre_model is None:
                raise ValueError("beat_metre_model is required for BeatMetre stage.")
            if (
                bm_split is not None
                and _bm_mod._predict_batch_beat_metre is _bm_mod._ORIG_PREDICT_BATCH_BEAT_METRE
            ):
                out = _bm_mod._pure_predict_batch_beat_metre(bm_split[0], bm_split[1], x_j, m_j)
            elif isinstance(beat_metre_model, nnx.Module):
                out = _bm_mod._predict_batch_beat_metre(beat_metre_model, x_j, m_j)
            else:
                out = beat_metre_model(x_j, m_j, deterministic=True)
        elif kind == "model2_pass1":
            if model2 is None:
                raise ValueError("model2 is required for Model2Pass1 stage.")
            if (
                p1_split is not None
                and _train_m2.predict_batch_pass1 is _train_m2._ORIG_PREDICT_BATCH_PASS1
            ):
                out = _train_m2._pure_predict_batch_pass1(p1_split[0], p1_split[1], x_j, m_j)
            elif isinstance(model2.pass1, nnx.Module):
                out = _train_m2.predict_batch_pass1(model2.pass1, x_j, m_j)
            else:
                out = model2.pass1(x_j, m_j, deterministic=True)
        elif kind == "model2_pass2":
            if model2 is None:
                raise ValueError("model2 is required for Model2Pass2 stage.")
            if (
                p2_split is not None
                and _train_m2.predict_batch_pass2 is _train_m2._ORIG_PREDICT_BATCH_PASS2
            ):
                out = _train_m2._pure_predict_batch_pass2(p2_split[0], p2_split[1], x_j, m_j)
            elif isinstance(model2.pass2, nnx.Module):
                out = _train_m2.predict_batch_pass2(model2.pass2, x_j, m_j)
            else:
                out = model2.pass2(x_j, m_j, deterministic=True)
        else:
            raise ValueError(f"Unsupported model_kind from NativeSession: {kind!r}")

        payload = {
            str(k): np.ascontiguousarray(np.asarray(v, dtype=np.float32))
            for k, v in out.items()
            if v is not None
        }
        sess.submit(req_id, payload)


def _score_from_native_pipeline(sd: Mapping[str, Any]) -> ScoreResult:
    """Reconstruct a Python `ScoreResult` from `NativeSession.take_result()['score']`."""
    score_grid_v2 = _grid_from_native(sd["beat_grid_raw"])
    qnotes = [
        QuantizedNote(
            note_id=str(t0[0]),
            pitch=int(t0[1]),
            onset_sec=float(t0[2]),
            offset_sec=float(t0[3]),
            velocity=int(t0[4]),
            onset_beat=float(t0[5]),
            duration_beat=float(t0[6]),
            onset_quarter=float(t0[7]),
            duration_quarter=float(t0[8]),
            measure=int(t1[0]),
            beat_in_measure=float(t1[1]),
            subdivision=int(t1[2]),
            staff=int(t1[3]),
            voice=int(t1[4]),
            step=str(t1[5]),
            alter=int(t1[6]),
            octave=int(t1[7]),
            under_pedal=bool(t1[8]),
            is_grace=bool(t1[9]),
        )
        for t0, t1 in sd["notes"]
    ]
    pedal_lines = [
        PedalLine(
            onset_beat=float(a),
            offset_beat=float(b),
            onset_quarter=float(c),
            offset_quarter=float(d),
        )
        for a, b, c, d in sd["pedal_lines"]
    ]
    meta = dict(sd["metadata"])
    if "metre_segments" in meta:
        meta["metre_segments"] = [
            (int(sb), int(eb), TimeSignature(int(ts[0]), int(ts[1])))
            for sb, eb, ts in meta["metre_segments"]
        ]
    raw_ott = sd.get("note_ottava_probs")
    ott_top = (
        {str(k): (float(v[0]), float(v[1]), float(v[2])) for k, v in raw_ott.items()}
        if isinstance(raw_ott, Mapping)
        else None
    )
    if isinstance(meta.get("note_ottava_probs"), Mapping):
        meta["note_ottava_probs"] = {
            str(k): (float(v[0]), float(v[1]), float(v[2]))
            for k, v in meta["note_ottava_probs"].items()
        }
    return ScoreResult(
        beat_grid=score_grid_v2.to_legacy_beat_grid(),
        key_fifths=int(sd["key_fifths"]),
        key_mode=str(sd["key_mode"]),
        notes=qnotes,
        pedal_lines=pedal_lines,
        title=str(sd["title"]),
        composer=str(sd["composer"]),
        metadata=meta,
        note_ottava_probs=ott_top,
    )


_ORIG_TRIM_PERFORMANCE_SILENCE = trim_performance_silence
_ORIG_ENCODE_PIECE_FRAMES = encode_piece_frames
_ORIG_PREDICT_PIECE_MODEL1 = predict_piece_model1
_ORIG_RECONCILE_BEATS_SEMI_MARKOV = reconcile_beats_semi_markov
_ORIG_RECONCILE_BEATS_TOPK = reconcile_beats_topk
_ORIG_PREPEND_OPENING_BEATS_FOR_NOTES = prepend_opening_beats_for_notes
_ORIG_PREDICT_BEAT_METRE = predict_beat_metre
_ORIG_REFINE_GRID_WITH_BEAT_METRE = refine_grid_with_beat_metre
_ORIG_SCORE_CANDIDATE_GRID_WITH_BEAT_METRE = score_candidate_grid_with_beat_metre
_ORIG_SCORE_BEATGRID_UNDER_EMISSIONS = score_beatgrid_under_emissions
_ORIG_MAKE_MODEL2_SCORER_FN = make_model2_scorer_fn
_ORIG_RERANK_BEATGRIDS_WITH_MODEL2 = rerank_beatgrids_with_model2
_ORIG_DECODE_PIECE_WITH_MODEL2 = decode_piece_with_model2
_ORIG_RESPECTS_USER_LOCKS = _respects_user_locks
_ORIG_TRAIN_M2_DECODE_ONSETS = _train_m2.decode_onsets_structured


def _upstream_hooks_unpatched() -> bool:
    return (
        trim_performance_silence is _ORIG_TRIM_PERFORMANCE_SILENCE
        and encode_piece_frames is _ORIG_ENCODE_PIECE_FRAMES
        and predict_piece_model1 is _ORIG_PREDICT_PIECE_MODEL1
    )


def _downstream_hooks_unpatched() -> bool:
    return (
        reconcile_beats_semi_markov is _ORIG_RECONCILE_BEATS_SEMI_MARKOV
        and reconcile_beats_topk is _ORIG_RECONCILE_BEATS_TOPK
        and prepend_opening_beats_for_notes is _ORIG_PREPEND_OPENING_BEATS_FOR_NOTES
        and predict_beat_metre is _ORIG_PREDICT_BEAT_METRE
        and refine_grid_with_beat_metre is _ORIG_REFINE_GRID_WITH_BEAT_METRE
        and score_candidate_grid_with_beat_metre is _ORIG_SCORE_CANDIDATE_GRID_WITH_BEAT_METRE
        and score_beatgrid_under_emissions is _ORIG_SCORE_BEATGRID_UNDER_EMISSIONS
        and make_model2_scorer_fn is _ORIG_MAKE_MODEL2_SCORER_FN
        and rerank_beatgrids_with_model2 is _ORIG_RERANK_BEATGRIDS_WITH_MODEL2
        and decode_piece_with_model2 is _ORIG_DECODE_PIECE_WITH_MODEL2
        and _respects_user_locks is _ORIG_RESPECTS_USER_LOCKS
        and _train_m2.decode_onsets_structured is _ORIG_TRAIN_M2_DECODE_ONSETS
    )


def _run_production_pipeline(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    model1=None,
    model1_extra: Optional[dict] = None,
    model1_long=None,
    model1_long_extra: Optional[Mapping[str, Any]] = None,
    model2=None,
    model2_extra: Optional[Mapping[str, Any]] = None,
    beat_metre_model=None,
    beat_metre_extra: Optional[Mapping[str, Any]] = None,
    topk_rerank: int = 1,
    rerank_cfg: Optional[Union[RerankConfig, Mapping[str, Any]]] = None,
    offset_semantics: float = 0.0,
    reconciler_cfg: Optional[Union[ReconcilerConfig, Mapping[str, Any]]] = None,
    locks: Sequence[UserOverrideLock] = (),
    lead_margin_sec: float = DEFAULT_LEAD_MARGIN_SEC,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
    use_rust: bool = True,
    require_native_session: bool = False,
    precomputed_emissions: Optional[Dict[str, np.ndarray]] = None,
    trim_silence: bool = True,
    title: str = "",
    composer: str = "",
    full_score: bool = False,
    runtime_version: Optional[str] = None,
    enable_dn_level_selector: Optional[bool] = None,
    dn_selector_ambig_thresh: Optional[float] = None,
) -> Tuple[BeatGridV2, Dict[str, Any], bool]:
    """Execute the production pipeline via `NativeSession`, or hook-compatible orchestration if patched."""
    standalone_v11 = model1 is None and model1_long is not None
    eff_m1_extra = model1_long_extra if standalone_v11 else model1_extra
    rec_override_map = _extract_reconciler_override_map(reconciler_cfg, eff_m1_extra)
    resolved_reconciler_cfg = _resolve_reconciler_config(reconciler_cfg, eff_m1_extra)
    resolved_rerank_cfg = _resolve_rerank_config(rerank_cfg)

    can_native = (
        bool(use_rust)
        and _downstream_hooks_unpatched()
        and _is_standard_model_dims(
            precomputed_emissions=precomputed_emissions,
            model1=model1,
            model1_long=model1_long,
            beat_metre_model=beat_metre_model,
            model2=model2,
        )
        and (precomputed_emissions is not None or _upstream_hooks_unpatched())
    )
    bm_num_phase_req = int(getattr(getattr(beat_metre_model, "config", None), "num_phase_classes", 0) or 0)
    use_v20_req = runtime_version == "v2.0.0" or (
        runtime_version is None and standalone_v11 and beat_metre_model is not None and bm_num_phase_req > 0
    )
    eff_require_native = bool(require_native_session) or use_v20_req
    if eff_require_native and not can_native:
        raise RuntimeError(
            "require_native_session=True (always required for v2.0.0), but NativeSession fast path was disabled "
            "(check model dims, use_rust=True, and unpatched hooks)."
        )
    if not can_native and _is_v1_model1_stack(
        model1=model1,
        model1_long=model1_long,
        precomputed_emissions=precomputed_emissions,
    ):
        raise RuntimeError(
            "v1.0.0 Model 1 stack requires NativeSession (use_rust=True with unpatched hooks)."
        )
    if can_native:
        explicit_reconciler_override = rec_override_map is not None
        cfg_json = _build_runtime_config_v2(
            model1=model1,
            model1_extra=model1_extra,
            model1_long=model1_long,
            model1_long_extra=model1_long_extra,
            model2=model2,
            model2_extra=model2_extra,
            beat_metre_model=beat_metre_model,
            beat_metre_extra=beat_metre_extra,
            reconciler_cfg=resolved_reconciler_cfg,
            rerank_cfg=resolved_rerank_cfg,
            offset_semantics=offset_semantics,
            precomputed_emissions=precomputed_emissions,
            explicit_reconciler_override=explicit_reconciler_override,
            reconciler_override=rec_override_map,
            runtime_version=runtime_version,
            enable_dn_level_selector=enable_dn_level_selector,
            dn_selector_ambig_thresh=dn_selector_ambig_thresh,
        )
        engine = _native.NativeEngine(cfg_json)
        if precomputed_emissions is None:
            sess_kw = _session_model_kwargs(
                model1=model1,
                beat_metre_model=beat_metre_model,
                model2=model2,
                topk_rerank=topk_rerank,
                lead_margin_sec=lead_margin_sec,
                tail_margin_sec=tail_margin_sec,
                trim_silence=trim_silence,
                title=title,
                composer=composer,
                include_trim_silence=True,
            )
            if full_score and model2 is not None:
                sess = engine.session_from_events(notes, pedals, locks=locks, **sess_kw)
            else:
                sess = engine.session_infer_grid(notes, pedals, locks=locks, **sess_kw)
        else:
            sess_kw = _session_model_kwargs(
                model1=model1,
                beat_metre_model=beat_metre_model,
                model2=model2,
                topk_rerank=topk_rerank,
                lead_margin_sec=lead_margin_sec,
                tail_margin_sec=tail_margin_sec,
                trim_silence=trim_silence,
                title=title,
                composer=composer,
                include_trim_silence=False,
            )
            mode = "full_score" if (full_score and model2 is not None) else "grid_only"
            sess = engine.session_from_emissions(
                notes, pedals, precomputed_emissions, locks=locks, mode=mode, **sess_kw
            )

        raw = _run_native_session_with_jax(
            sess,
            model1=model1,
            model1_long=model1_long,
            model1_long_extra=model1_long_extra,
            beat_metre_model=beat_metre_model,
            model2=model2,
        )
        grid_v2 = _grid_from_native(raw["grid_v2"])
        work_grid_v2 = _grid_from_native(raw["work_grid_v2"])
        work_notes = [
            NoteEvent(onset_sec=on, offset_sec=off, pitch=p, velocity=v, note_id=nid)
            for on, off, p, v, nid in raw["work_notes"]
        ]
        work_pedals = [
            PedalInterval(onset_sec=on, offset_sec=off, value=val)
            for on, off, val in raw["work_pedals"]
        ]
        work_locks = [
            UserOverrideLock(kind=str(k), time_sec=float(t0), end_time_sec=t1, value=v)
            for k, t0, t1, v in raw["work_locks"]
        ]
        final_bm = raw["final_bm"]
        bm_cache: Dict[bytes, Dict[str, np.ndarray]] = {}
        if final_bm is not None and work_grid_v2.beats_sec:
            bm_cache[beat_sequence_key(work_grid_v2.beats_sec)] = final_bm
        cand_grids: List[BeatGridV2] = []
        for g_raw, kind in zip(raw["cand_grids"], raw["cand_kinds"]):
            g_c = _grid_from_native(g_raw)
            g_c.debug["hypothesis_kind"] = str(kind)
            cand_grids.append(g_c)
        native_score = _score_from_native_pipeline(raw["score"]) if raw["score"] is not None else None
        raw_diags = raw["rerank_diagnostics"]
        rerank_diags = (
            [
                CandidateRerankDiagnostic(
                    rank=int(d["rank"]),
                    candidate_index=int(d["candidate_index"]),
                    hypothesis_kind=str(d["hypothesis_kind"]),
                    time_signature=str(d["time_signature"]),
                    pulse_grouping=str(d["pulse_grouping"]),
                    tempo_bpm_median=float(d["tempo_bpm_median"]),
                    num_beats=int(d["num_beats"]),
                    num_bars=int(d["num_bars"]),
                    dp_score_norm=float(d["dp_score_norm"]),
                    beat_metre_score=float(d["beat_metre_score"]),
                    mean_onset_nll=float(d["mean_onset_nll"]),
                    fallback_rate=float(d["fallback_rate"]),
                    extreme_subdiv_rate=float(d["extreme_subdiv_rate"]),
                    scale_probs=(
                        tuple(float(x) for x in d["scale_probs"])
                        if d.get("scale_probs") is not None
                        else None
                    ),
                    scale_mismatch_penalty=float(d["scale_mismatch_penalty"]),
                    parsimony_penalty=float(d["parsimony_penalty"]),
                    total_score=float(d["total_score"]),
                    written_ts_prior=float(d.get("written_ts_prior", 0.0)),
                )
                for d in raw_diags
            ]
            if raw_diags is not None
            else None
        )
        aux: Dict[str, Any] = {
            "work_notes": work_notes,
            "work_pedals": work_pedals,
            "trim_offset_sec": float(raw["trim_offset_sec"]),
            "work_locks": work_locks,
            "emissions": raw["emissions"],
            "work_grid_v2": work_grid_v2,
            "bm_cache": bm_cache,
            "final_bm": final_bm,
            "reconciler_cfg": resolved_reconciler_cfg,
            "cand_grids": cand_grids,
            "rerank_diagnostics": rerank_diags,
            "requested_topk_rerank": int(raw["requested_topk_rerank"]),
            "effective_topk_rerank": int(raw["effective_topk_rerank"]),
            "rerank_executed": bool(raw["rerank_executed"]),
            "rerank_method": str(raw["rerank_method"]),
            "model2_result": native_score,
        }
        return grid_v2, aux, True

    ordered = sorted(
        sanitize_note_events(notes),
        key=lambda n: (n.onset_sec, n.pitch, n.note_id),
    )
    ordered_p = sorted(
        sanitize_pedal_intervals(pedals),
        key=lambda p: (p.onset_sec, p.offset_sec),
    )
    cal_raw = model1_extra.get("calibration") if isinstance(model1_extra, Mapping) else None
    cal = cal_raw if isinstance(cal_raw, Mapping) else {}
    ev_temp = float(cal.get("event_temp", 1.0))
    ev_bias_raw = cal.get("event_bias", None)
    ev_bias_arr = (
        np.asarray(ev_bias_raw, dtype=np.float32)
        if (ev_bias_raw is not None and len(ev_bias_raw) > 0)
        else None
    )

    if precomputed_emissions is None:
        if trim_silence:
            work_notes, work_pedals, trim_offset_sec = trim_performance_silence(
                ordered,
                ordered_p,
                lead_margin_sec=lead_margin_sec,
                tail_margin_sec=tail_margin_sec,
            )
        else:
            work_notes, work_pedals, trim_offset_sec = ordered, ordered_p, 0.0

        if not work_notes:
            empty_grid_v2 = BeatGridV2(
                beats_sec=[],
                downbeat_indices=[],
                metre_segments=[MetreSegment(0, 1, 2, 0, 1.0)],
                pickup_beats=0,
                tempo_bpm_median=120.0,
                locks=list(locks),
            )
            return empty_grid_v2, {
                "work_notes": [],
                "work_pedals": [],
                "trim_offset_sec": 0.0,
                "work_locks": list(locks),
                "emissions": None,
                "work_grid_v2": empty_grid_v2,
                "bm_cache": {},
                "final_bm": None,
                "reconciler_cfg": resolved_reconciler_cfg,
                "cand_grids": [],
                "rerank_diagnostics": None,
                "requested_topk_rerank": int(topk_rerank),
                "effective_topk_rerank": 1,
                "rerank_executed": False,
                "rerank_method": "none",
                "model2_result": None,
            }, False

        use_cluster_per = bool(
            model1 is not None and int(getattr(getattr(model1, "config", None), "input_dim", 0)) >= M1_INPUT_DIM_V7
        )
        x_full = encode_piece_frames(
            work_notes,
            work_pedals,
            offset_semantics=offset_semantics,
            include_cluster_periodicity=use_cluster_per,
        )
        work_emissions = predict_piece_model1(
            model1,
            x_full,
            batch_size=_default_model1_batch_size(),
            event_temp=ev_temp,
            event_bias=ev_bias_arr,
        )
        frame_horizon_sec = float(len(x_full)) * FRAME_HOP_SEC
    else:
        em_origin = _m1_timeline_origin_sec(precomputed_emissions)
        trim_offset_sec = float(em_origin)
        work_notes, work_pedals = _shift_events_by_origin(
            ordered, ordered_p, trim_offset_sec, tail_margin_sec=tail_margin_sec
        )
        work_emissions = {}
        for k_em, v_em in precomputed_emissions.items():
            if k_em in ("timeline_origin_sec", "trim_offset_sec"):
                continue
            arr_em = np.asarray(v_em)
            if arr_em.dtype == np.float16:
                arr_em = arr_em.astype(np.float32)
            work_emissions[k_em] = arr_em
        ev_p = work_emissions.get("event_probs")
        frame_horizon_sec = float(len(ev_p)) * FRAME_HOP_SEC if (ev_p is not None and len(ev_p) > 0) else 0.0

    max_note_t = max((max(n.onset_sec, n.offset_sec) for n in work_notes), default=0.0)
    max_ped_t = max((p.offset_sec for p in work_pedals), default=0.0)
    content_horizon_sec = max(max_note_t, max_ped_t) + max(float(tail_margin_sec), 0.5)
    trimmed_horizon_sec = max(frame_horizon_sec, content_horizon_sec)

    work_locks: Sequence[UserOverrideLock] = (
        shift_user_locks(locks, -trim_offset_sec, active_horizon_sec=trimmed_horizon_sec)
        if locks
        else ()
    )
    has_tempo_scale_lock = any(lk.kind == "tempo_scale" and lk.value is not None for lk in work_locks)
    ev_len = len(work_emissions.get("event_probs", ()))
    tempo_ref_grid: Optional[BeatGridV2] = None
    if has_tempo_scale_lock and ev_len >= 20:
        tempo_ref_grid = reconcile_beats_semi_markov(
            work_emissions,
            locks=(),
            config=resolved_reconciler_cfg,
        )
    req_tempo_ev = bool(has_tempo_scale_lock and ev_len >= 20)

    use_topk = int(topk_rerank) > 1 and (model2 is not None or beat_metre_model is not None)
    if use_topk:
        cand_grids = reconcile_beats_topk(
            work_emissions,
            notes=work_notes,
            k=int(topk_rerank),
            locks=work_locks,
            config=resolved_reconciler_cfg,
        )
    else:
        cand_grids = [
            reconcile_beats_semi_markov(
                work_emissions,
                locks=work_locks,
                config=resolved_reconciler_cfg,
            )
        ]

    def _post_bm_grid_sig(gr: BeatGridV2) -> Tuple[Any, ...]:
        return (
            beat_sequence_key(gr.beats_sec),
            tuple(int(d) for d in gr.downbeat_indices),
            tuple((int(s.start_bar), int(s.end_bar), int(s.pulse_grouping_id), int(s.written_ts_id)) for s in gr.metre_segments),
        )

    pre_sigs = [_post_bm_grid_sig(g) for g in cand_grids]
    cand_grids = [
        prepend_opening_beats_for_notes(
            g,
            work_notes,
            locks=work_locks,
            reference_grid=tempo_ref_grid,
            require_tempo_evidence=req_tempo_ev,
        )
        for g in cand_grids
    ]

    bm_scores: Optional[List[float]] = None
    bm_cache = {}
    if beat_metre_model is not None:
        refined_cands: List[BeatGridV2] = []
        bm_scores = [] if len(cand_grids) > 1 else None
        for g in cand_grids:
            hyp = str(g.debug.get("hypothesis_kind", g.debug.get("hypothesis", "primary")))
            bkey = beat_sequence_key(g.beats_sec)
            bm_preds = bm_cache.get(bkey)
            if bm_preds is None:
                bm_preds = predict_beat_metre(
                    beat_metre_model, work_notes, work_pedals, g.beats_sec, m1_preds=work_emissions
                )
                bm_cache[bkey] = bm_preds
            if hyp.startswith("written_ts_") or hyp.startswith("grouping_"):
                g_ref = g
            else:
                g_ref = refine_grid_with_beat_metre(
                    g, bm_preds, m1_preds=work_emissions, notes=work_notes, locks=work_locks
                )
                g_ref.debug["dp_score"] = g.debug.get("dp_score", 0.0)
                if "dp_score_per_beat" in g.debug:
                    g_ref.debug["dp_score_per_beat"] = g.debug["dp_score_per_beat"]
                g_ref.debug["hypothesis_kind"] = hyp
            if bm_scores is not None:
                bm_scores.append(score_candidate_grid_with_beat_metre(g_ref, bm_preds))
            refined_cands.append(g_ref)
        cand_grids = refined_cands

    if len(cand_grids) > 1:
        for ci_g, g_cand in enumerate(cand_grids):
            if _post_bm_grid_sig(g_cand) != pre_sigs[ci_g] or "comparable_dp_score" not in g_cand.debug:
                comp_tot, comp_pb = score_beatgrid_under_emissions(
                    g_cand, work_emissions, resolved_reconciler_cfg
                )
                g_cand.debug["comparable_dp_score"] = comp_tot
                g_cand.debug["comparable_dp_score_per_beat"] = comp_pb

        dedup_grids: List[BeatGridV2] = []
        dedup_bm: Optional[List[float]] = [] if bm_scores is not None else None
        seen_post: Dict[Tuple[Any, ...], int] = {}
        for ci_g, g_cand in enumerate(cand_grids):
            sig = _post_bm_grid_sig(g_cand)
            bm_v = float(bm_scores[ci_g]) if bm_scores is not None else 0.0
            if sig not in seen_post:
                seen_post[sig] = len(dedup_grids)
                dedup_grids.append(g_cand)
                if dedup_bm is not None:
                    dedup_bm.append(bm_v)
            else:
                prev_pos = seen_post[sig]
                prev_g = dedup_grids[prev_pos]
                prev_bm = dedup_bm[prev_pos] if dedup_bm is not None else 0.0
                cur_dp = float(
                    g_cand.debug.get("comparable_dp_score_per_beat", g_cand.debug.get("dp_score_per_beat", -1e9))
                )
                prev_dp = float(
                    prev_g.debug.get("comparable_dp_score_per_beat", prev_g.debug.get("dp_score_per_beat", -1e9))
                )
                if (cur_dp + bm_v) > (prev_dp + prev_bm) + 1e-6:
                    dedup_grids[prev_pos] = g_cand
                    if dedup_bm is not None:
                        dedup_bm[prev_pos] = bm_v
        cand_grids = dedup_grids
        bm_scores = dedup_bm

    scorer_fn = (
        make_model2_scorer_fn(model2, offset_semantics=offset_semantics)
        if (len(cand_grids) > 1 and model2 is not None and work_notes)
        else None
    )
    rerank_diag = None
    if len(cand_grids) > 1 and scorer_fn is not None:
        work_grid_v2, rerank_diag = rerank_beatgrids_with_model2(
            work_notes,
            work_pedals,
            cand_grids,
            scorer_fn,
            beat_metre_scores=bm_scores,
            emissions=work_emissions,
            config=resolved_rerank_cfg,
        )
        rerank_executed = True
        rerank_method = "model2_rerank"
        effective_topk_rerank = len(cand_grids)
    elif len(cand_grids) > 1 and bm_scores is not None:
        best_idx = int(np.argmax(np.asarray(bm_scores, dtype=np.float64)))
        work_grid_v2 = cand_grids[best_idx]
        rerank_executed = True
        rerank_method = "beat_metre_argmax"
        effective_topk_rerank = len(cand_grids)
    else:
        work_grid_v2 = cand_grids[0]
        rerank_executed = False
        rerank_method = "none"
        effective_topk_rerank = 1

    if not work_grid_v2.beats_sec and work_notes:
        work_grid_v2 = _build_short_piece_fallback_grid(
            work_notes,
            work_locks,
            debug=work_grid_v2.debug,
        )

    if work_locks and (work_grid_v2.beats_sec or work_notes) and not _respects_user_locks(
        work_grid_v2,
        work_locks,
        emissions=work_emissions,
        reference_grid=tempo_ref_grid,
        require_tempo_evidence=req_tempo_ev,
    ):
        raise ValueError("Inferred beatgrid failed user lock verification.")

    model2_result: Optional[ScoreResult] = None
    if model2 is not None and work_notes:
        model2_result, work_grid_v2 = decode_piece_with_model2(
            model2,
            work_notes,
            work_pedals,
            work_grid_v2,
            offset_semantics=offset_semantics,
            return_effective_grid=True,
            tempo_reference_grid=tempo_ref_grid,
        )
        if work_locks and not _respects_user_locks(
            work_grid_v2,
            work_locks,
            emissions=work_emissions,
            reference_grid=tempo_ref_grid,
            require_tempo_evidence=req_tempo_ev,
        ):
            raise ValueError("Model 2 effective beatgrid failed user lock verification.")

    final_bm: Optional[Dict[str, np.ndarray]] = None
    if beat_metre_model is not None and len(work_grid_v2.beats_sec) > 0:
        final_bkey = beat_sequence_key(work_grid_v2.beats_sec)
        final_bm = bm_cache.get(final_bkey)
        if final_bm is None:
            final_bm = predict_beat_metre(
                beat_metre_model,
                work_notes,
                work_pedals,
                work_grid_v2.beats_sec,
                m1_preds=work_emissions,
            )
            bm_cache[final_bkey] = final_bm

    grid_v2 = work_grid_v2.shift_time(trim_offset_sec)
    restored_ref_grid = tempo_ref_grid.shift_time(trim_offset_sec) if tempo_ref_grid is not None else None
    if grid_v2.locks and (grid_v2.beats_sec or notes) and not _respects_user_locks(
        grid_v2,
        grid_v2.locks,
        reference_grid=restored_ref_grid,
        require_tempo_evidence=req_tempo_ev,
    ):
        raise ValueError("Restored beatgrid failed user lock verification.")

    aux_emissions = dict(work_emissions)
    aux_emissions["timeline_origin_sec"] = np.asarray(float(trim_offset_sec), dtype=np.float64)
    return grid_v2, {
        "work_notes": work_notes,
        "work_pedals": work_pedals,
        "trim_offset_sec": trim_offset_sec,
        "work_locks": list(work_locks),
        "emissions": aux_emissions,
        "work_grid_v2": work_grid_v2,
        "bm_cache": bm_cache,
        "final_bm": final_bm,
        "reconciler_cfg": resolved_reconciler_cfg,
        "cand_grids": cand_grids,
        "rerank_diagnostics": rerank_diag,
        "requested_topk_rerank": int(topk_rerank),
        "effective_topk_rerank": int(effective_topk_rerank),
        "rerank_executed": bool(rerank_executed),
        "rerank_method": rerank_method,
        "model2_result": model2_result,
    }, False


def infer_production_beatgrid(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    model1=None,
    model1_extra: Optional[dict] = None,
    model1_long=None,
    model1_long_extra: Optional[Mapping[str, Any]] = None,
    model2=None,
    model2_extra: Optional[Mapping[str, Any]] = None,
    beat_metre_model=None,
    beat_metre_extra: Optional[Mapping[str, Any]] = None,
    topk_rerank: int = 1,
    rerank_cfg: Optional[Union[RerankConfig, Mapping[str, Any]]] = None,
    offset_semantics: float = 0.0,
    reconciler_cfg: Optional[Union[ReconcilerConfig, Mapping[str, Any]]] = None,
    locks: Sequence[UserOverrideLock] = (),
    lead_margin_sec: float = DEFAULT_LEAD_MARGIN_SEC,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
    use_rust: bool = True,
    require_native_session: bool = False,
    precomputed_emissions: Optional[Dict[str, np.ndarray]] = None,
    trim_silence: bool = True,
    return_aux: bool = False,
    runtime_version: Optional[str] = None,
    enable_dn_level_selector: Optional[bool] = None,
    dn_selector_ambig_thresh: Optional[float] = None,
) -> Union[BeatGridV2, Tuple[BeatGridV2, Dict[str, Any]]]:
    """Authoritative production BeatGridV2 inference routed through Rust `NativeSession` when unpatched."""
    grid_v2, aux, _used_native = _run_production_pipeline(
        notes,
        pedals,
        model1=model1,
        model1_extra=model1_extra,
        model1_long=model1_long,
        model1_long_extra=model1_long_extra,
        model2=model2,
        model2_extra=model2_extra,
        beat_metre_model=beat_metre_model,
        beat_metre_extra=beat_metre_extra,
        topk_rerank=topk_rerank,
        rerank_cfg=rerank_cfg,
        offset_semantics=offset_semantics,
        reconciler_cfg=reconciler_cfg,
        locks=locks,
        lead_margin_sec=lead_margin_sec,
        tail_margin_sec=tail_margin_sec,
        use_rust=use_rust,
        require_native_session=require_native_session,
        precomputed_emissions=precomputed_emissions,
        trim_silence=trim_silence,
        full_score=False,
        runtime_version=runtime_version,
        enable_dn_level_selector=enable_dn_level_selector,
        dn_selector_ambig_thresh=dn_selector_ambig_thresh,
    )
    return (grid_v2, aux) if return_aux else grid_v2


def score_piece_m2(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    model1=None,
    model1_extra: Optional[dict] = None,
    model1_long=None,
    model1_long_extra: Optional[Mapping[str, Any]] = None,
    model2=None,
    model2_extra: Optional[Mapping[str, Any]] = None,
    beat_metre_model=None,
    beat_metre_extra: Optional[Mapping[str, Any]] = None,
    topk_rerank: int = 1,
    rerank_cfg: Optional[RerankConfig] = None,
    offset_semantics: float = 0.0,
    reconciler_cfg: Optional[ReconcilerConfig] = None,
    locks: Sequence[UserOverrideLock] = (),
    title: str = "",
    composer: str = "",
    lead_margin_sec: float = DEFAULT_LEAD_MARGIN_SEC,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
    use_rust: bool = True,
    require_native_session: bool = False,
    precomputed_emissions: Optional[Dict[str, np.ndarray]] = None,
    runtime_version: Optional[str] = None,
    enable_dn_level_selector: Optional[bool] = None,
    dn_selector_ambig_thresh: Optional[float] = None,
) -> Tuple[ScoreResult, BeatGridV2]:
    """Run the full neural + semi-Markov reconciler (+ BeatMetre + Top-K rerank + Model 2) pipeline."""
    if not notes and model1 is None and model1_long is None and precomputed_emissions is None:
        empty_grid = BeatGridV2(
            beats_sec=[],
            downbeat_indices=[],
            metre_segments=[MetreSegment(0, 1, 2, 0, 1.0, None, 0.0)],
            pickup_beats=0,
            tempo_bpm_median=120.0,
            beat_confidences=[],
            locks=list(locks),
            debug={},
        )
        empty_res = ScoreResult(
            beat_grid=empty_grid.to_legacy_beat_grid(),
            key_fifths=0,
            key_mode="major",
            notes=[],
            pedal_lines=[],
            title=title,
            composer=composer,
            metadata={
                "metre_segments": empty_grid.measure_time_signatures(),
                "metre_qpb_segments": [(0, 1, 1.0)],
                "pickup_quarters": 0.0,
                "key_segments": [],
                "tempo_segments": [],
                "measure_map": [],
                "trim_offset_sec": 0.0,
            },
        )
        return empty_res, empty_grid
    if notes and _upstream_hooks_unpatched() and model1 is None and model1_long is None and precomputed_emissions is None:
        raise ValueError(
            "score_piece_m2 requires at least one Model 1 source "
            "(model1, model1_long, or precomputed_emissions)."
        )
    grid_v2, aux, used_native = _run_production_pipeline(
        notes,
        pedals,
        model1=model1,
        model1_extra=model1_extra,
        model1_long=model1_long,
        model1_long_extra=model1_long_extra,
        model2=model2,
        model2_extra=model2_extra,
        beat_metre_model=beat_metre_model,
        beat_metre_extra=beat_metre_extra,
        topk_rerank=topk_rerank,
        rerank_cfg=rerank_cfg,
        offset_semantics=offset_semantics,
        reconciler_cfg=reconciler_cfg,
        locks=locks,
        lead_margin_sec=lead_margin_sec,
        tail_margin_sec=tail_margin_sec,
        use_rust=use_rust,
        require_native_session=require_native_session,
        precomputed_emissions=precomputed_emissions,
        title=title,
        composer=composer,
        full_score=True,
        runtime_version=runtime_version,
        enable_dn_level_selector=enable_dn_level_selector,
        dn_selector_ambig_thresh=dn_selector_ambig_thresh,
    )
    work_notes: List[NoteEvent] = aux["work_notes"]
    work_pedals: List[PedalInterval] = aux["work_pedals"]
    trim_offset_sec: float = float(aux["trim_offset_sec"])
    work_grid_v2: BeatGridV2 = aux["work_grid_v2"]
    final_bm: Optional[Dict[str, np.ndarray]] = aux["final_bm"]
    model2_result: Optional[ScoreResult] = aux["model2_result"]

    if used_native and model2_result is not None and (not work_notes or model2 is not None):
        return replace(model2_result, title=title, composer=composer), grid_v2

    if not work_notes:
        empty_res = ScoreResult(
            beat_grid=grid_v2.to_legacy_beat_grid(),
            key_fifths=0,
            key_mode="major",
            notes=[],
            pedal_lines=[],
            title=title,
            composer=composer,
            metadata={
                "metre_segments": grid_v2.measure_time_signatures(),
                "metre_qpb_segments": [(0, 1, 1.0)],
                "pickup_quarters": 0.0,
                "key_segments": [],
                "tempo_segments": [],
                "measure_map": [],
                "trim_offset_sec": 0.0,
            },
        )
        return empty_res, grid_v2

    if model2 is not None:
        assert model2_result is not None
        res = replace(model2_result, title=title, composer=composer)
    else:
        # Model 1 + Reconciler paired with M1 rule-based downstream stages (clean ablation!)
        legacy_grid = work_grid_v2.to_legacy_beat_grid()
        staves = assign_staves(work_notes)
        qnotes = quantize_notes(work_notes, work_pedals, legacy_grid, staves)
        legacy_qpb = max(0.0625, float(legacy_grid.time_signature.quarters_per_beat))
        for qn in qnotes:
            meas, bib, seg = work_grid_v2.beat_to_bar_and_beat(qn.onset_beat)
            qn.onset_quarter = float(work_grid_v2.beat_to_quarter(qn.onset_beat))
            qn.duration_quarter = float(qn.duration_quarter * (max(0.0625, float(seg.quarters_per_beat)) / legacy_qpb))
            qn.duration_beat = float(qn.duration_quarter / max(0.0625, float(seg.quarters_per_beat)))
            qn.measure = int(meas)
            qn.beat_in_measure = float(bib)
        assign_voices_in_staves(qnotes)
        kf, km = estimate_key_signature(work_notes)
        key_segments = estimate_key_segments(qnotes, initial_key=(kf, km))
        open_kf, open_km = (key_segments[0][2], key_segments[0][3]) if key_segments else (kf, km)
        note_kfs = key_fifths_for_notes(qnotes, key_segments, default_fifths=open_kf) if len(key_segments) > 1 else None
        for qn, (st, al, oc) in zip(
            qnotes, spell_pitches_ps13([n.pitch for n in qnotes], key_fifths=open_kf, note_key_fifths=note_kfs)
        ):
            qn.step, qn.alter, qn.octave = st, al, oc
        fix_simultaneous_augmented_unisons(
            qnotes,
            default_fifths=open_kf,
            default_mode=open_km,
            key_segments=key_segments,
        )
        plines = simplify_pedals(work_pedals, work_grid_v2)
        tempo_segments = estimate_tempo_segments(work_grid_v2)
        metre_qpb_segments = [
            (int(seg.start_bar), int(seg.end_bar), float(seg.quarters_per_beat))
            for seg in work_grid_v2.metre_segments
        ]
        bar_start_quarters = [
            float(work_grid_v2.beat_to_quarter(float(db)))
            for db in work_grid_v2.downbeat_indices
        ]
        m1_metadata = {
            "metre_segments": work_grid_v2.measure_time_signatures(),
            "metre_qpb_segments": metre_qpb_segments,
            "pickup_quarters": float(work_grid_v2.beat_to_quarter(float(work_grid_v2.pickup_beats))),
            "key_segments": key_segments,
            "tempo_segments": tempo_segments,
        }
        if bar_start_quarters:
            m1_metadata["bar_start_quarters"] = bar_start_quarters
        res = ScoreResult(
            legacy_grid,
            open_kf,
            open_km,
            qnotes,
            plines,
            title=title,
            composer=composer,
            metadata=m1_metadata,
        )

    res = restore_score_timestamps(res, trim_offset_sec)
    if isinstance(res.metadata, dict):
        mmap = build_measure_map(res, grid_v2=grid_v2)
        res.metadata["measure_map"] = mmap
        if final_bm is not None and "octave_probs" in final_bm:
            res.metadata["beat_level_confidence"] = build_beat_level_confidence(
                grid_v2, final_bm["octave_probs"], measure_map=mmap
            )
        if isinstance(model2_extra, Mapping) and (
            isinstance(model2_extra.get("ottava"), Mapping)
            or isinstance(model2_extra.get("ottava_config"), Mapping)
        ):
            ott_cfg_json = json.loads(
                _build_runtime_config_v2(
                    model2_extra=model2_extra,
                    reconciler_cfg=_resolve_reconciler_config(reconciler_cfg, model1_extra=model1_extra),
                    rerank_cfg=RerankConfig(),
                )
            )
            res.metadata["ottava_config"] = ott_cfg_json["ottava"]
    return res, grid_v2


def run_m2_evaluation(
    *,
    model1_ckpt: Path,
    model2_ckpt: Optional[Path],
    beat_metre_ckpt: Optional[Path] = None,
    topk_rerank: int = 1,
    asap_dir: Path,
    maestro_dir: Path,
    v040_cache_dir: Path,
    v040_ckpt_dir: Path,
    output_dir: Path,
    splits: Sequence[str] = ("validation", "test"),
    manifest_path: Optional[Path] = None,
    export_examples_count: int = 5,
    run_oracle_m2_ablation: bool = True,
    finger_release: bool = False,
) -> dict:
    """Evaluate Milestone 2 pipeline on all 120 held-out (n)ASAP pieces (`clean_midi` & audio transcription)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model1, m1_extra = load_model1_checkpoint(model1_ckpt)
    model2 = None
    m2_extra = None
    if model2_ckpt is not None:
        if not Path(model2_ckpt).is_file():
            raise FileNotFoundError(f"Model 2 checkpoint not found: {model2_ckpt}")
        model2, m2_extra = load_model2_checkpoint(model2_ckpt)
    beat_metre_model = None
    bm_extra = None
    if beat_metre_ckpt is not None:
        if not Path(beat_metre_ckpt).is_file():
            raise FileNotFoundError(f"BeatMetre checkpoint not found: {beat_metre_ckpt}")
        beat_metre_model, bm_extra = load_beat_metre_checkpoint(beat_metre_ckpt)

    anns = load_annotations_json(asap_dir)
    entries = list_asap_entries(
        asap_dir,
        maestro_dir,
        annotations=anns,
        maestro_splits=splits,
        require_audio=True,
    )
    if manifest_path is not None:
        man_path = Path(manifest_path)
        man_data = json.loads(man_path.read_text(encoding="utf-8"))
        req_splits = set(splits)
        expected_ids = {
            str(r["piece_id"])
            for r in man_data.get("rows", [])
            if r.get("maestro_split") in req_splits and bool(r.get("has_maestro_audio", True))
        }
        loaded_ids = {str(e.piece_id) for e in entries}
        missing_ids = sorted(expected_ids - loaded_ids)
        extra_ids = sorted(loaded_ids - expected_ids)
        if not expected_ids or missing_ids or extra_ids:
            raise RuntimeError(
                f"Evaluation manifest mismatch for splits={list(splits)}: "
                f"expected={len(expected_ids)}, loaded={len(loaded_ids)}, "
                f"missing={len(missing_ids)} (e.g. {missing_ids[:5]}), "
                f"extra={len(extra_ids)} (e.g. {extra_ids[:5]}). "
                f"Manifest: {man_path}"
            )
    tx_probe = AudioTranscriber(
        v040_ckpt_dir,
        cache_dir=v040_cache_dir,
        pedal_extend_threshold=None,
        decoder="rust",
        finger_release=finger_release,
    )
    tx_offset_sem = tx_probe.offset_semantics

    records: List[PieceEvalRecord] = []
    extra_diag: Dict[str, List[dict]] = defaultdict(list)
    pieces_by_id: Dict[str, AsapPiece] = {}
    results_by_key: Dict[Tuple[str, str], ScoreResult] = {}

    oracle_m2_records: Dict[str, List[PieceEvalRecord]] = {"clean_midi": [], "v040_audio": []}

    print(f"Running Milestone 2 eval on {len(entries)} held-out pieces (model2={'ON' if model2 else 'OFF'}, finger_release={finger_release})...", flush=True)
    for idx, e in enumerate(entries, start=1):
        piece = load_asap_piece(e, asap_dir, maestro_dir, annotations=anns, load_score_alignment=True)
        pieces_by_id[piece.piece_id] = piece
        wid = canonical_work_id(piece.composer, piece.title)

        cpath = tx_probe.cache_path_for(piece.piece_id)
        if cpath is None or not cpath.is_file():
            tx_notes, tx_peds, _ = tx_probe.transcribe_piece(piece)
        else:
            tx_notes, tx_peds, _ = load_cached_transcription(cpath)

        for src, (nts, pds, sem) in (
            ("clean_midi", (piece.notes, piece.pedals, 0.0)),
            ("v040_audio", (tx_notes, tx_peds, tx_offset_sem)),
        ):
            t0 = time.perf_counter()
            res, grid_v2 = score_piece_m2(
                nts,
                pds,
                model1=model1,
                model1_extra=m1_extra,
                model2=model2,
                model2_extra=m2_extra,
                beat_metre_model=beat_metre_model,
                beat_metre_extra=bm_extra,
                topk_rerank=topk_rerank,
                offset_semantics=sem,
                title=f"{piece.title} (M2 {src})",
                composer=piece.composer,
            )
            dt = time.perf_counter() - t0
            oct_d = compute_beat_octave_diagnostics(piece.beats_sec, grid_v2.beats_sec)
            oct_cls, oct_ratio = classify_piece_tempo_octave(piece.beats_sec, grid_v2.beats_sec)
            met_d = compute_metre_diagnostics(piece.beats_sec, piece.time_signatures, grid_v2)
            rec = evaluate_score_result(
                piece,
                res,
                input_source=src,
                runtime_sec=dt,
                written_ts_acc=met_d.written_ts_acc,
                change_boundary_f1=met_d.change_boundary_f1,
            )
            records.append(rec)
            results_by_key[(piece.piece_id, src)] = res

            # Bar-preserving placement on matched pairs
            bar_place = None
            if piece.robust_note_alignment and piece.score_to_perf_id:
                from ..eval import _match_transcribed_to_clean

                mpairs = []
                if src == "clean_midi":
                    for qn in res.notes:
                        sid = piece.perf_to_score_id.get(qn.note_id)
                        if sid and sid in piece.score_notes:
                            mpairs.append((qn, piece.score_notes[sid]))
                else:
                    est_ev = [NoteEvent(n.onset_sec, n.offset_sec, n.pitch, n.velocity, n.note_id) for n in res.notes]
                    t2c, _, _, _ = _match_transcribed_to_clean(piece.notes, est_ev)
                    for ei, ci in t2c.items():
                        sid = piece.perf_to_score_id.get(piece.notes[ci].note_id)
                        if sid and sid in piece.score_notes:
                            mpairs.append((res.notes[ei], piece.score_notes[sid]))
                if mpairs:
                    from .train_model2 import compute_piece_ref_pulses

                    oracle_ref = build_oracle_beatgrid_v2(piece)
                    clean_ord = sorted(piece.notes, key=lambda n: (n.onset_sec, n.pitch, n.note_id))
                    clean_refs = [piece.score_notes.get(piece.perf_to_score_id.get(n.note_id, "")) for n in clean_ord]
                    _, ref_q_shift = compute_piece_ref_pulses(clean_ord, clean_refs, oracle_ref)
                    bar_place = compute_bar_preserving_placement_acc(
                        mpairs,
                        piece.primary_time_signature.quarters_per_bar,
                        piece.primary_time_signature.quarters_per_beat,
                        oracle_grid=oracle_ref,
                        ref_q_shift=ref_q_shift,
                    )

            extra_diag[src].append(
                {
                    "piece_id": piece.piece_id,
                    "work_id": wid,
                    "steadiness": rec.steadiness_bucket,
                    "robust": piece.robust_note_alignment,
                    "occ_1x": oct_d.occ_1x,
                    "occ_half": oct_d.occ_half,
                    "occ_double": oct_d.occ_double,
                    "local_octave_flips": oct_d.local_octave_flips,
                    "tempo_octave_class": oct_cls,
                    "tempo_octave_ratio": oct_ratio,
                    "pulse_grouping_acc": met_d.pulse_grouping_acc,
                    "written_ts_acc": met_d.written_ts_acc,
                    "change_boundary_f1": met_d.change_boundary_f1,
                    "bar_preserving_acc": bar_place,
                }
            )

            # Oracle BeatGridV2 ablation for Model 2 (robust-aligned subset)
            if run_oracle_m2_ablation and model2 is not None and piece.robust_note_alignment:
                oracle_g = build_oracle_beatgrid_v2(piece)
                oracle_notes = sanitize_note_events(nts)
                oracle_peds = sanitize_pedal_intervals(pds)
                res_o = decode_piece_with_model2(
                    model2,
                    oracle_notes,
                    oracle_peds,
                    oracle_g,
                    offset_semantics=sem,
                    title=piece.title,
                    composer=piece.composer,
                )
                oracle_m2_records[src].append(
                    evaluate_score_result(piece, res_o, input_source=src, runtime_sec=0.0)
                )

        if idx <= 3 or idx % 15 == 0 or idx == len(entries):
            rc = records[-2]
            rv = records[-1]
            print(
                f"[{idx:3d}/{len(entries)}] {piece.piece_id} ({rc.steadiness_bucket}): "
                f"clean beatF1={rc.beat_f1:.3f} dbF1={rc.downbeat_f1:.3f} ts={rc.pred_time_sig}/{rc.ref_time_sig} | "
                f"v040 beatF1={rv.beat_f1:.3f} dbF1={rv.downbeat_f1:.3f} dur={(rv.duration_acc_strict or 0):.3f} staff={(rv.staff_acc or 0):.3f}",
                flush=True,
            )

    summary = build_summary_report(records)

    # Aggregate Milestone 2 diagnostics + work-level 95% bootstrap CIs
    m2_diag_summary: Dict[str, dict] = {}
    for src in ("clean_midi", "v040_audio"):
        dlist = extra_diag[src]
        rlist = [r for r in records if r.input_source == src]
        wids = [d["work_id"] for d in dlist]
        chg_vals = [d["change_boundary_f1"] for d in dlist if d["change_boundary_f1"] is not None]
        bar_vals = [d["bar_preserving_acc"] for d in dlist if d["bar_preserving_acc"] is not None]
        m2_diag_summary[src] = {
            "occ_1x": float(np.mean([d["occ_1x"] for d in dlist])),
            "occ_half": float(np.mean([d["occ_half"] for d in dlist])),
            "occ_double": float(np.mean([d["occ_double"] for d in dlist])),
            "mean_octave_flips": float(np.mean([d["local_octave_flips"] for d in dlist])),
            "tempo_octave_breakdown": summarize_tempo_octave_breakdown(
                [d["tempo_octave_class"] for d in dlist]
            ),
            "pulse_grouping_acc": float(np.mean([d["pulse_grouping_acc"] for d in dlist])),
            "written_ts_acc": float(np.mean([d["written_ts_acc"] for d in dlist])),
            "change_boundary_f1": float(np.mean(chg_vals)) if chg_vals else None,
            "bar_preserving_acc": float(np.mean(bar_vals)) if bar_vals else None,
            "bootstrap_95ci": {
                "beat_f1": list(work_level_bootstrap_ci(wids, [r.beat_f1 for r in rlist])),
                "downbeat_f1": list(work_level_bootstrap_ci(wids, [r.downbeat_f1 for r in rlist])),
                "staff_acc": list(
                    work_level_bootstrap_ci(
                        [d["work_id"] for d, r in zip(dlist, rlist) if r.robust_note_alignment and r.staff_acc is not None],
                        [r.staff_acc for r in rlist if r.robust_note_alignment and r.staff_acc is not None],
                    )
                ),
                "duration_acc_strict": list(
                    work_level_bootstrap_ci(
                        [d["work_id"] for d, r in zip(dlist, rlist) if r.robust_note_alignment and r.duration_acc_strict is not None],
                        [r.duration_acc_strict for r in rlist if r.robust_note_alignment and r.duration_acc_strict is not None],
                    )
                ),
            },
        }

    oracle_m2_summary = {
        src: aggregate_records(lst) for src, lst in oracle_m2_records.items() if lst
    }

    examples = (
        select_and_export_examples(pieces_by_id, results_by_key, records, output_dir, num_examples=export_examples_count)
        if export_examples_count > 0
        else []
    )

    md_summary = format_markdown_summary(summary, m2_diagnostics=m2_diag_summary)

    payload = {
        "run_config": {
            "model1_ckpt": str(model1_ckpt),
            "model2_ckpt": str(model2_ckpt) if model2_ckpt is not None else None,
            "beat_metre_ckpt": str(beat_metre_ckpt) if beat_metre_ckpt is not None else None,
            "topk_rerank": int(topk_rerank),
            "splits": list(splits),
            "manifest_path": str(manifest_path) if manifest_path is not None else None,
        },
        "summary": summary,
        "m2_diagnostics": m2_diag_summary,
        "oracle_model2_ablation": oracle_m2_summary,
        "oracle_model2_per_piece": {
            src: [asdict(r) for r in lst] for src, lst in oracle_m2_records.items() if lst
        },
        "examples": examples,
        "per_piece": [asdict(r) for r in records],
        "per_piece_m2_diag": dict(extra_diag),
    }
    (output_dir / "results_m2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "summary_m2.md").write_text(md_summary, encoding="utf-8")
    print("\n" + md_summary, flush=True)
    print("M2 Diagnostics:", json.dumps(m2_diag_summary, indent=2), flush=True)
    if oracle_m2_summary:
        print("Oracle Model 2 Ablation:", json.dumps(oracle_m2_summary, indent=2), flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Milestone 2 Flax NNX pipeline on 120 held-out (n)ASAP pieces.")
    p.add_argument("--model1-ckpt", type=Path, required=True)
    p.add_argument("--model2-ckpt", type=Path, default=None)
    p.add_argument("--beat-metre-ckpt", type=Path, default=None)
    p.add_argument("--topk-rerank", type=int, default=1)
    p.add_argument("--asap-dir", type=Path, default=Path("./datasets/asap-dataset"))
    p.add_argument("--maestro-dir", type=Path, default=Path("./datasets/maestro-v3.0.0"))
    p.add_argument("--a2m-cache", "--v040-cache", dest="v040_cache", type=Path, default=Path.home() / ".cache" / "midi-to-score" / "transcriptions_v050_fr")
    p.add_argument("--a2m-ckpt", "--v040-ckpt", dest="v040_ckpt", type=Path, default=Path("./audio_to_midi_checkpoints"))
    p.add_argument("--finger-release", action="store_true", help="Use audio-to-midi v0.5.0 calibrated --finger-release key-up decoding (offset_semantics=0.0).")
    p.add_argument("--manifest", type=Path, default=None, help="Optional split manifest JSON to fail closed on missing/extra eval entries.")
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/eval"))
    p.add_argument("--examples", type=int, default=5)
    args = p.parse_args()

    run_m2_evaluation(
        model1_ckpt=args.model1_ckpt,
        model2_ckpt=args.model2_ckpt,
        beat_metre_ckpt=args.beat_metre_ckpt,
        topk_rerank=args.topk_rerank,
        asap_dir=args.asap_dir,
        maestro_dir=args.maestro_dir,
        v040_cache_dir=args.v040_cache,
        v040_ckpt_dir=args.v040_ckpt,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        export_examples_count=args.examples,
        finger_release=args.finger_release,
    )


if __name__ == "__main__":
    main()

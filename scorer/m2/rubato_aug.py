"""Wave 1C counterfactual rubato synthesis, symbolic corruption & renderer provenance audit.

Provides deterministic, RNG-seeded primitives designed to plug cleanly into `synth.py`,
`train_model1.py`, and `train_model2.py`:

  1. Renderer Provenance Audit (`audit_renderer_checkpoint_provenance`):
     Verifies train-work disjointness of an `ExpressiveRendererNNX` checkpoint against
     `asap_splits_manifest.json` (`PROVENANCE_CLEAN`, `PROVENANCE_LEAKED`, or
     `PROVENANCE_UNVERIFIED`), and gates optional offline neural counterfactual rendering.
  2. Counterfactual Timing & Texture Primitives (`synthesize_counterfactual_pair`,
     `synthesize_expressive_with_rubato_aug`):
     Generates paired steady vs expressive performances from the exact same
     `(bars, score_notes, pedals)` while preserving `(onset_q, dur_q, staff, voice)`
     and strictly monotonic `(beats_sec, downbeats_sec, time_signatures, perf_to_score_idx)`:
       - Sustained within-phrase accelerando / rubato trajectories (1.5-3.0x IBI excursions)
       - Fermata / expressive hold + smooth tempo recovery
       - Sparse-attack / silent-beat passages (beat grid continues cleanly over sparse/empty beats)
  3. Transcription-Like Symbolic Corruption (`corrupt_performance`):
     Models `v0.4.0` / `v0.5.0` audio transcriber errors with correlated missed low-velocity /
     inner-voice notes, octave/harmonic false positives (`perf_to_score_idx=None`), micro-split
     repeated/arpeggiated notes (`perf_to_score_idx=None` on fragments), onset/offset jitter,
     and sustain-pedal edge shifts.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ..types import NoteEvent, PedalInterval, TimeSignature
from .synth import (
    ScoreBar,
    ScoreNote,
    SynthPerformance,
    _build_score_beat_grid,
    _detect_phrase_cadence_strength,
    _synthesize_syncopated_pedals,
    _warp_q_array_to_sec,
    sample_ts_conditioned_base_ibi,
)

# ---------------------------------------------------------------------------
# Provenance Audit Constants & Helpers
# ---------------------------------------------------------------------------
PROVENANCE_CLEAN: str = "PROVENANCE_CLEAN"
PROVENANCE_LEAKED: str = "PROVENANCE_LEAKED"
PROVENANCE_UNVERIFIED: str = "PROVENANCE_UNVERIFIED"


class RendererProvenanceError(RuntimeError):
    """Raised when an ExpressiveRenderer checkpoint fails provenance verification."""


@dataclass(frozen=True)
class RendererProvenanceAudit:
    """Structured provenance verification verdict for an ExpressiveRenderer checkpoint."""

    verdict: str
    checkpoint_path: str
    manifest_path: str
    manifest_sha256: str
    checkpoint_extra_keys: Tuple[str, ...]
    recorded_manifest_sha256: Optional[str]
    num_train_works: int
    overlap_heldout_count: int
    overlap_internal_dev_count: int
    overlap_excluded_count: int
    reasons: Tuple[str, ...]


def _extract_provenance_field(extra: Dict[str, Any], key: str) -> Any:
    if key in extra:
        return extra[key]
    prov = extra.get("provenance")
    if isinstance(prov, dict) and key in prov:
        return prov[key]
    return None


def audit_renderer_checkpoint_provenance(
    checkpoint_path: Path,
    manifest_path: Path,
    *,
    history_path: Optional[Path] = None,
) -> RendererProvenanceAudit:
    """Audit `ExpressiveRendererNNX` checkpoint provenance against `asap_splits_manifest.json`.

    Never loads or exposes `heldout_eval` pieces as benchmarks; inspects only normalized
    `canonical_work_id` sets and manifest SHA-256 bindings.
    """
    ckpt_p = Path(checkpoint_path)
    man_p = Path(manifest_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Renderer checkpoint not found: {ckpt_p}")
    if not man_p.is_file():
        raise FileNotFoundError(f"Split manifest not found: {man_p}")

    man_bytes = man_p.read_bytes()
    manifest_sha256 = hashlib.sha256(man_bytes).hexdigest()
    manifest = json.loads(man_bytes.decode("utf-8"))

    split_works: Dict[str, Set[str]] = {
        "train": set(),
        "internal_dev": set(),
        "heldout_eval": set(),
        "excluded_overlap": set(),
    }
    for row in manifest.get("rows", []):
        sp = str(row.get("split", ""))
        wid = str(row.get("canonical_work_id", "")).strip().lower()
        if wid and sp in split_works:
            split_works[sp].add(wid)

    with ckpt_p.open("rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        return RendererProvenanceAudit(
            verdict=PROVENANCE_UNVERIFIED,
            checkpoint_path=str(ckpt_p),
            manifest_path=str(man_p),
            manifest_sha256=manifest_sha256,
            checkpoint_extra_keys=(),
            recorded_manifest_sha256=None,
            num_train_works=0,
            overlap_heldout_count=0,
            overlap_internal_dev_count=0,
            overlap_excluded_count=0,
            reasons=("Checkpoint payload is not a dictionary.",),
        )

    extra = payload.get("extra")
    if not isinstance(extra, dict):
        extra = {}
    extra_keys = tuple(sorted(str(k) for k in extra.keys()))

    # Only trust provenance embedded inside the checkpoint itself, UNLESS history_path
    # explicitly binds to this exact checkpoint's SHA-256. Even when bound, check both
    # sources for leakage and reject any conflicting provenance fields!
    hist_extra: Dict[str, Any] = {}
    if history_path is not None and Path(history_path).is_file():
        try:
            hist_data = json.loads(Path(history_path).read_text(encoding="utf-8"))
            if isinstance(hist_data, dict):
                ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
                hist_ckpt_sha = _extract_provenance_field(hist_data, "checkpoint_sha256")
                if hist_ckpt_sha is not None and str(hist_ckpt_sha).strip() == ckpt_sha:
                    hist_extra = hist_data
        except Exception:
            hist_extra = {}

    conflict_reasons: List[str] = []

    def _resolve_field(key: str) -> Any:
        v_ckpt = _extract_provenance_field(extra, key)
        v_hist = _extract_provenance_field(hist_extra, key) if hist_extra else None
        if v_ckpt is not None and v_hist is not None and v_ckpt != v_hist:
            conflict_reasons.append(f"Conflicting `{key}` between checkpoint and bound history.")
        return v_ckpt if v_ckpt is not None else v_hist

    def _parse_work_set(raw_val: Any) -> Tuple[Set[str], int]:
        out_w: Set[str] = set()
        empties = 0
        if isinstance(raw_val, (list, tuple, set)):
            for w in raw_val:
                wn = str(w).strip().lower()
                if wn:
                    out_w.add(wn)
                else:
                    empties += 1
        return out_w, empties

    rec_sha_raw = _resolve_field("manifest_sha256")
    recorded_manifest_sha256 = str(rec_sha_raw).strip() if rec_sha_raw is not None else None

    ckpt_train_wids, empty_train_c = _parse_work_set(_extract_provenance_field(extra, "train_canonical_work_ids"))
    hist_train_wids, empty_train_h = _parse_work_set(
        _extract_provenance_field(hist_extra, "train_canonical_work_ids") if hist_extra else None
    )
    if ckpt_train_wids and hist_train_wids and ckpt_train_wids != hist_train_wids:
        conflict_reasons.append("Conflicting `train_canonical_work_ids` between checkpoint and bound history.")
    train_wids = ckpt_train_wids | hist_train_wids
    empty_train_entries = empty_train_c + empty_train_h

    ckpt_ext_wids, empty_ext_c = _parse_work_set(_extract_provenance_field(extra, "external_canonical_work_ids"))
    hist_ext_wids, empty_ext_h = _parse_work_set(
        _extract_provenance_field(hist_extra, "external_canonical_work_ids") if hist_extra else None
    )
    if ckpt_ext_wids and hist_ext_wids and ckpt_ext_wids != hist_ext_wids:
        conflict_reasons.append("Conflicting `external_canonical_work_ids` between checkpoint and bound history.")
    ext_wids = ckpt_ext_wids | hist_ext_wids
    empty_ext_entries = empty_ext_c + empty_ext_h

    all_train_wids = train_wids | ext_wids
    ov_heldout = len(all_train_wids & split_works["heldout_eval"])
    ov_dev = len(all_train_wids & split_works["internal_dev"])
    ov_excl = len(all_train_wids & split_works["excluded_overlap"])

    # Also check dev_canonical_work_ids across both checkpoint & bound history
    ckpt_dev_wids, _ = _parse_work_set(_extract_provenance_field(extra, "dev_canonical_work_ids"))
    hist_dev_wids, _ = _parse_work_set(
        _extract_provenance_field(hist_extra, "dev_canonical_work_ids") if hist_extra else None
    )
    if ckpt_dev_wids and hist_dev_wids and ckpt_dev_wids != hist_dev_wids:
        conflict_reasons.append("Conflicting `dev_canonical_work_ids` between checkpoint and bound history.")
    dev_wids = ckpt_dev_wids | hist_dev_wids
    if dev_wids:
        ov_heldout += len(dev_wids & split_works["heldout_eval"])
        ov_excl += len(dev_wids & split_works["excluded_overlap"])

    reasons: List[str] = list(conflict_reasons)
    if ov_heldout > 0 or ov_dev > 0 or ov_excl > 0:
        leak_reasons: List[str] = []
        if ov_heldout > 0:
            leak_reasons.append(f"train/dev canonical_work_id overlap with heldout_eval: {ov_heldout}")
        if ov_dev > 0:
            leak_reasons.append(f"train canonical_work_id overlap with internal_dev: {ov_dev}")
        if ov_excl > 0:
            leak_reasons.append(f"train/dev canonical_work_id overlap with excluded_overlap: {ov_excl}")
        return RendererProvenanceAudit(
            verdict=PROVENANCE_LEAKED,
            checkpoint_path=str(ckpt_p),
            manifest_path=str(man_p),
            manifest_sha256=manifest_sha256,
            checkpoint_extra_keys=extra_keys,
            recorded_manifest_sha256=recorded_manifest_sha256,
            num_train_works=len(all_train_wids),
            overlap_heldout_count=ov_heldout,
            overlap_internal_dev_count=ov_dev,
            overlap_excluded_count=ov_excl,
            reasons=tuple(leak_reasons + conflict_reasons),
        )

    # Verify strict completeness, known-split membership, & cryptographic manifest binding for PROVENANCE_CLEAN
    if not train_wids:
        reasons.append("Missing or empty `train_canonical_work_ids` in checkpoint metadata.")
    if empty_train_entries > 0 or empty_ext_entries > 0:
        reasons.append(
            f"Found {empty_train_entries + empty_ext_entries} blank work entries in recorded work IDs."
        )
    unknown_asap_wids = train_wids - split_works["train"]
    if unknown_asap_wids:
        reasons.append(
            f"Found {len(unknown_asap_wids)} unrecognized `train_canonical_work_ids` absent from manifest `train` split."
        )
    if not recorded_manifest_sha256:
        reasons.append("Missing `manifest_sha256` in checkpoint metadata.")
    elif recorded_manifest_sha256 != manifest_sha256:
        reasons.append(
            f"Checkpoint `manifest_sha256` ({recorded_manifest_sha256[:12]}...) != active manifest ({manifest_sha256[:12]}...)."
        )

    ext_dir = _resolve_field("extra_aligned_dir")
    if ext_dir or ext_wids:
        if ext_dir and not ext_wids:
            reasons.append("External shards used without non-empty `external_canonical_work_ids` inventory.")
        rec_fp = _resolve_field("protected_works_fingerprint")
        if not rec_fp:
            reasons.append("External shards/works used without `protected_works_fingerprint` provenance binding.")
        else:
            from .pdmx_filter import compute_protected_works_fingerprint

            fp_dev_eval = compute_protected_works_fingerprint(man_p, splits=("heldout_eval", "internal_dev"))
            fp_all_prot = compute_protected_works_fingerprint(
                man_p, splits=("heldout_eval", "excluded_overlap", "internal_dev")
            )
            if str(rec_fp).strip() not in (fp_dev_eval, fp_all_prot):
                reasons.append("`protected_works_fingerprint` does not match active split manifest.")

    verdict = PROVENANCE_CLEAN if not reasons else PROVENANCE_UNVERIFIED
    if verdict == PROVENANCE_CLEAN:
        reasons.append(
            f"Verified {len(all_train_wids)} train canonical works disjoint from internal_dev/heldout_eval/excluded_overlap "
            f"with matching manifest sha256 {manifest_sha256[:12]}."
        )

    return RendererProvenanceAudit(
        verdict=verdict,
        checkpoint_path=str(ckpt_p),
        manifest_path=str(man_p),
        manifest_sha256=manifest_sha256,
        checkpoint_extra_keys=extra_keys,
        recorded_manifest_sha256=recorded_manifest_sha256,
        num_train_works=len(all_train_wids),
        overlap_heldout_count=0,
        overlap_internal_dev_count=0,
        overlap_excluded_count=0,
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# Public Configs & Data Containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScorePedal:
    """Sustain pedal interval expressed in score quarter-note coordinates."""

    onset_q: float
    offset_q: float
    value: float = 1.0


@dataclass(frozen=True)
class RubatoTrajectoryConfig:
    """Configuration for deterministic counterfactual expressive timing & sparse-beat synthesis."""

    mode: str = "mixed"  # 'accelerando', 'rubato_arch', 'fermata_recovery', 'sparse_beats', 'composite', 'mixed'
    min_ibi_sec: float = 0.16
    max_ibi_sec: float = 2.40
    fermata_max_ibi_sec: float = 3.20
    max_step_log_ratio: float = 0.45
    excursion_range: Tuple[float, float] = (1.55, 2.85)
    fermata_hold_range: Tuple[float, float] = (1.75, 2.90)
    fermata_recovery_beats: Tuple[int, int] = (2, 5)
    sparse_span_beats: Tuple[int, int] = (2, 6)
    sparse_max_attacks_per_beat: int = 0
    sparse_hold_sustain: bool = True
    smooth_warp: bool = True
    base_ibi_override_sec: Optional[float] = None
    t0_override_sec: Optional[float] = None
    steady_jitter_std: float = 0.0
    expressive_microtiming: bool = True


@dataclass(frozen=True)
class TranscriptionCorruptionConfig:
    """Opt-in config modeling symbolic `v0.4.0` / `v0.5.0` audio transcription errors."""

    miss_rate_range: Tuple[float, float] = (0.015, 0.055)
    low_vel_threshold: int = 52
    low_vel_miss_mult: float = 2.2
    inner_voice_miss_mult: float = 1.8
    correlated_miss_prob: float = 0.40
    correlated_window_sec: float = 0.35
    ghost_rate_range: Tuple[float, float] = (0.005, 0.030)
    ghost_intervals: Tuple[int, ...] = (-12, 12, 19, 24)
    split_rate_range: Tuple[float, float] = (0.006, 0.025)
    split_min_dur_sec: float = 0.24
    micro_split_rate_range: Tuple[float, float] = (0.006, 0.025)
    onset_jitter_std_range: Tuple[float, float] = (0.005, 0.018)
    offset_jitter_std_range: Tuple[float, float] = (0.010, 0.032)
    velocity_jitter_std: float = 8.0
    pedal_edge_jitter_sec: float = 0.035
    pedal_drop_prob: float = 0.06
    pedal_merge_gap_sec: float = 0.025
    chord_cluster_tol_sec: float = 0.045


@dataclass
class CounterfactualPair:
    """Paired `(steady, expressive)` performances synthesized from the same score slice."""

    steady: SynthPerformance
    expressive: SynthPerformance
    regime: str
    beat_qs: np.ndarray
    score_indices_in_window: List[int]
    steady_ibis_sec: np.ndarray
    expressive_ibis_sec: np.ndarray
    ibi_excursion_ratio: float
    fermata_beat_indices: List[int] = field(default_factory=list)
    sparse_beat_indices: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


_VALID_MODES: Tuple[str, ...] = (
    "accelerando",
    "rubato_arch",
    "fermata_recovery",
    "sparse_beats",
    "composite",
    "mixed",
)


# ---------------------------------------------------------------------------
# Pure Beat-Timing Trajectory Primitives
# ---------------------------------------------------------------------------
def integrate_beats_sec(
    beat_qs: np.ndarray,
    ibis: np.ndarray,
    *,
    t0: float = 0.5,
    min_step_sec: float = 0.10,
) -> np.ndarray:
    """Integrate quarter-note beat positions and local IBIs into strictly monotonic `beats_sec`."""
    n = len(beat_qs)
    if n == 0:
        return np.array([float(t0)], dtype=np.float64)
    beats_sec = np.empty(n, dtype=np.float64)
    beats_sec[0] = float(t0)
    if n > 1:
        dqs = np.maximum(1e-4, np.diff(beat_qs))
        ref_dq = max(1e-4, float(np.median(dqs)))
        steps = np.maximum(float(min_step_sec), np.asarray(ibis[: n - 1], dtype=np.float64) * (dqs / ref_dq))
        beats_sec[1:] = float(t0) + np.cumsum(steps)
    return beats_sec


def _smooth_step_limit(log_mod: np.ndarray, max_step: float, n_iters: int = 4) -> np.ndarray:
    """Gently smooth `log_mod` so adjacent beat-to-beat log-IBI jumps never exceed `max_step`."""
    out = np.asarray(log_mod, dtype=np.float64).copy()
    if len(out) < 3 or max_step <= 0.0:
        return out
    for _ in range(n_iters):
        if float(np.max(np.abs(np.diff(out)))) <= max_step:
            break
        nxt = out.copy()
        nxt[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
        out = nxt
    return out


def _enforce_log_step_limit(
    log_ibis: np.ndarray,
    max_step: float,
    lo_log: float,
    hi_log: float,
) -> np.ndarray:
    """Enforce `|log_ibis[k+1] - log_ibis[k]| <= max_step` via forward/backward Lipschitz clamping."""
    out = np.clip(np.asarray(log_ibis, dtype=np.float64), lo_log, hi_log)
    m = len(out)
    if m < 2 or max_step <= 0.0:
        return out
    ms = float(max_step)
    # Forward-backward Lipschitz projection preserves center anchor while guaranteeing step bounds
    for _ in range(2):
        for k in range(1, m):
            out[k] = min(out[k - 1] + ms, max(out[k - 1] - ms, out[k]))
        for k in range(m - 2, -1, -1):
            out[k] = min(out[k + 1] + ms, max(out[k + 1] - ms, out[k]))
    return np.clip(out, lo_log, hi_log)


def _fit_log_curve_into_bounds(
    log_mod: np.ndarray,
    base_ibi: float,
    min_ibi: float,
    max_ibi: float,
    target_ratio: Optional[float] = None,
    max_step_log_ratio: Optional[float] = None,
) -> np.ndarray:
    """Scale (optionally) and shift `log_mod` so `base_ibi * exp(log_mod)` obeys bounds & step limit."""
    m = len(log_mod)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    out = np.asarray(log_mod, dtype=np.float64).copy()
    lo_log = math.log(max(0.05, float(min_ibi)))
    hi_log = math.log(max(min_ibi + 0.05, float(max_ibi)))
    base_log = max(lo_log, min(hi_log, math.log(max(0.05, float(base_ibi)))))

    span_curr = float(np.max(out) - np.min(out))
    if target_ratio is not None and span_curr > 1e-6:
        max_feasible_log_span = max(0.0, hi_log - lo_log - 1e-4)
        if max_step_log_ratio is not None and max_step_log_ratio > 0.0 and m >= 2:
            # Respect maximum excursion achievable without violating per-beat step limit
            max_step_span = (m - 1) * float(max_step_log_ratio) * 0.999
            max_feasible_log_span = min(max_feasible_log_span, max_step_span)
        desired_span = min(math.log(max(1.01, float(target_ratio))), max_feasible_log_span)
        out = (out - float(np.mean(out))) * (desired_span / span_curr)

    cur_min = base_log + float(np.min(out))
    cur_max = base_log + float(np.max(out))
    if cur_min < lo_log:
        out = out + (lo_log - cur_min)
    elif cur_max > hi_log:
        out = out + (hi_log - cur_max)

    fitted = np.clip(base_log + out, lo_log, hi_log)
    if max_step_log_ratio is not None and max_step_log_ratio > 0.0:
        fitted = _enforce_log_step_limit(fitted, max_step_log_ratio, lo_log, hi_log)
    return fitted


def sample_accelerando_rubato_ibis(
    beat_qs: np.ndarray,
    is_db: Sequence[bool],
    base_ibi: float,
    rng: np.random.Generator,
    *,
    mode: str = "accelerando",
    score_notes: Optional[Sequence[ScoreNote]] = None,
    config: RubatoTrajectoryConfig = RubatoTrajectoryConfig(),
) -> Tuple[np.ndarray, str]:
    """Generate smooth within-phrase accelerando or rubato-arch IBIs (`1.5-3.0x` excursion, collision-free)."""
    n = len(beat_qs)
    if n <= 1:
        val = max(config.min_ibi_sec, min(config.max_ibi_sec, float(base_ibi)))
        return np.full(max(1, n), val, dtype=np.float64), mode

    m = n - 1  # number of inter-beat intervals
    lo_r, hi_r = config.excursion_range
    target_r = float(rng.uniform(max(1.05, lo_r), max(lo_r + 0.05, hi_r)))

    if m < 4:
        sign = -1.0 if (mode == "accelerando" or rng.random() < 0.6) else 1.0
        ramp = sign * np.linspace(0.0, math.log(target_r), m, dtype=np.float64)
        log_ibis = _fit_log_curve_into_bounds(
            ramp,
            base_ibi,
            config.min_ibi_sec,
            config.max_ibi_sec,
            target_ratio=target_r,
            max_step_log_ratio=config.max_step_log_ratio,
        )
        ibis = np.empty(n, dtype=np.float64)
        ibis[:m] = np.exp(log_ibis)
        ibis[m:] = ibis[m - 1]
        return ibis, mode

    t = np.linspace(0.0, 1.0, m, dtype=np.float64)
    cad = _detect_phrase_cadence_strength(beat_qs[:n], is_db[:n], score_notes or ())[:m]
    curve = np.zeros(m, dtype=np.float64)

    if mode == "accelerando":
        # Sustained within-phrase accelerando (or bidirectional accel + tail relaxation on long spans)
        win_len = m if m <= 10 else int(rng.integers(max(5, m // 3), max(6, (3 * m) // 4) + 1))
        s0 = 0 if win_len >= m else int(rng.integers(0, m - win_len + 1))
        s1 = s0 + win_len
        u = np.linspace(0.0, 1.0, win_len, dtype=np.float64)
        ramp_seg = -0.5 * (1.0 - np.cos(math.pi * u))
        curve[:s0] = 0.0
        curve[s0:s1] = ramp_seg
        if s1 < m:
            tail_len = m - s1
            if tail_len >= 4 and rng.random() < 0.65:
                # Smooth partial relaxation back toward phrase cadence at phrase end
                v = np.linspace(0.0, 1.0, tail_len, dtype=np.float64)
                curve[s1:] = -1.0 + 0.55 * 0.5 * (1.0 - np.cos(math.pi * v))
            else:
                curve[s1:] = -1.0
        if rng.random() < 0.30:
            # Occasional sustained ritardando variant so both accel & rit directions are covered
            curve = -curve
    else:
        # Smooth multi-phrase rubato arch coupled lightly to score cadences
        n_waves = 1 if m < 16 else int(rng.integers(2, 4))
        for _ in range(n_waves):
            center = float(rng.uniform(0.15, 0.85))
            width = float(rng.uniform(0.16, 0.38))
            amp = float(rng.uniform(0.5, 1.0)) * (1.0 if rng.random() < 0.5 else -1.0)
            curve += amp * np.exp(-0.5 * ((t - center) / width) ** 2)
        if np.any(cad > 0.0):
            curve += 0.22 * cad

    # Add subtle 3-tap smoothed expressive micro-variation
    micro = rng.normal(0.0, 0.012, size=m)
    if m >= 3:
        micro = 0.25 * np.roll(micro, 1) + 0.5 * micro + 0.25 * np.roll(micro, -1)
    curve = curve + micro

    # Bound step change BEFORE and AFTER scaling so final log_ibis strictly obeys max_step_log_ratio
    curve = _smooth_step_limit(curve, config.max_step_log_ratio, n_iters=6)
    log_ibis = _fit_log_curve_into_bounds(
        curve,
        base_ibi,
        config.min_ibi_sec,
        config.max_ibi_sec,
        target_ratio=target_r,
        max_step_log_ratio=config.max_step_log_ratio,
    )
    ibis = np.empty(n, dtype=np.float64)
    ibis[:m] = np.exp(log_ibis)
    ibis[m:] = ibis[m - 1]
    return ibis, mode


def sample_fermata_recovery_ibis(
    beat_qs: np.ndarray,
    is_db: Sequence[bool],
    base_ibi: float,
    rng: np.random.Generator,
    *,
    score_notes: Optional[Sequence[ScoreNote]] = None,
    config: RubatoTrajectoryConfig = RubatoTrajectoryConfig(),
) -> Tuple[np.ndarray, List[int]]:
    """Generate expressive fermata hold(s) with pre-hold broadening and smooth *a tempo* recovery."""
    n = len(beat_qs)
    if n <= 2:
        val = max(config.min_ibi_sec, min(config.fermata_max_ibi_sec, float(base_ibi)))
        return np.full(max(1, n), val, dtype=np.float64), []

    m = n - 1
    cad = _detect_phrase_cadence_strength(beat_qs[:n], is_db[:n], score_notes or ())[:m]

    # Gentle background rubato drift so non-fermata beats remain natural
    t_idx = np.arange(m, dtype=np.float64)
    drift = 0.04 * np.sin(2.0 * math.pi * t_idx / max(8.0, float(rng.uniform(14.0, 32.0))) + float(rng.uniform(0.0, 2.0 * math.pi)))
    lo_rec, hi_rec = config.fermata_recovery_beats
    k_rec_default = max(1, int(rng.integers(lo_rec, max(lo_rec, hi_rec) + 1)))

    # Choose fermata beat index(es) leaving room for recovery
    min_f = 1 if m < 6 else 2
    max_f = max(min_f, m - min(k_rec_default, max(1, m - min_f - 1)) - 1)
    if max_f <= min_f:
        f_candidates = [max(0, m // 2)]
    else:
        cands = np.arange(min_f, max_f + 1, dtype=np.int32)
        weights = 1.0 + 3.0 * cad[cands]
        # Slightly prefer pre-downbeat or cadence beats
        for ci, b_i in enumerate(cands):
            if int(b_i) + 1 < len(is_db) and is_db[int(b_i) + 1]:
                weights[ci] += 1.5
        probs = weights / np.sum(weights)
        n_ferm = 1 if m < 36 else int(rng.integers(1, min(4, max(2, m // 18 + 1))))
        chosen: List[int] = []
        for _ in range(n_ferm):
            avail_mask = np.array([all(abs(int(b) - p) >= 8 for p in chosen) for b in cands], dtype=bool)
            if not np.any(avail_mask):
                break
            sub_cands = cands[avail_mask]
            sub_p = probs[avail_mask]
            sub_p = sub_p / np.sum(sub_p)
            chosen.append(int(rng.choice(sub_cands, p=sub_p)))
        f_candidates = sorted(chosen) if chosen else [int(cands[len(cands) // 2])]

    hold_lo, hold_hi = config.fermata_hold_range
    max_hold_ratio = max(1.5, config.fermata_max_ibi_sec / max(config.min_ibi_sec, base_ibi))
    hold_target = float(rng.uniform(hold_lo, max(hold_lo + 0.05, hold_hi)))
    hold_target = min(hold_target, max_hold_ratio)

    # Cap base_ibi if needed so base_ibi * hold_target fits cleanly below fermata_max_ibi_sec
    eff_base = min(float(base_ibi), config.fermata_max_ibi_sec / max(1.55, hold_target))
    eff_base = max(config.min_ibi_sec, eff_base)

    log_mod = drift.copy()
    for f_idx in f_candidates:
        h = math.log(hold_target)
        # Pre-hold broadening (allargando)
        if f_idx >= 2:
            log_mod[f_idx - 2] = 0.16 * h
        if f_idx >= 1:
            log_mod[f_idx - 1] = 0.44 * h
        # Expressive fermata hold
        log_mod[f_idx] = h
        # Smooth monotonically decaying cosine recovery back toward baseline
        k_rec = min(k_rec_default, max(0, m - 1 - f_idx))
        for k in range(1, k_rec + 1):
            rec_frac = (0.5 * (1.0 + math.cos(math.pi * k / float(k_rec + 1)))) ** 1.35
            log_mod[f_idx + k] = h * rec_frac

    log_ibis = np.clip(
        math.log(eff_base) + log_mod,
        math.log(config.min_ibi_sec),
        math.log(config.fermata_max_ibi_sec),
    )
    ibis = np.empty(n, dtype=np.float64)
    ibis[:m] = np.exp(log_ibis)
    ibis[m:] = ibis[m - 1]
    return ibis, f_candidates


# ---------------------------------------------------------------------------
# Sparse-Attack / Silent-Beat Passage Primitives
# ---------------------------------------------------------------------------
def select_sparse_attack_beat_span(
    beat_qs: np.ndarray,
    note_onset_qs: np.ndarray,
    rng: np.random.Generator,
    *,
    span_range: Tuple[int, int] = (2, 6),
    min_surviving_notes: int = 4,
) -> List[int]:
    """Choose a contiguous beat span `[b0, b1)` for sparse-attack / silent-beat synthesis."""
    n_b = len(beat_qs)
    if n_b < 3:
        return []
    n_notes = len(note_onset_qs)
    if n_notes == 0:
        lo_s = max(1, min(int(span_range[0]), n_b))
        hi_s = max(lo_s, min(int(span_range[1]), n_b))
        L = min(n_b, int(rng.integers(lo_s, hi_s + 1)))
        b0 = int(rng.integers(0, max(1, n_b - L + 1)))
        return list(range(b0, b0 + L))

    note_beat = np.clip(np.searchsorted(beat_qs, note_onset_qs + 1e-4, side="right") - 1, 0, n_b - 1)
    counts = np.bincount(note_beat, minlength=n_b)

    # First check if score already contains >= 2 contiguous silent beats
    existing_zero: List[int] = []
    cur: List[int] = []
    for b in range(n_b):
        if counts[b] == 0:
            cur.append(b)
        else:
            if len(cur) > len(existing_zero):
                existing_zero = cur
            cur = []
    if len(cur) > len(existing_zero):
        existing_zero = cur

    min_keep = min(max(1, min_surviving_notes), max(1, n_notes // 3))
    lo_s = max(1, min(span_range[0], n_b - 1))
    hi_s = max(lo_s, min(span_range[1], n_b - 1))

    # Candidate interior beat spans that currently contain notes AND leave >= min_keep notes outside
    candidates: List[Tuple[int, int]] = []
    for L in range(hi_s, lo_s - 1, -1):
        for b0 in range(1 if n_b > L + 1 else 0, n_b - L + 1):
            b1 = b0 + L
            dropped = int(np.sum(counts[b0:b1]))
            if dropped > 0 and (n_notes - dropped) >= min_keep:
                candidates.append((b0, b1))
        if candidates:
            break

    if candidates:
        b0, b1 = candidates[int(rng.integers(0, len(candidates)))]
        return list(range(b0, b1))
    if len(existing_zero) >= 2:
        return existing_zero
    # Fallback: single interior beat leaving >= 1 note
    for b0 in range(1, n_b):
        if n_notes - int(counts[b0]) >= 1:
            return [b0]
    return []


def _apply_sparse_beat_thinning(
    beat_qs: np.ndarray,
    beats_sec: np.ndarray,
    sparse_beats: Sequence[int],
    t_ons: np.ndarray,
    t_offs: np.ndarray,
    q_ons: np.ndarray,
    pitches: np.ndarray,
    vel_ints: np.ndarray,
    valid_idxs: List[int],
    *,
    finger_lift_flags: Optional[np.ndarray] = None,
    finger_lift_durs: Optional[np.ndarray] = None,
    max_attacks_per_beat: int = 0,
    hold_sustain: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int], Optional[np.ndarray], Optional[np.ndarray]]:
    """Thin note attacks in `sparse_beats` while preserving exact `score_notes` index alignment."""
    m_notes = len(valid_idxs)
    if m_notes == 0 or not sparse_beats:
        return t_ons, t_offs, q_ons, pitches, vel_ints, valid_idxs, finger_lift_flags, finger_lift_durs

    n_b = len(beat_qs)
    sparse_set = {int(b) for b in sparse_beats if 0 <= int(b) < n_b}
    if not sparse_set:
        return t_ons, t_offs, q_ons, pitches, vel_ints, valid_idxs, finger_lift_flags, finger_lift_durs

    note_beat = np.clip(np.searchsorted(beat_qs, q_ons + 1e-4, side="right") - 1, 0, n_b - 1)
    keep_mask = np.ones(m_notes, dtype=bool)

    if max_attacks_per_beat <= 0:
        for k in range(m_notes):
            if int(note_beat[k]) in sparse_set:
                keep_mask[k] = False
    else:
        # Keep up to `max_attacks_per_beat` onset clusters per sparse beat (preferring highest melody pitch)
        for b in sorted(sparse_set):
            in_b = np.where(note_beat == b)[0]
            if len(in_b) == 0:
                continue
            q_buckets = np.rint(q_ons[in_b] * 48.0).astype(np.int64)
            uniq_q = sorted(set(q_buckets.tolist()))
            kept_qs = set(uniq_q[:max_attacks_per_beat])
            # Within each kept onset cluster, keep single top-pitch anchor to stay truly sparse
            for qk in kept_qs:
                grp = in_b[q_buckets == qk]
                top_k = int(grp[int(np.argmax(pitches[grp]))])
                for idx_k in grp:
                    if int(idx_k) != top_k:
                        keep_mask[int(idx_k)] = False
            for pos_i, idx_k in enumerate(in_b):
                if int(q_buckets[pos_i]) not in kept_qs:
                    keep_mask[int(idx_k)] = False

    if not np.any(keep_mask):
        # Never empty the entire performance via sparse thinning
        keep_mask[0] = True

    t_ons_k = t_ons[keep_mask].copy()
    t_offs_k = t_offs[keep_mask].copy()
    q_ons_k = q_ons[keep_mask]
    pitches_k = pitches[keep_mask]
    vel_ints_k = vel_ints[keep_mask]
    valid_idxs_k = [valid_idxs[k] for k in range(m_notes) if keep_mask[k]]
    fl_flags_k = finger_lift_flags[keep_mask] if finger_lift_flags is not None else None
    fl_durs_k = finger_lift_durs[keep_mask] if finger_lift_durs is not None else None
    nb_k = note_beat[keep_mask]

    if hold_sustain and len(t_ons_k) > 0:
        b_lo = min(sparse_set)
        b_hi = max(sparse_set)
        t_hold_end = float(beats_sec[min(b_hi + 1, len(beats_sec) - 1)])
        if b_hi + 1 >= len(beats_sec) and len(beats_sec) >= 2:
            t_hold_end = float(beats_sec[-1] + (beats_sec[-1] - beats_sec[-2]))

        # Extend anchor notes right before or at the start of the sparse span across the silent beats
        anchor_b = max(0, b_lo - 1) if b_lo > 0 else b_lo
        anchor_mask = (nb_k == anchor_b) | (nb_k == b_lo)
        if np.any(anchor_mask):
            t_offs_k = np.where(anchor_mask, np.maximum(t_offs_k, t_hold_end - 0.02), t_offs_k)
            # Exempt ONLY sustained anchor notes from early finger-lift while preserving shared lifts elsewhere
            if fl_flags_k is not None:
                fl_flags_k = np.where(anchor_mask, False, fl_flags_k)
            # Cap at next onset of the same pitch to avoid overlapping same-pitch keys
            order_p = np.lexsort((t_ons_k, pitches_k))
            sp_p = pitches_k[order_p]
            sp_on = t_ons_k[order_p]
            same_next = sp_p[:-1] == sp_p[1:]
            if np.any(same_next):
                cur_i = order_p[:-1][same_next]
                cap_v = np.maximum(t_ons_k[cur_i] + 0.03, sp_on[1:][same_next] - 0.01)
                t_offs_k[cur_i] = np.minimum(t_offs_k[cur_i], cap_v)

    return t_ons_k, t_offs_k, q_ons_k, pitches_k, vel_ints_k, valid_idxs_k, fl_flags_k, fl_durs_k


# ---------------------------------------------------------------------------
# Shared Pedal Mapping & Score-Space Window Slicing Helpers
# ---------------------------------------------------------------------------
def _pedals_sec_to_score_pedals(
    pedals: Sequence[PedalInterval],
    beat_qs: np.ndarray,
    ref_beats_sec: np.ndarray,
) -> List[ScorePedal]:
    """Invert `(PedalInterval, ref_beats_sec)` into score quarter-note `ScorePedal` intervals."""
    if not pedals or len(beat_qs) < 2 or len(ref_beats_sec) < 2:
        return []
    n_b = min(len(beat_qs), len(ref_beats_sec))
    b_s = np.asarray(ref_beats_sec[:n_b], dtype=np.float64)
    b_q = np.asarray(beat_qs[:n_b], dtype=np.float64)

    ts_in = np.array([float(p.onset_sec) for p in pedals] + [float(p.offset_sec) for p in pedals], dtype=np.float64)
    qs_out = np.interp(ts_in, b_s, b_q)
    lo_m = ts_in < b_s[0]
    if np.any(lo_m):
        sl_lo = (b_q[1] - b_q[0]) / max(1e-4, b_s[1] - b_s[0])
        qs_out[lo_m] = b_q[0] + (ts_in[lo_m] - b_s[0]) * sl_lo
    hi_m = ts_in > b_s[-1]
    if np.any(hi_m):
        sl_hi = (b_q[-1] - b_q[-2]) / max(1e-4, b_s[-1] - b_s[-2])
        qs_out[hi_m] = b_q[-1] + (ts_in[hi_m] - b_s[-1]) * sl_hi

    n_p = len(pedals)
    out: List[ScorePedal] = []
    for k, p in enumerate(pedals):
        q0 = float(qs_out[k])
        q1 = float(qs_out[k + n_p])
        if q1 > q0 + 1e-3:
            out.append(ScorePedal(q0, q1, float(p.value)))
    return out


def _score_pedals_to_sec(
    score_pedals: Sequence[ScorePedal],
    beat_qs: np.ndarray,
    target_beats_sec: np.ndarray,
    *,
    smooth: bool = False,
) -> List[PedalInterval]:
    """Warp `ScorePedal` intervals into strictly non-overlapping `PedalInterval`s in seconds."""
    if not score_pedals or len(beat_qs) < 2 or len(target_beats_sec) < 2:
        return []
    q_arr = np.array(
        [sp.onset_q for sp in score_pedals] + [sp.offset_q for sp in score_pedals],
        dtype=np.float64,
    )
    t_arr = _warp_q_array_to_sec(q_arr, beat_qs, target_beats_sec, smooth=smooth)
    n_p = len(score_pedals)
    out: List[PedalInterval] = []
    for k, sp in enumerate(score_pedals):
        t0 = max(0.0, float(t_arr[k]))
        t1 = float(t_arr[k + n_p])
        if out:
            t0 = max(out[-1].offset_sec + 0.010, t0)
        if t1 > t0 + 0.06:
            out.append(PedalInterval(t0, t1, float(sp.value)))
    return out


def _clean_pedal_intervals(pedals: Sequence[PedalInterval]) -> List[PedalInterval]:
    """Normalize explicit `PedalInterval`s to strictly sorted, non-overlapping positive spans."""
    if not pedals:
        return []
    out: List[PedalInterval] = []
    for p in sorted(pedals, key=lambda x: (x.onset_sec, x.offset_sec)):
        t0 = max(0.0, float(p.onset_sec))
        t1 = float(p.offset_sec)
        if out:
            t0 = max(out[-1].offset_sec + 0.010, t0)
        if t1 > t0 + 0.04:
            out.append(PedalInterval(t0, t1, float(p.value)))
    return out


def _slice_beats_range(
    beat_qs: np.ndarray,
    is_db: List[bool],
    ts_changes: List[Tuple[int, TimeSignature, int]],
    b_lo: int,
    b_hi: int,
) -> Tuple[np.ndarray, List[bool], List[Tuple[int, TimeSignature, int]]]:
    """Slice beat grid `(beat_qs, is_db, ts_changes)` to `[b_lo, b_hi)` preserving active TS."""
    active_ts = ts_changes[0] if ts_changes else (0, TimeSignature(4, 4), 4)
    for ts_e in ts_changes:
        if ts_e[0] <= b_lo:
            active_ts = ts_e
        else:
            break
    new_ts = [(0, active_ts[1], active_ts[2])]
    for bi, ts_o, bpb in ts_changes:
        if b_lo < bi < b_hi:
            new_ts.append((bi - b_lo, ts_o, bpb))
    return beat_qs[b_lo:b_hi], is_db[b_lo:b_hi], new_ts


def _slice_score_window(
    beat_qs: np.ndarray,
    is_db: List[bool],
    ts_changes: List[Tuple[int, TimeSignature, int]],
    score_notes: Sequence[ScoreNote],
    valid_idxs: List[int],
    rng: np.random.Generator,
    *,
    base_ibi: float,
    target_window_sec: Optional[float],
    target_window_notes: Optional[int],
    max_beats: Optional[int],
) -> Tuple[np.ndarray, List[bool], List[Tuple[int, TimeSignature, int]], List[int]]:
    """Slice ONE shared contiguous score window `(beat_qs, is_db, ts_changes, valid_idxs)`."""
    n_b = len(beat_qs)
    target_n_beats: Optional[int] = None
    if max_beats is not None and int(max_beats) >= 2 and n_b > int(max_beats):
        target_n_beats = int(max_beats)
    if target_window_sec is not None and n_b >= 2:
        min_sec_beats = 2 if (max_beats is not None and int(max_beats) < 4) else 4
        est_beats = max(min_sec_beats, int(round((float(target_window_sec) + 2.0) / max(0.16, base_ibi))))
        if n_b > est_beats:
            target_n_beats = min(target_n_beats, est_beats) if target_n_beats is not None else est_beats

    if target_n_beats is not None and 2 <= target_n_beats < n_b:
        full_beat_qs = beat_qs
        b_lo = int(rng.integers(0, n_b - target_n_beats + 1))
        b_hi = b_lo + target_n_beats
        beat_qs, is_db, ts_changes = _slice_beats_range(beat_qs, is_db, ts_changes, b_lo, b_hi)
        q_lo = float(beat_qs[0]) - 0.05
        if b_hi < n_b:
            # Exclude notes starting at or past the upper boundary beat b_hi
            q_hi = float(full_beat_qs[b_hi]) - 1e-4
        else:
            q_hi = 1e18
        valid_idxs = [i for i in valid_idxs if q_lo <= score_notes[i].onset_q <= q_hi]

    if target_window_notes is not None and len(valid_idxs) > target_window_notes + 64:
        span_n = target_window_notes + 48
        s_off = int(rng.integers(0, len(valid_idxs) - span_n + 1))
        valid_idxs = valid_idxs[s_off : s_off + span_n]
        # Slice beat grid, downbeats, & time signatures to cover the retained note window tightly
        if valid_idxs and len(beat_qs) > 2:
            q_first = min(score_notes[i].onset_q for i in valid_idxs)
            q_last = max(score_notes[i].onset_q for i in valid_idxs)
            b_lo_n = min(len(beat_qs) - 2, max(0, int(np.searchsorted(beat_qs, q_first + 1e-4, side="right")) - 1))
            b_hi_n = min(len(beat_qs), max(b_lo_n + 2, int(np.searchsorted(beat_qs, q_last + 1e-4, side="right")) + 1))
            if b_hi_n - b_lo_n < len(beat_qs):
                beat_qs, is_db, ts_changes = _slice_beats_range(beat_qs, is_db, ts_changes, b_lo_n, b_hi_n)

    return beat_qs, is_db, ts_changes, valid_idxs


# ---------------------------------------------------------------------------
# Shared Performance Render Helper
# ---------------------------------------------------------------------------
def _apply_acoustic_pedal_semantics(
    t_ons: np.ndarray,
    t_offs: np.ndarray,
    pitches: np.ndarray,
    pedals: Sequence[PedalInterval],
    simulate_v040_acoustics: bool,
    *,
    finger_lift_flags: Optional[np.ndarray] = None,
    finger_lift_durs: Optional[np.ndarray] = None,
    allow_finger_lift: bool = True,
) -> np.ndarray:
    """Apply either v0.4.0 acoustic sustain extension or shared v0.5.0 early finger-lift."""
    out_offs = t_offs.copy()
    m_notes = len(t_ons)
    if m_notes == 0 or not pedals:
        return out_offs

    ped_on = np.array([p.onset_sec for p in pedals], dtype=np.float64)
    ped_off = np.array([p.offset_sec for p in pedals], dtype=np.float64)

    if simulate_v040_acoustics:
        p_idx = np.searchsorted(ped_on, out_offs + 0.02, side="right") - 1
        in_p = (p_idx >= 0) & (out_offs <= ped_off[np.maximum(0, p_idx)])
        out_offs = np.where(in_p, np.maximum(out_offs, ped_off[np.maximum(0, p_idx)]), out_offs)

        order_p = np.lexsort((t_ons, pitches))
        sp_pitches = pitches[order_p]
        sp_ons = t_ons[order_p]
        same_next = sp_pitches[:-1] == sp_pitches[1:]
        if np.any(same_next):
            cur_i = order_p[:-1][same_next]
            cap_v = np.maximum(t_ons[cur_i] + 0.03, sp_ons[1:][same_next] - 0.01)
            out_offs[cur_i] = np.minimum(out_offs[cur_i], cap_v)
    elif allow_finger_lift and finger_lift_flags is not None and finger_lift_durs is not None:
        p_idx = np.searchsorted(ped_on, t_ons + 0.04, side="right") - 1
        in_p = (p_idx >= 0) & (t_ons <= ped_off[np.maximum(0, p_idx)])
        lift_mask = in_p & finger_lift_flags
        if np.any(lift_mask):
            out_offs = np.where(lift_mask, np.minimum(out_offs, t_ons + finger_lift_durs), out_offs)
    return out_offs


def _render_view_from_beats(
    *,
    score_notes: Sequence[ScoreNote],
    valid_idxs: List[int],
    beat_qs: np.ndarray,
    beats_sec: np.ndarray,
    is_db: Sequence[bool],
    ts_changes: Sequence[Tuple[int, TimeSignature, int]],
    vel_ints: np.ndarray,
    artic_mult: np.ndarray,
    min_note_dur: float,
    micro_sec: np.ndarray,
    smooth_warp: bool,
    pedals_in: Optional[Sequence[Union[PedalInterval, ScorePedal]]],
    pedals_ref_beats_sec: Optional[Sequence[float]],
    synth_score_pedals: Optional[Sequence[ScorePedal]],
    simulate_v040_acoustics: bool,
    finger_lift_flags: Optional[np.ndarray],
    finger_lift_durs: Optional[np.ndarray],
    sparse_beats: Sequence[int],
    sparse_max_attacks_per_beat: int,
    sparse_hold_sustain: bool,
) -> SynthPerformance:
    """Render one `SynthPerformance` view on `beats_sec` preserving exact score indices."""
    downbeats_sec = [float(beats_sec[i]) for i, d in enumerate(is_db) if d]
    beat_types = ["db" if d else "b" for d in is_db]
    time_sigs = [(float(beats_sec[bi]), ts, bpb) for bi, ts, bpb in ts_changes if bi < len(beats_sec)]
    offset_sem = 1.0 if simulate_v040_acoustics else 0.0

    m_notes = len(valid_idxs)
    if m_notes == 0:
        return SynthPerformance([], [], [float(x) for x in beats_sec], downbeats_sec, beat_types, time_sigs, offset_sem, [])

    q_ons = np.array([score_notes[i].onset_q for i in valid_idxs], dtype=np.float64)
    q_durs = np.array([max(0.0625, score_notes[i].dur_q) for i in valid_idxs], dtype=np.float64)
    pitches = np.array([score_notes[i].pitch for i in valid_idxs], dtype=np.int32)

    t_ons_nom = _warp_q_array_to_sec(q_ons, beat_qs, beats_sec, smooth=smooth_warp)
    t_offs_written = _warp_q_array_to_sec(q_ons + q_durs, beat_qs, beats_sec, smooth=smooth_warp)

    t_ons = np.maximum(0.0, t_ons_nom + micro_sec)
    raw_durs = np.maximum(min_note_dur, (t_offs_written - t_ons_nom) * artic_mult)
    t_offs = t_ons + raw_durs

    # Apply sparse-attack / silent-beat thinning if requested on this view
    if sparse_beats:
        t_ons, t_offs, q_ons, pitches, vel_ints, valid_idxs, fl_flags, fl_durs = _apply_sparse_beat_thinning(
            beat_qs,
            beats_sec,
            sparse_beats,
            t_ons,
            t_offs,
            q_ons,
            pitches,
            vel_ints,
            valid_idxs,
            finger_lift_flags=finger_lift_flags,
            finger_lift_durs=finger_lift_durs,
            max_attacks_per_beat=sparse_max_attacks_per_beat,
            hold_sustain=sparse_hold_sustain,
        )
    else:
        fl_flags = finger_lift_flags
        fl_durs = finger_lift_durs

    # Resolve pedals consistently onto this view's timeline
    if pedals_in is not None:
        if len(pedals_in) == 0:
            pedals: List[PedalInterval] = []
        elif isinstance(pedals_in[0], ScorePedal):
            pedals = _score_pedals_to_sec(pedals_in, beat_qs, beats_sec, smooth=smooth_warp)  # type: ignore[arg-type]
        elif pedals_ref_beats_sec is not None:
            sc_peds = _pedals_sec_to_score_pedals(pedals_in, beat_qs, np.asarray(pedals_ref_beats_sec, dtype=np.float64))  # type: ignore[arg-type]
            pedals = _score_pedals_to_sec(sc_peds, beat_qs, beats_sec, smooth=smooth_warp)
        else:
            pedals = _clean_pedal_intervals(pedals_in)  # type: ignore[arg-type]
    elif synth_score_pedals is not None:
        pedals = _score_pedals_to_sec(synth_score_pedals, beat_qs, beats_sec, smooth=smooth_warp)
    else:
        pedals = []

    t_offs = _apply_acoustic_pedal_semantics(
        t_ons,
        t_offs,
        pitches,
        pedals,
        simulate_v040_acoustics,
        finger_lift_flags=fl_flags,
        finger_lift_durs=fl_durs,
        allow_finger_lift=True,
    )

    ord_idx = np.lexsort((pitches, t_ons))
    perf_notes = [
        NoteEvent(float(t_ons[k]), float(t_offs[k]), int(pitches[k]), int(vel_ints[k]), f"s{valid_idxs[k]}")
        for k in ord_idx
    ]
    perf_to_score: List[Optional[int]] = [valid_idxs[k] for k in ord_idx]

    return SynthPerformance(
        notes=perf_notes,
        pedals=pedals,
        beats_sec=[float(x) for x in beats_sec],
        downbeats_sec=downbeats_sec,
        beat_types=beat_types,
        time_signatures=time_sigs,
        offset_semantics=offset_sem,
        perf_to_score_idx=perf_to_score,
    )


def _sample_shared_microtiming(
    q_ons: np.ndarray,
    pitches: np.ndarray,
    staffs: np.ndarray,
    t_ons_nom: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample realistic pianistic microtiming (melody lead / hand asynchrony / chord roll)."""
    m_notes = len(q_ons)
    if m_notes == 0:
        return np.zeros(0, dtype=np.float64)
    micro = rng.normal(0.0, 0.007, size=m_notes)
    has_both_staffs = bool(np.any(staffs == 1) and np.any(staffs != 1))
    is_rh = (staffs == 1) if has_both_staffs else (pitches >= 60)
    async_r = float(rng.random())
    if async_r < 0.45:
        mel_lead_base = float(rng.uniform(0.008, 0.028))
        phrase_mod = 0.75 + 0.50 * np.sin(2.0 * math.pi * (t_ons_nom / max(4.0, float(rng.uniform(6.0, 16.0)))))
        q_key = np.rint(q_ons * 48.0).astype(np.int64)
        max_p_by_q: Dict[int, int] = {}
        for qk, pt in zip(q_key.tolist(), pitches.tolist()):
            if pt > max_p_by_q.get(qk, -1):
                max_p_by_q[qk] = pt
        is_top_mel = np.array(
            [bool(is_rh[k]) and (int(pitches[k]) >= max_p_by_q[int(q_key[k])] - 1) for k in range(m_notes)],
            dtype=bool,
        )
        lead_sign = -1.0 if rng.random() < 0.80 else 1.0
        micro += np.where(is_top_mel, lead_sign * mel_lead_base * phrase_mod, 0.0)
        micro += np.where(is_rh & (~is_top_mel), 0.35 * lead_sign * mel_lead_base * phrase_mod, 0.0)
    elif async_r < 0.70:
        hand_bias = float(rng.uniform(0.014, 0.030)) * (1.0 if rng.random() < 0.5 else -1.0)
        micro += np.where(is_rh, 0.5 * hand_bias, -0.5 * hand_bias) + rng.normal(0.0, 0.005, size=m_notes) * np.where(is_rh, 1.0, -1.0)
    if rng.random() < 0.25:
        micro += 0.0012 * (pitches - 60)
    return micro


# ---------------------------------------------------------------------------
# Transcription-Like Symbolic Corruption Arm
# ---------------------------------------------------------------------------
def corrupt_performance(
    perf: SynthPerformance,
    rng: np.random.Generator,
    *,
    config: TranscriptionCorruptionConfig = TranscriptionCorruptionConfig(),
    score_notes: Optional[Sequence[ScoreNote]] = None,
) -> SynthPerformance:
    """Deterministically apply `v0.4.0`/`v0.5.0`-like transcription corruptions while keeping `perf_to_score_idx` valid.

    Models:
      - Correlated missed low-velocity & inner-voice notes
      - Octave / harmonic false positives (`perf_to_score_idx = None`)
      - Sustained splits & micro-split repeated/arpeggiated notes (`perf_to_score_idx = None` on fragments)
      - Onset/offset/velocity jitter & sustain-pedal edge shifts/merges
    """
    notes = list(perf.notes)
    p2s = list(perf.perf_to_score_idx)
    if len(p2s) != len(notes):
        raise ValueError(f"perf.perf_to_score_idx length ({len(p2s)}) != perf.notes length ({len(notes)})")

    if notes:
        n_orig = len(notes)
        miss_rate = float(rng.uniform(*config.miss_rate_range))
        ghost_rate = float(rng.uniform(*config.ghost_rate_range))
        split_rate = float(rng.uniform(*config.split_rate_range))
        micro_split_rate = float(rng.uniform(*config.micro_split_rate_range))
        onset_jit = float(rng.uniform(*config.onset_jitter_std_range))
        offset_jit = float(rng.uniform(*config.offset_jitter_std_range))

        # Precompute chord cluster membership, inner-voice status & repeated/arpeggiated indicators
        on_arr = np.array([nt.onset_sec for nt in notes], dtype=np.float64)
        p_arr = np.array([nt.pitch for nt in notes], dtype=np.int32)
        order_on = np.argsort(on_arr, kind="mergesort")
        cluster_id = np.zeros(n_orig, dtype=np.int32)
        is_inner = np.zeros(n_orig, dtype=bool)
        is_arp_or_rep = np.zeros(n_orig, dtype=bool)

        cid = 0
        pos = 0
        while pos < n_orig:
            c_start = pos
            t0_c = on_arr[order_on[c_start]]
            while pos + 1 < n_orig and (on_arr[order_on[pos + 1]] - t0_c) <= config.chord_cluster_tol_sec:
                pos += 1
            grp = order_on[c_start : pos + 1]
            cluster_id[grp] = cid
            if len(grp) >= 3:
                p_lo = int(np.min(p_arr[grp]))
                p_hi = int(np.max(p_arr[grp]))
                for idx in grp:
                    if p_lo < int(p_arr[idx]) < p_hi:
                        is_inner[idx] = True
                # Detect closely staggered arpeggiated cluster
                if (float(np.max(on_arr[grp])) - float(np.min(on_arr[grp]))) > 0.008:
                    is_arp_or_rep[grp] = True
            cid += 1
            pos += 1

        # Next same-pitch onset map for non-overlapping micro-split bounces & repeated-note detection
        next_same_pitch_on = np.full(n_orig, 1e18, dtype=np.float64)
        by_pitch: Dict[int, List[int]] = {}
        for idx in order_on:
            by_pitch.setdefault(int(p_arr[idx]), []).append(int(idx))
        for p_idxs in by_pitch.values():
            for j in range(len(p_idxs) - 1):
                cur_i, nxt_i = p_idxs[j], p_idxs[j + 1]
                next_same_pitch_on[cur_i] = float(on_arr[nxt_i])
                if (on_arr[nxt_i] - on_arr[cur_i]) <= 0.40:
                    is_arp_or_rep[cur_i] = True
                    is_arp_or_rep[nxt_i] = True

        noisy_notes: List[NoteEvent] = []
        noisy_map: List[Optional[int]] = []
        last_miss_t = -1e9
        last_miss_cid = -1

        for i, (nt, sidx) in enumerate(zip(notes, p2s)):
            # Verify source pitch if score_notes supplied
            if score_notes is not None and sidx is not None:
                if not (0 <= sidx < len(score_notes)):
                    raise IndexError(f"Invalid perf_to_score_idx={sidx} for len(score_notes)={len(score_notes)}")

            is_low_v = nt.velocity < config.low_vel_threshold
            p_miss = miss_rate
            if is_low_v:
                p_miss *= config.low_vel_miss_mult
            if is_inner[i]:
                p_miss *= config.inner_voice_miss_mult

            # Correlated dropout boost when an adjacent soft/inner note was recently dropped
            in_corr_win = (cluster_id[i] == last_miss_cid) or ((nt.onset_sec - last_miss_t) <= config.correlated_window_sec)
            if in_corr_win and (is_low_v or is_inner[i]):
                p_miss = max(p_miss, config.correlated_miss_prob)
            elif in_corr_win:
                p_miss = min(0.95, p_miss * 1.5)

            p_miss = min(0.95, max(0.0, p_miss))
            if rng.random() < p_miss:
                last_miss_t = nt.onset_sec
                last_miss_cid = int(cluster_id[i])
                continue

            jit_on = nt.onset_sec + float(rng.normal(0.0, onset_jit))
            on = max(0.0, jit_on) if nt.onset_sec >= 0.0 else jit_on
            off = max(on + 0.025, nt.offset_sec + float(rng.normal(0.0, offset_jit)))
            if off <= 0.0:
                continue
            vel = max(1, min(127, int(round(nt.velocity + rng.normal(0.0, config.velocity_jitter_std)))))

            # Check sustained split OR micro-split on repeated/arpeggiated notes
            dur = off - on
            did_split = False
            if on >= 0.0 and dur >= config.split_min_dur_sec and rng.random() < split_rate:
                mid = on + dur * float(rng.uniform(0.35, 0.65))
                gap = float(rng.uniform(0.008, 0.022))
                if mid - gap >= on + 0.025 and off >= mid + 0.025:
                    noisy_notes.append(NoteEvent(on, mid - gap, nt.pitch, vel, nt.note_id))
                    noisy_map.append(sidx)
                    noisy_notes.append(NoteEvent(mid, off, nt.pitch, max(8, vel - 16), f"{nt.note_id}_sp"))
                    noisy_map.append(None)
                    did_split = True

            if (not did_split) and on >= 0.0 and is_arp_or_rep[i] and rng.random() < micro_split_rate:
                if dur >= 0.085:
                    d1 = float(rng.uniform(0.030, min(0.055, dur - 0.040)))
                    gap = float(rng.uniform(0.006, 0.014))
                    frag_on = on + d1 + gap
                    if off - frag_on >= 0.025:
                        noisy_notes.append(NoteEvent(on, on + d1, nt.pitch, vel, nt.note_id))
                        noisy_map.append(sidx)
                        noisy_notes.append(NoteEvent(frag_on, off, nt.pitch, max(8, vel - 18), f"{nt.note_id}_ms"))
                        noisy_map.append(None)
                        did_split = True
                else:
                    # Short repeated/arpeggiated note: emit primary event + brief post-release re-onset flicker
                    bounce_on = off + float(rng.uniform(0.008, 0.018))
                    bounce_dur = float(rng.uniform(0.028, 0.050))
                    if bounce_on + bounce_dur < float(next_same_pitch_on[i]) - 0.025:
                        noisy_notes.append(NoteEvent(on, off, nt.pitch, vel, nt.note_id))
                        noisy_map.append(sidx)
                        noisy_notes.append(
                            NoteEvent(bounce_on, bounce_on + bounce_dur, nt.pitch, max(8, vel - 20), f"{nt.note_id}_ms")
                        )
                        noisy_map.append(None)
                        did_split = True

            if not did_split:
                noisy_notes.append(NoteEvent(on, off, nt.pitch, vel, nt.note_id))
                noisy_map.append(sidx)

            # Harmonic / octave false positive (perf_to_score_idx = None)
            if on >= 0.0 and config.ghost_intervals and rng.random() < ghost_rate:
                delta = int(config.ghost_intervals[int(rng.integers(0, len(config.ghost_intervals)))])
                gp = nt.pitch + delta
                if 21 <= gp <= 108:
                    g_on = max(0.0, on + float(rng.uniform(-0.022, 0.032)))
                    g_dur = float(rng.uniform(0.06, 0.28))
                    g_vel = max(8, min(vel - 14, int(round(vel * float(rng.uniform(0.45, 0.78))))))
                    noisy_notes.append(NoteEvent(g_on, g_on + g_dur, gp, g_vel, f"fp_{nt.note_id}_{i}"))
                    noisy_map.append(None)

        comb = sorted(zip(noisy_notes, noisy_map), key=lambda pair: (pair[0].onset_sec, pair[0].pitch, pair[0].note_id))
        out_notes = [c[0] for c in comb]
        out_map = [c[1] for c in comb]
    else:
        out_notes = []
        out_map = []

    # Perturb sustain-pedal edges, drop occasional intervals, or merge close pedal resets
    out_pedals: List[PedalInterval] = []
    if perf.pedals:
        shifted: List[PedalInterval] = []
        for p in perf.pedals:
            if rng.random() < config.pedal_drop_prob:
                continue
            s_new = max(0.0, p.onset_sec + float(rng.normal(0.0, config.pedal_edge_jitter_sec)))
            e_new = max(s_new + 0.045, p.offset_sec + float(rng.normal(0.0, config.pedal_edge_jitter_sec)))
            shifted.append(PedalInterval(s_new, e_new, p.value))
        shifted.sort(key=lambda x: (x.onset_sec, x.offset_sec))
        for p in shifted:
            if out_pedals and (p.onset_sec - out_pedals[-1].offset_sec) <= config.pedal_merge_gap_sec:
                prev = out_pedals[-1]
                if p.onset_sec <= prev.offset_sec + 0.005 or rng.random() < 0.50:
                    out_pedals[-1] = PedalInterval(prev.onset_sec, max(prev.offset_sec, p.offset_sec), max(prev.value, p.value))
                    continue
            s_adj = max(out_pedals[-1].offset_sec + 0.005, p.onset_sec) if out_pedals else p.onset_sec
            if p.offset_sec > s_adj + 0.04:
                out_pedals.append(PedalInterval(s_adj, p.offset_sec, p.value))

    return SynthPerformance(
        notes=out_notes,
        pedals=out_pedals,
        beats_sec=list(perf.beats_sec),
        downbeats_sec=list(perf.downbeats_sec),
        beat_types=list(perf.beat_types),
        time_signatures=list(perf.time_signatures),
        offset_semantics=perf.offset_semantics,
        perf_to_score_idx=out_map,
    )


# ---------------------------------------------------------------------------
# Public Counterfactual Synthesis APIs
# ---------------------------------------------------------------------------
def _resolve_aug_mode(mode: str, rng: np.random.Generator) -> str:
    m = mode.strip().lower()
    if m not in _VALID_MODES:
        raise ValueError(f"Unsupported RubatoTrajectoryConfig.mode={mode!r}; expected one of {_VALID_MODES}")
    if m == "mixed":
        choices = ("accelerando", "rubato_arch", "fermata_recovery", "sparse_beats", "composite")
        return choices[int(rng.integers(0, len(choices)))]
    return m


def _sample_expressive_ibis_for_mode(
    eff_mode: str,
    beat_qs: np.ndarray,
    is_db: Sequence[bool],
    base_ibi: float,
    rng: np.random.Generator,
    *,
    score_notes: Sequence[ScoreNote],
    config: RubatoTrajectoryConfig,
) -> Tuple[np.ndarray, List[int], List[int]]:
    """Build `(expressive_ibis, fermata_beats, sparse_beats)` for the resolved trajectory mode."""
    fermata_beats: List[int] = []
    sparse_beats: List[int] = []

    if eff_mode == "accelerando":
        ibis, _ = sample_accelerando_rubato_ibis(
            beat_qs, is_db, base_ibi, rng, mode="accelerando", score_notes=score_notes, config=config
        )
    elif eff_mode == "rubato_arch":
        ibis, _ = sample_accelerando_rubato_ibis(
            beat_qs, is_db, base_ibi, rng, mode="rubato_arch", score_notes=score_notes, config=config
        )
    elif eff_mode == "fermata_recovery":
        ibis, fermata_beats = sample_fermata_recovery_ibis(
            beat_qs, is_db, base_ibi, rng, score_notes=score_notes, config=config
        )
    elif eff_mode == "sparse_beats":
        sub = "accelerando" if rng.random() < 0.5 else "rubato_arch"
        ibis, _ = sample_accelerando_rubato_ibis(
            beat_qs, is_db, base_ibi, rng, mode=sub, score_notes=score_notes, config=config
        )
        q_ons_all = np.array([sn.onset_q for sn in score_notes if 21 <= sn.pitch <= 108], dtype=np.float64)
        sparse_beats = select_sparse_attack_beat_span(
            beat_qs, q_ons_all, rng, span_range=config.sparse_span_beats
        )
    else:  # "composite"
        sub = "accelerando" if rng.random() < 0.5 else "rubato_arch"
        ibis_base, _ = sample_accelerando_rubato_ibis(
            beat_qs, is_db, base_ibi, rng, mode=sub, score_notes=score_notes, config=config
        )
        if len(beat_qs) >= 10:
            med_b = float(np.median(ibis_base[: len(beat_qs) - 1]))
            ibis_ferm, fermata_beats = sample_fermata_recovery_ibis(
                beat_qs, is_db, med_b, rng, score_notes=score_notes, config=config
            )
            # Compose phrase excursion with localized fermata hold & recovery multiplier
            ferm_base = max(1e-4, float(np.median(ibis_ferm[: len(beat_qs) - 1])))
            ibis = np.clip(
                ibis_base * (ibis_ferm / ferm_base),
                config.min_ibi_sec,
                config.fermata_max_ibi_sec,
            )
        else:
            ibis = ibis_base
        if len(beat_qs) >= 8 and rng.random() < 0.5:
            q_ons_all = np.array([sn.onset_q for sn in score_notes if 21 <= sn.pitch <= 108], dtype=np.float64)
            sparse_beats = select_sparse_attack_beat_span(
                beat_qs, q_ons_all, rng, span_range=config.sparse_span_beats
            )
    return ibis, fermata_beats, sparse_beats


def synthesize_counterfactual_pair(
    bars: Sequence[ScoreBar],
    score_notes: Sequence[ScoreNote],
    rng: np.random.Generator,
    *,
    pedals: Optional[Sequence[Union[PedalInterval, ScorePedal]]] = None,
    pedals_ref_beats_sec: Optional[Sequence[float]] = None,
    rubato_aug_config: Optional[RubatoTrajectoryConfig] = None,
    corruption_config: Optional[TranscriptionCorruptionConfig] = None,
    corrupt_steady: bool = False,
    corrupt_expressive: bool = False,
    simulate_v040_acoustics: Optional[bool] = None,
    target_window_sec: Optional[float] = None,
    target_window_notes: Optional[int] = None,
    max_beats: Optional[int] = None,
) -> CounterfactualPair:
    """Synthesize a counterfactual `(steady, expressive)` pair from the exact same score slice.

    Both views share the exact same score window, base tempo, dynamics, articulation, and
    harmonic sustain-pedal plan, differing cleanly in beat-timing trajectory (plus optional
    sparse-attack thinning and symbolic transcription corruption).
    """
    cfg = rubato_aug_config or RubatoTrajectoryConfig()
    eff_mode = _resolve_aug_mode(cfg.mode, rng)

    beat_qs, is_db, ts_changes = _build_score_beat_grid(bars)
    primary_ts = ts_changes[0][1] if ts_changes else TimeSignature(4, 4)
    if score_notes and len(beat_qs) >= 1:
        uniq_q = len({round(sn.onset_q * 24.0) for sn in score_notes})
        onsets_per_beat: Optional[float] = float(uniq_q) / float(len(beat_qs))
    else:
        onsets_per_beat = None

    base_ibi = (
        max(cfg.min_ibi_sec, min(cfg.max_ibi_sec, float(cfg.base_ibi_override_sec)))
        if cfg.base_ibi_override_sec is not None
        else sample_ts_conditioned_base_ibi(primary_ts, onsets_per_beat, rng)
    )

    # Pre-convert PedalInterval + reference beats to score-coordinate ScorePedals BEFORE window slicing
    resolved_pedals_in: Optional[Sequence[Union[PedalInterval, ScorePedal]]] = pedals
    resolved_pedals_ref = pedals_ref_beats_sec
    if pedals is not None and len(pedals) > 0 and not isinstance(pedals[0], ScorePedal) and pedals_ref_beats_sec is not None:
        resolved_pedals_in = _pedals_sec_to_score_pedals(
            pedals,  # type: ignore[arg-type]
            beat_qs,
            np.asarray(pedals_ref_beats_sec, dtype=np.float64),
        )
        resolved_pedals_ref = None

    valid_idxs = [i for i, sn in enumerate(score_notes) if 21 <= sn.pitch <= 108]
    beat_qs, is_db, ts_changes, valid_idxs = _slice_score_window(
        beat_qs,
        is_db,
        ts_changes,
        score_notes,
        valid_idxs,
        rng,
        base_ibi=base_ibi,
        target_window_sec=target_window_sec,
        target_window_notes=target_window_notes,
        max_beats=max_beats,
    )

    if resolved_pedals_in is not None and len(resolved_pedals_in) > 0 and isinstance(resolved_pedals_in[0], ScorePedal):
        win_q_lo = float(beat_qs[0]) - 0.1
        win_q_hi = float(beat_qs[-1]) + (float(beat_qs[-1] - beat_qs[-2]) if len(beat_qs) >= 2 else 1.0)
        clipped_sp: List[ScorePedal] = []
        for sp in resolved_pedals_in:  # type: ignore[assignment]
            q0 = max(win_q_lo, float(sp.onset_q))
            q1 = min(win_q_hi, float(sp.offset_q))
            if q1 > q0 + 1e-3:
                clipped_sp.append(ScorePedal(q0, q1, float(sp.value)))
        resolved_pedals_in = clipped_sp

    n_b = len(beat_qs)
    m_b = max(1, n_b - 1)
    t0 = float(cfg.t0_override_sec) if cfg.t0_override_sec is not None else float(rng.uniform(0.2, 1.2))
    t0 = max(0.05, t0)

    # 1. Build steady vs expressive beat timelines
    if cfg.steady_jitter_std > 0.0 and m_b >= 2:
        st_noise = rng.normal(0.0, float(cfg.steady_jitter_std), size=n_b)
        steady_ibis = np.clip(base_ibi * np.exp(st_noise), cfg.min_ibi_sec, cfg.max_ibi_sec)
    else:
        steady_ibis = np.full(n_b, float(base_ibi), dtype=np.float64)
    steady_beats_sec = integrate_beats_sec(beat_qs, steady_ibis, t0=t0, min_step_sec=0.10)

    win_score_notes = [score_notes[i] for i in valid_idxs]
    expr_ibis, fermata_beats, sparse_beats = _sample_expressive_ibis_for_mode(
        eff_mode, beat_qs, is_db, base_ibi, rng, score_notes=win_score_notes, config=cfg
    )
    expr_beats_sec = integrate_beats_sec(beat_qs, expr_ibis, t0=t0, min_step_sec=0.10)

    # 2. Sample shared note dynamics, articulation, microtiming, and score-space pedal plan
    if simulate_v040_acoustics is None:
        simulate_v040_acoustics = bool(rng.random() < 0.35)
    use_pedal = bool(rng.random() < 0.58)
    base_vel = float(rng.uniform(52.0, 86.0))
    if (not simulate_v040_acoustics) and rng.random() < 0.20:
        artic_factor = float(rng.uniform(0.18, 0.52))
        min_note_dur = 0.032
    else:
        artic_factor = float(rng.uniform(0.60, 1.03))
        min_note_dur = 0.04

    m_notes = len(valid_idxs)
    if m_notes > 0:
        q_ons = np.array([score_notes[i].onset_q for i in valid_idxs], dtype=np.float64)
        pitches = np.array([score_notes[i].pitch for i in valid_idxs], dtype=np.int32)
        staffs = np.array([score_notes[i].staff for i in valid_idxs], dtype=np.int32)
        vels = base_vel + np.where(staffs == 1, 10.0, -4.0) + np.where(pitches < 48, 6.0, 0.0) + rng.normal(0.0, 7.5, size=m_notes)
        vel_ints = np.clip(np.rint(vels).astype(np.int32), 12, 124)
        artic_mult = artic_factor * rng.uniform(0.85, 1.10, size=m_notes)
        t_nom_steady = _warp_q_array_to_sec(q_ons, beat_qs, steady_beats_sec, smooth=False)
        expr_micro = (
            _sample_shared_microtiming(q_ons, pitches, staffs, t_nom_steady, rng)
            if cfg.expressive_microtiming
            else np.zeros(m_notes, dtype=np.float64)
        )
    else:
        q_ons = np.zeros(0, dtype=np.float64)
        pitches = np.zeros(0, dtype=np.int32)
        vel_ints = np.zeros(0, dtype=np.int32)
        artic_mult = np.zeros(0, dtype=np.float64)
        t_nom_steady = np.zeros(0, dtype=np.float64)
        expr_micro = np.zeros(0, dtype=np.float64)

    synth_score_pedals: Optional[List[ScorePedal]] = None
    if pedals is None and use_pedal and m_notes > 0:
        st_peds = _synthesize_syncopated_pedals(q_ons, pitches, t_nom_steady, beat_qs, steady_beats_sec, is_db, rng)
        synth_score_pedals = _pedals_sec_to_score_pedals(st_peds, beat_qs, steady_beats_sec)

    # Share finger-lift decisions across both counterfactual views so articulation stays paired
    do_finger_lift = (not simulate_v040_acoustics) and bool(rng.random() < 0.35)
    if do_finger_lift and m_notes > 0:
        finger_lift_flags: Optional[np.ndarray] = rng.random(m_notes) < 0.65
        finger_lift_durs: Optional[np.ndarray] = rng.uniform(0.05, 0.32, size=m_notes)
    else:
        finger_lift_flags = None
        finger_lift_durs = None

    steady_perf = _render_view_from_beats(
        score_notes=score_notes,
        valid_idxs=valid_idxs,
        beat_qs=beat_qs,
        beats_sec=steady_beats_sec,
        is_db=is_db,
        ts_changes=ts_changes,
        vel_ints=vel_ints,
        artic_mult=artic_mult,
        min_note_dur=min_note_dur,
        micro_sec=np.zeros(m_notes, dtype=np.float64),
        smooth_warp=False,
        pedals_in=resolved_pedals_in,
        pedals_ref_beats_sec=resolved_pedals_ref,
        synth_score_pedals=synth_score_pedals,
        simulate_v040_acoustics=simulate_v040_acoustics,
        finger_lift_flags=finger_lift_flags,
        finger_lift_durs=finger_lift_durs,
        sparse_beats=(),
        sparse_max_attacks_per_beat=0,
        sparse_hold_sustain=False,
    )

    expressive_perf = _render_view_from_beats(
        score_notes=score_notes,
        valid_idxs=valid_idxs,
        beat_qs=beat_qs,
        beats_sec=expr_beats_sec,
        is_db=is_db,
        ts_changes=ts_changes,
        vel_ints=vel_ints,
        artic_mult=artic_mult,
        min_note_dur=min_note_dur,
        micro_sec=expr_micro,
        smooth_warp=cfg.smooth_warp,
        pedals_in=resolved_pedals_in,
        pedals_ref_beats_sec=resolved_pedals_ref,
        synth_score_pedals=synth_score_pedals,
        simulate_v040_acoustics=simulate_v040_acoustics,
        finger_lift_flags=finger_lift_flags,
        finger_lift_durs=finger_lift_durs,
        sparse_beats=sparse_beats,
        sparse_max_attacks_per_beat=cfg.sparse_max_attacks_per_beat,
        sparse_hold_sustain=cfg.sparse_hold_sustain,
    )

    corr_cfg = corruption_config or TranscriptionCorruptionConfig()
    if corrupt_steady:
        steady_perf = corrupt_performance(steady_perf, rng, config=corr_cfg, score_notes=score_notes)
    if corrupt_expressive:
        expressive_perf = corrupt_performance(expressive_perf, rng, config=corr_cfg, score_notes=score_notes)

    expr_steps = np.diff(expr_beats_sec) if n_b >= 2 else np.array([base_ibi], dtype=np.float64)
    st_steps = np.diff(steady_beats_sec) if n_b >= 2 else np.array([base_ibi], dtype=np.float64)
    norm_expr = expr_ibis[:m_b]
    exc_ratio = float(np.max(norm_expr) / max(1e-6, float(np.min(norm_expr))))

    return CounterfactualPair(
        steady=steady_perf,
        expressive=expressive_perf,
        regime=eff_mode,
        beat_qs=beat_qs,
        score_indices_in_window=valid_idxs,
        steady_ibis_sec=st_steps,
        expressive_ibis_sec=expr_steps,
        ibi_excursion_ratio=exc_ratio,
        fermata_beat_indices=fermata_beats,
        sparse_beat_indices=sparse_beats,
        metadata={
            "base_ibi_sec": base_ibi,
            "t0_sec": t0,
            "simulate_v040_acoustics": simulate_v040_acoustics,
            "corrupt_steady": corrupt_steady,
            "corrupt_expressive": corrupt_expressive,
        },
    )


def synthesize_expressive_with_rubato_aug(
    bars: Sequence[ScoreBar],
    score_notes: Sequence[ScoreNote],
    rng: np.random.Generator,
    *,
    rubato_aug_config: RubatoTrajectoryConfig = RubatoTrajectoryConfig(),
    corruption_config: Optional[TranscriptionCorruptionConfig] = None,
    pedals: Optional[Sequence[Union[PedalInterval, ScorePedal]]] = None,
    pedals_ref_beats_sec: Optional[Sequence[float]] = None,
    rubato_regime: Optional[str] = None,
    rubato_bank: Optional[Sequence[np.ndarray]] = None,
    simulate_v040_acoustics: Optional[bool] = None,
    corrupt_transcription: Optional[bool] = None,
    target_window_sec: Optional[float] = None,
    target_window_notes: Optional[int] = None,
) -> SynthPerformance:
    """Single-view opt-in synthesizer backing `synth.synthesize_expressive_performance(..., rubato_aug_config=...)`."""
    del rubato_bank  # Counterfactual trajectories use analytical parameterized trajectories
    cfg = rubato_aug_config
    if rubato_regime is not None and cfg.mode == "mixed" and rubato_regime in _VALID_MODES:
        cfg = RubatoTrajectoryConfig(
            mode=rubato_regime,
            min_ibi_sec=cfg.min_ibi_sec,
            max_ibi_sec=cfg.max_ibi_sec,
            fermata_max_ibi_sec=cfg.fermata_max_ibi_sec,
            max_step_log_ratio=cfg.max_step_log_ratio,
            excursion_range=cfg.excursion_range,
            fermata_hold_range=cfg.fermata_hold_range,
            fermata_recovery_beats=cfg.fermata_recovery_beats,
            sparse_span_beats=cfg.sparse_span_beats,
            sparse_max_attacks_per_beat=cfg.sparse_max_attacks_per_beat,
            sparse_hold_sustain=cfg.sparse_hold_sustain,
            smooth_warp=cfg.smooth_warp,
            base_ibi_override_sec=cfg.base_ibi_override_sec,
            t0_override_sec=cfg.t0_override_sec,
            steady_jitter_std=cfg.steady_jitter_std,
            expressive_microtiming=cfg.expressive_microtiming,
        )

    if simulate_v040_acoustics is None:
        simulate_v040_acoustics = bool(rng.random() < 0.35)
    if corrupt_transcription is None:
        corrupt_transcription = (
            True
            if corruption_config is not None
            else (bool(rng.random() < 0.80) if simulate_v040_acoustics else bool(rng.random() < 0.55))
        )

    pair = synthesize_counterfactual_pair(
        bars,
        score_notes,
        rng,
        pedals=pedals,
        pedals_ref_beats_sec=pedals_ref_beats_sec,
        rubato_aug_config=cfg,
        corruption_config=corruption_config,
        corrupt_steady=False,
        corrupt_expressive=bool(corrupt_transcription),
        simulate_v040_acoustics=simulate_v040_acoustics,
        target_window_sec=target_window_sec,
        target_window_notes=target_window_notes,
    )
    return pair.expressive


# ---------------------------------------------------------------------------
# Provenance-Gated Offline ExpressiveRenderer Counterfactual Producer
# ---------------------------------------------------------------------------
def synthesize_renderer_counterfactual_pair(
    checkpoint_path: Path,
    manifest_path: Path,
    bars: Sequence[ScoreBar],
    score_notes: Sequence[ScoreNote],
    rng: np.random.Generator,
    *,
    steady_style: str = "metronomic",
    expressive_style: str = "rubato",
    temperature: float = 0.9,
    simulate_v040_acoustics: bool = False,
    corrupt_expressive: bool = False,
    corruption_config: Optional[TranscriptionCorruptionConfig] = None,
    allow_unverified_provenance: bool = False,
    history_path: Optional[Path] = None,
    batch_size: int = 8,
) -> CounterfactualPair:
    """Optional offline ExpressiveRenderer counterfactual producer strictly gated on train-work provenance.

    Refuses any checkpoint whose verdict is `PROVENANCE_LEAKED` (always) or
    `PROVENANCE_UNVERIFIED` (unless `allow_unverified_provenance=True` is explicitly set).
    """
    audit = audit_renderer_checkpoint_provenance(checkpoint_path, manifest_path, history_path=history_path)
    if audit.verdict == PROVENANCE_LEAKED:
        raise RendererProvenanceError(
            f"Refusing leaked ExpressiveRenderer checkpoint ({audit.checkpoint_path}): {'; '.join(audit.reasons)}"
        )
    if audit.verdict != PROVENANCE_CLEAN and not allow_unverified_provenance:
        raise RendererProvenanceError(
            f"Refusing unverified ExpressiveRenderer checkpoint ({audit.verdict}): {'; '.join(audit.reasons)}"
        )

    from .renderer.expressive_renderer_nnx import (
        PerformanceStyle,
        load_renderer_checkpoint,
        render_score_to_performance,
    )

    renderer, _ = load_renderer_checkpoint(Path(checkpoint_path))
    beat_qs, is_db, ts_changes = _build_score_beat_grid(bars)
    primary_ts = ts_changes[0][1] if ts_changes else TimeSignature(4, 4)
    uniq_q = len({round(sn.onset_q * 24.0) for sn in score_notes}) if score_notes else 0
    onsets_per_beat = (float(uniq_q) / float(len(beat_qs))) if (score_notes and len(beat_qs) > 0) else None
    shared_base_ibi = sample_ts_conditioned_base_ibi(primary_ts, onsets_per_beat, rng)

    # Render steady & expressive views from the exact same score & shared base tempo
    st_obj = (
        PerformanceStyle(steadiness_bucket=0, rubato_scale=-0.85, base_ibi_override_sec=shared_base_ibi)
        if steady_style == "metronomic"
        else replace(PerformanceStyle.from_preset(steady_style, rng=rng), base_ibi_override_sec=shared_base_ibi)
    )
    ex_obj = replace(PerformanceStyle.from_preset(expressive_style, rng=rng), base_ibi_override_sec=shared_base_ibi)

    steady_perf = render_score_to_performance(
        renderer,
        bars,
        score_notes,
        rng,
        style=st_obj,
        temperature=0.0 if steady_style == "metronomic" else temperature,
        simulate_v040_acoustics=simulate_v040_acoustics,
        corrupt_transcription=False,
        batch_size=batch_size,
    )
    expr_perf = render_score_to_performance(
        renderer,
        bars,
        score_notes,
        rng,
        style=ex_obj,
        temperature=temperature,
        simulate_v040_acoustics=simulate_v040_acoustics,
        corrupt_transcription=False,
        batch_size=batch_size,
    )
    if corrupt_expressive:
        expr_perf = corrupt_performance(
            expr_perf,
            rng,
            config=corruption_config or TranscriptionCorruptionConfig(),
            score_notes=score_notes,
        )

    st_steps = np.diff(np.asarray(steady_perf.beats_sec, dtype=np.float64)) if len(steady_perf.beats_sec) >= 2 else np.array([shared_base_ibi])
    ex_steps = np.diff(np.asarray(expr_perf.beats_sec, dtype=np.float64)) if len(expr_perf.beats_sec) >= 2 else np.array([shared_base_ibi])
    exc_ratio = float(np.max(ex_steps) / max(1e-6, float(np.min(ex_steps))))
    valid_idxs = [i for i, sn in enumerate(score_notes) if 21 <= sn.pitch <= 108]
    return CounterfactualPair(
        steady=steady_perf,
        expressive=expr_perf,
        regime=f"renderer:{steady_style}_vs_{expressive_style}",
        beat_qs=beat_qs,
        score_indices_in_window=valid_idxs,
        steady_ibis_sec=st_steps,
        expressive_ibis_sec=ex_steps,
        ibi_excursion_ratio=exc_ratio,
        metadata={
            "provenance_verdict": audit.verdict,
            "checkpoint_path": str(checkpoint_path),
            "base_ibi_sec": shared_base_ibi,
        },
    )


__all__ = [
    "CounterfactualPair",
    "PROVENANCE_CLEAN",
    "PROVENANCE_LEAKED",
    "PROVENANCE_UNVERIFIED",
    "RendererProvenanceAudit",
    "RendererProvenanceError",
    "RubatoTrajectoryConfig",
    "ScorePedal",
    "TranscriptionCorruptionConfig",
    "audit_renderer_checkpoint_provenance",
    "corrupt_performance",
    "integrate_beats_sec",
    "sample_accelerando_rubato_ibis",
    "sample_fermata_recovery_ibis",
    "select_sparse_attack_beat_span",
    "synthesize_counterfactual_pair",
    "synthesize_expressive_with_rubato_aug",
    "synthesize_renderer_counterfactual_pair",
]

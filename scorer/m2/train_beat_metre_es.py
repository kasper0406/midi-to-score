"""Post-DP Sequence-Level Tuning & Evolution Strategies (ES) for BeatMetreTransformerNNX.

Why this exists:
  Token/beat-level cross-entropy only teaches `BeatMetreTransformerNNX` local frame/beat
  probabilities (`downbeat`, `grouping`, `written_ts`), without seeing the downstream non-
  differentiable Viterbi metre-refinement DP (`refine_grid_with_beat_metre`), minimum-dwell
  gating, boundary proximity, or spurious-change penalties.

Three strictly separated, anti-leakage-enforced stages:
  - **Stage A (DP Scalar Tuning)**: Tunes the 10 scalar parameters of `refine_grid_with_beat_metre`
    on the `train` pool with frozen neural weights `θ₀`. Evaluated on `internal_dev`.
  - **Stage B (Head-Only Antithetic ES)**: Precomputes frozen transformer trunk activations
    `h [N_beats, 128]` once, then runs antithetic rank-shaped Evolution Strategies over the 3
    metre heads (`downbeat_head`, `grouping_head`, `written_ts_head`; `octave_head` frozen) + L2 anchor.
  - **Stage C (Optional EGGROLL Low-Rank Top-2 Blocks + Heads)**: Only run if explicitly enabled
    and Stage B beats Stage A quickly (`< 10s/gen`); perturbs `blocks[-2:]`, `out_norm`, and the
    3 metre heads via rank-`r` factored matrix perturbations (`A @ B.T / sqrt(r)`).

Never touches `heldout_eval`, and never overwrites `beat_metre_v4b_v040_run/beat_metre_best.pkl`.
"""

from __future__ import annotations

import os

# Must run before importing JAX inside spawned CPU DP worker processes so workers do not grab GPU VRAM.
if os.environ.get("M2_ES_CPU_WORKER") == "1":
    os.environ["JAX_PLATFORMS"] = "cpu"

import argparse
import copy
import dataclasses
import inspect
import json
import math
import multiprocessing as mp
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import jax
import jax.numpy as jnp
import mir_eval
import numpy as np
from flax import nnx

from ..asap_loader import list_asap_entries, load_annotations_json, load_asap_piece
from ..silence import sanitize_note_events, sanitize_pedal_intervals
from ..transcribe import load_cached_transcription
from ..types import NoteEvent, TimeSignature
from .beat_metre_nnx import (
    BeatMetreConfig,
    BeatMetreTransformerNNX,
    _extract_beat_ts_change_peaks,
    _extract_local_beat_onset_stats,
    _predict_beat_metre_from_feats,
    _softmax_np,
    _work_macro_mean,
    extract_beat_sync_features,
    load_beat_metre_checkpoint,
    refine_grid_with_beat_metre,
    save_beat_metre_checkpoint,
)
from .beatgrid_v2 import BeatGridV2
from .diagnostics import compute_metre_diagnostics
from .external_corpus import load_external_asap_pieces
from .splits import canonical_work_id
from .vocab import BM_MAX_BEATS

REFINER_SCALAR_KEYS: Tuple[str, ...] = (
    "metre_change_cost",
    "boundary_bonus",
    "min_dwell_bars",
    "strong_boundary_thresh",
    "written_ts_change_cost",
    "written_ts_min_dwell_bars",
    "grouping_weight",
    "downbeat_weight",
    "bm_wts_weight",
    "incomplete_bar_switch_cost",
)

REFINER_SCALAR_BOUNDS: Dict[str, Tuple[float, float, bool]] = {
    # (min_val, max_val, is_int)
    "metre_change_cost": (25.0, 220.0, False),
    "boundary_bonus": (0.0, 40.0, False),
    "min_dwell_bars": (2.0, 12.0, True),
    "strong_boundary_thresh": (0.08, 0.65, False),
    "written_ts_change_cost": (15.0, 140.0, False),
    "written_ts_min_dwell_bars": (2.0, 12.0, True),
    "grouping_weight": (0.3, 2.5, False),
    "downbeat_weight": (0.4, 2.5, False),
    "bm_wts_weight": (0.2, 1.0, False),
    "incomplete_bar_switch_cost": (2.0, 35.0, False),
}


def default_refiner_scalars() -> Dict[str, float]:
    """Read current `refine_grid_with_beat_metre` defaults into a clean float dict."""
    sig = inspect.signature(refine_grid_with_beat_metre)
    out: Dict[str, float] = {}
    for k in REFINER_SCALAR_KEYS:
        out[k] = float(sig.parameters[k].default)
    return out


def clamp_refiner_scalars(cfg: Mapping[str, float]) -> Dict[str, Any]:
    """Clamp refiner scalars to safe musical bounds and cast integer dwell knobs."""
    out: Dict[str, Any] = {}
    base = default_refiner_scalars()
    for k in REFINER_SCALAR_KEYS:
        lo, hi, is_int = REFINER_SCALAR_BOUNDS[k]
        v = float(cfg.get(k, base[k]))
        v = max(lo, min(hi, v))
        out[k] = int(round(v)) if is_int else float(v)
    return out


# ---------------------------------------------------------------------------
# Smooth Sequence-Level Reward & Metrics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PieceEvalMetrics:
    work_id: str
    is_multi_ts: bool
    db_f1: float
    pulse_grouping_acc: float
    written_ts_acc: float
    change_boundary_f1: Optional[float]
    smooth_boundary_prox: Optional[float]
    est_changes: int
    ref_changes: int
    num_segments: int
    reward: float


def compute_smooth_boundary_proximity(
    ref_beats: Sequence[float],
    ref_time_sigs: Sequence[Tuple[float, TimeSignature, int]],
    est_grid: BeatGridV2,
    *,
    sigma_beats: float = 1.5,
) -> Optional[float]:
    """Soft Gaussian proximity F1 between ground-truth TS changes and `est_grid` segment boundaries.

    Returns `None` when both reference and estimate have 0 mid-piece metre changes;
    `0.0` when one side has changes and the other does not; otherwise greedy one-to-one
    Gaussian kernel matching (`sigma = sigma_beats * med_ibi`) in `[0, 1]`.
    """
    sorted_ref_ts = sorted(ref_time_sigs, key=lambda x: x[0])
    ref_chg = [float(x[0]) for x in sorted_ref_ts[1:]]
    est_chg: List[float] = []
    dbs = est_grid.downbeats_sec
    for seg in est_grid.metre_segments[1:]:
        if 0 <= seg.start_bar < len(dbs):
            est_chg.append(float(dbs[seg.start_bar]))

    if not ref_chg and not est_chg:
        return None
    if not ref_chg or not est_chg:
        return 0.0

    med_ibi = float(np.median(np.diff(np.asarray(ref_beats, dtype=np.float64)))) if len(ref_beats) > 1 else 0.5
    sigma = max(0.05, float(sigma_beats) * max(0.1, med_ibi))
    inv_2s2 = 0.5 / (sigma * sigma)

    pairs: List[Tuple[float, int, int]] = []
    for ri, rc in enumerate(ref_chg):
        for ei, ec in enumerate(est_chg):
            d = ec - rc
            k_val = math.exp(-(d * d) * inv_2s2)
            pairs.append((k_val, ri, ei))
    pairs.sort(key=lambda x: x[0], reverse=True)

    used_r: Set[int] = set()
    used_e: Set[int] = set()
    prox_sum = 0.0
    for k_val, ri, ei in pairs:
        if ri in used_r or ei in used_e:
            continue
        used_r.add(ri)
        used_e.add(ei)
        prox_sum += k_val

    prec = prox_sum / float(len(est_chg))
    rec = prox_sum / float(len(ref_chg))
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0


def evaluate_refined_grid_reward(
    work_id: str,
    beats_sec: Sequence[float],
    downbeats_sec: np.ndarray,
    time_signatures: Sequence[Tuple[float, TimeSignature, int]],
    ref_grid: BeatGridV2,
) -> PieceEvalMetrics:
    """Compute exact DP-output reward combining DB F1, grouping, written TS, and boundary proximity."""
    est_db = np.asarray(ref_grid.downbeats_sec, dtype=np.float64)
    db_f1 = (
        float(mir_eval.beat.f_measure(downbeats_sec, est_db))
        if (len(est_db) >= 1 and len(downbeats_sec) >= 1)
        else 0.0
    )
    md = compute_metre_diagnostics(beats_sec, time_signatures, ref_grid)
    prox = compute_smooth_boundary_proximity(beats_sec, time_signatures, ref_grid)
    ref_chg = max(0, len(time_signatures) - 1)
    est_chg = max(0, len(ref_grid.metre_segments) - 1)
    prox_val = float(prox) if (ref_chg > 0 and prox is not None) else 0.0
    spurious_pen = 0.03 * float(max(0, est_chg - ref_chg))
    reward = (
        0.40 * db_f1
        + 0.30 * float(md.pulse_grouping_acc)
        + 0.20 * float(md.written_ts_acc)
        + 0.25 * prox_val
        - spurious_pen
    )
    return PieceEvalMetrics(
        work_id=str(work_id),
        is_multi_ts=(ref_chg > 0),
        db_f1=db_f1,
        pulse_grouping_acc=float(md.pulse_grouping_acc),
        written_ts_acc=float(md.written_ts_acc),
        change_boundary_f1=md.change_boundary_f1,
        smooth_boundary_prox=prox,
        est_changes=est_chg,
        ref_changes=ref_chg,
        num_segments=len(ref_grid.metre_segments),
        reward=float(reward),
    )


def summarize_piece_metrics(items: Sequence[PieceEvalMetrics]) -> Dict[str, float]:
    """Aggregate work-macro metrics matching `BeatMetre` evaluation reporting."""
    db_w: Dict[str, List[float]] = {}
    grp_w: Dict[str, List[float]] = {}
    wts_w: Dict[str, List[float]] = {}
    rew_w: Dict[str, List[float]] = {}
    chg_vals: List[float] = []
    multi_chg_vals: List[float] = []
    multi_prox_vals: List[float] = []
    segs: List[float] = []

    for m in items:
        db_w.setdefault(m.work_id, []).append(m.db_f1)
        grp_w.setdefault(m.work_id, []).append(m.pulse_grouping_acc)
        wts_w.setdefault(m.work_id, []).append(m.written_ts_acc)
        rew_w.setdefault(m.work_id, []).append(m.reward)
        if m.change_boundary_f1 is not None:
            chg_vals.append(float(m.change_boundary_f1))
        if m.is_multi_ts:
            multi_chg_vals.append(float(m.change_boundary_f1) if m.change_boundary_f1 is not None else 0.0)
            multi_prox_vals.append(float(m.smooth_boundary_prox) if m.smooth_boundary_prox is not None else 0.0)
        segs.append(float(m.num_segments))

    return {
        "work_db_f1": _work_macro_mean(db_w),
        "work_grp": _work_macro_mean(grp_w),
        "work_wts": _work_macro_mean(wts_w),
        "work_reward": _work_macro_mean(rew_w),
        "chg_f1": float(np.mean(chg_vals)) if chg_vals else 0.0,
        "multi_ts_chg_f1": float(np.mean(multi_chg_vals)) if multi_chg_vals else 0.0,
        "multi_ts_smooth_prox": float(np.mean(multi_prox_vals)) if multi_prox_vals else 0.0,
        "avg_segs": float(np.mean(segs)) if segs else 0.0,
        "n_pieces": float(len(items)),
        "n_works": float(len(db_w)),
    }


# ---------------------------------------------------------------------------
# Trunk Activation Extraction & Bit-Exact Hann Stitching
# ---------------------------------------------------------------------------
@nnx.jit
def _trunk_batch_jit(m: BeatMetreTransformerNNX, x_b: jax.Array, v_b: jax.Array) -> jax.Array:
    """Module-level JIT-compiled BeatMetre trunk forward (compiled once, never per piece)."""
    b = x_b.shape[0]
    dt = m.compute_dtype if m.compute_dtype is not None else jnp.float32
    mask_b = v_b > 0.5
    mask_f = mask_b.astype(dt)
    x = jnp.where(mask_b[:, :, None], x_b.astype(dt), jnp.zeros_like(x_b, dtype=dt))
    has_any = jnp.any(mask_b, axis=1, keepdims=True)
    m0_safe = jnp.where(has_any, mask_b[:, :1], jnp.ones((b, 1), dtype=jnp.bool_))
    mask_safe = jnp.concatenate([m0_safe, mask_b[:, 1:]], axis=1)

    h = jax.nn.gelu(m.in_norm(m.in_proj(x)).astype(dt))
    h = m.in_mlp(h)
    h = jnp.where(mask_b[:, :, None], h, jnp.zeros_like(h))
    cos = m.rope_cos[...]
    sin = m.rope_sin[...]
    for block in m.blocks:
        h = block(h, mask_safe, cos, sin, deterministic=True, rngs=None)
    return m.out_norm(h).astype(jnp.float32) * mask_f.astype(jnp.float32)[:, :, None]


def compute_trunk_hidden_batched(
    model: BeatMetreTransformerNNX,
    feats_list: Sequence[np.ndarray],
    *,
    batch_size: int = 32,
) -> List[np.ndarray]:
    """Run BeatMetre trunk in cross-piece GPU batches of `batch_size` with Hann stitching."""
    d_model = int(model.config.d_model)
    max_b = int(model.config.max_beats)
    hop = max(1, max_b // 2)
    hann = np.maximum(0.05, np.hanning(max_b).astype(np.float64))

    windows: List[Tuple[int, int, int, int]] = []  # (piece_idx, start_beat, len_beats, num_starts)
    acc_h_list: List[np.ndarray] = []
    acc_w_list: List[np.ndarray] = []
    for p_idx, feats in enumerate(feats_list):
        n_b = int(feats.shape[0])
        acc_h_list.append(np.zeros((n_b, d_model), dtype=np.float64))
        acc_w_list.append(np.zeros((n_b,), dtype=np.float64))
        if n_b == 0:
            continue
        if n_b <= max_b:
            starts = [0]
        else:
            starts = list(range(0, max(1, n_b - max_b + 1), hop))
            if starts[-1] + max_b < n_b:
                starts.append(max(0, n_b - max_b))
        for s in starts:
            windows.append((p_idx, s, min(max_b, n_b - s), len(starts)))

    if windows:
        feat_dim = int(model.config.feature_dim)
        for b_start in range(0, len(windows), batch_size):
            chunk = windows[b_start : b_start + batch_size]
            real_n = len(chunk)
            xs = np.zeros((batch_size, max_b, feat_dim), dtype=np.float32)
            ms = np.zeros((batch_size, max_b), dtype=np.float32)
            for row_i, (p_idx, s, ln, _ns) in enumerate(chunk):
                xs[row_i, :ln] = feats_list[p_idx][s : s + ln]
                ms[row_i, :ln] = 1.0
            if real_n < batch_size:
                xs[real_n:] = xs[real_n - 1]
                ms[real_n:] = ms[real_n - 1]
            h_np = np.asarray(_trunk_batch_jit(model, jnp.asarray(xs), jnp.asarray(ms))[:real_n], dtype=np.float64)
            for row_i, (p_idx, s, ln, n_starts) in enumerate(chunk):
                w = np.ones((ln,), dtype=np.float64) if n_starts == 1 else hann[:ln].copy()
                n_b = int(feats_list[p_idx].shape[0])
                if s == 0:
                    w = np.maximum(w, 0.5)
                if s + ln >= n_b:
                    w = np.maximum(w, 0.5)
                acc_h_list[p_idx][s : s + ln] += h_np[row_i, :ln] * w[:, None]
                acc_w_list[p_idx][s : s + ln] += w

    return [
        (ah / np.maximum(aw[:, None], 1e-6)).astype(np.float32)
        for ah, aw in zip(acc_h_list, acc_w_list)
    ]


def compute_trunk_hidden_stitched(
    model: BeatMetreTransformerNNX,
    feats: np.ndarray,
    *,
    batch_size: int = 8,
) -> np.ndarray:
    """Run BeatMetre trunk up to `out_norm` (prior to heads) with exact `_predict_beat_metre_from_feats` stitching.

    Linear heads satisfy `W @ (sum w_k h_k) + b = sum w_k (W @ h_k + b)` whenever weights sum to 1,
    making head evaluation from `h_stitched` numerically identical to running the full network!
    """
    return compute_trunk_hidden_batched(model, [feats], batch_size=batch_size)[0]


def extract_head_weights_dict(model: BeatMetreTransformerNNX) -> Dict[str, np.ndarray]:
    """Extract float32 weights/biases for the 3 mutable metre heads (`octave_head` stays frozen!)."""
    _, params, _ = nnx.split(model, nnx.Param, ...)
    pd = nnx.to_pure_dict(params)
    out: Dict[str, np.ndarray] = {}
    for h_name in ("downbeat_head", "grouping_head", "written_ts_head"):
        out[f"{h_name}.kernel"] = np.asarray(pd[h_name]["kernel"], dtype=np.float32).copy()
        out[f"{h_name}.bias"] = np.asarray(pd[h_name]["bias"], dtype=np.float32).copy()
    return out


def apply_head_weights_numpy(
    h_stitched: np.ndarray,
    head_weights: Mapping[str, np.ndarray],
    oct_probs: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute exact `bm_preds` dictionary directly from stitched trunk hidden activations `[N, 128]`."""
    h = h_stitched.astype(np.float64, copy=False)
    db_lg = (h @ head_weights["downbeat_head.kernel"].astype(np.float64) + head_weights["downbeat_head.bias"].astype(np.float64))[..., 0]
    grp_lg = h @ head_weights["grouping_head.kernel"].astype(np.float64) + head_weights["grouping_head.bias"].astype(np.float64)
    wts_lg = h @ head_weights["written_ts_head.kernel"].astype(np.float64) + head_weights["written_ts_head.bias"].astype(np.float64)

    db_lg32 = db_lg.astype(np.float32)
    grp_lg32 = grp_lg.astype(np.float32)
    wts_lg32 = wts_lg.astype(np.float32)
    db_p = (1.0 / (1.0 + np.exp(-np.clip(db_lg, -30.0, 30.0)))).astype(np.float32)
    return {
        "downbeat_logits": db_lg32,
        "downbeat_probs": db_p,
        "grouping_logits": grp_lg32,
        "grouping_probs": _softmax_np(grp_lg32),
        "written_ts_logits": wts_lg32,
        "written_ts_probs": _softmax_np(wts_lg32),
        "octave_probs": oct_probs,
    }


def apply_head_weights_to_model(
    model: BeatMetreTransformerNNX,
    head_weights: Mapping[str, np.ndarray],
) -> BeatMetreTransformerNNX:
    """Return a copy of `model` with updated 3 metre head weights while leaving `octave_head` untouched."""
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    pd = nnx.to_pure_dict(params)
    for h_name in ("downbeat_head", "grouping_head", "written_ts_head"):
        pd[h_name]["kernel"] = jnp.asarray(head_weights[f"{h_name}.kernel"], dtype=jnp.float32)
        pd[h_name]["bias"] = jnp.asarray(head_weights[f"{h_name}.bias"], dtype=jnp.float32)
    nnx.replace_by_pure_dict(params, pd)
    return nnx.merge(graphdef, params, rest)


# ---------------------------------------------------------------------------
# Multiprocessing CPU DP Worker Pool (Spawned BEFORE GPU Init)
# ---------------------------------------------------------------------------
_ES_WORKER_RECS: Dict[int, dict] = {}


def _es_worker_init(records: Sequence[dict]) -> None:
    os.environ["M2_ES_CPU_WORKER"] = "1"
    global _ES_WORKER_RECS
    _ES_WORKER_RECS = {int(r["idx"]): r for r in records}


def _es_worker_eval_one(task: Tuple[int, Mapping[str, np.ndarray], Dict[str, Any]]) -> PieceEvalMetrics:
    idx, head_weights, refiner_kw = task
    r = _ES_WORKER_RECS[int(idx)]
    bm_p = apply_head_weights_numpy(r["h"], head_weights, r["oct_probs"])
    ref_grid = refine_grid_with_beat_metre(
        r["pred_grid"],
        bm_p,
        m1_preds=r["m1_preds"],
        notes=r.get("notes"),
        local_onset_stats=r.get("local_onset_stats"),
        **refiner_kw,
    )
    return evaluate_refined_grid_reward(
        r["work_id"],
        r["beats_sec"],
        r["downbeats_sec"],
        r["time_signatures"],
        ref_grid,
    )


def _es_worker_eval_candidate(
    task: Tuple[Sequence[int], Mapping[str, np.ndarray], Dict[str, Any]],
) -> Tuple[List[PieceEvalMetrics], float]:
    idxs, head_weights, refiner_kw = task
    out: List[PieceEvalMetrics] = []
    for idx in idxs:
        out.append(_es_worker_eval_one((idx, head_weights, refiner_kw)))
    mean_rew = float(np.mean([m.reward for m in out])) if out else 0.0
    return out, mean_rew


# ---------------------------------------------------------------------------
# Dataset Assembly With Strict Manifest Anti-Leakage
# ---------------------------------------------------------------------------
def _find_v050_cache_json(v050_dir: Path, piece_id: str) -> Optional[Path]:
    p_under = piece_id.replace("/", "__")
    cands = sorted(v050_dir.glob(f"{p_under}__*.json"))
    if not cands:
        cands = sorted(v050_dir.glob(f"{p_under.removesuffix('.mid')}__*.json"))
    return cands[0] if cands else None


class TrunkCacheVerificationError(ValueError):
    """Raised when an ES trunk cache fails split-policy or anti-leakage verification."""


def _file_sha256_or_empty(path: Optional[Path]) -> str:
    if path is None or not Path(path).is_file():
        return ""
    from .ottava_labels import compute_file_sha256

    return compute_file_sha256(Path(path))


def _dir_inventory_digest(dir_path: Optional[Path]) -> str:
    import hashlib

    if dir_path is None or not Path(dir_path).is_dir():
        return "missing"
    entries = []
    for p in sorted(Path(dir_path).rglob("*.json")):
        try:
            st = p.stat()
            entries.append((p.relative_to(dir_path).as_posix(), int(st.st_size), int(st.st_mtime_ns)))
        except OSError:
            continue
    encoded = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_external_piece_work_map(shard_paths: Sequence[Path]) -> Dict[str, str]:
    """Scan verified external `.jsonl.gz` shards for authoritative `{piece_id: canonical_work_id}` mapping."""
    import gzip
    from .split_policy import extract_record_work_id, normalize_work_id

    piece_to_wid: Dict[str, str] = {}
    for sp in shard_paths:
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                pid = str(rec.get("piece_id", ""))
                if not pid:
                    continue
                wid_comp = canonical_work_id(str(rec.get("composer", "") or ""), str(rec.get("title", "") or ""))
                wid_rec = normalize_work_id(extract_record_work_id(rec))
                wid = wid_comp if wid_comp and wid_comp != "::" else wid_rec
                prev = piece_to_wid.get(pid)
                if prev is not None and prev != wid:
                    raise TrunkCacheVerificationError(
                        f"Duplicate external piece_id {pid!r} with conflicting work_ids: {prev!r} vs {wid!r}"
                    )
                piece_to_wid[pid] = wid
    return piece_to_wid


def verify_es_trunk_cache_payload(
    cached: Any,
    *,
    expected_fp: Mapping[str, Any],
    protected_wids: AbstractSet[str],
    dev_rows: Mapping[str, Any],
    heldout_wids: AbstractSet[str],
    train_rows: Optional[Mapping[str, Any]] = None,
    heldout_rows: Optional[Mapping[str, Any]] = None,
    include_external: Optional[bool] = None,
    ext_piece_to_wid: Optional[Mapping[str, str]] = None,
    exclusion_filter: Optional[Any] = None,
) -> Tuple[List[dict], List[dict]]:
    """Fail-closed validation of cached ES trunk records, authoritative split mappings, and policy digest."""
    from .split_policy import _expand_equiv_keys_from_ids_and_keys, _normalize_eq_set, _normalize_id_set, is_work_excluded, normalize_work_id

    if not isinstance(cached, dict):
        raise TrunkCacheVerificationError("Invalid ES trunk cache payload (not a dict)")
    fp = cached.get("fingerprint")
    if not isinstance(fp, Mapping):
        raise TrunkCacheVerificationError("ES trunk cache missing fingerprint dictionary")
    if fp.get("split_policy_sha256") != expected_fp.get("split_policy_sha256"):
        raise TrunkCacheVerificationError(
            f"ES trunk cache split_policy_sha256 mismatch: "
            f"cached={fp.get('split_policy_sha256')!r}, expected={expected_fp.get('split_policy_sha256')!r}"
        )
    if fp.get("exclude_filter_digest") != expected_fp.get("exclude_filter_digest"):
        raise TrunkCacheVerificationError(
            f"ES trunk cache exclude_filter_digest mismatch: "
            f"cached={fp.get('exclude_filter_digest')!r}, expected={expected_fp.get('exclude_filter_digest')!r}"
        )
    if dict(fp) != dict(expected_fp):
        raise TrunkCacheVerificationError("ES trunk cache fingerprint mismatch")

    eff_include_external = (
        bool(expected_fp.get("include_external", True))
        if include_external is None
        else bool(include_external)
    )
    norm_protected = {normalize_work_id(w) for w in protected_wids}
    norm_heldout = {normalize_work_id(w) for w in heldout_wids}

    tr_r = cached["train_records"]
    dv_r = cached["dev_records"]
    for r in tr_r:
        pid = str(r.get("piece_id", ""))
        wid = normalize_work_id(str(r.get("work_id", "")))
        sk = str(r.get("source_kind", ""))
        if not pid or not wid:
            raise TrunkCacheVerificationError("Cached ES train record missing piece_id or work_id")
        if heldout_rows is not None and pid in heldout_rows:
            raise TrunkCacheVerificationError(
                f"Blind/excluded ASAP piece_id leaked into cached ES train records: {pid!r}"
            )
        if pid in dev_rows:
            raise TrunkCacheVerificationError(
                f"internal_dev piece_id leaked into cached ES train records: {pid!r}"
            )
        if wid in norm_protected:
            raise TrunkCacheVerificationError("Leakage in cached ES train records (protected work_id)!")

        if sk.startswith("asap"):
            if train_rows is not None:
                if pid not in train_rows:
                    raise TrunkCacheVerificationError(
                        f"Cached ASAP train piece_id {pid!r} not in authoritative asap train split!"
                    )
                auth_wid = normalize_work_id(str(train_rows[pid]["canonical_work_id"]))
                if wid != auth_wid:
                    raise TrunkCacheVerificationError(
                        f"Cached ASAP train piece_id {pid!r} work_id mismatch: cached={wid!r} != manifest={auth_wid!r}"
                    )
            is_asap_verified = True
        else:
            if not eff_include_external:
                raise TrunkCacheVerificationError(
                    f"External record {pid!r} present in cached ES train records while include_external=False"
                )
            if train_rows is not None and pid in train_rows:
                raise TrunkCacheVerificationError(
                    f"ASAP piece_id {pid!r} cached under non-ASAP source_kind={sk!r}"
                )
            if ext_piece_to_wid is None:
                raise TrunkCacheVerificationError(
                    f"External record {pid!r} present in cached ES train records without verified external corpus manifest!"
                )
            if pid not in ext_piece_to_wid:
                raise TrunkCacheVerificationError(
                    f"Cached external train piece_id {pid!r} not found in verified external shards!"
                )
            auth_ext_wid = normalize_work_id(str(ext_piece_to_wid[pid]))
            if wid != auth_ext_wid:
                raise TrunkCacheVerificationError(
                    f"Cached external train piece_id {pid!r} work_id mismatch: cached={wid!r} != corpus={auth_ext_wid!r}"
                )
            is_asap_verified = False

        if exclusion_filter is not None and exclusion_filter.is_excluded(wid, asap_train_mode=is_asap_verified):
            raise TrunkCacheVerificationError(
                f"Excluded work present in cached ES train records: {wid!r} (source={sk!r})"
            )

    for r in dv_r:
        pid = str(r.get("piece_id", ""))
        wid = normalize_work_id(str(r.get("work_id", "")))
        if pid not in dev_rows:
            raise TrunkCacheVerificationError(
                f"Cached ES dev record {pid!r} outside authoritative internal_dev!"
            )
        if heldout_rows is not None and pid in heldout_rows:
            raise TrunkCacheVerificationError(
                f"Held-out/excluded piece_id leaked into cached ES dev records: {pid!r}"
            )
        if train_rows is not None and pid in train_rows:
            raise TrunkCacheVerificationError(
                f"Train piece_id leaked into cached ES dev records: {pid!r}"
            )
        auth_dev_wid = normalize_work_id(str(dev_rows[pid]["canonical_work_id"]))
        if wid != auth_dev_wid or wid in norm_heldout:
            raise TrunkCacheVerificationError(
                f"Cached ES dev record {pid!r} work_id mismatch: cached={wid!r} != manifest={auth_dev_wid!r}"
            )

    if exclusion_filter is not None:
        pol = exclusion_filter.policy
        non_dev_wids: Set[str] = set()
        non_dev_eqs: Set[str] = set()
        if pol is not None:
            dev_cohort_wids = _normalize_id_set(pol.cohorts.get("asap_internal_dev", {}).get("canonical_work_ids", ()))
            non_dev_wids.update(pol.excluded_work_ids - dev_cohort_wids)
            for c_name, c_info in pol.cohorts.items():
                if c_name != "asap_internal_dev":
                    c_wids = _normalize_id_set(c_info.get("canonical_work_ids", ()))
                    c_eqs = _normalize_eq_set(c_info.get("work_equiv_keys", ()))
                    non_dev_eqs.update(_expand_equiv_keys_from_ids_and_keys(c_wids, c_eqs))
        if exclusion_filter.manifest_excluded_work_ids or exclusion_filter.manifest_excluded_equiv_keys:
            non_dev_wids.update(exclusion_filter.manifest_excluded_work_ids)
            non_dev_eqs.update(exclusion_filter.manifest_excluded_equiv_keys)
        if non_dev_wids or non_dev_eqs:
            for r in dv_r:
                if is_work_excluded(
                    str(r.get("work_id", "")),
                    extra_excluded_work_ids=non_dev_wids,
                    extra_excluded_eq_keys=non_dev_eqs,
                ):
                    raise TrunkCacheVerificationError(
                        f"Excluded work present in cached ES dev records: {r.get('work_id')!r}"
                    )
    return tr_r, dv_r


def load_es_dataset_records(
    *,
    manifest_path: Path,
    asap_dir: Path,
    maestro_dir: Path,
    v050_cache_dir: Path,
    external_dir: Optional[Path],
    m1_cache_path: Path,
    bm_ckpt_path: Path,
    trunk_cache_path: Path,
    include_external: bool = True,
    max_single_ts_train_works: int = 240,
    seed: int = 42,
    split_policy_path: Optional[Path] = None,
    exclude_works_manifest: Optional[Path] = None,
    allow_no_split_policy: bool = False,
    allow_stale_cache_rebuild: bool = True,
) -> Tuple[List[dict], List[dict], BeatMetreTransformerNNX, dict]:
    """Load strictly split-verified `train` and `internal_dev` records with precomputed trunk activations `h`."""
    import hashlib
    from .external_corpus import resolve_verified_external_shards
    from .ottava_labels import compute_file_sha256
    from .split_policy import build_exclude_filter_digest, build_exclusion_filter

    if split_policy_path is None and not allow_no_split_policy:
        raise ValueError(
            "load_es_dataset_records requires split_policy_path (--split-policy) for fail-closed leakage protection. "
            "Pass allow_no_split_policy=True (--allow-no-split-policy) to explicitly opt out."
        )

    ext_dir_path = Path(external_dir) if (include_external and external_dir is not None) else None
    ext_dir_exists = bool(ext_dir_path is not None and ext_dir_path.is_dir())
    ext_manifest_p = (ext_dir_path / "external_corpus_manifest.json") if ext_dir_exists and ext_dir_path is not None else None

    exclusion_filter = None
    if split_policy_path is not None or exclude_works_manifest is not None:
        exclusion_filter = build_exclusion_filter(
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
            manifest_path=manifest_path,
            external_manifest_path=ext_manifest_p,
        )

    # Always verify external corpus manifest/shards upfront when external data is referenced (even on cache hit).
    ext_manifest_sha256 = ""
    verified_ext_shards: List[Path] = []
    if ext_dir_exists and ext_dir_path is not None:
        verified_ext_shards = resolve_verified_external_shards(
            ext_dir_path,
            manifest_path=manifest_path,
            verify_sha256=bool(exclusion_filter is not None),
        )
        assert ext_manifest_p is not None
        ext_manifest_sha256 = compute_file_sha256(ext_manifest_p)

    manifest_text = Path(manifest_path).read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    rows = manifest["rows"]

    train_rows = {r["piece_id"]: r for r in rows if r["split"] == "train"}
    dev_rows = {r["piece_id"]: r for r in rows if r["split"] == "internal_dev"}
    heldout_rows = {r["piece_id"]: r for r in rows if r["split"] in ("heldout_eval", "excluded_overlap")}

    train_wids = {r["canonical_work_id"] for r in train_rows.values()}
    dev_wids = {r["canonical_work_id"] for r in dev_rows.values()}
    heldout_wids = {r["canonical_work_id"] for r in heldout_rows.values()}
    protected_wids = dev_wids | heldout_wids

    assert len(set(train_rows) & (set(dev_rows) | set(heldout_rows))) == 0, "Split piece_id leakage!"
    assert len(train_wids & protected_wids) == 0, f"Work leakage detected: {train_wids & protected_wids}"

    bm_model, bm_extra = load_beat_metre_checkpoint(bm_ckpt_path)
    feat_dim = int(bm_model.config.feature_dim)

    manifest_sha256 = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    split_policy_sha256 = exclusion_filter.split_policy_sha256 if exclusion_filter is not None else ""
    exclude_filter_digest = (
        exclusion_filter.filter_digest
        if exclusion_filter is not None
        else build_exclude_filter_digest()
    )
    cache_fp = {
        "schema_version": 4,
        "manifest_sha256": manifest_sha256,
        "bm_ckpt": str(bm_ckpt_path.resolve()),
        "bm_ckpt_sha256": compute_file_sha256(bm_ckpt_path),
        "m1_cache": str(Path(m1_cache_path).resolve()),
        "m1_cache_sha256": _file_sha256_or_empty(Path(m1_cache_path)),
        "v050_cache_dir": str(Path(v050_cache_dir).resolve()),
        "v050_cache_digest": _dir_inventory_digest(Path(v050_cache_dir)),
        "external_dir": str(ext_dir_path.resolve()) if ext_dir_path is not None else "",
        "external_dir_exists": ext_dir_exists,
        "external_manifest_sha256": ext_manifest_sha256,
        "include_external": bool(include_external),
        "max_single_ts_train_works": int(max_single_ts_train_works),
        "seed": int(seed),
        "split_policy_sha256": split_policy_sha256,
        "exclude_manifest_sha256": exclusion_filter.exclude_manifest_sha256 if exclusion_filter is not None else "",
        "exclude_filter_digest": exclude_filter_digest,
    }
    if trunk_cache_path.is_file():
        fp_matches = False
        try:
            cached = pickle.loads(trunk_cache_path.read_bytes())
            fp_matches = isinstance(cached, dict) and dict(cached.get("fingerprint") or {}) == cache_fp
            has_ext_records = isinstance(cached, dict) and any(
                isinstance(r, Mapping) and not str(r.get("source_kind", "")).startswith("asap")
                for r in cached.get("train_records", ())
            )
            cached_ext_map = (
                _load_external_piece_work_map(verified_ext_shards)
                if (has_ext_records and include_external and ext_dir_exists and verified_ext_shards)
                else None
            )
            tr_r, dv_r = verify_es_trunk_cache_payload(
                cached,
                expected_fp=cache_fp,
                protected_wids=protected_wids,
                dev_rows=dev_rows,
                heldout_wids=heldout_wids,
                train_rows=train_rows,
                heldout_rows=heldout_rows,
                include_external=include_external,
                ext_piece_to_wid=cached_ext_map,
                exclusion_filter=exclusion_filter,
            )
            print(
                f"[ES Data] Loaded trunk cache ({len(tr_r)} train, {len(dv_r)} internal_dev) from {trunk_cache_path}",
                flush=True,
            )
            return tr_r, dv_r, bm_model, bm_extra
        except TrunkCacheVerificationError as exc:
            # Never swallow leakage when the cache claims the active fingerprint, or when rebuild is disallowed.
            if fp_matches or not allow_stale_cache_rebuild:
                raise
            print(f"[ES Data] Rejecting stale trunk cache and rebuilding ({exc})...", flush=True)
        except Exception as exc:
            if not allow_stale_cache_rebuild:
                raise
            print(f"[ES Data] Rebuilding trunk cache ({exc})...", flush=True)

    m1_raw = pickle.loads(Path(m1_cache_path).read_bytes())
    m1_items = m1_raw["items"] if isinstance(m1_raw, dict) and "items" in m1_raw else m1_raw

    anns = load_annotations_json(asap_dir)
    all_entries = list_asap_entries(asap_dir, maestro_dir, annotations=anns)

    raw_train: List[dict] = []
    raw_dev: List[dict] = []

    for e in all_entries:
        if e.piece_id in heldout_rows:
            continue
        is_dev = e.piece_id in dev_rows
        is_tr = e.piece_id in train_rows
        if not (is_dev or is_tr):
            continue
        wid = dev_rows[e.piece_id]["canonical_work_id"] if is_dev else train_rows[e.piece_id]["canonical_work_id"]
        if is_tr:
            assert wid not in protected_wids
            if exclusion_filter is not None and exclusion_filter.is_excluded(wid, asap_train_mode=True):
                continue

        rc = m1_items.get((e.piece_id, "asap_v050_fr"))
        if rc is None:
            continue
        jp = _find_v050_cache_json(v050_cache_dir, e.piece_id)
        if jp is None:
            continue
        piece = load_asap_piece(e, asap_dir, maestro_dir, annotations=anns, load_score_alignment=False)
        if len(piece.beats_sec) < 8:
            continue
        notes, peds, _ = load_cached_transcription(jp)
        notes = sorted(sanitize_note_events(notes), key=lambda n: (n.onset_sec, n.pitch, n.note_id))
        peds = sorted(sanitize_pedal_intervals(peds), key=lambda p: (p.onset_sec, p.offset_sec))
        rec = {
            "piece_id": e.piece_id,
            "work_id": wid,
            "source_kind": "asap_v050_fr",
            "notes": notes,
            "pedals": peds,
            "beats_sec": piece.beats_sec,
            "downbeats_sec": np.asarray(piece.downbeats_sec, dtype=np.float64),
            "time_signatures": piece.time_signatures,
            "pred_grid": rc["pred_grid"],
            "m1_preds": rc["m1_preds"],
        }
        if is_dev:
            raw_dev.append(rec)
        else:
            raw_train.append(rec)

    if include_external and external_dir is not None and external_dir.is_dir():
        ext_pieces = load_external_asap_pieces(
            external_dir,
            manifest_path=manifest_path,
            license_filter="all",
            max_perfs_per_work=4,
            load_score_alignment=False,
            exclude_works_manifest=exclude_works_manifest,
            split_policy_path=split_policy_path,
        )
        for ep in ext_pieces:
            sk = f"ext_{ep.corpus_source}"
            rc = m1_items.get((ep.piece_id, sk))
            if rc is None or len(ep.beats_sec) < 8:
                continue
            wid = canonical_work_id(ep.composer, ep.title)
            assert wid not in protected_wids, f"External work leaked into protected set: {wid}"
            if exclusion_filter is not None and exclusion_filter.is_excluded(wid, asap_train_mode=False):
                continue
            raw_train.append(
                {
                    "piece_id": ep.piece_id,
                    "work_id": wid,
                    "source_kind": sk,
                    "notes": ep.notes,
                    "pedals": ep.pedals,
                    "beats_sec": ep.beats_sec,
                    "downbeats_sec": np.asarray(ep.downbeats_sec, dtype=np.float64),
                    "time_signatures": ep.time_signatures,
                    "pred_grid": rc["pred_grid"],
                    "m1_preds": rc["m1_preds"],
                }
            )

    # Keep ALL multi-TS train works + capped balanced subset of single-TS works for fast, rich ES
    rng = np.random.default_rng(seed)
    multi_train = [r for r in raw_train if len(r["time_signatures"]) > 1]
    single_by_w: Dict[str, List[dict]] = {}
    for r in raw_train:
        if len(r["time_signatures"]) <= 1:
            single_by_w.setdefault(r["work_id"], []).append(r)
    single_wids = sorted(single_by_w.keys())
    if len(single_wids) > max_single_ts_train_works:
        chosen = rng.choice(len(single_wids), size=max_single_ts_train_works, replace=False)
        single_wids = [single_wids[int(i)] for i in sorted(chosen)]
    balanced_train = list(multi_train)
    for wid in single_wids:
        cands = single_by_w[wid]
        if len(cands) > 2:
            pick = rng.choice(len(cands), size=2, replace=False)
            balanced_train.extend(cands[int(i)] for i in pick)
        else:
            balanced_train.extend(cands)

    print(
        f"[ES Data] Extracting BeatMetre trunk activations for {len(balanced_train)} train "
        f"({len(multi_train)} multi-TS) + {len(raw_dev)} dev pieces (anti-leakage verified)...",
        flush=True,
    )

    # Frozen octave head weights for compact octave_probs storage
    _, bparams, _ = nnx.split(bm_model, nnx.Param, ...)
    bpd = nnx.to_pure_dict(bparams)
    oct_k = np.asarray(bpd["octave_head"]["kernel"], dtype=np.float64)
    oct_b = np.asarray(bpd["octave_head"]["bias"], dtype=np.float64)

    def _finalize(raw_list: List[dict], keep_notes: bool, label: str) -> List[dict]:
        t_f = time.perf_counter()
        feats_list: List[np.ndarray] = []
        for r in raw_list:
            pg: BeatGridV2 = r["pred_grid"]
            feats_list.append(
                extract_beat_sync_features(
                    r["notes"], r["pedals"], pg.beats_sec, m1_preds=r["m1_preds"], feature_dim=feat_dim
                )
            )
        print(f"[ES Data] Extracted {label} symbolic features in {time.perf_counter() - t_f:.1f}s; running GPU trunk...", flush=True)
        h_list = compute_trunk_hidden_batched(bm_model, feats_list, batch_size=32)
        out_recs: List[dict] = []
        for idx, (r, h_stitched) in enumerate(zip(raw_list, h_list)):
            pg = r["pred_grid"]
            oct_lg = (h_stitched.astype(np.float64) @ oct_k + oct_b).astype(np.float32)
            # Only compact m1 fields needed by refine_grid_with_beat_metre
            m1_p = r["m1_preds"]
            compact_m1: Dict[str, np.ndarray] = {}
            for mk in ("ts_change_probs", "written_ts_logits", "event_probs", "timeline_origin_sec", "trim_offset_sec"):
                if mk in m1_p:
                    compact_m1[mk] = m1_p[mk]
            rec_out = {
                "idx": idx,
                "piece_id": r["piece_id"],
                "work_id": r["work_id"],
                "source_kind": r["source_kind"],
                "beats_sec": r["beats_sec"],
                "downbeats_sec": r["downbeats_sec"],
                "time_signatures": r["time_signatures"],
                "pred_grid": pg,
                "m1_preds": compact_m1,
                "h": h_stitched,
                "oct_probs": _softmax_np(oct_lg),
                "local_onset_stats": (
                    tuple(arr.astype(np.float32) for arr in _extract_local_beat_onset_stats(pg.beats_sec, r["notes"]))
                    if r.get("notes")
                    else None
                ),
                "notes": r["notes"] if keep_notes else None,
            }
            out_recs.append(rec_out)
        print(f"[ES Data] Finalized {label} ({len(out_recs)} pieces) in {time.perf_counter() - t_f:.1f}s", flush=True)
        return out_recs

    train_records = _finalize(balanced_train, keep_notes=False, label="train")
    dev_records = _finalize(raw_dev, keep_notes=True, label="internal_dev")

    payload = {
        "fingerprint": cache_fp,
        "train_records": train_records,
        "dev_records": dev_records,
    }
    rebuilt_ext_map: Optional[Dict[str, str]] = (
        {
            str(r["piece_id"]): str(r["work_id"])
            for r in train_records
            if not str(r.get("source_kind", "")).startswith("asap")
        }
        if (include_external and ext_dir_exists)
        else None
    )
    verify_es_trunk_cache_payload(
        payload,
        expected_fp=cache_fp,
        protected_wids=protected_wids,
        dev_rows=dev_rows,
        heldout_wids=heldout_wids,
        train_rows=train_rows,
        heldout_rows=heldout_rows,
        include_external=include_external,
        ext_piece_to_wid=rebuilt_ext_map,
        exclusion_filter=exclusion_filter,
    )
    trunk_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = trunk_cache_path.with_suffix(".tmp")
    with tmp_p.open("wb") as f:
        pickle.dump(
            payload,
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp_p.replace(trunk_cache_path)
    print(f"[ES Data] Cached trunk dataset to {trunk_cache_path}", flush=True)
    return train_records, dev_records, bm_model, bm_extra


# ---------------------------------------------------------------------------
# Parallel Evaluation Helpers
# ---------------------------------------------------------------------------
def evaluate_population_candidate_list(
    pool: mp.pool.Pool,
    batch_indices: Sequence[int],
    candidates: Sequence[Tuple[Mapping[str, np.ndarray], Dict[str, Any]]],
    *,
    num_workers: int,
) -> List[Tuple[List[PieceEvalMetrics], float]]:
    """Evaluate a list of `(head_weights, refiner_kw)` candidates across `batch_indices`."""
    if len(candidates) == 1:
        hw, kw = candidates[0]
        tasks = [(idx, hw, kw) for idx in batch_indices]
        metrics_list = pool.map(_es_worker_eval_one, tasks, chunksize=max(1, len(tasks) // max(1, num_workers * 2)))
        mean_rew = float(np.mean([m.reward for m in metrics_list])) if metrics_list else 0.0
        return [(metrics_list, mean_rew)]

    tasks = [(batch_indices, hw, kw) for hw, kw in candidates]
    return pool.map(_es_worker_eval_candidate, tasks, chunksize=1)


def sample_stratified_train_indices(
    train_records: Sequence[dict],
    rng: np.random.Generator,
    *,
    batch_pieces: int = 32,
) -> List[int]:
    """Sample a work-balanced batch (~50% multi-TS works, ~50% single-TS works)."""
    multi_by_w: Dict[str, List[int]] = {}
    single_by_w: Dict[str, List[int]] = {}
    for r in train_records:
        target = multi_by_w if len(r["time_signatures"]) > 1 else single_by_w
        target.setdefault(r["work_id"], []).append(int(r["idx"]))

    m_wids = list(multi_by_w.keys())
    s_wids = list(single_by_w.keys())
    n_m = batch_pieces // 2 if m_wids else 0
    n_s = batch_pieces - n_m

    picks: List[int] = []
    if n_m > 0:
        w_sel = rng.choice(len(m_wids), size=n_m, replace=(n_m > len(m_wids)))
        for wi in w_sel:
            cands = multi_by_w[m_wids[int(wi)]]
            picks.append(cands[int(rng.integers(0, len(cands)))])
    if n_s > 0 and s_wids:
        w_sel = rng.choice(len(s_wids), size=n_s, replace=(n_s > len(s_wids)))
        for wi in w_sel:
            cands = single_by_w[s_wids[int(wi)]]
            picks.append(cands[int(rng.integers(0, len(cands)))])
    return picks


# ---------------------------------------------------------------------------
# Stage A: Refiner Scalar Hyperparameter Search (Frozen Neural Weights)
# ---------------------------------------------------------------------------
def tune_refiner_scalars_stage_a(
    train_pool: mp.pool.Pool,
    train_records: Sequence[dict],
    base_heads: Mapping[str, np.ndarray],
    *,
    num_workers: int,
    eval_pieces: int = 128,
    num_iters: int = 18,
    pop_size: int = 16,
    seed: int = 42,
) -> Tuple[Dict[str, Any], float]:
    """Bounded coordinate + antithetic ES scalar search over `refine_grid_with_beat_metre` knobs."""
    rng = np.random.default_rng(seed + 101)
    fixed_eval = sample_stratified_train_indices(train_records, rng, batch_pieces=min(eval_pieces, len(train_records)))
    best_cfg = clamp_refiner_scalars(default_refiner_scalars())
    _, base_rew = evaluate_population_candidate_list(
        train_pool, fixed_eval, [(base_heads, best_cfg)], num_workers=num_workers
    )[0]
    best_rew = float(base_rew)
    print(f"[Stage A] Base train reward ({len(fixed_eval)} stratified pieces): {best_rew:.5f}", flush=True)

    # Initial fractional perturbation scales per scalar
    rel_sigma = {
        "metre_change_cost": 0.25,
        "boundary_bonus": 0.35,
        "min_dwell_bars": 0.25,
        "strong_boundary_thresh": 0.30,
        "written_ts_change_cost": 0.25,
        "written_ts_min_dwell_bars": 0.25,
        "grouping_weight": 0.25,
        "downbeat_weight": 0.25,
        "bm_wts_weight": 0.25,
        "incomplete_bar_switch_cost": 0.30,
    }

    for it in range(1, num_iters + 1):
        decay = 0.90 ** (it - 1)
        cands_cfg: List[Dict[str, Any]] = [best_cfg]
        half = max(2, pop_size // 2)
        for _ in range(half):
            plus: Dict[str, Any] = {}
            minus: Dict[str, Any] = {}
            for k in REFINER_SCALAR_KEYS:
                lo, hi, _ = REFINER_SCALAR_BOUNDS[k]
                span = max(abs(float(best_cfg[k])), 0.15 * (hi - lo))
                step = float(rng.normal()) * rel_sigma[k] * decay * span
                plus[k] = float(best_cfg[k]) + step
                minus[k] = float(best_cfg[k]) - step
            cands_cfg.append(clamp_refiner_scalars(plus))
            cands_cfg.append(clamp_refiner_scalars(minus))

        results = evaluate_population_candidate_list(
            train_pool,
            fixed_eval,
            [(base_heads, cfg) for cfg in cands_cfg],
            num_workers=num_workers,
        )
        scores = [r[1] for r in results]
        top_i = int(np.argmax(scores))
        if scores[top_i] > best_rew + 1e-5:
            best_rew = float(scores[top_i])
            best_cfg = cands_cfg[top_i]
        print(f"[Stage A] Iter {it:2d}/{num_iters}: best_train_rew={best_rew:.5f}", flush=True)

    return best_cfg, best_rew


# ---------------------------------------------------------------------------
# Stage B: Head-Only Antithetic ES (Frozen Trunk + Octave Head)
# ---------------------------------------------------------------------------
def centered_rank_utilities(scores: Sequence[float]) -> np.ndarray:
    """Standard Salimans et al. (2017) rank-shaped centered utilities in `[-0.5, +0.5]` with exact tie averaging."""
    n = len(scores)
    if n <= 1:
        return np.zeros((n,), dtype=np.float64)
    arr = np.asarray(scores, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty((n,), dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(arr[order[j]] - arr[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * float(i + j - 1)
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return (ranks / float(n - 1)) - 0.5


def head_es_step(
    theta: Dict[str, np.ndarray],
    theta0: Mapping[str, np.ndarray],
    noises: Sequence[Dict[str, np.ndarray]],
    plus_rewards: Sequence[float],
    minus_rewards: Sequence[float],
    adam_m: Dict[str, np.ndarray],
    adam_v: Dict[str, np.ndarray],
    step_idx: int,
    *,
    sigma: float,
    lr: float,
    l2_anchor: float,
) -> Tuple[Dict[str, np.ndarray], float]:
    """Perform one antithetic ES parameter update with rank shaping and Adam + L2 anchor."""
    n_pairs = len(noises)
    all_scores = list(plus_rewards) + list(minus_rewards)
    utils = centered_rank_utilities(all_scores)
    u_diff = utils[:n_pairs] - utils[n_pairs:]  # signed rank advantage for (+eps) over (-eps)

    norm_scale = 1.0 / (2.0 * float(sigma) * max(1, n_pairs))
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    next_theta: Dict[str, np.ndarray] = {}
    sq_drift = 0.0

    for name, w in theta.items():
        g_est = np.zeros_like(w, dtype=np.float64)
        for p_idx, eps_dict in enumerate(noises):
            g_est += float(u_diff[p_idx]) * eps_dict[name].astype(np.float64)
        g_est *= norm_scale
        # Maximize reward => ascend g_est, descend L2 anchor distance to theta0
        g_est -= float(l2_anchor) * (w.astype(np.float64) - theta0[name].astype(np.float64))

        # Adam ascent
        adam_m[name] = beta1 * adam_m[name] + (1.0 - beta1) * g_est
        adam_v[name] = beta2 * adam_v[name] + (1.0 - beta2) * (g_est * g_est)
        m_hat = adam_m[name] / (1.0 - (beta1 ** step_idx))
        v_hat = adam_v[name] / (1.0 - (beta2 ** step_idx))
        w_new = w.astype(np.float64) + float(lr) * m_hat / (np.sqrt(v_hat) + eps)
        next_theta[name] = w_new.astype(np.float32)
        diff = w_new - theta0[name].astype(np.float64)
        sq_drift += float(np.sum(diff * diff))

    return next_theta, math.sqrt(sq_drift)


def train_head_es_stage_b(
    train_pool: mp.pool.Pool,
    dev_pool: mp.pool.Pool,
    train_records: Sequence[dict],
    dev_records: Sequence[dict],
    base_model: BeatMetreTransformerNNX,
    refiner_kw: Mapping[str, Any],
    output_dir: Path,
    *,
    num_workers: int,
    generations: int = 36,
    pairs_per_gen: int = 16,
    batch_pieces: int = 32,
    sigma: float = 0.015,
    lr: float = 0.005,
    l2_anchor: float = 1e-3,
    eval_every: int = 6,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], List[dict]]:
    """Run Stage B head-only antithetic ES optimizing full-piece DP sequence metrics."""
    rng = np.random.default_rng(seed + 202)
    theta0 = extract_head_weights_dict(base_model)
    theta = {k: v.copy() for k, v in theta0.items()}
    adam_m = {k: np.zeros_like(v, dtype=np.float64) for k, v in theta.items()}
    adam_v = {k: np.zeros_like(v, dtype=np.float64) for k, v in theta.items()}

    dev_indices = [int(r["idx"]) for r in dev_records]
    best_theta = {k: v.copy() for k, v in theta.items()}
    init_dev_m, _ = evaluate_population_candidate_list(
        dev_pool, dev_indices, [(best_theta, dict(refiner_kw))], num_workers=num_workers
    )[0]
    best_dev_summary = summarize_piece_metrics(init_dev_m)
    init_dev_summary = dict(best_dev_summary)
    print(
        f"[Stage B] Init internal_dev: db={best_dev_summary['work_db_f1']:.4f} "
        f"grp={best_dev_summary['work_grp']:.4f} wts={best_dev_summary['work_wts']:.4f} "
        f"chg={best_dev_summary['chg_f1']:.4f} multi_chg={best_dev_summary['multi_ts_chg_f1']:.4f} "
        f"prox={best_dev_summary['multi_ts_smooth_prox']:.4f} rew={best_dev_summary['work_reward']:.4f}",
        flush=True,
    )

    history: List[dict] = []
    t_start = time.perf_counter()

    for gen in range(1, generations + 1):
        t_gen = time.perf_counter()
        batch_idx = sample_stratified_train_indices(train_records, rng, batch_pieces=batch_pieces)

        noises: List[Dict[str, np.ndarray]] = []
        cand_list: List[Tuple[Dict[str, np.ndarray], Dict[str, Any]]] = []
        for _ in range(pairs_per_gen):
            eps_d = {k: rng.normal(0.0, 1.0, size=v.shape).astype(np.float32) for k, v in theta.items()}
            noises.append(eps_d)
        # First all +eps then all -eps for clean rank pairing
        for eps_d in noises:
            cand_p = {k: theta[k] + float(sigma) * eps_d[k] for k in theta}
            cand_list.append((cand_p, dict(refiner_kw)))
        for eps_d in noises:
            cand_m = {k: theta[k] - float(sigma) * eps_d[k] for k in theta}
            cand_list.append((cand_m, dict(refiner_kw)))

        res_pop = evaluate_population_candidate_list(pool=train_pool, batch_indices=batch_idx, candidates=cand_list, num_workers=num_workers)
        rews = [r[1] for r in res_pop]
        plus_r = rews[:pairs_per_gen]
        minus_r = rews[pairs_per_gen:]

        theta, l2_norm = head_es_step(
            theta,
            theta0,
            noises,
            plus_r,
            minus_r,
            adam_m,
            adam_v,
            gen,
            sigma=sigma,
            lr=lr,
            l2_anchor=l2_anchor,
        )
        dt_gen = time.perf_counter() - t_gen
        row_log = {
            "gen": gen,
            "mean_pop_reward": float(np.mean(rews)),
            "max_pop_reward": float(np.max(rews)),
            "l2_drift": float(l2_norm),
            "sec": float(dt_gen),
        }

        if gen == 1 or gen % eval_every == 0 or gen == generations:
            # Evaluate current theta on train fixed sample? Evaluate on internal_dev!
            dev_m, _ = evaluate_population_candidate_list(
                dev_pool, dev_indices, [(theta, dict(refiner_kw))], num_workers=num_workers
            )[0]
            dev_sum = summarize_piece_metrics(dev_m)
            row_log["dev"] = dev_sum
            print(
                f"[Stage B] Gen {gen:2d}/{generations} ({dt_gen:.2f}s) | pop_rew={row_log['mean_pop_reward']:.4f} "
                f"drift={l2_norm:.3f} | DEV db={dev_sum['work_db_f1']:.4f} grp={dev_sum['work_grp']:.4f} "
                f"wts={dev_sum['work_wts']:.4f} multi_chg={dev_sum['multi_ts_chg_f1']:.4f} "
                f"prox={dev_sum['multi_ts_smooth_prox']:.4f} rew={dev_sum['work_reward']:.4f}",
                flush=True,
            )
            # Only keep if it beats previous best dev reward without > 0.005 metric drop vs init
            no_reg = (
                dev_sum["work_db_f1"] >= init_dev_m_val(init_dev_summary, "work_db_f1") - 0.005
                and dev_sum["work_grp"] >= init_dev_m_val(init_dev_summary, "work_grp") - 0.005
                and dev_sum["work_wts"] >= init_dev_m_val(init_dev_summary, "work_wts") - 0.005
            )
            if no_reg and dev_sum["work_reward"] > best_dev_summary["work_reward"] + 1e-5:
                best_dev_summary = dev_sum
                best_theta = {k: v.copy() for k, v in theta.items()}
                best_model = apply_head_weights_to_model(base_model, best_theta)
                save_beat_metre_checkpoint(
                    output_dir / "beat_metre_es_best.pkl",
                    best_model,
                    bm_cfg_fp32(base_model),
                    {
                        "es_stage": "stage_b_heads",
                        "gen": gen,
                        "dev_summary": best_dev_summary,
                        "refiner_config": dict(refiner_kw),
                    },
                )
        else:
            print(
                f"[Stage B] Gen {gen:2d}/{generations} ({dt_gen:.2f}s) | pop_rew={row_log['mean_pop_reward']:.4f} drift={l2_norm:.3f}",
                flush=True,
            )
        history.append(row_log)

    print(f"[Stage B] Finished {generations} generations in {time.perf_counter() - t_start:.1f}s", flush=True)
    return best_theta, best_dev_summary, history


def init_dev_m_val(summary: Mapping[str, float], key: str) -> float:
    return float(summary.get(key, 0.0))


def bm_cfg_fp32(model: BeatMetreTransformerNNX) -> BeatMetreConfig:
    return dataclasses.replace(model.config, compute_dtype="float32")


# ---------------------------------------------------------------------------
# CLI Entrypoint (Orchestrates Pools BEFORE JAX GPU Initialization!)
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="BeatMetre Post-DP Sequence Tuning & Antithetic ES Prototype.")
    p.add_argument("--manifest", type=Path, default=Path("scorer/results/m2/asap_splits_manifest.json"))
    p.add_argument("--asap-dir", type=Path, default=Path("/home/knielsen/code/ml/datasets/asap-dataset"))
    p.add_argument("--maestro-dir", type=Path, default=Path("/home/knielsen/code/ml/datasets/maestro-v3.0.0"))
    p.add_argument("--v050-cache", type=Path, default=Path("/home/knielsen/.cache/audio-to-midi-scorer/transcriptions_v050_fr"))
    p.add_argument("--external-dir", type=Path, default=Path("/home/knielsen/code/ml/datasets/external_aligned/compiled_v1"))
    p.add_argument("--m1-cache", type=Path, default=Path("scorer/results/m2/beat_metre_v4b_v040_run/m1_precompute_cache.pkl"))
    p.add_argument("--bm-ckpt", type=Path, default=Path("scorer/results/m2/beat_metre_v4b_v040_run/beat_metre_best.pkl"))
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/beat_metre_v4_es_run"))
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--stage-a-iters", type=int, default=18)
    p.add_argument("--stage-a-eval-pieces", type=int, default=128)
    p.add_argument("--generations", type=int, default=36)
    p.add_argument("--pairs-per-gen", type=int, default=16)
    p.add_argument("--batch-pieces", type=int, default=32)
    p.add_argument("--sigma", type=float, default=0.015)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--l2-anchor", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=6)
    p.add_argument("--max-single-works", type=int, default=240)
    p.add_argument("--no-external", action="store_true")
    p.add_argument("--split-policy", type=Path, default=None, help="Fail-closed split_policy.json path enforcing cross-corpus work exclusions (required unless --allow-no-split-policy).")
    p.add_argument("--allow-no-split-policy", action="store_true", help="Explicitly opt out of requiring --split-policy.")
    p.add_argument("--exclude-works-manifest", type=Path, default=None, help="Optional excluded-works manifest (reserved_dev_8vb_manifest.json or ext_stress_v2_manifest.json).")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trunk_cache = args.output_dir / "es_trunk_cache.pkl"

    # Load datasets & extract/load trunk hidden features
    train_records, dev_records, bm_model, _bm_extra = load_es_dataset_records(
        manifest_path=args.manifest,
        asap_dir=args.asap_dir,
        maestro_dir=args.maestro_dir,
        v050_cache_dir=args.v050_cache,
        external_dir=None if args.no_external else args.external_dir,
        m1_cache_path=args.m1_cache,
        bm_ckpt_path=args.bm_ckpt,
        trunk_cache_path=trunk_cache,
        include_external=not args.no_external,
        max_single_ts_train_works=int(args.max_single_works),
        seed=int(args.seed),
        split_policy_path=args.split_policy,
        exclude_works_manifest=args.exclude_works_manifest,
        allow_no_split_policy=bool(args.allow_no_split_policy),
    )

    # Verify exact linearity identity: Head(h_stitched) == _predict_beat_metre_from_feats(feats)
    if dev_records:
        pg0 = dev_records[0]["pred_grid"]
        f0 = extract_beat_sync_features(
            dev_records[0]["notes"], [], pg0.beats_sec, m1_preds=dev_records[0]["m1_preds"], feature_dim=int(bm_model.config.feature_dim)
        )
        # Note: dev_records didn't store pedals so verify with zero-pedal features against trunk forward on same feats:
        h0_check = compute_trunk_hidden_stitched(bm_model, f0, batch_size=4)
        pred_full0 = _predict_beat_metre_from_feats(bm_model, f0, batch_size=4)
        pred_head0 = apply_head_weights_numpy(h0_check, extract_head_weights_dict(bm_model), pred_full0["octave_probs"])
        max_diff = max(
            float(np.max(np.abs(pred_head0["downbeat_logits"] - pred_full0["downbeat_logits"]))),
            float(np.max(np.abs(pred_head0["grouping_logits"] - pred_full0["grouping_logits"]))),
            float(np.max(np.abs(pred_head0["written_ts_logits"] - pred_full0["written_ts_logits"]))),
        )
        print(f"[ES Verify] Max trunk-head stitch logit diff: {max_diff:.2e}", flush=True)
        assert max_diff < 1e-3, f"Trunk-head identity check failed: max_diff={max_diff}"

    if not train_records or not dev_records:
        raise RuntimeError(
            f"ES dataset requires non-empty train ({len(train_records)}) and internal_dev ({len(dev_records)}) pools; "
            f"verify m1_cache={args.m1_cache} contains asap_v050_fr entries and v050_cache={args.v050_cache} exists."
        )

    # Ensure spawned worker processes see M2_ES_CPU_WORKER=1 at import time (zero GPU VRAM in workers!)
    os.environ["M2_ES_CPU_WORKER"] = "1"
    n_workers = max(1, int(args.num_workers))
    spawn_ctx = mp.get_context("spawn")
    train_pool = spawn_ctx.Pool(processes=n_workers, initializer=_es_worker_init, initargs=(train_records,))
    dev_pool = spawn_ctx.Pool(processes=min(n_workers, len(dev_records)), initializer=_es_worker_init, initargs=(dev_records,))

    try:
        base_heads = extract_head_weights_dict(bm_model)
        base_cfg = clamp_refiner_scalars(default_refiner_scalars())
        dev_indices = [int(r["idx"]) for r in dev_records]

        base_dev_m, _ = evaluate_population_candidate_list(
            dev_pool, dev_indices, [(base_heads, base_cfg)], num_workers=n_workers
        )[0]
        base_dev_sum = summarize_piece_metrics(base_dev_m)
        print(f"[Baseline internal_dev] {json.dumps(base_dev_sum)}", flush=True)

        # Stage A: Scalar tuning with frozen neural weights
        best_cfg_a, train_rew_a = tune_refiner_scalars_stage_a(
            train_pool,
            train_records,
            base_heads,
            num_workers=n_workers,
            eval_pieces=int(args.stage_a_eval_pieces),
            num_iters=int(args.stage_a_iters),
            seed=int(args.seed),
        )
        stage_a_dev_m, _ = evaluate_population_candidate_list(
            dev_pool, dev_indices, [(base_heads, best_cfg_a)], num_workers=n_workers
        )[0]
        stage_a_dev_sum = summarize_piece_metrics(stage_a_dev_m)
        print(f"[Stage A internal_dev] {json.dumps(stage_a_dev_sum)}", flush=True)
        print(f"[Stage A scalars] {json.dumps(best_cfg_a)}", flush=True)

        # Choose starting refiner config for Stage B: use Stage A ONLY if it beat Baseline on dev without regressing
        use_a_for_b = (
            stage_a_dev_sum["work_reward"] > base_dev_sum["work_reward"] + 1e-5
            and stage_a_dev_sum["work_db_f1"] >= base_dev_sum["work_db_f1"] - 0.005
            and stage_a_dev_sum["work_grp"] >= base_dev_sum["work_grp"] - 0.005
            and stage_a_dev_sum["work_wts"] >= base_dev_sum["work_wts"] - 0.005
        )
        ref_cfg_for_b = best_cfg_a if use_a_for_b else base_cfg

        # Stage B: Head-only Antithetic ES
        best_theta_b, stage_b_dev_sum, stage_b_hist = train_head_es_stage_b(
            train_pool,
            dev_pool,
            train_records,
            dev_records,
            bm_model,
            ref_cfg_for_b,
            args.output_dir,
            num_workers=n_workers,
            generations=int(args.generations),
            pairs_per_gen=int(args.pairs_per_gen),
            batch_pieces=int(args.batch_pieces),
            sigma=float(args.sigma),
            lr=float(args.lr),
            l2_anchor=float(args.l2_anchor),
            eval_every=int(args.eval_every),
            seed=int(args.seed),
        )

        promoted_stage_a = bool(use_a_for_b)
        promoted_stage_b = bool(
            stage_b_dev_sum["work_reward"] > max(base_dev_sum["work_reward"], stage_a_dev_sum["work_reward"]) + 1e-5
            and stage_b_dev_sum["work_db_f1"] >= base_dev_sum["work_db_f1"] - 0.005
            and stage_b_dev_sum["work_grp"] >= base_dev_sum["work_grp"] - 0.005
            and stage_b_dev_sum["work_wts"] >= base_dev_sum["work_wts"] - 0.005
        )

        summary = {
            "baseline_dev": base_dev_sum,
            "baseline_scalars": base_cfg,
            "stage_a_train_reward": train_rew_a,
            "stage_a_dev": stage_a_dev_sum,
            "stage_a_scalars": best_cfg_a,
            "stage_b_dev": stage_b_dev_sum,
            "stage_b_scalars_used": ref_cfg_for_b,
            "promoted_stage_a": promoted_stage_a,
            "promoted_stage_b": promoted_stage_b,
            "stage_b_history": stage_b_hist,
        }
        (args.output_dir / "es_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[ES Done] promoted_stage_a={promoted_stage_a}, promoted_stage_b={promoted_stage_b} | "
            f"Summary written to {args.output_dir / 'es_summary.json'}",
            flush=True,
        )
    finally:
        train_pool.close()
        train_pool.join()
        dev_pool.close()
        dev_pool.join()


if __name__ == "__main__":
    main()

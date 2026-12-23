"""Hygiene-hardened multi-genre dev cohort evaluator and aggregation helpers.

Pure-CPU module: zero top-level `jax`, `flax`, `pyarrow`, or `mido` imports.
Enforces exact dev cohort counts (`EXPECTED_COUNTS`) and fails closed on sealed holdout paths.
"""

from __future__ import annotations

import collections
import json
import math
import pathlib
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ...types import NoteEvent, PedalInterval
from ..diagnostics import work_level_bootstrap_ci
from .gangqinpu import load_gangqinpu_val_items
from .pop909_jtd import (
    PROHIBITED_PATH_SUBSTRINGS,
    assert_safe_corpus_path,
    load_jtd_beats_and_downbeats,
    load_pop909_beats_and_downbeats,
    parse_midi_note_events,
    sha256_file,
)

PathLike = Union[str, pathlib.Path]

EXPECTED_COUNTS: Dict[str, int] = {
    "carve80": 909,
    "pop909_dev": 90,
    "jtd_dev_strict": 84,
    "gqp_val": 390,
}

EXPECTED_GROUP_COUNTS: Dict[str, int] = {
    "carve80_g80": 80,
    "carve80_work_clean": 104,
    "pop909_dev_artists": 33,
    "jtd_dev_strict_pianists": 3,
    "gqp_val_score_groups": 336,
}

EMISSION_KEYS: Tuple[str, ...] = (
    "event_probs",
    "event_logits",
    "ibi_probs",
    "ibi_probs_55",
    "phase_sc",
    "subframe",
    "subbeat_probs",
    "grouping_logits",
    "written_ts_logits",
    "ts_change_probs",
    "timeline_origin_sec",
)

RATIO_TARGETS: Tuple[Tuple[str, float], ...] = (
    ("1/3", 1.0 / 3.0),
    ("1/2", 0.5),
    ("2/3", 2.0 / 3.0),
    ("1", 1.0),
    ("3/2", 1.5),
    ("2", 2.0),
    ("3", 3.0),
)
RATIO_LOG2_TOL = 0.20
RATIO_CLASSES: Tuple[str, ...] = (
    "1/3",
    "1/2",
    "2/3",
    "1x_ok",
    "1x_low_cmlt",
    "3/2",
    "2",
    "3",
    "other",
)

MIXED_METRE_MIN_FRAC = 0.20
BAD_BM_DB_F1_THRESH = 45.0
CMLT_PASS_THRESH = 50.0
CMLT_HIGH_THRESH = 80.0
FLIP_LOG2_THRESH = 0.70

# Canonical `work_clean` alias table for duplicate spellings inside carve80.
# Distinct movements/works that were lumped into multi-work `g80` super-groups
# (notably the 11 work_ids inside `g:beethoven::piano_sonatas_13-4`) stay distinct,
# while true spelling variants of the same movement merge cleanly.
WORK_CLEAN_ALIASES: Dict[str, str] = {
    # g:beethoven::piano_sonatas_13-4 (11 raw -> 8 canonical works)
    "frédéric chopin::ballade no. 2 op. 38": "chopin::ballades_2",
    "frederic chopin::ballade no. 2 op. 38": "chopin::ballades_2",
    "ludwig van beethoven::piano sonata no. 13 in e flat major, op. 27 no.1: ii. allegro molto e vivace": "beethoven::piano_sonatas_13-2",
    "ludwig van beethoven::piano sonata no.13 in e flat, op.27 no.1 2. allegro molto e vivace": "beethoven::piano_sonatas_13-2",
    "ludwig van beethoven::piano sonata no. 13 in e flat major, op. 27 no.1: iii. adagio con espressione": "beethoven::piano_sonatas_13-3",
    "ludwig van beethoven::piano sonata no.13 in e flat, op.27 no.1 3. adagio con espressione": "beethoven::piano_sonatas_13-3",
    # g:johann sebastian bach::english suite no. 3... (8 raw -> 7 canonical works)
    "johann sebastian bach::english suite no. 3 in g minor, bwv 808: i. prélude": "bach::english_suite_3_bwv808_1_prelude",
    "johann sebastian bach::english suite no.3 in g minor, bwv 808 1. prélude": "bach::english_suite_3_bwv808_1_prelude",
    # g:ludwig van beethoven::piano sonata no. 4... op. 7 (4 raw -> 2 canonical works)
    'ludwig van beethoven::piano sonata no. 4 in e-flat major, op. 7 "grand" ii. largo, con gran espressione': "beethoven::piano_sonatas_4-2",
    "ludwig van beethoven::piano sonata no. 4 in e-flat major, op. 7: 2. largo, con gran espressione": "beethoven::piano_sonatas_4-2",
    'ludwig van beethoven::piano sonata no. 4 in e-flat major, op. 7 "grand" iii. allegro': "beethoven::piano_sonatas_4-3",
    "ludwig van beethoven::piano sonata no. 4 in e-flat major, op. 7: iii. allegro": "beethoven::piano_sonatas_4-3",
    # g:mozart::piano_sonatas_12-1 (6 raw -> 2 canonical works)
    "wolfgang amadeus mozart::piano sonata no.12 in f, k.332 1. allegro": "mozart::piano_sonatas_12-1",
    "wolfgang amadeus mozart::piano sonata no.12 in f, k.332: 1. allegro": "mozart::piano_sonatas_12-1",
    "wolfgang amadeus mozart::piano sonata no.12 in f, k.332 2. adagio": "mozart::piano_sonatas_12-2",
    "wolfgang amadeus mozart::piano sonata no.12 in f, k.332: 2. adagio": "mozart::piano_sonatas_12-2",
    # 9 single-movement duplicate-spelling groups (stay merged into 1 canonical work each)
    "frederic chopin::12 études, op. 25 no. 2 in f minor": "chopin::etudes_op_25_2",
    "claude debussy::preludes, book 1: no. 5. les collines d'anacapri": "debussy::preludes_b1_5_les_collines_danacapri",
    "claude debussy::préludes, book 1, l. 117 no. 5, les collines d'anacapri": "debussy::preludes_b1_5_les_collines_danacapri",
    "franz joseph haydn::partita in g major, hob.xvi:6 1. allegro (g major)": "haydn::keyboard_sonatas_6-1",
    "franz liszt::annees de pelerinage, 2nd year, italy supplement, s162/r10: venezia e napoli: no. 1. gondoliera (gondolier's song)": "liszt::annees_de_pelerinage_2_1_gondoliera",
    'franz liszt::années de pèlerinage, 2nd year, s. 162 "italy supplement" no. 1. gondoliera (gondolier\'s song)': "liszt::annees_de_pelerinage_2_1_gondoliera",
    'franz schubert::piano sonata no. 15 in c major, d. 840 "reliquie" i. moderato': "schubert::piano_sonata_15_d840_1",
    "franz schubert::piano sonata no.15 in c, d.840: 1. moderato": "schubert::piano_sonata_15_d840_1",
    "frederic chopin::nocturne no.2 in e flat major, op.9 no.2": "chopin::nocturne_op_9_2",
    "frederic chopin::nocturnes, op.9 2. andante (e-flat major)": "chopin::nocturne_op_9_2",
    "ludwig van beethoven::piano sonata no. 25 in g major, op. 79: ii. andante": "beethoven::piano_sonatas_25-2",
    "ludwig van beethoven::piano sonata no.25 in g, op.79 2. andante": "beethoven::piano_sonatas_25-2",
    "sergei rachmaninoff::13 preludes, op. 32 no. 10 in b minor: lento": "rachmaninoff::preludes_op_32_10",
    "sergei rachmaninoff::seven preludes from op. 32: no. 10 in b minor, lento": "rachmaninoff::preludes_op_32_10",
    "wolfgang amadeus mozart::piano sonata no. 10 in c major, k. 330: i. allegro moderato": "mozart::piano_sonatas_10-1",
    "wolfgang amadeus mozart::piano sonata no. 10 in c major, k.330 1. allegro moderato": "mozart::piano_sonatas_10-1",
}


def assert_expected_counts(
    counts_by_dataset: Mapping[str, int],
    *,
    expected: Mapping[str, int] = EXPECTED_COUNTS,
    require_all: bool = True,
) -> None:
    """Fail closed when cohort counts shrink, expand, or omit expected datasets."""
    extra = sorted(set(counts_by_dataset) - set(expected))
    if extra:
        raise ValueError(f"Unexpected dataset(s) in evaluation cohort: {extra}")
    if require_all:
        missing = sorted(set(expected) - set(counts_by_dataset))
        if missing:
            raise ValueError(f"Missing expected dataset(s) in evaluation cohort: {missing}")
    mismatches = {
        ds: (int(counts_by_dataset[ds]), int(expected[ds]))
        for ds in sorted(counts_by_dataset)
        if int(counts_by_dataset[ds]) != int(expected[ds])
    }
    if mismatches:
        detail = ", ".join(f"{ds}: got {got} != expected {exp}" for ds, (got, exp) in mismatches.items())
        raise ValueError(f"Evaluation cohort count mismatch ({detail})")


def verify_frozen_pins(pins: Mapping[PathLike, str]) -> Dict[str, str]:
    """Verify explicit SHA-256 pins via streaming hashing (rejecting sealed holdout paths)."""
    verified: Dict[str, str] = {}
    for raw_p, expected in pins.items():
        p = assert_safe_corpus_path(raw_p)
        if not p.is_file():
            raise FileNotFoundError(f"Frozen pin file missing: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"SHA-256 pin mismatch for {p}: expected {expected}, got {actual}")
        verified[str(p)] = actual
    return verified


def assert_finite_array(arr: Any, label: str) -> None:
    """Fail closed on NaN or Inf values in numeric arrays."""
    a = np.asarray(arr)
    if a.dtype.kind in ("f", "c") and a.size > 0:
        if not bool(np.all(np.isfinite(a))):
            n_bad = int(np.sum(~np.isfinite(a)))
            raise RuntimeError(f"Non-finite values detected in {label}: {n_bad}/{a.size}")


def assert_finite_emissions(em: Mapping[str, Any], label: str) -> None:
    """Fail closed on non-finite values in any emission array."""
    for k, v in em.items():
        if v is None:
            continue
        assert_finite_array(v, f"{label}.emissions[{k}]")


def normalize_work_id_basic(work_id: str) -> str:
    """Normalize `work_id` via `scorer.m2.split_policy.normalize_work_id` when available, else clean lower."""
    raw = str(work_id or "").strip()
    try:
        from ..split_policy import normalize_work_id

        return str(normalize_work_id(raw))
    except Exception:
        if "::" in raw:
            c, t = raw.split("::", 1)
            return f"{' '.join(c.strip().lower().split())}::{' '.join(t.strip().lower().split())}"
        return " ".join(raw.lower().split())


def canonicalize_work_clean(work_id: str) -> str:
    """Map raw `work_id` to canonical `work_clean` identifier (104 works on carve80)."""
    norm = normalize_work_id_basic(work_id)
    if norm in WORK_CLEAN_ALIASES:
        return WORK_CLEAN_ALIASES[norm]
    norm_sp = " ".join(norm.split())
    return WORK_CLEAN_ALIASES.get(norm_sp, norm_sp)


def _median_ibi_sec(beats_sec: Sequence[float]) -> Optional[float]:
    b = np.asarray(beats_sec, dtype=np.float64).reshape(-1)
    if b.size < 2:
        return None
    b = np.sort(b[np.isfinite(b)])
    if b.size < 2:
        return None
    dt = np.diff(b)
    dt = dt[dt > 1e-4]
    if dt.size == 0:
        return None
    med = float(np.median(dt))
    if not math.isfinite(med) or med <= 1e-4:
        return None
    return med


def tempo_bin_from_bpm(gt_bpm: Optional[float]) -> str:
    if gt_bpm is None or not math.isfinite(float(gt_bpm)) or float(gt_bpm) <= 0.0:
        return "unknown"
    bpm = float(gt_bpm)
    if bpm < 80.0:
        return "slow"
    if bpm > 130.0:
        return "fast"
    return "mid"


def classify_nearest_ratio_error(
    gt_beats_sec: Sequence[float],
    pred_beats_sec: Sequence[float],
    cmlt_pct: float,
    *,
    tol_log2: float = RATIO_LOG2_TOL,
) -> Tuple[str, Optional[float], Optional[float]]:
    """Classify `ratio = pred_med_ibi / gt_med_ibi` into nearest target in `{1/3, 1/2, 2/3, 1, 3/2, 2, 3, other}`.

    When nearest target is `1` (within `tol_log2`), splits into `1x_ok` (`CMLt >= 50%`)
    vs `1x_low_cmlt` (`CMLt < 50%`).
    """
    gt_med = _median_ibi_sec(gt_beats_sec)
    pred_med = _median_ibi_sec(pred_beats_sec)
    if gt_med is None or pred_med is None:
        return "other", None, None
    ratio = float(pred_med / gt_med)
    if not math.isfinite(ratio) or ratio <= 0.0:
        return "other", None, None

    best_lbl = "other"
    best_err = float("inf")
    for lbl, tgt in RATIO_TARGETS:
        err = abs(math.log2(ratio / tgt))
        if err < best_err:
            best_err = err
            best_lbl = lbl

    if best_err > tol_log2:
        return "other", ratio, best_err
    if best_lbl == "1":
        if not math.isfinite(float(cmlt_pct)):
            raise RuntimeError(f"Non-finite cmlt_pct={cmlt_pct!r}")
        return ("1x_ok" if float(cmlt_pct) >= CMLT_PASS_THRESH else "1x_low_cmlt"), ratio, best_err
    return best_lbl, ratio, best_err


def measure_local_flip_rate(
    beats_sec: Sequence[float],
    *,
    block_sec: float = 5.0,
    thresh_log2: float = FLIP_LOG2_THRESH,
) -> Dict[str, Any]:
    """Compute 5s-block median IBI local flip diagnostics."""
    b = np.asarray(beats_sec, dtype=np.float64).reshape(-1)
    b = np.sort(b[np.isfinite(b)])
    empty = {
        "n_blocks": 0,
        "range_log2": 0.0,
        "max_step_log2": 0.0,
        "n_steps_ge_070": 0,
        "range_flip_070": False,
        "range_flip_100": False,
        "step_flip_070": False,
        "roll5_step_flip_070": False,
    }
    if b.size < 4:
        return empty
    dt = np.diff(b)
    valid = dt > 1e-4
    dt = dt[valid]
    mids = 0.5 * (b[:-1] + b[1:])[valid]
    if dt.size < 3:
        return empty

    blk_idx = np.floor((mids - float(b[0])) / float(block_sec)).astype(np.int64)
    by_blk: Dict[int, List[float]] = collections.defaultdict(list)
    for bi, d in zip(blk_idx, dt):
        by_blk[int(bi)].append(float(d))
    meds = [float(np.median(by_blk[k])) for k in sorted(by_blk) if len(by_blk[k]) >= 2]

    roll5_flip = False
    if dt.size >= 10:
        w = 5
        rm = np.asarray(
            [float(np.median(dt[i : i + w])) for i in range(0, dt.size - w + 1)],
            dtype=np.float64,
        )
        adj = np.abs(np.log2(rm[w:] / rm[:-w])) if rm.size > w else np.zeros((0,), dtype=np.float64)
        roll5_flip = bool(adj.size > 0 and float(np.max(adj)) >= thresh_log2)

    if len(meds) < 2:
        out = dict(empty)
        out["n_blocks"] = len(meds)
        out["roll5_step_flip_070"] = roll5_flip
        return out

    arr = np.asarray(meds, dtype=np.float64)
    steps = np.abs(np.log2(arr[1:] / arr[:-1]))
    rng_l2 = float(np.log2(np.max(arr) / np.min(arr)))
    stp_l2 = float(np.max(steps))
    n_steps = int(np.sum(steps >= thresh_log2))
    return {
        "n_blocks": int(arr.size),
        "range_log2": round(rng_l2, 4),
        "max_step_log2": round(stp_l2, 4),
        "n_steps_ge_070": n_steps,
        "range_flip_070": bool(rng_l2 >= thresh_log2),
        "range_flip_100": bool(rng_l2 >= 1.00),
        "step_flip_070": bool(stp_l2 >= thresh_log2),
        "roll5_step_flip_070": roll5_flip,
    }


def classify_mixed_metre(
    ts_entries: Sequence[Tuple[float, str, int]],
    gt_downbeats_trim: Sequence[float],
    dur_sec: float,
    *,
    min_frac: float = MIXED_METRE_MIN_FRAC,
) -> Dict[str, Any]:
    """Tag `is_mixed_metre=True` when >=2 distinct TS labels each cover >= `min_frac` of bars."""
    if not ts_entries:
        return {
            "primary_ts_clean": None,
            "dominant_ts_raw": None,
            "is_mixed_metre": False,
            "gt_bpb": None,
            "ts_bar_fractions": {},
            "weight_mode": "none",
        }
    entries = sorted(
        [(float(t), str(lbl), int(bpb)) for t, lbl, bpb in ts_entries if lbl],
        key=lambda x: x[0],
    )
    if not entries:
        return {
            "primary_ts_clean": None,
            "dominant_ts_raw": None,
            "is_mixed_metre": False,
            "gt_bpb": None,
            "ts_bar_fractions": {},
            "weight_mode": "none",
        }

    ts_times = np.asarray([e[0] for e in entries], dtype=np.float64)
    ts_labels = [e[1] for e in entries]
    ts_bpbs = [e[2] for e in entries]

    weights: collections.Counter[str] = collections.Counter()
    bpb_weights: collections.Counter[int] = collections.Counter()
    dbs = np.asarray(gt_downbeats_trim, dtype=np.float64).reshape(-1)
    dbs = dbs[np.isfinite(dbs)]

    if dbs.size >= 1:
        weight_mode = "downbeat_bars"
        idxs = np.clip(np.searchsorted(ts_times, dbs, side="right") - 1, 0, len(entries) - 1)
        for i in idxs:
            weights[ts_labels[int(i)]] += 1
            bpb_weights[ts_bpbs[int(i)]] += 1
    elif float(dur_sec) > 0.0:
        weight_mode = "duration_sec"
        d_end = float(dur_sec)
        for k, (t_s, lbl, bpb) in enumerate(entries):
            t_e = float(entries[k + 1][0]) if (k + 1 < len(entries)) else d_end
            span = max(0.0, min(d_end, t_e) - max(0.0, t_s))
            if span > 0.0:
                weights[lbl] += span
                bpb_weights[bpb] += span
        if sum(weights.values()) <= 0.0:
            weight_mode = "entry_count"
            for _t, lbl, bpb in entries:
                weights[lbl] += 1
                bpb_weights[bpb] += 1
    else:
        weight_mode = "entry_count"
        for _t, lbl, bpb in entries:
            weights[lbl] += 1
            bpb_weights[bpb] += 1

    total = float(sum(weights.values()))
    fracs = {
        lbl: round(float(w) / total, 4)
        for lbl, w in sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
    }
    dom_ts = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    dom_bpb = sorted(bpb_weights.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    major = [lbl for lbl, w in weights.items() if (float(w) / total) >= min_frac]
    is_mixed = len(major) >= 2
    return {
        "primary_ts_clean": "mixed_metre" if is_mixed else dom_ts,
        "dominant_ts_raw": dom_ts,
        "is_mixed_metre": is_mixed,
        "gt_bpb": int(dom_bpb),
        "ts_bar_fractions": fracs,
        "weight_mode": weight_mode,
    }


def _interpolate_double_beats(beats: np.ndarray) -> np.ndarray:
    b = np.sort(np.asarray(beats, dtype=np.float64).reshape(-1))
    if b.size < 2:
        return b
    out = np.empty(2 * b.size - 1, dtype=np.float64)
    out[0::2] = b
    out[1::2] = 0.5 * (b[:-1] + b[1:])
    return out


def _subsample_beats(beats: np.ndarray, step: int) -> List[np.ndarray]:
    b = np.sort(np.asarray(beats, dtype=np.float64).reshape(-1))
    return [b[off::step] for off in range(step) if b[off::step].size >= 2]


def build_accl_candidates(
    gt_beats_trim: Sequence[float],
    gt_downbeats_trim: Sequence[float],
    *,
    dataset: str,
    primary_ts_clean: Optional[str],
    gt_bpm: Optional[float],
    octave_ambig_flag: bool = False,
    strict_only: bool = False,
) -> List[Tuple[str, np.ndarray]]:
    """Build musically valid on-beat alternative GT beat grids for `AccL-CMLt` (no 180-deg offbeats)."""
    gt_b = np.sort(np.asarray(gt_beats_trim, dtype=np.float64).reshape(-1))
    gt_db = np.sort(np.asarray(gt_downbeats_trim, dtype=np.float64).reshape(-1))
    cands: List[Tuple[str, np.ndarray]] = [("strict_1x", gt_b)]
    if gt_b.size < 2:
        return cands

    ts = str(primary_ts_clean or "").strip()
    bpm = float(gt_bpm) if (gt_bpm is not None and math.isfinite(float(gt_bpm))) else 0.0

    allow_2x = False
    allow_05x = False
    reason_2x = ""
    reason_05x = ""

    if (not strict_only and ts in ("2/2", "4/4")) or (strict_only and ts == "2/2"):
        allow_2x = True
        allow_05x = True
        reason_2x = "ts_2_2_4_4_2x"
        reason_05x = "ts_2_2_4_4_05x"
    if (not strict_only and ts in ("6/4", "3/4")) or (strict_only and ts == "6/4"):
        allow_2x = True
        if not reason_2x:
            reason_2x = "ts_6_4_3_4_2x"
        if ts == "6/4":
            allow_05x = True
            if not reason_05x:
                reason_05x = "ts_6_4_05x"
    if dataset == "pop909_dev" and octave_ambig_flag:
        allow_2x = True
        reason_2x = reason_2x or "pop909_oct_ambig_2x"
        if ts != "3/4":
            allow_05x = True
            reason_05x = reason_05x or "pop909_oct_ambig_05x"
    if ts == "3/4":
        allow_05x = False

    if allow_2x:
        dbl = _interpolate_double_beats(gt_b)
        if dbl.size >= 2:
            cands.append((reason_2x, dbl))
    if allow_05x and gt_db.size >= 1:
        anchored_phases: Set[int] = set()
        for db_t in gt_db:
            idx = int(np.searchsorted(gt_b, float(db_t)))
            best_i = -1
            best_d = 1e-3
            for cand_i in (idx - 1, idx):
                if 0 <= cand_i < gt_b.size:
                    d = abs(float(gt_b[cand_i]) - float(db_t))
                    if d <= best_d:
                        best_d = d
                        best_i = cand_i
            if best_i >= 0:
                anchored_phases.add(best_i % 2)
        for ph in sorted(anchored_phases):
            sub = gt_b[ph::2]
            if sub.size >= 2:
                cands.append((f"{reason_05x}_ph{ph}", sub))

    if ts in ("3/8", "3/4") and bpm > 170.0:
        if gt_db.size >= 2:
            cands.append(("fast_triple_bar_3x_db", gt_db))
        else:
            for ph, sub in enumerate(_subsample_beats(gt_b, 3)):
                cands.append((f"fast_triple_bar_3x_ph{ph}", sub))

    return cands


def compute_accl_cmlt(
    gt_beats_trim: Sequence[float],
    gt_downbeats_trim: Sequence[float],
    pred_beats_sec: Sequence[float],
    *,
    dataset: str,
    primary_ts_clean: Optional[str],
    gt_bpm: Optional[float],
    octave_ambig_flag: bool = False,
    beat_metrics_fn: Optional[Callable[[Sequence[float], Sequence[float]], Tuple[float, float, float]]] = None,
    strict_cmlt_pct: Optional[float] = None,
    strict_only: bool = False,
) -> Tuple[float, str]:
    """Compute `AccL-CMLt` (%) and the winning rule label."""
    if beat_metrics_fn is None:
        from ...eval import _beat_metrics

        beat_metrics_fn = _beat_metrics

    pb = np.asarray(pred_beats_sec, dtype=np.float64).reshape(-1)
    gt_b = np.asarray(gt_beats_trim, dtype=np.float64).reshape(-1)
    if gt_b.size < 2 or pb.size < 2:
        return 0.0, "strict_1x"

    cands = build_accl_candidates(
        gt_b,
        gt_downbeats_trim,
        dataset=dataset,
        primary_ts_clean=primary_ts_clean,
        gt_bpm=gt_bpm,
        octave_ambig_flag=octave_ambig_flag,
        strict_only=strict_only,
    )
    best_cmlt = (
        float(strict_cmlt_pct)
        if strict_cmlt_pct is not None
        else 100.0 * float(beat_metrics_fn(gt_b, pb)[1])
    )
    best_rule = "strict_1x"
    for rule, alt in cands:
        if rule == "strict_1x":
            if strict_cmlt_pct is None:
                continue
            val = float(strict_cmlt_pct)
        else:
            val = 100.0 * float(beat_metrics_fn(alt, pb)[1])
        if not math.isfinite(val):
            raise RuntimeError(f"Non-finite AccL-CMLt under rule {rule}: {val}")
        if val > best_cmlt + 1e-9:
            best_cmlt = val
            best_rule = rule
    return best_cmlt, best_rule


def group_macro_bootstrap_ci(
    group_ids: Sequence[str],
    values: Sequence[Optional[float]],
    *,
    num_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute equal-weight group-macro `(mean, ci_low_95, ci_high_95)` via `work_level_bootstrap_ci`."""
    by_g: Dict[str, List[float]] = collections.defaultdict(list)
    for gid, val in zip(group_ids, values):
        if val is not None and math.isfinite(float(val)):
            by_g[str(gid)].append(float(val))
    if not by_g:
        return 0.0, 0.0, 0.0
    keys = sorted(by_g.keys())
    g_means = [float(np.mean(by_g[k])) for k in keys]
    return work_level_bootstrap_ci(keys, g_means, num_boot=num_boot, seed=seed)


def _mean_opt(rows: Sequence[Mapping[str, Any]], key: str) -> Optional[float]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    return round(float(np.mean(vals)), 4) if vals else None


def _group_macro_opt(rows: Sequence[Mapping[str, Any]], group_key: str, key: str) -> Optional[float]:
    by_g: Dict[str, List[float]] = collections.defaultdict(list)
    for r in rows:
        v = r.get(key)
        if v is not None and math.isfinite(float(v)):
            by_g[str(r[group_key])].append(float(v))
    if not by_g:
        return None
    return round(float(np.mean([float(np.mean(vs)) for vs in by_g.values()])), 4)


def _dominant_ts_from_segments(segs: Sequence[Tuple[int, int, Any]]) -> Optional[str]:
    counts: collections.Counter[str] = collections.Counter()
    for s_bar, e_bar, ts in segs:
        n_b = max(1, int(e_bar) - int(s_bar))
        counts[str(ts.label)] += n_b
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def _dominant_bpb_from_grid(grid: Any) -> Optional[int]:
    counts: collections.Counter[int] = collections.Counter()
    dbs = list(grid.downbeat_indices)
    if len(dbs) >= 2:
        for a, b in zip(dbs[:-1], dbs[1:]):
            if b > a:
                counts[int(b - a)] += 1
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def _ts_str_to_bpb(ts_str: str) -> Optional[int]:
    s = str(ts_str or "").strip()
    if "/" not in s:
        return None
    num_s, den_s = s.split("/", 1)
    if not (num_s.isdigit() and den_s.isdigit()):
        return None
    num_i, den_i = int(num_s), int(den_s)
    if den_i == 8 and num_i in (6, 9, 12):
        return num_i // 3
    return num_i


def score_grid_item(
    item: Mapping[str, Any],
    grid: Any,
    *,
    beat_metrics_fn: Callable[[Sequence[float], Sequence[float]], Tuple[float, float, float]],
    downbeat_f1_fn: Callable[[Sequence[float], Sequence[float]], float],
) -> Dict[str, Any]:
    """Compute hygiene-hardened metrics (incl. `num_metre_segments`) for one predicted `BeatGridV2`."""
    pb = np.asarray(grid.beats_sec, dtype=np.float64)
    pdbs = np.asarray(grid.downbeats_sec, dtype=np.float64)
    gt_b = np.asarray(item["gt_beats_trim"], dtype=np.float64)
    gt_db = np.asarray(item.get("gt_downbeats_trim", ()), dtype=np.float64)
    assert_finite_array(pb, f"{item['dataset']}:{item['id']}.pred_beats")
    assert_finite_array(pdbs, f"{item['dataset']}:{item['id']}.pred_downbeats")

    bf1, cmlt, amlt = beat_metrics_fn(gt_b, pb) if (gt_b.size >= 2 and pb.size >= 2) else (0.0, 0.0, 0.0)
    if gt_db.size >= 1:
        db_f1: Optional[float] = (100.0 * float(downbeat_f1_fn(gt_db, pdbs))) if pdbs.size >= 1 else 0.0
    else:
        db_f1 = None
    bf1_pct, cmlt_pct, amlt_pct = 100.0 * float(bf1), 100.0 * float(cmlt), 100.0 * float(amlt)
    for nm, val in (("BF1", bf1_pct), ("CMLt", cmlt_pct), ("AMLt", amlt_pct)):
        if not math.isfinite(val):
            raise RuntimeError(f"Non-finite {nm} on {item['dataset']}:{item['id']}: {val}")
    if db_f1 is not None and not math.isfinite(db_f1):
        raise RuntimeError(f"Non-finite DB_F1 on {item['dataset']}:{item['id']}: {db_f1}")

    accl_pct, accl_rule = compute_accl_cmlt(
        gt_b,
        gt_db,
        pb,
        dataset=str(item["dataset"]),
        primary_ts_clean=item.get("primary_ts_clean"),
        gt_bpm=item.get("gt_bpm"),
        octave_ambig_flag=bool(item.get("octave_ambig_flag", False)),
        beat_metrics_fn=beat_metrics_fn,
        strict_cmlt_pct=cmlt_pct,
        strict_only=False,
    )
    accl_narrow_pct, accl_narrow_rule = compute_accl_cmlt(
        gt_b,
        gt_db,
        pb,
        dataset=str(item["dataset"]),
        primary_ts_clean=item.get("primary_ts_clean"),
        gt_bpm=item.get("gt_bpm"),
        octave_ambig_flag=bool(item.get("octave_ambig_flag", False)),
        beat_metrics_fn=beat_metrics_fn,
        strict_cmlt_pct=cmlt_pct,
        strict_only=True,
    )

    segs = list(grid.measure_time_signatures()) if hasattr(grid, "measure_time_signatures") else []
    n_segs: Optional[int]
    if segs:
        n_segs = len(segs)
    elif hasattr(grid, "metre_segments") and grid.metre_segments is not None:
        n_segs = len(grid.metre_segments)
    else:
        n_segs = None

    pred_ts = _dominant_ts_from_segments(segs)
    dom_ts_raw = item.get("dominant_ts_raw")
    is_mixed = bool(item.get("is_mixed_metre", False))
    ts_ok_all = (
        (100.0 if (pred_ts == dom_ts_raw) else 0.0)
        if (dom_ts_raw and pred_ts and "/" in str(dom_ts_raw))
        else None
    )
    ts_ok_non_mixed = ts_ok_all if (not is_mixed) else None

    pred_bpb = _dominant_bpb_from_grid(grid)
    gt_bpb = item.get("gt_bpb")
    bpb_ok = (100.0 if (pred_bpb == gt_bpb) else 0.0) if (gt_bpb is not None and pred_bpb is not None) else None

    ratio_cls, ratio_val, _ratio_err = classify_nearest_ratio_error(gt_b, pb, cmlt_pct)
    pred_flips = measure_local_flip_rate(pb)
    gt_flips = measure_local_flip_rate(gt_b)

    return {
        "dataset": str(item["dataset"]),
        "id": str(item["id"]),
        "work_id": str(item["work_id"]),
        "group_id": str(item["group_id"]),
        "work_clean": str(item["work_clean"]),
        "source": str(item["source"]),
        "primary_ts_clean": item.get("primary_ts_clean"),
        "dominant_ts_raw": dom_ts_raw,
        "is_mixed_metre": is_mixed,
        "gt_bpb": gt_bpb,
        "pred_ts": pred_ts,
        "pred_bpb": pred_bpb,
        "num_metre_segments": n_segs,
        "tempo_bin_bpm": str(item.get("tempo_bin_bpm") or "unknown"),
        "gt_bpm": item.get("gt_bpm"),
        "is_high_rubato": bool(item.get("is_high_rubato", False)),
        "octave_ambig_flag": bool(item.get("octave_ambig_flag", False)),
        "has_manual_first_downbeat": bool(item.get("has_manual_first_downbeat", False)),
        "genre": str(item.get("genre") or "unknown"),
        "timing_tier": str(item.get("timing_tier") or "unknown"),
        "swing_ratio_est": item.get("swing_ratio_est"),
        "dur_sec": item.get("dur_sec"),
        "n_gt_beats": int(gt_b.size),
        "n_pred_beats": int(pb.size),
        "CMLt_pct": round(cmlt_pct, 4),
        "AccL_CMLt_pct": round(accl_pct, 4),
        "accl_rule": accl_rule,
        "AccL_CMLt_narrow_pct": round(accl_narrow_pct, 4),
        "accl_narrow_rule": accl_narrow_rule,
        "AMLt_pct": round(amlt_pct, 4),
        "BF1_pct": round(bf1_pct, 4),
        "DB_F1_pct": round(db_f1, 4) if db_f1 is not None else None,
        "primary_ts_exact_pct": ts_ok_all,
        "primary_ts_exact_non_mixed_pct": ts_ok_non_mixed,
        "bpb_exact_pct": bpb_ok,
        "ratio_err_cls": ratio_cls,
        "ibi_ratio_pred_gt": round(float(ratio_val), 4) if ratio_val is not None else None,
        "pred_step_flip_070": bool(pred_flips["step_flip_070"]),
        "pred_range_flip_070": bool(pred_flips["range_flip_070"]),
        "pred_range_flip_100": bool(pred_flips["range_flip_100"]),
        "pred_roll5_step_flip_070": bool(pred_flips["roll5_step_flip_070"]),
        "pred_max_step_log2": pred_flips["max_step_log2"],
        "gt_step_flip_070": bool(gt_flips["step_flip_070"]),
        "gt_range_flip_070": bool(gt_flips["range_flip_070"]),
    }


def summarize_ratio_taxonomy(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    cnt = collections.Counter(str(r.get("ratio_err_cls") or "other") for r in rows)
    return {
        "n_items": n,
        "counts": {k: int(cnt.get(k, 0)) for k in RATIO_CLASSES},
        "pct": {k: round(100.0 * float(cnt.get(k, 0)) / float(max(1, n)), 2) for k in RATIO_CLASSES},
    }


def summarize_flip_rates(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_items": 0}

    def _one(flag_key: str) -> Dict[str, Any]:
        fl = [r for r in rows if bool(r.get(flag_key, False))]
        nf = [r for r in rows if not bool(r.get(flag_key, False))]
        fm = float(np.mean([float(r["CMLt_pct"]) for r in fl])) if fl else None
        nfm = float(np.mean([float(r["CMLt_pct"]) for r in nf])) if nf else None
        return {
            "n_flip": len(fl),
            "flip_pct": round(100.0 * len(fl) / float(n), 2),
            "flip_mean_CMLt": round(fm, 2) if fm is not None else None,
            "nonflip_mean_CMLt": round(nfm, 2) if nfm is not None else None,
            "gap_pp": round(nfm - fm, 2) if (fm is not None and nfm is not None) else None,
        }

    return {
        "n_items": n,
        "pred_step_070": _one("pred_step_flip_070"),
        "pred_range_070": _one("pred_range_flip_070"),
        "pred_range_100": _one("pred_range_flip_100"),
        "pred_roll5_step_070": _one("pred_roll5_step_flip_070"),
        "gt_step_070_ref": _one("gt_step_flip_070"),
        "gt_range_070_ref": _one("gt_range_flip_070"),
    }


def summarize_work_consistency(
    rows: Sequence[Mapping[str, Any]],
    group_key: str,
    *,
    pass_thresh: float = CMLT_PASS_THRESH,
) -> Dict[str, Any]:
    """Summarize multi-performance consistency (`pass_all`, `split_pass_fail`, `fail_all`) on groups with n>=2."""
    by_g: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_g[str(r[group_key])].append(r)

    multi = {g: lst for g, lst in sorted(by_g.items()) if len(lst) >= 2}
    n_pass_all = 0
    n_fail_all = 0
    n_split = 0
    n_ratio_disagree = 0
    spreads: List[float] = []
    worst_splits: List[Dict[str, Any]] = []

    for g, lst in multi.items():
        cmlts = [float(x["CMLt_pct"]) for x in lst]
        n_ok = sum(1 for c in cmlts if c >= pass_thresh)
        spread = float(max(cmlts) - min(cmlts))
        spreads.append(spread)
        ratios = {str(x.get("ratio_err_cls") or "other") for x in lst}
        if len(ratios) > 1:
            n_ratio_disagree += 1
        if n_ok == len(lst):
            n_pass_all += 1
        elif n_ok == 0:
            n_fail_all += 1
        else:
            n_split += 1
            worst_splits.append(
                {
                    "group": g,
                    "n": len(lst),
                    "n_pass": n_ok,
                    "n_fail": len(lst) - n_ok,
                    "min_CMLt": round(min(cmlts), 2),
                    "max_CMLt": round(max(cmlts), 2),
                    "spread_pp": round(spread, 2),
                }
            )

    worst_splits.sort(key=lambda d: (-d["spread_pp"], -d["n"], d["group"]))
    return {
        "group_key": group_key,
        "pass_thresh_pct": pass_thresh,
        "n_groups_total": len(by_g),
        "n_groups_multi": len(multi),
        "pass_all": n_pass_all,
        "split_pass_fail": n_split,
        "fail_all": n_fail_all,
        "ratio_disagree_groups": n_ratio_disagree,
        "mean_spread_pp": round(float(np.mean(spreads)), 2) if spreads else None,
        "top_splits": worst_splits[:10],
    }


def summarize_good_beats_bad_bm(
    rows: Sequence[Mapping[str, Any]],
    *,
    cmlt_thresh: float = CMLT_HIGH_THRESH,
    db_f1_thresh: float = BAD_BM_DB_F1_THRESH,
) -> Dict[str, Any]:
    """Count items with `CMLt >= 80%` but poor BeatMetre (`DB_F1 < 45%` or wrong `bpb`)."""
    good_b = [r for r in rows if float(r["CMLt_pct"]) >= cmlt_thresh]
    bad_db = [r for r in good_b if r.get("DB_F1_pct") is not None and float(r["DB_F1_pct"]) < db_f1_thresh]
    bad_bpb = [r for r in good_b if r.get("bpb_exact_pct") is not None and float(r["bpb_exact_pct"]) < 50.0]
    bad_either = [
        r
        for r in good_b
        if (
            (r.get("DB_F1_pct") is not None and float(r["DB_F1_pct"]) < db_f1_thresh)
            or (r.get("bpb_exact_pct") is not None and float(r["bpb_exact_pct"]) < 50.0)
        )
    ]
    return {
        "cmlt_thresh_pct": cmlt_thresh,
        "db_f1_thresh_pct": db_f1_thresh,
        "n_items": len(rows),
        "n_cmlt_ge_80": len(good_b),
        "n_bad_db_f1": len(bad_db),
        "n_bad_bpb": len(bad_bpb),
        "n_bad_bm_either": len(bad_either),
        "pct_of_good_beats_bad_bm": round(100.0 * len(bad_either) / float(len(good_b)), 2) if good_b else None,
        "sample_ids": [str(r["id"]) for r in bad_either[:8]],
    }


def _metric_block(
    rows: Sequence[Mapping[str, Any]],
    group_key: Optional[str] = None,
    *,
    num_boot: int = 0,
    seed: int = 42,
) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_items": 0}
    metric_keys = (
        ("CMLt", "CMLt_pct"),
        ("AccL_CMLt", "AccL_CMLt_pct"),
        ("AccL_CMLt_narrow", "AccL_CMLt_narrow_pct"),
        ("AMLt", "AMLt_pct"),
        ("BF1", "BF1_pct"),
        ("DB_F1", "DB_F1_pct"),
        ("primary_ts_exact", "primary_ts_exact_pct"),
        ("primary_ts_exact_non_mixed", "primary_ts_exact_non_mixed_pct"),
        ("bpb_exact", "bpb_exact_pct"),
        ("segs_per_piece", "num_metre_segments"),
    )
    out: Dict[str, Any] = {
        "n_items": n,
        "item_mean": {name: _mean_opt(rows, col) for name, col in metric_keys},
    }
    if group_key is not None:
        gm: Dict[str, Any] = {
            "n_groups": len({str(r[group_key]) for r in rows}),
            **{name: _group_macro_opt(rows, group_key, col) for name, col in metric_keys},
        }
        if num_boot > 0:
            gids = [str(r[group_key]) for r in rows]
            ci_map: Dict[str, List[float]] = {}
            for name, col in (("CMLt", "CMLt_pct"), ("AccL_CMLt", "AccL_CMLt_pct"), ("DB_F1", "DB_F1_pct")):
                vals = [r.get(col) for r in rows]
                if any(v is not None and math.isfinite(float(v)) for v in vals):
                    _m, lo, hi = group_macro_bootstrap_ci(gids, vals, num_boot=num_boot, seed=seed)
                    ci_map[name] = [round(lo, 4), round(hi, 4)]
            gm["ci95"] = ci_map
        out["group_macro"] = gm
    return out


def summarize_dataset_rows(
    dataset: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    num_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build complete hygiene-hardened summary (incl. `segs_per_piece` and group-macro 95% CIs)."""
    if dataset == "carve80":
        g80_blk = _metric_block(rows, "group_id", num_boot=num_boot, seed=seed)
        wc_blk = _metric_block(rows, "work_clean", num_boot=num_boot, seed=seed)
        by_source = {
            src: _metric_block([r for r in rows if r["source"] == src], "work_clean")
            for src in sorted({str(r["source"]) for r in rows})
        }
        by_tempo = {
            tb: _metric_block([r for r in rows if r["tempo_bin_bpm"] == tb], "work_clean")
            for tb in ("slow", "mid", "fast")
        }
        hrub = _metric_block([r for r in rows if r["is_high_rubato"]], "work_clean")
        mixed = _metric_block([r for r in rows if r["is_mixed_metre"]], "work_clean")
        non_mixed = _metric_block([r for r in rows if not r["is_mixed_metre"]], "work_clean")
        super_rows = [r for r in rows if r["group_id"] == "g:beethoven::piano_sonatas_13-4"]
        super_by_work = {
            w: _metric_block([r for r in super_rows if r["work_clean"] == w], None)
            for w in sorted({str(r["work_clean"]) for r in super_rows})
        }
        return {
            "dataset": dataset,
            "n_items": len(rows),
            "item_mean": g80_blk["item_mean"],
            "g80_macro": g80_blk["group_macro"],
            "work_clean_macro": wc_blk["group_macro"],
            "by_source_per_item": by_source,
            "by_tempo_bin": by_tempo,
            "high_rubato": hrub,
            "mixed_metre": mixed,
            "non_mixed_metre": non_mixed,
            "legacy_super_group_13_4": {
                "n_items": len(super_rows),
                "n_works_clean": len(super_by_work),
                "by_work_clean": super_by_work,
            },
            "ratio_taxonomy": summarize_ratio_taxonomy(rows),
            "local_flips": summarize_flip_rates(rows),
            "work_consistency_work_clean": summarize_work_consistency(rows, "work_clean"),
            "work_consistency_g80": summarize_work_consistency(rows, "group_id"),
            "good_beats_bad_bm": summarize_good_beats_bad_bm(rows),
            "accl_rule_counts": dict(collections.Counter(str(r.get("accl_rule") or "strict_1x") for r in rows)),
        }

    if dataset == "pop909_dev":
        return {
            "dataset": dataset,
            "n_items": len(rows),
            "all": _metric_block(rows, "group_id", num_boot=num_boot, seed=seed),
            "non_ambig": _metric_block([r for r in rows if not r["octave_ambig_flag"]], "group_id"),
            "octave_ambig": _metric_block([r for r in rows if r["octave_ambig_flag"]], "group_id"),
            "ratio_taxonomy": summarize_ratio_taxonomy(rows),
            "local_flips": summarize_flip_rates(rows),
            "good_beats_bad_bm": summarize_good_beats_bad_bm(rows),
            "accl_rule_counts": dict(collections.Counter(str(r.get("accl_rule") or "strict_1x") for r in rows)),
        }

    if dataset == "jtd_dev_strict":
        manual_rows = [r for r in rows if r["has_manual_first_downbeat"]]
        auto_rows = [r for r in rows if not r["has_manual_first_downbeat"]]
        return {
            "dataset": dataset,
            "n_items": len(rows),
            "all": _metric_block(rows, "group_id", num_boot=num_boot, seed=seed),
            "manual_first_db": _metric_block(manual_rows, "group_id"),
            "auto_only_db": _metric_block(auto_rows, "group_id"),
            "non_ambig": _metric_block([r for r in rows if not r["octave_ambig_flag"]], "group_id"),
            "octave_ambig": _metric_block([r for r in rows if r["octave_ambig_flag"]], "group_id"),
            "gt240_bpm": _metric_block([r for r in rows if (r.get("gt_bpm") or 0.0) > 240.0], "group_id"),
            "ts_4": _metric_block([r for r in rows if r.get("primary_ts_clean") == "4/4"], "group_id"),
            "ts_3": _metric_block([r for r in rows if r.get("primary_ts_clean") == "3/4"], "group_id"),
            "ratio_taxonomy": summarize_ratio_taxonomy(rows),
            "local_flips": summarize_flip_rates(rows),
            "good_beats_bad_bm_all": summarize_good_beats_bad_bm(rows),
            "good_beats_bad_bm_manual27": summarize_good_beats_bad_bm(manual_rows),
            "accl_rule_counts": dict(collections.Counter(str(r.get("accl_rule") or "strict_1x") for r in rows)),
        }

    if dataset == "gqp_val":
        return {
            "dataset": dataset,
            "n_items": len(rows),
            "all": _metric_block(rows, "group_id", num_boot=num_boot, seed=seed),
            "by_timing_tier": {
                t: _metric_block([r for r in rows if r["timing_tier"] == t], "group_id")
                for t in ("human_like", "borderline", "rendered_like")
            },
            "by_tempo_bin": {
                tb: _metric_block([r for r in rows if r["tempo_bin_bpm"] == tb], "group_id")
                for tb in ("slow", "mid", "fast")
            },
            "by_genre": {
                g: _metric_block([r for r in rows if r["genre"] == g], "group_id")
                for g in sorted({str(r["genre"]) for r in rows})
            },
            "ratio_taxonomy": summarize_ratio_taxonomy(rows),
            "local_flips": summarize_flip_rates(rows),
            "work_consistency_group_id": summarize_work_consistency(rows, "group_id"),
            "good_beats_bad_bm": summarize_good_beats_bad_bm(rows),
            "accl_rule_counts": dict(collections.Counter(str(r.get("accl_rule") or "strict_1x") for r in rows)),
        }

    return {
        "dataset": dataset,
        "n_items": len(rows),
        "all": _metric_block(rows, "group_id", num_boot=num_boot, seed=seed),
    }


def summarize_all_cohorts(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_counts: Mapping[str, int] = EXPECTED_COUNTS,
    validate_counts: bool = True,
    num_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Group scored rows by dataset, validate exact counts (fail-closed), and build summaries."""
    by_ds: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_ds[str(r["dataset"])].append(r)
    if validate_counts:
        assert_expected_counts({k: len(v) for k, v in by_ds.items()}, expected=expected_counts)
    return {
        ds: summarize_dataset_rows(ds, by_ds[ds], num_boot=num_boot, seed=seed)
        for ds in sorted(by_ds)
    }


def _resolve_dev_file(
    rec: Mapping[str, Any],
    *,
    path_key: str,
    rel_key: str,
    root: Optional[pathlib.Path],
) -> pathlib.Path:
    if root is not None and rec.get(rel_key):
        cand = (assert_safe_corpus_path(root).resolve(strict=False) / str(rec[rel_key])).resolve(strict=False)
        r_res = root.resolve(strict=False)
        if r_res not in cand.parents and cand != r_res:
            raise RuntimeError(f"Path traversal blocked for {rel_key}={rec[rel_key]!r}")
        return assert_safe_corpus_path(cand)
    if rec.get(path_key):
        return assert_safe_corpus_path(str(rec[path_key]))
    raise ValueError(f"Dev manifest record missing {rel_key!r} and {path_key!r}")


def load_multigenre_dev_items(
    *,
    dev_manifest_json: PathLike,
    gqp_val_pkl: PathLike,
    carve80_items: Optional[Sequence[Mapping[str, Any]]] = None,
    pop909_root: Optional[PathLike] = None,
    jtd_root: Optional[PathLike] = None,
    validate_counts: bool = True,
) -> List[Dict[str, Any]]:
    """Load clean multi-genre dev items with explicit paths and fail-closed count verification."""
    from ...asap_loader import parse_midi_pedals
    from ...silence import trim_performance_silence

    man_p = assert_safe_corpus_path(dev_manifest_json)
    gqp_p = assert_safe_corpus_path(gqp_val_pkl)
    p_root = pathlib.Path(pop909_root) if pop909_root is not None else None
    j_root = pathlib.Path(jtd_root) if jtd_root is not None else None
    if p_root is not None:
        assert_safe_corpus_path(p_root)
    if j_root is not None:
        assert_safe_corpus_path(j_root)

    all_items: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}

    if carve80_items is not None:
        counts["carve80"] = len(carve80_items)
        for it in carve80_items:
            wn = it["wn"]
            wp = it["wp"]
            dur = max(
                max((float(n.offset_sec) for n in wn), default=0.0),
                max((float(p.offset_sec) for p in wp), default=0.0),
                1.5,
            ) + 0.5
            gt_b = np.asarray(it["gt_beats_trim"], dtype=np.float64)
            gt_db = np.asarray(it.get("gt_downbeats_trim", ()), dtype=np.float64)
            gt_ts_objs = it.get("gt_ts_trim") or []
            ts_tuples = [(float(t), int(ts.numerator), int(ts.denominator), int(b)) for t, ts, b in gt_ts_objs]
            ts_str_entries = [(float(t), str(ts.label), int(b)) for t, ts, b in gt_ts_objs]
            mm_info = classify_mixed_metre(ts_str_entries, gt_db, dur)
            med_ibi = _median_ibi_sec(gt_b)
            gt_bpm = (60.0 / med_ibi) if med_ibi else None
            raw_wid = str(it["work_id"])
            raw_tbin = str(it.get("tempo_bin_bpm") or "").strip().lower()
            tbin = raw_tbin if raw_tbin in ("slow", "mid", "fast") else tempo_bin_from_bpm(gt_bpm)
            all_items.append(
                {
                    "dataset": "carve80",
                    "id": str(it["piece_id"]),
                    "work_id": raw_wid,
                    "group_id": str(it["group_id"]),
                    "work_clean": canonicalize_work_clean(raw_wid),
                    "source": str(it["source"]),
                    "primary_ts_clean": mm_info["primary_ts_clean"],
                    "dominant_ts_raw": mm_info["dominant_ts_raw"],
                    "is_mixed_metre": bool(mm_info["is_mixed_metre"]),
                    "ts_bar_fractions": mm_info["ts_bar_fractions"],
                    "gt_bpb": mm_info["gt_bpb"],
                    "tempo_bin_bpm": tbin,
                    "gt_bpm": round(float(gt_bpm), 3) if gt_bpm is not None else None,
                    "is_high_rubato": bool(it.get("is_high_rubato", False)),
                    "octave_ambig_flag": False,
                    "has_manual_first_downbeat": False,
                    "genre": "classical",
                    "timing_tier": "human_real",
                    "swing_ratio_est": None,
                    "dur_sec": round(float(dur), 3),
                    "wn": wn,
                    "wp": wp,
                    "gt_beats_trim": gt_b,
                    "gt_downbeats_trim": gt_db,
                    "gt_ts_trim": ts_tuples,
                }
            )

    mg_man = json.loads(man_p.read_text(encoding="utf-8"))
    pop_recs = mg_man["eval_slices"]["pop909_dev"]
    counts["pop909_dev"] = len(pop_recs)
    for rec in pop_recs:
        mp = _resolve_dev_file(rec, path_key="midi_path", rel_key="midi_rel_path", root=p_root)
        bp = _resolve_dev_file(rec, path_key="beat_midi_path", rel_key="beat_midi_rel_path", root=p_root)
        notes = parse_midi_note_events(mp, drop_bleed=False)
        peds = parse_midi_pedals(mp)
        wn, wp, toff = trim_performance_silence(notes, peds)
        dur = max(
            max((float(n.offset_sec) for n in wn), default=0.0),
            max((float(p.offset_sec) for p in wp), default=0.0),
            1.5,
        ) + 0.5
        b_orig, db_orig, _ = load_pop909_beats_and_downbeats(bp)
        gt_b = np.sort(b_orig) - float(toff)
        gt_b = gt_b[(gt_b >= 0.0) & (gt_b <= dur)]
        gt_db = np.sort(db_orig) - float(toff)
        gt_db = gt_db[(gt_db >= 0.0) & (gt_db <= dur)]
        med_ibi = _median_ibi_sec(gt_b)
        gt_bpm = (60.0 / med_ibi) if med_ibi else (float(rec["bpm"]) if rec.get("bpm") else None)
        ts_meta_raw = str(rec.get("ts_meta") or "").strip()
        gt_bpb = int(rec["beats_per_bar_from_midi"]) if rec.get("beats_per_bar_from_midi") else None
        all_items.append(
            {
                "dataset": "pop909_dev",
                "id": str(rec["id"]),
                "work_id": str(rec.get("work_family") or rec["id"]),
                "group_id": str(rec["artist_family"]),
                "work_clean": str(rec.get("work_family") or rec["id"]),
                "source": str(rec.get("source") or "pop909"),
                "primary_ts_clean": ts_meta_raw if "/" in ts_meta_raw else None,
                "dominant_ts_raw": ts_meta_raw if "/" in ts_meta_raw else None,
                "is_mixed_metre": False,
                "ts_bar_fractions": {},
                "gt_bpb": gt_bpb,
                "tempo_bin_bpm": tempo_bin_from_bpm(gt_bpm),
                "gt_bpm": round(float(gt_bpm), 3) if gt_bpm is not None else None,
                "is_high_rubato": False,
                "octave_ambig_flag": bool(rec.get("octave_ambig_flag", False)),
                "has_manual_first_downbeat": False,
                "genre": "pop",
                "timing_tier": "human_real",
                "swing_ratio_est": float(rec["swing_ratio_est"]) if rec.get("swing_ratio_est") is not None else None,
                "dur_sec": round(float(dur), 3),
                "wn": wn,
                "wp": wp,
                "gt_beats_trim": gt_b,
                "gt_downbeats_trim": gt_db,
                "gt_ts_trim": [],
            }
        )

    jtd_recs = mg_man["eval_slices"]["jtd_dev_strict"]
    counts["jtd_dev_strict"] = len(jtd_recs)
    for rec in jtd_recs:
        mp = _resolve_dev_file(rec, path_key="midi_path", rel_key="midi_rel_path", root=j_root)
        bp = _resolve_dev_file(rec, path_key="beats_csv_path", rel_key="beats_csv_rel_path", root=j_root)
        notes = parse_midi_note_events(mp, drop_bleed=False)
        peds = parse_midi_pedals(mp)
        wn, wp, toff = trim_performance_silence(notes, peds)
        dur = max(
            max((float(n.offset_sec) for n in wn), default=0.0),
            max((float(p.offset_sec) for p in wp), default=0.0),
            1.5,
        ) + 0.5
        b_orig, db_orig, _, _ = load_jtd_beats_and_downbeats(bp)
        gt_b = np.sort(b_orig) - float(toff)
        gt_b = gt_b[(gt_b >= 0.0) & (gt_b <= dur)]
        gt_db = np.sort(db_orig) - float(toff)
        gt_db = gt_db[(gt_db >= 0.0) & (gt_db <= dur)]
        med_ibi = _median_ibi_sec(gt_b)
        gt_bpm = (60.0 / med_ibi) if med_ibi else (float(rec["bpm"]) if rec.get("bpm") else None)
        ts_meta = str(rec.get("time_signature_meta") or "").strip()
        bpb_val = int(ts_meta) if ts_meta.isdigit() else None
        ts_clean = f"{bpb_val}/4" if bpb_val in (3, 4) else None
        all_items.append(
            {
                "dataset": "jtd_dev_strict",
                "id": str(rec["id"]),
                "work_id": str(rec.get("work_family") or rec["id"]),
                "group_id": str(rec["pianist_family"]),
                "work_clean": str(rec.get("work_family") or rec["id"]),
                "source": str(rec.get("source") or "jtd_v02"),
                "primary_ts_clean": ts_clean,
                "dominant_ts_raw": ts_clean,
                "is_mixed_metre": False,
                "ts_bar_fractions": {ts_clean: 1.0} if ts_clean else {},
                "gt_bpb": bpb_val,
                "tempo_bin_bpm": tempo_bin_from_bpm(gt_bpm),
                "gt_bpm": round(float(gt_bpm), 3) if gt_bpm is not None else None,
                "is_high_rubato": False,
                "octave_ambig_flag": bool(rec.get("octave_ambig_flag", False)),
                "has_manual_first_downbeat": bool(rec.get("has_manual_first_downbeat", False)),
                "genre": "jazz",
                "timing_tier": "human_real",
                "swing_ratio_est": float(rec["swing_ratio_est"]) if rec.get("swing_ratio_est") is not None else None,
                "dur_sec": round(float(dur), 3),
                "wn": wn,
                "wp": wp,
                "gt_beats_trim": gt_b,
                "gt_downbeats_trim": gt_db,
                "gt_ts_trim": [(0.0, bpb_val, 4, bpb_val)] if ts_clean and bpb_val else [],
            }
        )

    gqp_raw = load_gangqinpu_val_items(gqp_p)
    counts["gqp_val"] = len(gqp_raw)
    for r in gqp_raw:
        ons = np.asarray(r["onsets"], dtype=np.float64)
        offs = np.asarray(r["offsets"], dtype=np.float64)
        pits = np.asarray(r["pitches"], dtype=np.int32)
        vels = np.asarray(r["velocities"], dtype=np.int32)
        notes = [
            NoteEvent(
                float(ons[j]),
                float(max(ons[j] + 0.02, offs[j])),
                int(pits[j]),
                max(1, min(127, int(vels[j]))),
            )
            for j in range(ons.size)
        ]
        notes.sort(key=lambda n: (n.onset_sec, n.pitch))
        raw_peds = r.get("pedals")
        peds: List[PedalInterval] = []
        if raw_peds is not None:
            for prow in raw_peds:
                if len(prow) == 2:
                    a, b = prow
                    v = 1.0
                elif len(prow) >= 3:
                    a, b, v = prow[0], prow[1], prow[2]
                else:
                    continue
                if float(b) > float(a):
                    peds.append(PedalInterval(float(a), float(b), float(v)))
        wn, wp, toff = trim_performance_silence(notes, peds)
        dur = max(
            max((float(n.offset_sec) for n in wn), default=0.0),
            max((float(p.offset_sec) for p in wp), default=0.0),
            1.5,
        ) + 0.5
        gt_b = np.asarray(r["beats_sec"], dtype=np.float64) - float(toff)
        gt_b = gt_b[(gt_b >= 0.0) & (gt_b <= dur)]
        raw_db = r.get("downbeats_sec")
        gt_db = np.asarray(raw_db if raw_db is not None else (), dtype=np.float64) - float(toff)
        gt_db = gt_db[(gt_db >= 0.0) & (gt_db <= dur)]
        med_ibi = _median_ibi_sec(gt_b)
        gt_bpm = (60.0 / med_ibi) if med_ibi else (float(r["bpm"]) if r.get("bpm") else None)
        pts = str(r.get("primary_ts") or "").strip()
        ts_clean = pts if "/" in pts else None
        bpb_val = _ts_str_to_bpb(pts)
        gid = str(r.get("score_group_id") or r.get("group_id") or r["sample_id"])
        all_items.append(
            {
                "dataset": "gqp_val",
                "id": str(r["sample_id"]),
                "work_id": str(r.get("group_id") or r["sample_id"]),
                "group_id": gid,
                "work_clean": gid,
                "source": "gangqinpu",
                "primary_ts_clean": ts_clean,
                "dominant_ts_raw": ts_clean,
                "is_mixed_metre": False,
                "ts_bar_fractions": {ts_clean: 1.0} if ts_clean else {},
                "gt_bpb": bpb_val,
                "tempo_bin_bpm": tempo_bin_from_bpm(gt_bpm),
                "gt_bpm": round(float(gt_bpm), 3) if gt_bpm is not None else None,
                "is_high_rubato": False,
                "octave_ambig_flag": False,
                "has_manual_first_downbeat": False,
                "genre": str(r.get("genre") or "unknown"),
                "timing_tier": str(r.get("timing_tier") or "unknown"),
                "swing_ratio_est": float(r["swing_ratio_est"]) if r.get("swing_ratio_est") is not None else None,
                "dur_sec": round(float(dur), 3),
                "wn": wn,
                "wp": wp,
                "gt_beats_trim": gt_b,
                "gt_downbeats_trim": gt_db,
                "gt_ts_trim": (
                    [(0.0, int(ts_clean.split("/")[0]), int(ts_clean.split("/")[1]), int(bpb_val))]
                    if (ts_clean and bpb_val is not None)
                    else []
                ),
            }
        )

    if validate_counts:
        assert_expected_counts(counts, require_all=(carve80_items is not None))
    return all_items


__all__ = [
    "BAD_BM_DB_F1_THRESH",
    "CMLT_HIGH_THRESH",
    "CMLT_PASS_THRESH",
    "EMISSION_KEYS",
    "EXPECTED_COUNTS",
    "EXPECTED_GROUP_COUNTS",
    "FLIP_LOG2_THRESH",
    "MIXED_METRE_MIN_FRAC",
    "PROHIBITED_PATH_SUBSTRINGS",
    "RATIO_CLASSES",
    "RATIO_LOG2_TOL",
    "RATIO_TARGETS",
    "WORK_CLEAN_ALIASES",
    "assert_expected_counts",
    "assert_finite_array",
    "assert_finite_emissions",
    "build_accl_candidates",
    "canonicalize_work_clean",
    "classify_mixed_metre",
    "classify_nearest_ratio_error",
    "compute_accl_cmlt",
    "group_macro_bootstrap_ci",
    "load_multigenre_dev_items",
    "measure_local_flip_rate",
    "normalize_work_id_basic",
    "score_grid_item",
    "summarize_all_cohorts",
    "summarize_dataset_rows",
    "summarize_flip_rates",
    "summarize_good_beats_bad_bm",
    "summarize_ratio_taxonomy",
    "summarize_work_consistency",
    "tempo_bin_from_bpm",
    "verify_frozen_pins",
]

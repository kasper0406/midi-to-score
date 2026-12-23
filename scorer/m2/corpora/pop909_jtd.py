"""Path-parameterized POP909 & Jazz-Trio-Database (JTD v0.2) loaders and train cache builders.

All file system paths must be passed explicitly by callers or CLI flags; zero local machine
paths are hardcoded. Sealed holdout paths are blocked fail-closed by `assert_safe_corpus_path`.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import pathlib
import pickle
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ...types import NoteEvent

PathLike = Union[str, pathlib.Path]

PROHIBITED_PATH_SUBSTRINGS: Tuple[str, ...] = (
    "cal143",
    "nbm-dev",
    "nbm_dev",
    "internal_dev",
    "fit_real_val",
    "asap_splits_manifest.json",
    "gangqinpu_test",
    "gqp_test",
    "test-00000-of-00001",
)

NBM_GUARD_KEYWORDS: Tuple[str, ...] = (
    "great crush collision",
    "scott joplin's new rag",
    "new rag",
    "bydlo",
    "bwv anh 115",
    "anh 115",
    "carioca",
)

DEFAULT_CACHE_NAMES: Tuple[str, ...] = (
    "gqp_classical_train.pkl",
    "gqp_nonclassical_train.pkl",
    "gqp_jazz_blues_train.pkl",
    "pop909_train.pkl",
    "jtd_train.pkl",
)


def assert_safe_corpus_path(path: PathLike) -> pathlib.Path:
    """Reject paths referencing sealed holdouts (fail-closed zero-leakage guard)."""
    p = pathlib.Path(path)
    raw_low = str(p).lower().replace("\\", "/")
    resolved_low = str(p.expanduser().resolve(strict=False)).lower().replace("\\", "/")
    for bad in PROHIBITED_PATH_SUBSTRINGS:
        if bad in raw_low or bad in resolved_low:
            raise RuntimeError(
                f"Zero-leakage invariant violated: refusing to access path matching {bad!r}: {p}"
            )
    return p


def _resolve_entry_path(
    meta: Mapping[str, Any],
    *,
    path_keys: Sequence[str],
    rel_keys: Sequence[str],
    dataset_root: Optional[pathlib.Path],
) -> pathlib.Path:
    if dataset_root is not None:
        root = assert_safe_corpus_path(dataset_root).resolve(strict=False)
        for rk in rel_keys:
            rv = meta.get(rk)
            if rv:
                cand = (root / str(rv)).resolve(strict=False)
                if root not in cand.parents and cand != root:
                    raise RuntimeError(f"Path traversal blocked for {rk}={rv!r} under {root}")
                return assert_safe_corpus_path(cand)
    for pk in path_keys:
        pv = meta.get(pk)
        if pv:
            p = pathlib.Path(str(pv))
            if not p.is_absolute() and dataset_root is not None:
                root = assert_safe_corpus_path(dataset_root).resolve(strict=False)
                cand = (root / p).resolve(strict=False)
                if root not in cand.parents and cand != root:
                    raise RuntimeError(f"Path traversal blocked for {pk}={pv!r} under {root}")
                return assert_safe_corpus_path(cand)
            return assert_safe_corpus_path(p)
    raise ValueError(f"Record missing file path; checked rel_keys={rel_keys}, path_keys={path_keys}")


def sha256_file(path: PathLike) -> str:
    """Compute streaming SHA-256 hex digest after verifying path safety."""
    p = assert_safe_corpus_path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def normalize_ascii(text: str) -> str:
    """Normalize a work title/identifier for conservative cross-corpus overlap checks."""
    s = (text or "").lower().strip()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_midi_arrays(
    midi_path: PathLike,
    *,
    drop_bleed: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Parse non-drum piano MIDI notes (21 <= pitch <= 108) into sorted contiguous numpy arrays.

    When `drop_bleed=True` (used for JTD v0.2 separated piano MIDI), drops very quiet short
    transients (`velocity < 20` and `duration < 30 ms`).

    Returns `(onsets, offsets, pitches, velocities, n_bleed_dropped)`.
    """
    import mido

    p_mid = assert_safe_corpus_path(midi_path)
    mid = mido.MidiFile(str(p_mid))
    merged = mido.merge_tracks(mid.tracks)
    tpb = max(1, int(mid.ticks_per_beat))
    tempo = 500000
    t_sec = 0.0
    active: Dict[Tuple[int, int], List[Tuple[float, int]]] = collections.defaultdict(list)
    obs_t: List[float] = []
    obs_off: List[float] = []
    obs_p: List[int] = []
    obs_v: List[int] = []
    n_bleed = 0

    for msg in merged:
        if msg.time > 0:
            t_sec += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = int(msg.tempo)
        elif msg.type == "note_on" and msg.velocity > 0:
            ch = int(getattr(msg, "channel", 0))
            if ch == 9:
                continue
            p = int(msg.note)
            if 21 <= p <= 108:
                active[(ch, p)].append((t_sec, max(1, min(127, int(msg.velocity)))))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            ch = int(getattr(msg, "channel", 0))
            if ch == 9:
                continue
            p = int(msg.note)
            if not (21 <= p <= 108):
                continue
            stk = active.get((ch, p))
            if stk:
                t0, v0 = stk.pop(0)
                dur = t_sec - t0
                if drop_bleed and v0 < 20 and dur < 0.030:
                    n_bleed += 1
                    continue
                obs_t.append(float(t0))
                obs_off.append(float(max(t0 + 0.02, t_sec)))
                obs_p.append(p)
                obs_v.append(v0)

    for (_ch, p), stk in active.items():
        for t0, v0 in stk:
            dur = t_sec - t0
            if drop_bleed and v0 < 20 and dur < 0.030:
                n_bleed += 1
                continue
            obs_t.append(float(t0))
            obs_off.append(float(max(t0 + 0.02, t_sec)))
            obs_p.append(p)
            obs_v.append(v0)

    ons_r = np.asarray(obs_t, dtype=np.float64)
    offs_r = np.asarray(obs_off, dtype=np.float64)
    pits_r = np.asarray(obs_p, dtype=np.int16)
    vels_r = np.asarray(obs_v, dtype=np.uint8)
    ord_i = np.lexsort((pits_r, ons_r)) if ons_r.size else np.zeros((0,), dtype=np.int64)
    return (
        np.ascontiguousarray(ons_r[ord_i], dtype=np.float64),
        np.ascontiguousarray(offs_r[ord_i], dtype=np.float64),
        np.ascontiguousarray(pits_r[ord_i], dtype=np.int16),
        np.ascontiguousarray(vels_r[ord_i], dtype=np.uint8),
        n_bleed,
    )


def parse_midi_note_events(
    midi_path: PathLike,
    *,
    drop_bleed: bool = False,
) -> List[NoteEvent]:
    """Parse non-drum piano MIDI notes (21 <= pitch <= 108) as sorted `NoteEvent` objects."""
    ons, offs, pits, vels, _ = parse_midi_arrays(midi_path, drop_bleed=drop_bleed)
    return [
        NoteEvent(
            onset_sec=float(ons[i]),
            offset_sec=float(offs[i]),
            pitch=int(pits[i]),
            velocity=int(vels[i]),
        )
        for i in range(ons.size)
    ]


def _default_pedals_array(midi_path: pathlib.Path, parse_pedals_fn: Optional[Callable[[pathlib.Path], Sequence[Any]]]) -> np.ndarray:
    p_mid = assert_safe_corpus_path(midi_path)
    if parse_pedals_fn is None:
        from ...asap_loader import parse_midi_pedals

        parse_pedals_fn = parse_midi_pedals
    peds = parse_pedals_fn(p_mid)
    ivs = [(float(p.onset_sec), float(p.offset_sec)) for p in peds if float(p.offset_sec) > float(p.onset_sec)]
    return np.asarray(ivs, dtype=np.float64) if ivs else np.zeros((0, 2), dtype=np.float64)


def load_pop909_beats_and_downbeats(
    beat_midi_path: PathLike,
) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    """Load POP909 `beat_midi.txt` returning `(beats_sec, downbeats_sec, beat_types)`."""
    p_bt = assert_safe_corpus_path(beat_midi_path)
    bts: List[float] = []
    btypes: List[str] = []
    dbs: List[float] = []
    for ln in p_bt.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = ln.strip().split()
        if not parts:
            continue
        t = float(parts[0])
        if not math.isfinite(t):
            continue
        is_db = False
        if len(parts) >= 3:
            try:
                is_db = float(parts[2]) > 0.5
            except ValueError:
                is_db = False
        bts.append(t)
        btypes.append("db" if is_db else "b")
        if is_db:
            dbs.append(t)
    return (
        np.asarray(bts, dtype=np.float64),
        np.asarray(dbs, dtype=np.float64),
        tuple(btypes),
    )


def load_jtd_beats_and_downbeats(
    beats_csv_path: PathLike,
) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...], List[int]]:
    """Load JTD v0.2 `beats.csv` returning `(beats_sec, downbeats_sec, beat_types, downbeat_indices)`."""
    p_csv = assert_safe_corpus_path(beats_csv_path)
    bts: List[float] = []
    btypes: List[str] = []
    dbs: List[float] = []
    db_idxs: List[int] = []
    with p_csv.open("r", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            s = (row.get("beats") or "").strip()
            if not s:
                continue
            t = float(s)
            if not math.isfinite(t):
                continue
            ms = (row.get("metre_auto") or "").strip()
            is_db = False
            if ms:
                try:
                    is_db = int(round(float(ms))) == 1
                except ValueError:
                    is_db = False
            idx_b = len(bts)
            bts.append(t)
            btypes.append("db" if is_db else "b")
            if is_db:
                dbs.append(t)
                db_idxs.append(idx_b)
    return (
        np.asarray(bts, dtype=np.float64),
        np.asarray(dbs, dtype=np.float64),
        tuple(btypes),
        db_idxs,
    )


def compute_inactive_intervals(
    onsets: np.ndarray,
    beats_sec: np.ndarray,
    db_indices: Sequence[int],
    *,
    min_notes_per_bar: int = 2,
) -> np.ndarray:
    """Detect sparse/tacet bars (`< min_notes_per_bar` note onsets between consecutive downbeats)."""
    ons = np.asarray(onsets, dtype=np.float64)
    b_arr = np.asarray(beats_sec, dtype=np.float64)
    inact: List[Tuple[float, float]] = []
    for a, b in zip(db_indices[:-1], db_indices[1:]):
        t_a, t_b = float(b_arr[a]), float(b_arr[b])
        if t_b <= t_a:
            continue
        i0 = int(np.searchsorted(ons, t_a))
        i1 = int(np.searchsorted(ons, t_b))
        if (i1 - i0) < min_notes_per_bar:
            inact.append((t_a, t_b))
    return np.asarray(inact, dtype=np.float64) if inact else np.zeros((0, 2), dtype=np.float64)


def build_pop909_record(
    meta: Mapping[str, Any],
    *,
    dataset_root: Optional[PathLike] = None,
    parse_pedals_fn: Optional[Callable[[pathlib.Path], Sequence[Any]]] = None,
) -> Dict[str, Any]:
    """Build one POP909 train cache item matching the multi-genre training schema."""
    if meta.get("leaked_carve80") or meta.get("is_sequenced_flag"):
        raise ValueError(f"POP909 item {meta.get('id')!r} failed hygiene/anti-leakage guard")
    root = pathlib.Path(dataset_root) if dataset_root is not None else None
    mid_p = _resolve_entry_path(
        meta,
        path_keys=("midi_path",),
        rel_keys=("midi_rel_path",),
        dataset_root=root,
    )
    beat_p = _resolve_entry_path(
        meta,
        path_keys=("beat_midi_path",),
        rel_keys=("beat_midi_rel_path",),
        dataset_root=root,
    )
    ons, offs, pits, vels, _ = parse_midi_arrays(mid_p, drop_bleed=False)
    peds = _default_pedals_array(mid_p, parse_pedals_fn)
    b_arr, db_arr, btypes = load_pop909_beats_and_downbeats(beat_p)
    bpb_m = int(meta.get("beats_per_bar_from_midi") or 4)
    bpb_dummy = 3 if bpb_m == 3 else 4
    ts_dummy = ((float(b_arr[0]), bpb_dummy, 4, bpb_dummy),) if b_arr.size else ()
    sw = meta.get("swing_ratio_est")
    return {
        "entry_id": f"pop909::{meta['id']}",
        "piece_id": str(meta["id"]),
        "work_id": str(meta["work_family"]),
        "component_id": str(meta["work_family"]),
        "artist_family": str(meta["artist_family"]),
        "source": "pop909",
        "corpus_source": "pop909",
        "genre": "pop",
        "timing_tier": "click_track",
        "onsets": ons,
        "offsets": offs,
        "pitches": pits,
        "velocities": vels,
        "pedals": peds,
        "beats_sec": b_arr,
        "downbeats_sec": db_arr,
        "beat_types": btypes,
        "time_signatures": ts_dummy,
        "primary_ts_label": "unknown",
        "has_label_downbeats": bool(meta.get("has_label_downbeats", False)),
        "has_label_metre": False,
        "has_label_subbeat": bool(sw is None or float(sw) < 0.56),
        "octave_ambig_flag": bool(meta.get("octave_ambig_flag", False)),
        "swing_ratio_est": sw,
        "inactive_intervals": np.zeros((0, 2), dtype=np.float64),
        "bpm": meta.get("bpm"),
        "ts_inferred_frac": 1.0,
    }


def _jtd_candidate_titles(meta: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    for k in ("title", "tune", "song_name", "work_family"):
        val = meta.get(k)
        if not val:
            continue
        raw = str(val)
        n = normalize_ascii(raw)
        if n:
            out.append(n)
        if "::" in raw:
            ns = normalize_ascii(raw.split("::", 1)[1])
            if ns and ns not in out:
                out.append(ns)
    return out


def build_jtd_record(
    meta: Mapping[str, Any],
    *,
    dataset_root: Optional[PathLike] = None,
    parse_pedals_fn: Optional[Callable[[pathlib.Path], Sequence[Any]]] = None,
    dev_shared_titles: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Any], int, int]:
    """Build one JTD v0.2 train cache item (bleed-filtered + inactive-bar intervals).

    Always emits boolean `is_jtd_shared_tune`: when `dev_shared_titles` is provided,
    matches normalized tune titles against it; otherwise defaults conservatively to
    `bool(meta.get("is_jtd_shared_tune", True))`.

    Returns `(record, n_bleed_dropped, n_inactive_bars)`.
    """
    if not meta.get("hygiene_pass_strict") or meta.get("leaked_carve80"):
        raise ValueError(f"JTD item {meta.get('id')!r} failed strict hygiene/anti-leakage guard")
    if dev_shared_titles is None:
        is_shared = bool(meta.get("is_jtd_shared_tune", True))
    else:
        norm_dev = {normalize_ascii(t) for t in dev_shared_titles if normalize_ascii(t)}
        cand_titles = _jtd_candidate_titles(meta)
        if not cand_titles:
            is_shared = bool(meta.get("is_jtd_shared_tune", True))
        else:
            is_shared = bool(meta.get("is_jtd_shared_tune", False)) or any(
                t in norm_dev for t in cand_titles
            )
    root = pathlib.Path(dataset_root) if dataset_root is not None else None
    mid_p = _resolve_entry_path(
        meta,
        path_keys=("midi_path",),
        rel_keys=("midi_rel_path",),
        dataset_root=root,
    )
    beats_p = _resolve_entry_path(
        meta,
        path_keys=("beats_csv_path",),
        rel_keys=("beats_csv_rel_path",),
        dataset_root=root,
    )
    ons, offs, pits, vels, n_bleed = parse_midi_arrays(mid_p, drop_bleed=True)
    peds = _default_pedals_array(mid_p, parse_pedals_fn)
    b_arr, db_arr, btypes, db_idxs = load_jtd_beats_and_downbeats(beats_p)
    inact = compute_inactive_intervals(ons, b_arr, db_idxs)
    ts_val = str(meta.get("time_signature_meta") or "4")
    bpb_dummy = 3 if ts_val == "3" else 4
    ts_dummy = ((float(b_arr[0]), bpb_dummy, 4, bpb_dummy),) if b_arr.size else ()
    rec = {
        "entry_id": f"jtd::{meta['id']}",
        "piece_id": str(meta["id"]),
        "work_id": str(meta["work_family"]),
        "component_id": str(meta["work_family"]),
        "pianist_family": str(meta["pianist_family"]),
        "source": "jtd_v02",
        "corpus_source": "jtd_v02",
        "genre": "jazz",
        "timing_tier": "human_like",
        "onsets": ons,
        "offsets": offs,
        "pitches": pits,
        "velocities": vels,
        "pedals": peds,
        "beats_sec": b_arr,
        "downbeats_sec": db_arr,
        "beat_types": btypes,
        "time_signatures": ts_dummy,
        "primary_ts_label": "unknown",
        "has_label_downbeats": bool(meta.get("has_manual_first_downbeat", False)),
        "has_label_metre": False,
        "has_label_subbeat": False,
        "octave_ambig_flag": bool(meta.get("octave_ambig_flag", False)),
        "is_jtd_shared_tune": bool(is_shared),
        "swing_ratio_est": meta.get("swing_ratio_est"),
        "inactive_intervals": inact,
        "bpm": meta.get("bpm"),
        "ts_inferred_frac": 1.0,
    }
    return rec, n_bleed, int(inact.shape[0])


def build_pop909_train_cache(
    candidates_json: PathLike,
    output_pkl: PathLike,
    *,
    dataset_root: Optional[PathLike] = None,
    parse_pedals_fn: Optional[Callable[[pathlib.Path], Sequence[Any]]] = None,
) -> Dict[str, Any]:
    """Build `pop909_train.pkl` from a train-candidates JSON manifest."""
    cand_p = assert_safe_corpus_path(candidates_json)
    out_p = assert_safe_corpus_path(output_pkl)
    cand = json.loads(cand_p.read_text(encoding="utf-8"))
    items = [
        build_pop909_record(r, dataset_root=dataset_root, parse_pedals_fn=parse_pedals_fn)
        for r in cand["pop909_train"]
    ]
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as fh:
        pickle.dump(
            {"schema_version": 1, "source_bucket": "pop909", "items": items},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return {"output_pkl": str(out_p), "n_items": len(items), "sha256": sha256_file(out_p)}


def build_jtd_train_cache(
    candidates_json: PathLike,
    output_pkl: PathLike,
    *,
    dataset_root: Optional[PathLike] = None,
    parse_pedals_fn: Optional[Callable[[pathlib.Path], Sequence[Any]]] = None,
    dev_shared_titles: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Build `jtd_train.pkl` from a train-candidates JSON manifest."""
    cand_p = assert_safe_corpus_path(candidates_json)
    out_p = assert_safe_corpus_path(output_pkl)
    cand = json.loads(cand_p.read_text(encoding="utf-8"))
    eff_dev_titles: Optional[List[str]] = list(dev_shared_titles) if dev_shared_titles is not None else None
    if eff_dev_titles is None:
        dev_rows = None
        if isinstance(cand.get("eval_slices"), Mapping) and "jtd_dev_strict" in cand["eval_slices"]:
            dev_rows = cand["eval_slices"]["jtd_dev_strict"]
        elif "jtd_dev_strict" in cand:
            dev_rows = cand["jtd_dev_strict"]
        if dev_rows is not None:
            eff_dev_titles = []
            for dr in dev_rows:
                if isinstance(dr, Mapping):
                    eff_dev_titles.extend(_jtd_candidate_titles(dr))
    items: List[Dict[str, Any]] = []
    tot_bleed = 0
    tot_inact = 0
    tracks_with_inact = 0
    for r in cand["jtd_train_strict"]:
        rec, n_bleed, n_inact = build_jtd_record(
            r,
            dataset_root=dataset_root,
            parse_pedals_fn=parse_pedals_fn,
            dev_shared_titles=eff_dev_titles,
        )
        items.append(rec)
        tot_bleed += n_bleed
        if n_inact > 0:
            tracks_with_inact += 1
            tot_inact += n_inact
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as fh:
        pickle.dump(
            {"schema_version": 1, "source_bucket": "jtd_v02", "items": items},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return {
        "output_pkl": str(out_p),
        "n_items": len(items),
        "bleed_notes_dropped": tot_bleed,
        "tracks_with_inactive_bars": tracks_with_inact,
        "inactive_bars_total": tot_inact,
        "n_manual_first_db": sum(1 for x in items if x["has_label_downbeats"]),
        "n_shared_tune": sum(1 for x in items if x["is_jtd_shared_tune"]),
        "sha256": sha256_file(out_p),
    }


_GENERIC_CARVE_TOKENS: Set[str] = {
    "piano", "solo", "sonata", "sonatas", "prelude", "preludes", "etude", "etudes",
    "nocturne", "nocturnes", "waltz", "waltzes", "mazurka", "mazurkas", "ballade",
    "ballades", "scherzo", "scherzos", "polonaise", "polonaises", "impromptu",
    "fugue", "suite", "concerto", "variations", "movement", "allegro", "adagio",
    "andante", "lento", "presto", "moderato", "major", "minor", "no", "nr", "op",
}


def _is_distinctive_token_tuple(toks: Tuple[str, ...]) -> bool:
    if len(toks) >= 3:
        return True
    if len(toks) == 2 and any(len(t) >= 6 and t not in _GENERIC_CARVE_TOKENS for t in toks):
        return True
    return False


def _is_token_subsequence(sub: Tuple[str, ...], full: Tuple[str, ...]) -> bool:
    ns, nf = len(sub), len(full)
    if ns == 0 or ns > nf:
        return False
    for i in range(nf - ns + 1):
        if full[i : i + ns] == sub:
            return True
    return False


def _collect_carve80_matchers(split_json: PathLike) -> Tuple[Set[str], Set[str], Set[Tuple[str, ...]]]:
    from ..split_policy import canonical_work_equiv_keys

    sp_p = assert_safe_corpus_path(split_json)
    sp = json.loads(sp_p.read_text(encoding="utf-8"))
    raw_wids: List[str] = [str(w) for w in sp["val_work_ids"]]
    for g in sp.get("val_groups", ()):
        raw_wids.append(str(g.get("group_id", "")).removeprefix("g:"))
        for w in g.get("work_ids", ()):
            raw_wids.append(str(w))

    val_wids: Set[str] = set()
    val_eq_keys: Set[str] = set()
    val_tok_seqs: Set[Tuple[str, ...]] = set()
    for rw in raw_wids:
        nw = normalize_ascii(rw)
        if len(nw) >= 8:
            val_wids.add(nw)
        val_eq_keys.update(canonical_work_equiv_keys(rw))
        toks = tuple(nw.split())
        if _is_distinctive_token_tuple(toks):
            val_tok_seqs.add(toks)
    return val_wids, val_eq_keys, val_tok_seqs


def _collect_carve80_norm_work_ids(split_json: PathLike) -> Set[str]:
    val_wids, _eqs, _toks = _collect_carve80_matchers(split_json)
    return val_wids


def _matches_carve80(
    item: Mapping[str, Any],
    val_wids: Set[str],
    val_eq_keys: Set[str],
    val_tok_seqs: Set[Tuple[str, ...]],
    equiv_fn: Callable[..., Any],
) -> bool:
    wid_s = str(item["work_id"])
    nw = normalize_ascii(wid_s)
    if nw in val_wids:
        return True
    if equiv_fn(wid_s) & val_eq_keys:
        return True
    comp = str(item.get("composer") or "")
    title = str(item.get("title") or "")
    if (comp or title) and (equiv_fn(comp, title) & val_eq_keys):
        return True
    cand_toks = tuple(nw.split())
    cand_distinct = _is_distinctive_token_tuple(cand_toks)
    for vt in val_tok_seqs:
        if _is_token_subsequence(vt, cand_toks):
            return True
        if cand_distinct and _is_token_subsequence(cand_toks, vt):
            return True
    return False


def verify_multigenre_caches(
    cache_dir: PathLike,
    *,
    dev_manifest_json: PathLike,
    gqp_val_pkl: PathLike,
    carve80_split_json: PathLike,
    cache_names: Sequence[str] = DEFAULT_CACHE_NAMES,
    output_manifest_json: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Cross-verify multi-genre train caches for schema integrity and zero dev leakage."""
    t0 = time.monotonic()
    c_dir = assert_safe_corpus_path(cache_dir)
    man_p = assert_safe_corpus_path(dev_manifest_json)
    gqp_p = assert_safe_corpus_path(gqp_val_pkl)

    man = json.loads(man_p.read_text(encoding="utf-8"))
    gqp_doc = pickle.loads(gqp_p.read_bytes())
    if gqp_doc.get("split") != "val":
        raise RuntimeError(f"Expected GQP val split, got {gqp_doc.get('split')!r}")
    gqp_val = gqp_doc["items"]
    gqp_val_sids = {str(x["sample_id"]) for x in gqp_val}
    gqp_val_gids = {str(x["group_id"]) for x in gqp_val if x.get("group_id")}
    gqp_val_sgids = {str(x["score_group_id"]) for x in gqp_val if x.get("score_group_id")}

    pop_dev_ids = {str(x["id"]) for x in man["eval_slices"]["pop909_dev"]}
    pop_dev_arts = {str(x["artist_family"]) for x in man["eval_slices"]["pop909_dev"]}
    jtd_dev_ids = {str(x["id"]) for x in man["eval_slices"]["jtd_dev_strict"]}
    jtd_dev_pfs = {str(x["pianist_family"]) for x in man["eval_slices"]["jtd_dev_strict"]}
    from ..split_policy import canonical_work_equiv_keys

    val_wids, val_eq_keys, val_tok_seqs = _collect_carve80_matchers(carve80_split_json)

    manifest_entries: Dict[str, Any] = {}
    for cn in cache_names:
        cp = assert_safe_corpus_path(c_dir / cn)
        doc = pickle.loads(cp.read_bytes())
        items = doc["items"]
        if not items:
            raise RuntimeError(f"Empty cache: {cn}")
        for x in items:
            wid_s = str(x["work_id"])
            wid_low = wid_s.lower()
            for gk in NBM_GUARD_KEYWORDS:
                if gk in wid_low:
                    raise RuntimeError(f"Anti-leakage guard keyword {gk!r} hit in {cn}: {wid_s}")
            if _matches_carve80(x, val_wids, val_eq_keys, val_tok_seqs, canonical_work_equiv_keys):
                raise RuntimeError(f"carve80 work_id overlap detected in {cn}: {wid_s}")
            if cn.startswith("gqp_"):
                if str(x["piece_id"]) in gqp_val_sids:
                    raise RuntimeError(f"GQP val sample_id leak in {cn}: {x['piece_id']}")
                if str(x["group_id"]) in gqp_val_gids:
                    raise RuntimeError(f"GQP val group_id leak in {cn}: {x['group_id']}")
                if str(x["score_group_id"]) in gqp_val_sgids:
                    raise RuntimeError(f"GQP val score_group_id leak in {cn}: {x['score_group_id']}")
            elif cn == "pop909_train.pkl":
                if str(x["piece_id"]) in pop_dev_ids or str(x["artist_family"]) in pop_dev_arts:
                    raise RuntimeError(f"POP909 dev leak in {cn}: {x['piece_id']}")
            elif cn == "jtd_train.pkl":
                if str(x["piece_id"]) in jtd_dev_ids or str(x["pianist_family"]) in jtd_dev_pfs:
                    raise RuntimeError(f"JTD dev leak in {cn}: {x['piece_id']}")
        manifest_entries[cn] = {
            "n_items": len(items),
            "size_mb": round(cp.stat().st_size / 1e6, 2),
            "sha256": sha256_file(cp),
            "timing_tiers": dict(collections.Counter(str(x["timing_tier"]) for x in items)),
            "genres": dict(collections.Counter(str(x["genre"]) for x in items)),
            "n_has_db": sum(1 for x in items if x["has_label_downbeats"]),
            "n_has_metre": sum(1 for x in items if x["has_label_metre"]),
            "n_has_subbeat": sum(1 for x in items if x["has_label_subbeat"]),
            "n_octave_ambig": sum(1 for x in items if x["octave_ambig_flag"]),
            "n_unique_component_id": len({str(x["component_id"]) for x in items}),
        }

    result = {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "caches": manifest_entries,
    }
    if output_manifest_json is not None:
        out_p = assert_safe_corpus_path(output_manifest_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Build POP909 and JTD v0.2 train caches")
    ap.add_argument("--candidates-json", type=pathlib.Path, required=True)
    ap.add_argument("--output-dir", type=pathlib.Path, required=True)
    ap.add_argument("--pop909-root", type=pathlib.Path, default=None)
    ap.add_argument("--jtd-root", type=pathlib.Path, default=None)
    ap.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cross-verify output caches against dev manifests (default: True).",
    )
    ap.add_argument("--dev-manifest-json", type=pathlib.Path, default=None)
    ap.add_argument("--gqp-val-pkl", type=pathlib.Path, default=None)
    ap.add_argument("--carve80-split-json", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    pop_info = build_pop909_train_cache(
        args.candidates_json,
        args.output_dir / "pop909_train.pkl",
        dataset_root=args.pop909_root,
    )
    jtd_info = build_jtd_train_cache(
        args.candidates_json,
        args.output_dir / "jtd_train.pkl",
        dataset_root=args.jtd_root,
    )
    print(f"[POP909-CACHE] n={pop_info['n_items']} sha={pop_info['sha256'][:12]}...")
    print(
        f"[JTD-CACHE] n={jtd_info['n_items']} bleed_dropped={jtd_info['bleed_notes_dropped']} "
        f"inactive_bars={jtd_info['inactive_bars_total']} sha={jtd_info['sha256'][:12]}..."
    )
    if args.verify:
        if not (args.dev_manifest_json and args.gqp_val_pkl and args.carve80_split_json):
            raise ValueError(
                "--verify requires --dev-manifest-json, --gqp-val-pkl, and --carve80-split-json"
            )
        man = verify_multigenre_caches(
            args.output_dir,
            dev_manifest_json=args.dev_manifest_json,
            gqp_val_pkl=args.gqp_val_pkl,
            carve80_split_json=args.carve80_split_json,
            output_manifest_json=args.output_dir / "cache_manifest.json",
        )
        print(f"[VERIFY PASS] {len(man['caches'])} caches verified in {man['elapsed_sec']}s")


if __name__ == "__main__":
    main()

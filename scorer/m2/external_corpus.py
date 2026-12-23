"""Real aligned external piano score-performance data engine (Milestone 2 / Bet A).

Provides:
  1. Three-stage strict anti-leakage gate (`ExternalAntiLeakageGate`) blocking any
     work overlapping `(n)ASAP` `heldout_eval` (60 works) or `internal_dev` (24 works)
     via:
       - Layer 1: Exact normalized `(composer, title)` self-match + alias/catalogue denylist.
       - Layer 2a: Transposition-invariant pitch-interval 8-gram collinear matching.
       - Layer 2b: Transposition-invariant 128-perm pitch-interval 7-gram MinHash Jaccard
                   and exact full-corpus excerpt containment (evaluated against ALL protected works).
     Enforces 100% per-work reference index coverage and persists a deterministic SHA-256
     `protected_works_fingerprint` verified at load time by every trainer.
  2. Unfolded/folded MusicXML measure/beat/note extractor (`extract_unfolded_score_grid`).
  3. Direct parsers for pre-aligned corpora:
       - **PERiScoPe v1.1** (`license_tag="nc"`, CC-BY-NC-SA 4.0) with monotone piecewise-shift
         anchoring onto unmodified raw human performance MIDI + pedals and full-denominator
         coverage checks.
       - **Vienna 4x22** (`license_tag="cc_by"`, CC BY 4.0) preserving exact gold `.match`
         note-to-note score IDs.
  4. **Jump-HMM / repeat-safe symbolic score-to-performance aligner**
     (`align_score_to_performance_jump_hmm`) for unaligned score+MIDI pairs such as
     **ATEPP v1.2** (`license_tag="cc_by"`, CC BY 4.0) or MAESTRO+PDMX, with exact
     non-overlapping played-segment stitching and beat-level `"bR"` confidence masking.
  5. Atomic staged multiprocessing compiler (`compile_external_corpus`) and streaming/verified
     loaders (`iter_external_asap_pieces`, `load_external_asap_pieces`,
     `load_external_cached_pieces`) preserving explicit `license_tag` (`"cc_by"` vs `"nc"`).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import struct
import time
import unicodedata
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import mido
import numpy as np

from ..asap_loader import compute_tempo_steadiness, parse_midi_pedals, tempo_steadiness_bucket
from ..types import AsapPiece, NoteEvent, PedalInterval, ScoreNoteRef, TimeSignature
from .pdmx_filter import (
    AntiLeakageGate,
    _canonical_surname,
    _norm_text,
    compute_protected_works_fingerprint,
    parse_score_file,
)
from .splits import DEFAULT_ASAP_DIR, canonical_work_id
from .synth import ScoreNote

DEFAULT_ASAP_MANIFEST = Path("scorer/results/m2/asap_splits_manifest.json")
DEFAULT_EXTERNAL_OUTPUT = Path("./datasets/external_aligned/compiled_v1")

COMMERCIAL_CLEAN_LICENSES: Set[str] = {"cc_by", "cc0", "pdm"}
ALL_LICENSE_TAGS: Set[str] = {"cc_by", "cc0", "pdm", "nc"}

SOURCE_PROVENANCE: Dict[str, Dict[str, str]] = {
    "periscope": {
        "name": "PERiScoPe",
        "version": "1.1",
        "license_tag": "nc",
        "license_spdx": "CC-BY-NC-SA-4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "source_url": "https://huggingface.co/datasets/SyMuPe/PERiScoPe",
        "attribution": "SyMuPe / PERiScoPe v1.1 (Borovik et al., 2025/2026)",
    },
    "atepp": {
        "name": "ATEPP",
        "version": "1.2",
        "license_tag": "cc_by",
        "license_spdx": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_url": "https://github.com/tangjjbetsy/ATEPP",
        "attribution": "ATEPP v1.2 (Zhang, Tang, Rafee, Fazekas & Dixon, ISMIR 2022)",
    },
    "vienna4x22": {
        "name": "Vienna 4x22 Piano Corpus",
        "version": "1.0.0",
        "license_tag": "cc_by",
        "license_spdx": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_url": "https://github.com/CPJKU/vienna4x22",
        "attribution": "Vienna 4x22 Piano Corpus (Goebl, 1999; CPJKU match v1.0.0)",
    },
}

# Deterministic 64-bit universal hash parameters for 128-perm MinHash
_MINHASH_NUM_PERM: int = 128
_MINHASH_COEFFS: Tuple[Tuple[int, int], ...] = tuple(
    (
        (int.from_bytes(hashlib.blake2b(f"mh_a_{i}".encode("ascii"), digest_size=8).digest(), "little") | 1),
        int.from_bytes(hashlib.blake2b(f"mh_b_{i}".encode("ascii"), digest_size=8).digest(), "little"),
    )
    for i in range(_MINHASH_NUM_PERM)
)

# ---------------------------------------------------------------------------
# Fast O(N log N) Grouped Anchor Median Helper
# ---------------------------------------------------------------------------


def _grouped_median_by_q(
    anchor_qs: np.ndarray,
    anchor_ts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Compute sorted unique rounded `q` and median `t` in O(N log N) without O(N^2) scans."""
    if anchor_qs.size == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64), []
    q_round = np.round(anchor_qs, 6)
    order = np.argsort(q_round, kind="mergesort")
    qs_sorted = q_round[order]
    ts_sorted = anchor_ts[order]

    change = np.empty(qs_sorted.size, dtype=bool)
    change[0] = True
    change[1:] = qs_sorted[1:] != qs_sorted[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], qs_sorted.size)

    uniq_q = qs_sorted[starts]
    med_t = np.empty(starts.size, dtype=np.float64)
    residuals: List[float] = []
    for k, (s, e) in enumerate(zip(starts, ends)):
        sl = ts_sorted[s:e]
        mt = float(np.median(sl))
        med_t[k] = mt
        if (e - s) > 1:
            residuals.extend(np.abs(sl - mt).tolist())
    return uniq_q, med_t, residuals


def _monotonic_anchor_curve(
    anchor_qs: np.ndarray,
    anchor_ts: np.ndarray,
    *,
    tol_back_sec: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Collapse chord anchors to a strictly non-decreasing `(uniq_q, med_t)` curve."""
    uniq_q, med_t, residuals = _grouped_median_by_q(anchor_qs, anchor_ts)
    if uniq_q.size == 0:
        return uniq_q, med_t, residuals
    keep = np.ones(uniq_q.size, dtype=bool)
    max_t = -1e9
    for i in range(uniq_q.size):
        if med_t[i] < max_t - tol_back_sec:
            keep[i] = False
        else:
            max_t = max(max_t, float(med_t[i]))
    return uniq_q[keep], med_t[keep], residuals


# ---------------------------------------------------------------------------
# Layer 2b: Transposition-Invariant Melodic / Pitch-Interval MinHash
# ---------------------------------------------------------------------------


def notes_events_to_score_notes(
    notes: Sequence[NoteEvent],
    *,
    chord_tol_sec: float = 0.035,
) -> List[ScoreNote]:
    """Convert performance `NoteEvent`s into onset-clustered `ScoreNote`s for content fingerprinting."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.onset_sec, -n.pitch))
    out: List[ScoreNote] = []
    cluster_idx = 0
    cluster_t = ordered[0].onset_sec
    for nt in ordered:
        if nt.onset_sec - cluster_t > chord_tol_sec:
            cluster_idx += 1
            cluster_t = nt.onset_sec
        out.append(ScoreNote(onset_q=float(cluster_idx), dur_q=1.0, pitch=int(nt.pitch), staff=1, voice=1))
    return out


def extract_interval_7gram_hashes(notes: Sequence[ScoreNote]) -> Set[int]:
    """Extract transposition-invariant 64-bit hashes of top-line & bass-line pitch-interval 7-grams."""
    if not notes:
        return set()
    ordered = sorted(notes, key=lambda n: n.onset_q)
    top_p: List[int] = []
    bass_p: List[int] = []
    cur_q = ordered[0].onset_q
    c_max = ordered[0].pitch
    c_min = ordered[0].pitch
    for nt in ordered[1:]:
        if abs(nt.onset_q - cur_q) <= 1e-6:
            if nt.pitch > c_max:
                c_max = nt.pitch
            if nt.pitch < c_min:
                c_min = nt.pitch
        else:
            top_p.append(c_max)
            bass_p.append(c_min)
            cur_q = nt.onset_q
            c_max = nt.pitch
            c_min = nt.pitch
    top_p.append(c_max)
    bass_p.append(c_min)

    hashes: Set[int] = set()
    for stream_id, seq in ((0, top_p), (1, bass_p)):
        if len(seq) < 8:
            continue
        ivs = [max(-127, min(127, seq[i + 1] - seq[i])) for i in range(len(seq) - 1)]
        for pos in range(len(ivs) - 6):
            g = ivs[pos : pos + 7]
            if len(set(g)) <= 2:
                continue
            if all(x in (1, 2) for x in g) or all(x in (-1, -2) for x in g):
                continue
            raw = struct.pack("B7b", stream_id, *g)
            h = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
            hashes.add(h)
    return hashes


def compute_interval_minhash(
    notes: Sequence[ScoreNote],
    *,
    num_perm: int = _MINHASH_NUM_PERM,
) -> Optional[np.ndarray]:
    """Compute a transposition-invariant pitch-interval MinHash signature (`uint64[num_perm]`)."""
    hashes = extract_interval_7gram_hashes(notes)
    if len(hashes) < 8:
        return None
    h_arr = np.fromiter(hashes, dtype=np.uint64, count=len(hashes))
    sig = np.empty((num_perm,), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for i in range(num_perm):
            a, b = _MINHASH_COEFFS[i]
            sig[i] = np.min((h_arr * np.uint64(a)) + np.uint64(b))
    return sig


def minhash_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Estimate Jaccard similarity between two MinHash signatures."""
    if sig_a.shape != sig_b.shape or sig_a.size == 0:
        return 0.0
    return float(np.mean(sig_a == sig_b))


@dataclass
class LeakageAudit:
    """Exact rejection counters logged by `ExternalAntiLeakageGate`."""

    checked_works: int = 0
    accepted_works: int = 0
    rejected_layer1_metadata: int = 0
    rejected_layer2_8gram: int = 0
    rejected_layer2_minhash: int = 0
    rejected_insufficient_evidence: int = 0
    rejected_perf_content: int = 0
    rejected_examples: List[Dict[str, str]] = field(default_factory=list)

    def record_rejection(self, layer: str, work_id: str, detail: str) -> None:
        if layer == "layer1_metadata":
            self.rejected_layer1_metadata += 1
        elif layer == "layer2_8gram":
            self.rejected_layer2_8gram += 1
        elif layer == "layer2_minhash":
            self.rejected_layer2_minhash += 1
        elif layer == "insufficient_evidence":
            self.rejected_insufficient_evidence += 1
        elif layer == "perf_content":
            self.rejected_perf_content += 1
        if len(self.rejected_examples) < 50:
            self.rejected_examples.append({"layer": layer, "work_id": work_id, "detail": detail})


class ExternalAntiLeakageGate:
    """Strict 3-stage anti-leakage gate against ALL `(n)ASAP` `heldout_eval` + `internal_dev` works.

    Combines:
      - Layer 1: Exact normalized `(composer, title)` self-match + catalogue/alias denylist.
      - Layer 2a: Transposition-invariant pitch-interval 8-gram collinear matching.
      - Layer 2b: Transposition-invariant 128-perm pitch-interval 7-gram MinHash Jaccard (`>= 0.22`)
                  AND exact 7-gram set containment (`>= 0.30` with `>= 14` hits) evaluated against
                  ALL protected works (never restricted to top-K Jaccard!).
    """

    def __init__(
        self,
        base_gate: AntiLeakageGate,
        ref_minhashes: Sequence[Tuple[str, np.ndarray, Set[int]]],
        *,
        protected_fingerprint: str = "",
        minhash_jaccard_thresh: float = 0.22,
        containment_thresh: float = 0.30,
        min_candidate_hashes: int = 8,
    ) -> None:
        self.base_gate = base_gate
        self.ref_minhashes = list(ref_minhashes)
        self.protected_fingerprint = protected_fingerprint
        self.minhash_jaccard_thresh = float(minhash_jaccard_thresh)
        self.containment_thresh = float(containment_thresh)
        self.min_candidate_hashes = int(min_candidate_hashes)

        # Exact normalized `(surname, norm_title)` lookup guaranteeing 100% self-match on all protected works
        self._exact_meta: Dict[Tuple[str, str], str] = {}
        for w in self.base_gate.protected_works:
            wid = str(w["canonical_work_id"])
            sur = _canonical_surname(str(w["composer"]))
            nt = _norm_text(str(w["title"]))
            if sur and nt:
                self._exact_meta[(sur, nt)] = wid

        if self.ref_minhashes:
            self._ref_wids = [w for w, _, _ in self.ref_minhashes]
            self._ref_mh_mat = np.stack([mh for _, mh, _ in self.ref_minhashes], axis=0)
            self._ref_hash_sets = [hs for _, _, hs in self.ref_minhashes]
        else:
            self._ref_wids = []
            self._ref_mh_mat = np.zeros((0, _MINHASH_NUM_PERM), dtype=np.uint64)
            self._ref_hash_sets = []

    @classmethod
    def from_asap_manifest(
        cls,
        manifest_path: Path = DEFAULT_ASAP_MANIFEST,
        asap_dir: Path = DEFAULT_ASAP_DIR,
        *,
        splits: Tuple[str, ...] = ("heldout_eval", "internal_dev"),
        minhash_jaccard_thresh: float = 0.22,
        containment_thresh: float = 0.30,
        require_full_coverage: bool = True,
    ) -> "ExternalAntiLeakageGate":
        manifest_path = Path(manifest_path)
        asap_dir = Path(asap_dir)
        protected_fp = compute_protected_works_fingerprint(manifest_path, splits=splits)
        base_gate = AntiLeakageGate.from_asap_manifest(
            manifest_path,
            asap_dir,
            splits=splits,
            require_full_coverage=require_full_coverage,
        )

        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        target_splits = set(splits)
        prot_wids = {str(r["canonical_work_id"]) for r in data.get("rows", []) if r.get("split") in target_splits}
        wid_to_xmls: Dict[str, Set[str]] = defaultdict(set)
        for row in data.get("rows", []):
            wid = str(row.get("canonical_work_id", ""))
            if wid in prot_wids:
                rel = str(row.get("source_score_id", "")).strip()
                if rel:
                    wid_to_xmls[wid].add(rel)

        # Verify 8-gram coverage per protected work in base_gate
        indexed_work_idxs: Set[int] = set()
        for hits in base_gate.ref_index.values():
            for w_idx, _ in hits:
                indexed_work_idxs.add(w_idx)

        ref_minhashes: List[Tuple[str, np.ndarray, Set[int]]] = []
        missing_works: List[str] = []
        for w_info in base_gate.protected_works:
            w_idx = int(w_info["work_idx"])
            wid = str(w_info["canonical_work_id"])
            combined_hashes: Set[int] = set()
            for rel in sorted(wid_to_xmls.get(wid, ())):
                xml_p = asap_dir / rel
                if not xml_p.is_file():
                    continue
                parsed, err = parse_score_file(xml_p, enforce_sanity=False)
                if parsed is None or err is not None:
                    continue
                combined_hashes.update(extract_interval_7gram_hashes(parsed.notes))
            if len(combined_hashes) >= 8 and w_idx in indexed_work_idxs:
                h_arr = np.fromiter(combined_hashes, dtype=np.uint64, count=len(combined_hashes))
                sig = np.empty((_MINHASH_NUM_PERM,), dtype=np.uint64)
                with np.errstate(over="ignore"):
                    for i in range(_MINHASH_NUM_PERM):
                        a, b = _MINHASH_COEFFS[i]
                        sig[i] = np.min((h_arr * np.uint64(a)) + np.uint64(b))
                ref_minhashes.append((wid, sig, combined_hashes))
            else:
                missing_works.append(wid)

        if require_full_coverage and missing_works:
            raise RuntimeError(
                f"Incomplete anti-leakage reference index: {len(missing_works)}/{len(base_gate.protected_works)} "
                f"protected works lack usable XML fingerprints (e.g. {missing_works[:5]}). "
                f"Verify --asap-dir ({asap_dir}) and --manifest ({manifest_path})."
            )

        return cls(
            base_gate=base_gate,
            ref_minhashes=ref_minhashes,
            protected_fingerprint=protected_fp,
            minhash_jaccard_thresh=minhash_jaccard_thresh,
            containment_thresh=containment_thresh,
        )

    def check_metadata(
        self,
        composer: str,
        title: str,
        movement: str = "",
        extra_texts: Sequence[str] = (),
    ) -> Optional[str]:
        """Layer 1 check: exact normalized self-match + normalized catalogue/alias denylist."""
        clean_comp = composer.replace("_", " ").replace("/", " ")
        clean_title = " ".join([title, movement]).replace("_", " ").replace("/", " ").strip()
        cand_sur = _canonical_surname(clean_comp)
        cand_norm_title = _norm_text(clean_title)
        if cand_sur and cand_norm_title:
            exact_hit = self._exact_meta.get((cand_sur, cand_norm_title))
            if exact_hit is not None:
                return exact_hit
        extras = [str(x).replace("_", " ").replace("/", " ") for x in extra_texts]
        return self.base_gate.check_metadata(clean_comp, clean_title, extra_texts=extras)

    def check_minhash(self, notes: Sequence[ScoreNote]) -> Tuple[Optional[Tuple[str, str]], bool]:
        """Layer 2b check: returns `(hit_or_none, has_sufficient_evidence)`.

        Evaluates MinHash Jaccard AND exact 7-gram containment against ALL protected works so a short
        excerpt inside a long work is never missed by top-K Jaccard pruning.
        """
        if self._ref_mh_mat.shape[0] == 0:
            return None, True
        cand_hashes = extract_interval_7gram_hashes(notes)
        if len(cand_hashes) < self.min_candidate_hashes:
            return None, False
        h_arr = np.fromiter(cand_hashes, dtype=np.uint64, count=len(cand_hashes))
        cand_sig = np.empty((_MINHASH_NUM_PERM,), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for i in range(_MINHASH_NUM_PERM):
                a, b = _MINHASH_COEFFS[i]
                cand_sig[i] = np.min((h_arr * np.uint64(a)) + np.uint64(b))

        jaccards = np.mean(self._ref_mh_mat == cand_sig[None, :], axis=1)
        best_idx = int(np.argmax(jaccards))
        best_j = float(jaccards[best_idx])
        if best_j >= self.minhash_jaccard_thresh:
            return (self._ref_wids[best_idx], f"minhash_jaccard={best_j:.3f}"), True

        # Exact excerpt containment evaluated against ALL protected works
        n_cand = float(len(cand_hashes))
        for i, ref_hs in enumerate(self._ref_hash_sets):
            inter = len(cand_hashes.intersection(ref_hs))
            if inter >= 14:
                cont = inter / max(1.0, min(n_cand, float(len(ref_hs))))
                if cont >= self.containment_thresh:
                    return (self._ref_wids[i], f"minhash_containment={cont:.3f}_inter={inter}"), True
        return None, True

    def check_content_only(
        self,
        notes: Sequence[ScoreNote],
        *,
        reject_insufficient_evidence: bool = True,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Run Layer 2a + Layer 2b content fingerprinting (used on both scores and performances)."""
        l2a = self.base_gate.check_content(notes)
        if l2a is not None:
            return True, "layer2_8gram", f"{l2a[0]} ({l2a[1]})"

        l2b, has_ev = self.check_minhash(notes)
        if l2b is not None:
            return True, "layer2_minhash", f"{l2b[0]} ({l2b[1]})"
        if reject_insufficient_evidence and not has_ev:
            return True, "insufficient_evidence", f"too_few_7grams(<{self.min_candidate_hashes})"
        return False, None, None

    def check(
        self,
        composer: str,
        title: str,
        notes: Sequence[ScoreNote],
        *,
        movement: str = "",
        extra_texts: Sequence[str] = (),
        reject_insufficient_evidence: bool = True,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Run full Layer 1 + Layer 2a (8-gram) + Layer 2b (MinHash + full containment) gate."""
        l1 = self.check_metadata(composer, title, movement=movement, extra_texts=extra_texts)
        if l1 is not None:
            return True, "layer1_metadata", l1
        return self.check_content_only(notes, reject_insufficient_evidence=reject_insufficient_evidence)


# ---------------------------------------------------------------------------
# Unfolded / Folded MusicXML Measure, Beat, and ScoreNoteRef Extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreMeasureGrid:
    """Exact measure boundary and metre descriptor in quarter-note coordinates."""

    measure_idx: int
    start_q: float
    end_q: float
    ts_num: int
    ts_den: int
    beats_per_bar: int
    qpb: float
    is_pickup: bool


@dataclass
class UnfoldedScoreGrid:
    """MusicXML measures, beat positions, key signatures, and `ScoreNoteRef`s."""

    measures: List[ScoreMeasureGrid]
    beat_qs: np.ndarray
    beat_is_db: np.ndarray
    beat_measure_idx: np.ndarray
    beat_ts: List[Tuple[int, int, int]]
    key_signatures_q: List[Tuple[float, int]]
    score_notes: List[ScoreNoteRef]
    fingerprint_notes: List[ScoreNote]
    repeat_jumps: List[Tuple[int, int]]


def _normalize_ts_params(num: int, den: int) -> Tuple[int, int, int, float]:
    num = max(1, min(32, int(num)))
    den = int(den) if int(den) in (1, 2, 4, 8, 16, 32) else 4
    ts = TimeSignature(num, den)
    return num, den, ts.beats_per_bar, ts.quarters_per_beat


def _extract_grid_from_partitura(xml_path: Path, *, unfold: bool = True) -> Optional[UnfoldedScoreGrid]:
    """Parse MusicXML / MXL via Partitura preserving exact measure lengths, pickups, and spelling."""
    import partitura as pt

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score = pt.load_score(str(xml_path))
            part = pt.score.merge_parts(score)
            work_part = pt.score.unfold_part_maximal(part) if unfold else part
            qm = work_part.quarter_map
            sa = work_part.note_array(
                include_pitch_spelling=True,
                include_metrical_position=True,
                include_staff=True,
            )
            ms = list(work_part.iter_all(pt.score.Measure))
            tss_pt = list(work_part.iter_all(pt.score.TimeSignature))
            kss_pt = list(work_part.iter_all(pt.score.KeySignature))
            reps_pt = list(work_part.iter_all(pt.score.Repeat)) if not unfold else []
    except Exception:
        return None

    if len(sa) == 0 or not ms:
        return None

    ts_list = sorted(
        [(float(qm(t.start.t)), int(t.beats), int(t.beat_type)) for t in tss_pt],
        key=lambda x: x[0],
    )
    if not ts_list:
        ts_list = [(float(qm(ms[0].start.t)), 4, 4)]

    ks_list = sorted(
        [(float(qm(k.start.t)), max(-7, min(7, int(k.fifths)))) for k in kss_pt],
        key=lambda x: x[0],
    )
    if not ks_list:
        ks_list = [(float(qm(ms[0].start.t)), 0)]

    measures: List[ScoreMeasureGrid] = []
    beat_qs: List[float] = []
    beat_is_db: List[bool] = []
    beat_m_idx: List[int] = []
    beat_ts: List[Tuple[int, int, int]] = []

    ts_idx = 0
    for m in ms:
        m_start = float(qm(m.start.t))
        m_end = float(qm(m.end.t))
        m_len = m_end - m_start
        if m_len <= 1e-4:
            continue
        while ts_idx + 1 < len(ts_list) and ts_list[ts_idx + 1][0] <= m_start + 1e-4:
            ts_idx += 1
        num, den, bpb, qpb = _normalize_ts_params(ts_list[ts_idx][1], ts_list[ts_idx][2])
        nom_bar = TimeSignature(num, den).quarters_per_bar
        is_pickup = (len(measures) == 0) and (m_len < nom_bar - 1e-3)
        m_idx = len(measures)
        measures.append(ScoreMeasureGrid(m_idx, m_start, m_end, num, den, bpb, qpb, is_pickup))
        if is_pickup:
            n_pick = int(round(m_len / qpb))
            for k in range(n_pick, 0, -1):
                bq = m_end - k * qpb
                if bq >= m_start - 1e-3:
                    beat_qs.append(bq)
                    beat_is_db.append(False)
                    beat_m_idx.append(m_idx)
                    beat_ts.append((num, den, bpb))
        else:
            n_b = max(1, int(round(m_len / qpb)))
            for b in range(n_b):
                bq = m_start + b * qpb
                if bq < m_end - 1e-3:
                    beat_qs.append(bq)
                    beat_is_db.append(b == 0)
                    beat_m_idx.append(m_idx)
                    beat_ts.append((num, den, bpb))

    if len(beat_qs) < 4:
        return None

    score_notes: List[ScoreNoteRef] = []
    fp_notes: List[ScoreNote] = []
    for row in sa:
        pitch = int(row["pitch"])
        if not (21 <= pitch <= 108):
            continue
        oq = float(row["onset_quarter"])
        dq = max(0.0, float(row["duration_quarter"]))
        staff_raw = int(row["staff"])
        staff_val = staff_raw if staff_raw in (1, 2) else (1 if pitch >= 60 else 2)
        voice_val = max(1, int(row["voice"]))
        score_notes.append(
            ScoreNoteRef(
                score_id=str(row["id"]),
                pitch=pitch,
                onset_beat=float(row["onset_beat"]),
                duration_beat=max(0.0, float(row["duration_beat"])),
                onset_quarter=oq,
                duration_quarter=dq,
                staff=staff_val,
                voice=voice_val,
                step=str(row["step"]),
                alter=int(row["alter"]),
                octave=int(row["octave"]),
                is_downbeat=bool(int(row["is_downbeat"])),
            )
        )
        fp_notes.append(ScoreNote(onset_q=oq, dur_q=max(0.0625, dq), pitch=pitch, staff=staff_val, voice=voice_val))

    if len(score_notes) < 20:
        return None

    repeat_jumps: List[Tuple[int, int]] = []
    if reps_pt and measures:
        m_starts = np.asarray([m.start_q for m in measures], dtype=np.float64)
        for rep in reps_pt:
            if rep.start is None or rep.end is None:
                continue
            rs_q = float(qm(rep.start.t))
            re_q = float(qm(rep.end.t))
            s_idx = int(np.clip(np.searchsorted(m_starts, rs_q + 1e-3) - 1, 0, len(measures) - 1))
            e_idx = int(np.clip(np.searchsorted(m_starts, re_q - 1e-3) - 1, 0, len(measures) - 1))
            if e_idx > s_idx:
                repeat_jumps.append((e_idx, s_idx))

    return UnfoldedScoreGrid(
        measures=measures,
        beat_qs=np.asarray(beat_qs, dtype=np.float64),
        beat_is_db=np.asarray(beat_is_db, dtype=bool),
        beat_measure_idx=np.asarray(beat_m_idx, dtype=np.int32),
        beat_ts=beat_ts,
        key_signatures_q=ks_list,
        score_notes=score_notes,
        fingerprint_notes=fp_notes,
        repeat_jumps=repeat_jumps,
    )


def _attach_ottava_to_score_grid(grid: Optional[UnfoldedScoreGrid], xml_path: Path) -> Optional[UnfoldedScoreGrid]:
    """Attach MusicXML ottava labels to `grid.score_notes` and `grid.fingerprint_notes` when available."""
    if grid is None or not Path(xml_path).is_file():
        return grid
    try:
        from scorer.m2.ottava_labels import (
            attach_ottava_to_pdmx_notes,
            extract_ottava_note_labels,
            extract_partitura_id_ottava_map,
            lookup_ottava_for_score_id,
        )

        info = extract_ottava_note_labels(xml_path, include_pdmx_keys=True)
        if not info.get("ok"):
            return grid
        unif = info.get("uniform_label")
        id_map = info.get("by_xml_id", {}) if unif is not None else extract_partitura_id_ottava_map(xml_path, info)
        updated_refs: List[ScoreNoteRef] = []
        for sn in grid.score_notes:
            sh, mk = lookup_ottava_for_score_id(id_map, sn.score_id, uniform_label=unif)
            updated_refs.append(
                ScoreNoteRef(
                    score_id=sn.score_id,
                    pitch=sn.pitch,
                    onset_beat=sn.onset_beat,
                    duration_beat=sn.duration_beat,
                    onset_quarter=sn.onset_quarter,
                    duration_quarter=sn.duration_quarter,
                    staff=sn.staff,
                    voice=sn.voice,
                    step=sn.step,
                    alter=sn.alter,
                    octave=sn.octave,
                    is_downbeat=sn.is_downbeat,
                    ottava_shift=int(sh),
                    ottava_mask=bool(mk),
                )
            )
        grid.score_notes = updated_refs
        if grid.fingerprint_notes and info.get("by_pdmx_key"):
            grid.fingerprint_notes = attach_ottava_to_pdmx_notes(grid.fingerprint_notes, info)
    except Exception:
        return grid
    return grid


def extract_unfolded_score_grid(xml_path: Path, *, unfold: bool = True) -> Optional[UnfoldedScoreGrid]:
    """Extract an `UnfoldedScoreGrid` from MusicXML/MXL (Partitura primary, `pdmx_filter` fallback)."""
    grid = _extract_grid_from_partitura(xml_path, unfold=unfold)
    if grid is not None:
        return _attach_ottava_to_score_grid(grid, xml_path)

    parsed, err = parse_score_file(xml_path, enforce_sanity=False)
    if parsed is None or err is not None or not parsed.bars or len(parsed.notes) < 20:
        return None

    measures: List[ScoreMeasureGrid] = []
    beat_qs: List[float] = []
    beat_is_db: List[bool] = []
    beat_m_idx: List[int] = []
    beat_ts: List[Tuple[int, int, int]] = []
    for i, b in enumerate(parsed.bars):
        num, den, bpb, qpb = _normalize_ts_params(b.ts_num, b.ts_den)
        nom_bar = TimeSignature(num, den).quarters_per_bar
        is_pick = (i == 0) and (b.len_q < nom_bar - 1e-3)
        measures.append(ScoreMeasureGrid(i, b.start_q, b.start_q + b.len_q, num, den, bpb, qpb, is_pick))
        if is_pick:
            n_pick = int(round(b.len_q / qpb))
            for k in range(n_pick, 0, -1):
                bq = (b.start_q + b.len_q) - k * qpb
                if bq >= b.start_q - 1e-3:
                    beat_qs.append(bq)
                    beat_is_db.append(False)
                    beat_m_idx.append(i)
                    beat_ts.append((num, den, bpb))
        else:
            n_b = max(1, int(round(b.len_q / qpb)))
            for bi in range(n_b):
                bq = b.start_q + bi * qpb
                if bq < b.start_q + b.len_q - 1e-3:
                    beat_qs.append(bq)
                    beat_is_db.append(bi == 0)
                    beat_m_idx.append(i)
                    beat_ts.append((num, den, bpb))

    if len(beat_qs) < 4:
        return None

    _pc_step = [("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0), ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0)]
    s_refs: List[ScoreNoteRef] = []
    for idx, n in enumerate(parsed.notes):
        if not (21 <= n.pitch <= 108):
            continue
        st, al = _pc_step[n.pitch % 12]
        octv = (n.pitch // 12) - 1
        s_refs.append(
            ScoreNoteRef(
                score_id=f"n{idx}",
                pitch=int(n.pitch),
                onset_beat=float(n.onset_q),
                duration_beat=float(n.dur_q),
                onset_quarter=float(n.onset_q),
                duration_quarter=float(n.dur_q),
                staff=int(n.staff) if int(n.staff) in (1, 2) else (1 if n.pitch >= 60 else 2),
                voice=max(1, int(n.voice)),
                step=st,
                alter=al,
                octave=octv,
                is_downbeat=False,
            )
        )
    grid_fb = UnfoldedScoreGrid(
        measures=measures,
        beat_qs=np.asarray(beat_qs, dtype=np.float64),
        beat_is_db=np.asarray(beat_is_db, dtype=bool),
        beat_measure_idx=np.asarray(beat_m_idx, dtype=np.int32),
        beat_ts=beat_ts,
        key_signatures_q=[(0.0, 0)],
        score_notes=s_refs,
        fingerprint_notes=list(parsed.notes),
        repeat_jumps=[],
    )
    return _attach_ottava_to_score_grid(grid_fb, xml_path)


# ---------------------------------------------------------------------------
# Fast MIDI Parsing & Performance Tail Trimming
# ---------------------------------------------------------------------------


def parse_midi_notes_and_pedals(midi_path: Path) -> Tuple[List[NoteEvent], List[PedalInterval]]:
    """Parse performance MIDI into `NoteEvent`s (key-held offsets, piano range 21..108) and sustain pedals."""
    mf = mido.MidiFile(str(midi_path))
    notes: List[NoteEvent] = []
    active: Dict[int, List[Tuple[float, int]]] = {}
    t = 0.0
    note_idx = 0
    for msg in mf:
        t += float(msg.time)
        if msg.type == "note_on" and msg.velocity > 0:
            if 21 <= msg.note <= 108:
                active.setdefault(msg.note, []).append((t, max(1, min(127, int(msg.velocity)))))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            stk = active.get(msg.note)
            if stk:
                on_t, vel = stk.pop(0)
                off_t = max(t, on_t + 0.02)
                notes.append(NoteEvent(on_t, off_t, int(msg.note), vel, f"n{note_idx}"))
                note_idx += 1
    for pitch, stk in active.items():
        for on_t, vel in stk:
            notes.append(NoteEvent(on_t, on_t + 0.10, int(pitch), vel, f"n{note_idx}"))
            note_idx += 1
    notes.sort(key=lambda n: (n.onset_sec, n.pitch, n.note_id))
    pedals = parse_midi_pedals(midi_path)
    return notes, pedals


def _parse_midi_note_on_order(midi_path: Path) -> List[Tuple[float, int, int]]:
    mf = mido.MidiFile(str(midi_path))
    t = 0.0
    out: List[Tuple[float, int, int]] = []
    for msg in mf:
        t += float(msg.time)
        if msg.type == "note_on" and msg.velocity > 0:
            out.append((t, int(msg.note), int(msg.velocity)))
    return out


def _parse_score_midi_note_on_quarters(score_midi_path: Path) -> List[Tuple[float, int]]:
    mf = mido.MidiFile(str(score_midi_path))
    tpb = max(1, int(mf.ticks_per_beat))
    out: List[Tuple[float, int]] = []
    for tr in mf.tracks:
        tk = 0
        for msg in tr:
            tk += int(msg.time)
            if msg.type == "note_on" and msg.velocity > 0:
                out.append((float(tk) / float(tpb), int(msg.note)))
    return out


def _trim_unaligned_performance_tails(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beats_sec: Sequence[float],
    *,
    pad_sec: float = 2.0,
) -> Tuple[List[NoteEvent], List[PedalInterval], float]:
    """Keep notes/pedals within `[beats_sec[0]-pad_sec, beats_sec[-1]+pad_sec]`; return supported note frac."""
    if not notes or not beats_sec:
        return list(notes), list(pedals), 0.0
    lo = float(beats_sec[0]) - pad_sec
    hi = float(beats_sec[-1]) + pad_sec
    kept_notes = [n for n in notes if lo <= n.onset_sec <= hi]
    kept_peds = [
        PedalInterval(max(lo, p.onset_sec), min(hi, p.offset_sec), p.value)
        for p in pedals
        if p.offset_sec >= lo and p.onset_sec <= hi and min(hi, p.offset_sec) > max(lo, p.onset_sec)
    ]
    frac = float(len(kept_notes)) / float(max(1, len(notes)))
    return kept_notes, kept_peds, frac


# ---------------------------------------------------------------------------
# Beat-Level Confidence Masking & Alignment Quality Assembly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlignmentQuality:
    """Per-performance alignment quality metrics."""

    anchor_coverage: float
    reliable_beat_frac: float
    supported_note_frac: float
    num_beats: int
    num_reliable_beats: int
    num_br_beats: int
    num_matched_notes: int
    note_match_frac: float
    median_anchor_residual_sec: float


def _finalize_beats_with_confidence_mask(
    beat_qs: Sequence[float],
    beat_is_db: Sequence[bool],
    beat_m_idx: Sequence[int],
    beat_ts: Sequence[Tuple[int, int, int]],
    anchor_qs: np.ndarray,
    anchor_ts: np.ndarray,
    measure_coverage: Dict[int, float],
    *,
    min_measure_cov: float = 0.35,
    max_anchor_gap_beats: float = 1.5,
    max_ibi_log_jump: float = 0.85,
    min_ibi_sec: float = 0.12,
    max_ibi_sec: float = 3.50,
    jump_boundary_midxs: Optional[Set[int]] = None,
    total_expected_beats: Optional[int] = None,
) -> Tuple[List[float], List[float], List[str], List[Tuple[float, TimeSignature, int]], AlignmentQuality]:
    """Interpolate strictly increasing beats, preserve structural downbeats, and emit `"bR"` on low-confidence beats."""
    if len(beat_qs) < 4 or len(anchor_qs) < 4:
        return [], [], [], [], AlignmentQuality(0.0, 0.0, 0.0, 0, 0, 0, 0, 0.0, 1.0)

    uniq_q, med_t, residuals = _monotonic_anchor_curve(anchor_qs, anchor_ts)
    if len(uniq_q) < 4:
        return [], [], [], [], AlignmentQuality(0.0, 0.0, 0.0, 0, 0, 0, 0, 0.0, 1.0)

    sel_qs: List[float] = []
    sel_db: List[bool] = []
    sel_midx: List[int] = []
    sel_ts: List[Tuple[int, int, int]] = []
    sel_dq: List[float] = []

    q_min, q_max = float(uniq_q[0]), float(uniq_q[-1])
    dq_u = np.diff(uniq_q)
    dt_u = np.diff(med_t)
    good_u = (dq_u > 1e-4) & (dt_u > 1e-4)
    med_spq = float(np.median(dt_u[good_u] / dq_u[good_u])) if np.any(good_u) else 0.5
    med_spq = max(0.05, min(3.5, med_spq))

    sel_qs: List[float] = []
    sel_db: List[bool] = []
    sel_midx: List[int] = []
    sel_ts: List[Tuple[int, int, int]] = []
    sel_dq: List[float] = []
    sel_raw_t: List[float] = []
    sel_force_br: List[bool] = []

    expected_n = max(len(beat_qs), int(total_expected_beats or len(beat_qs)))
    for bq, db, midx, ts_t in zip(beat_qs, beat_is_db, beat_m_idx, beat_ts):
        num, den, bpb = ts_t
        qpb = TimeSignature(num, den).quarters_per_beat
        out_of_range = bq < q_min - qpb * 0.75 or bq > q_max + qpb * 0.5
        idx = int(np.searchsorted(uniq_q, bq))
        dq_r = abs(float(uniq_q[idx]) - bq) if idx < len(uniq_q) else 999.0
        dq_l = abs(float(uniq_q[idx - 1]) - bq) if idx > 0 else 999.0
        dq = min(dq_r, dq_l)
        large_gap = dq > bpb * qpb * 2.0

        if bq < q_min:
            t_est = float(med_t[0]) - (q_min - float(bq)) * med_spq
            if t_est < 0.0:
                # Never clamp leading extrapolations onto stacked t=0 timestamps; keep counted in denom_beats.
                continue
        elif bq > q_max:
            t_est = float(med_t[-1]) + (float(bq) - q_max) * med_spq
        else:
            t_est = float(np.interp(float(bq), uniq_q, med_t))

        # Keep interior anchor-gap beats that naturally interpolate monotonically as `"bR"`.
        sel_qs.append(float(bq))
        sel_db.append(bool(db))
        sel_midx.append(int(midx))
        sel_ts.append(ts_t)
        sel_dq.append(dq)
        sel_raw_t.append(t_est)
        sel_force_br.append(bool(out_of_range or large_gap))

    if len(sel_qs) < 8:
        return [], [], [], [], AlignmentQuality(0.0, 0.0, 0.0, 0, 0, 0, 0, 0.0, 1.0)

    # Emit only strictly monotonic non-stacked timestamps; colliding/backward repeat seams are
    # dropped from `beats_sec` (marking the seam boundary `"bR"`) while staying in `denom_beats`.
    beats_sec: List[float] = []
    is_db_f: List[bool] = []
    midx_f: List[int] = []
    ts_f: List[Tuple[int, int, int]] = []
    dq_f: List[float] = []
    seam_flags: List[bool] = []
    force_br_f: List[bool] = []

    for i in range(len(sel_raw_t)):
        t_val = float(sel_raw_t[i])
        is_seam = bool(jump_boundary_midxs and sel_midx[i] in jump_boundary_midxs)
        is_fbr = sel_force_br[i]
        if beats_sec and t_val <= beats_sec[-1] + 0.02:
            seam_flags[-1] = True
            continue
        beats_sec.append(t_val)
        is_db_f.append(sel_db[i])
        midx_f.append(sel_midx[i])
        ts_f.append(sel_ts[i])
        dq_f.append(sel_dq[i])
        seam_flags.append(is_seam)
        force_br_f.append(is_fbr)

    n_b = len(beats_sec)
    if n_b < 8:
        return [], [], [], [], AlignmentQuality(0.0, 0.0, 0.0, 0, 0, 0, 0, 0.0, 1.0)

    ibis = np.diff(np.asarray(beats_sec, dtype=np.float64))
    beat_types: List[str] = []
    for i in range(n_b):
        midx = midx_f[i]
        num, den, bpb = ts_f[i]
        qpb = TimeSignature(num, den).quarters_per_beat
        m_cov = measure_coverage.get(midx, 0.0)
        reliable = True

        if seam_flags[i] or force_br_f[i]:
            reliable = False
        if m_cov < min_measure_cov:
            reliable = False
        if dq_f[i] > max_anchor_gap_beats * qpb:
            reliable = False

        in_ibi = float(ibis[i - 1]) if i > 0 else float(ibis[0])
        out_ibi = float(ibis[i]) if i < n_b - 1 else float(ibis[-1])
        if not (min_ibi_sec <= in_ibi <= max_ibi_sec) or not (min_ibi_sec <= out_ibi <= max_ibi_sec):
            reliable = False
        else:
            if abs(math.log(out_ibi / in_ibi)) > max_ibi_log_jump:
                reliable = False

        if not reliable:
            beat_types.append("bR")
        else:
            beat_types.append("db" if is_db_f[i] else "b")

    # Always preserve structural downbeats (so BeatGridV2 barlines never merge across a bR downbeat!),
    # while beat_types="bR" carries the exact per-beat confidence mask to Model 1, BeatMetre, and Model 2.
    downbeats_sec = [beats_sec[i] for i in range(n_b) if is_db_f[i]]

    time_signatures: List[Tuple[float, TimeSignature, int]] = []
    for i in range(n_b):
        num, den, bpb = ts_f[i]
        if not time_signatures or (
            time_signatures[-1][1].numerator != num
            or time_signatures[-1][1].denominator != den
            or time_signatures[-1][2] != bpb
        ):
            time_signatures.append((beats_sec[i], TimeSignature(num, den), bpb))

    n_br = sum(1 for bt in beat_types if bt == "bR")
    n_rel = n_b - n_br
    denom_beats = max(n_b, expected_n)
    med_res = float(np.median(residuals)) if residuals else 0.0
    qual = AlignmentQuality(
        anchor_coverage=float(np.mean(list(measure_coverage.values()))) if measure_coverage else 0.0,
        reliable_beat_frac=float(n_rel / max(1, denom_beats)),
        supported_note_frac=1.0,
        num_beats=n_b,
        num_reliable_beats=n_rel,
        num_br_beats=n_br,
        num_matched_notes=0,
        note_match_frac=0.0,
        median_anchor_residual_sec=med_res,
    )
    return beats_sec, downbeats_sec, beat_types, time_signatures, qual


def _build_reliable_beat_intervals(beats_sec: Sequence[float], beat_types: Sequence[str]) -> np.ndarray:
    return np.asarray([bt != "bR" for bt in beat_types], dtype=bool)


def _is_time_in_reliable_zone(t_sec: float, beats_arr: np.ndarray, rel_mask: np.ndarray) -> bool:
    if beats_arr.size == 0:
        return False
    idx = int(np.searchsorted(beats_arr, t_sec))
    if idx <= 0:
        return bool(rel_mask[0])
    if idx >= beats_arr.size:
        return bool(rel_mask[-1])
    return bool(rel_mask[idx - 1] and rel_mask[idx])


def _link_perf_notes_to_score_refs(
    perf_notes: Sequence[NoteEvent],
    score_notes: Sequence[ScoreNoteRef],
    anchor_qs: np.ndarray,
    anchor_ts: np.ndarray,
    q_offset_xml_to_anchor: float,
    beats_sec: Sequence[float],
    beat_types: Sequence[str],
    *,
    tol_sec: float = 0.090,
) -> Tuple[Dict[str, ScoreNoteRef], Dict[str, str], Dict[str, str]]:
    """Map reliable performance notes to exact `ScoreNoteRef`s via monotonic `(pitch, projected_sec)` matching."""
    if not perf_notes or not score_notes or len(anchor_qs) < 4 or not beats_sec:
        return {}, {}, {}

    uniq_q, med_t, _ = _monotonic_anchor_curve(anchor_qs, anchor_ts)
    if len(uniq_q) < 4:
        return {}, {}, {}

    beats_arr = np.asarray(beats_sec, dtype=np.float64)
    rel_mask = _build_reliable_beat_intervals(beats_sec, beat_types)

    perf_by_pitch: Dict[int, List[Tuple[float, str]]] = defaultdict(list)
    for n in perf_notes:
        if _is_time_in_reliable_zone(n.onset_sec, beats_arr, rel_mask):
            perf_by_pitch[n.pitch].append((n.onset_sec, n.note_id))
    for p in perf_by_pitch:
        perf_by_pitch[p].sort(key=lambda x: x[0])

    score_by_id: Dict[str, ScoreNoteRef] = {sn.score_id: sn for sn in score_notes}
    used_perf: Set[str] = set()
    perf_to_score: Dict[str, str] = {}
    score_to_perf: Dict[str, str] = {}

    q_lo, q_hi = float(uniq_q[0]) - 0.5, float(uniq_q[-1]) + 0.5
    s_qs = np.asarray([sn.onset_quarter + q_offset_xml_to_anchor for sn in score_notes], dtype=np.float64)
    pred_ts = np.interp(s_qs, uniq_q, med_t)

    for sn, sq, pt_est in zip(score_notes, s_qs, pred_ts):
        if sq < q_lo or sq > q_hi:
            continue
        if not _is_time_in_reliable_zone(float(pt_est), beats_arr, rel_mask):
            continue
        cands = perf_by_pitch.get(sn.pitch)
        if not cands:
            continue
        lo, hi = 0, len(cands)
        while lo < hi:
            mid = (lo + hi) // 2
            if cands[mid][0] < pt_est:
                lo = mid + 1
            else:
                hi = mid
        best_pid: Optional[str] = None
        best_err = tol_sec
        for k in (lo - 1, lo, lo + 1):
            if 0 <= k < len(cands):
                ct, pid = cands[k]
                if pid in used_perf:
                    continue
                err = abs(ct - pt_est)
                if err < best_err:
                    best_err = err
                    best_pid = pid
        if best_pid is not None:
            used_perf.add(best_pid)
            perf_to_score[best_pid] = sn.score_id
            score_to_perf[sn.score_id] = best_pid

    used_score_dict = {sid: score_by_id[sid] for sid in score_to_perf.keys()}
    return used_score_dict, perf_to_score, score_to_perf


# ---------------------------------------------------------------------------
# Direct Parser 1: PERiScoPe v1.1 (Aligned + Raw Unmodified Human Performance)
# ---------------------------------------------------------------------------


def _match_aligned_to_raw_perf_monotone(
    ap: Sequence[Tuple[float, int, int]],
    rp: Sequence[Tuple[float, int, int]],
    *,
    tol_sec: float = 0.045,
) -> np.ndarray:
    """Monotonically map `data_aligned` note indices onto unmodified `data/` raw performance onset times.

    Enforces non-decreasing `raw_perf` time progression (`last_rt - 0.15`) so relocks cannot
    jump backward into already-passed music while still handling clipped pauses (+shift) and
    skipped repeats (-shift where `al_perf` interpolated an unplayed repeat).
    """
    n_ap = len(ap)
    matched_rt = np.full(n_ap, np.nan, dtype=np.float64)
    if n_ap == 0 or not rp:
        return matched_rt

    by_pv: Dict[Tuple[int, int], List[Tuple[float, int]]] = defaultdict(list)
    for k, (rt, p, v) in enumerate(rp):
        by_pv[(p, v)].append((rt, k))

    diffs: List[float] = []
    for i in range(min(80, n_ap)):
        at, p, v = ap[i]
        for rt, _ in by_pv.get((p, v), ()):
            d = rt - at
            if -60.0 <= d <= 60.0:
                diffs.append(round(d, 2))
    if not diffs:
        return matched_rt

    cur_shift = Counter(diffs).most_common(1)[0][0]
    used_rp: Set[int] = set()
    last_rt = -1e9
    misses = 0

    for i in range(n_ap):
        at, p, v = ap[i]
        cands = by_pv.get((p, v), ())
        best_k: Optional[int] = None
        best_err = tol_sec
        for rt, k in cands:
            if k in used_rp or rt < last_rt - 0.15:
                continue
            err = abs((rt - at) - cur_shift)
            if err < best_err:
                best_err = err
                best_k = k
        if best_k is not None:
            rt_hit = rp[best_k][0]
            matched_rt[i] = rt_hit
            used_rp.add(best_k)
            last_rt = max(last_rt, rt_hit)
            cur_shift = 0.8 * cur_shift + 0.2 * (rt_hit - at)
            misses = 0
        else:
            misses += 1
            if misses >= 3:
                ahead: List[float] = []
                for j in range(i, min(n_ap, i + 30)):
                    ajt, jp, jv = ap[j]
                    for rt, k in by_pv.get((jp, jv), ()):
                        if k not in used_rp and rt >= last_rt - 0.15 and abs((rt - ajt) - cur_shift) <= 180.0:
                            ahead.append(round(rt - ajt, 2))
                if ahead:
                    cand_s, cnt = Counter(ahead).most_common(1)[0]
                    if cnt >= 6:
                        cur_shift = cand_s
                        misses = 0
                        for rt, k in cands:
                            if k not in used_rp and rt >= last_rt - 0.15 and abs((rt - at) - cur_shift) < tol_sec:
                                matched_rt[i] = rt
                                used_rp.add(k)
                                last_rt = max(last_rt, rt)
                                break
    return matched_rt


def extract_periscope_piece(
    *,
    piece_id: str,
    composer: str,
    title: str,
    score_grid: UnfoldedScoreGrid,
    aligned_score_mid: Path,
    aligned_perf_mid: Path,
    aligned_npy: Path,
    raw_perf_mid: Path,
    license_tag: str = "nc",
    min_anchor_cov: float = 0.55,
    min_reliable_frac: float = 0.65,
    min_supported_note_frac: float = 0.75,
) -> Tuple[Optional[AsapPiece], Optional[AlignmentQuality], Optional[str]]:
    """Extract an `AsapPiece` with `"bR"` confidence masking from a PERiScoPe v1.1 pair."""
    try:
        arr = np.load(aligned_npy)
        s_on_pairs = _parse_score_midi_note_on_quarters(aligned_score_mid)
        ap_on = _parse_midi_note_on_order(aligned_perf_mid)
        rp_on = _parse_midi_note_on_order(raw_perf_mid)
        raw_notes, raw_pedals = parse_midi_notes_and_pedals(raw_perf_mid)
    except Exception as exc:
        return None, None, f"midi_parse_error:{exc}"

    if len(arr) != len(s_on_pairs) or len(ap_on) < 20 or len(raw_notes) < 20:
        return None, None, "note_count_mismatch_or_too_short"

    xml_first_q = min(sn.onset_quarter for sn in score_grid.score_notes)
    mid_first_q = min(q for q, _ in s_on_pairs)
    q_off = round((mid_first_q - xml_first_q) * 24.0) / 24.0

    ap_to_rt = _match_aligned_to_raw_perf_monotone(ap_on, rp_on)
    # Keep FULL score denominator (including invalid/unaligned indices in `arr`)!
    n_score_total = len(s_on_pairs)
    sq_full = np.asarray([q for q, _ in s_on_pairs], dtype=np.float64)
    rt_full = np.full(n_score_total, np.nan, dtype=np.float64)
    valid_idx_mask = (arr >= 0) & (arr < len(ap_on))
    rt_full[valid_idx_mask] = ap_to_rt[arr[valid_idx_mask]]

    good = np.isfinite(rt_full)
    if int(np.sum(good)) < 20:
        return None, None, "low_anchor_cov:0.000"

    # Build monotonic anchor curve first so backwards-time anchors are excluded from measure coverage too
    uniq_q_mono, med_t_mono, _ = _monotonic_anchor_curve(sq_full[good], rt_full[good])
    if len(uniq_q_mono) < 8:
        return None, None, "non_monotonic_anchors"
    mono_q_set = {round(float(q), 3) for q in uniq_q_mono}

    m_starts = np.asarray([m.start_q + q_off for m in score_grid.measures], dtype=np.float64)
    m_total_groups: Dict[int, Set[float]] = defaultdict(set)
    m_matched_groups: Dict[int, Set[float]] = defaultdict(set)
    for q_val, is_g in zip(sq_full, good):
        m_i = int(np.clip(np.searchsorted(m_starts, float(q_val) + 1e-4) - 1, 0, len(score_grid.measures) - 1))
        rq = round(float(q_val), 3)
        m_total_groups[m_i].add(rq)
        if is_g and rq in mono_q_set:
            m_matched_groups[m_i].add(rq)

    # Also include expected onset groups from the MusicXML score itself so dropped score_mid bars can't fake 1.0
    xml_m_groups: Dict[int, Set[float]] = defaultdict(set)
    for sn in score_grid.score_notes:
        sq_x = sn.onset_quarter + q_off
        m_i = int(np.clip(np.searchsorted(m_starts, sq_x + 1e-4) - 1, 0, len(score_grid.measures) - 1))
        xml_m_groups[m_i].add(round(sq_x, 3))

    measure_cov: Dict[int, float] = {}
    tot_groups_all = 0
    mat_groups_all = 0
    for m in score_grid.measures:
        expected_g = m_total_groups.get(m.measure_idx, set()) | xml_m_groups.get(m.measure_idx, set())
        tot = len(expected_g)
        mat = len(m_matched_groups.get(m.measure_idx, set()))
        tot_groups_all += tot
        mat_groups_all += min(mat, tot)
        # True whole-bar rest (0 expected notes in both score_mid & XML) gets 1.0; otherwise mat/tot
        measure_cov[m.measure_idx] = (float(min(mat, tot)) / float(tot)) if tot > 0 else 1.0

    overall_cov = float(mat_groups_all / max(1, tot_groups_all))
    if overall_cov < min_anchor_cov:
        return None, None, f"low_anchor_cov:{overall_cov:.3f}"

    shifted_beat_qs = score_grid.beat_qs + q_off
    beats_sec, downbeats_sec, beat_types, time_sigs, qual = _finalize_beats_with_confidence_mask(
        shifted_beat_qs,
        score_grid.beat_is_db,
        score_grid.beat_measure_idx,
        score_grid.beat_ts,
        sq_full[good],
        rt_full[good],
        measure_cov,
        total_expected_beats=len(shifted_beat_qs),
    )
    if len(beats_sec) < 16 or qual.reliable_beat_frac < min_reliable_frac:
        return None, qual, f"low_reliable_beats:{qual.reliable_beat_frac:.3f}_n={len(beats_sec)}"

    # Trim unaligned leading/trailing performance tails and reject pieces with huge unaligned sections
    trimmed_notes, trimmed_pedals, sup_note_frac = _trim_unaligned_performance_tails(
        raw_notes, raw_pedals, beats_sec, pad_sec=2.0
    )
    if sup_note_frac < min_supported_note_frac or len(trimmed_notes) < 20:
        return None, qual, f"unaligned_perf_tail:{sup_note_frac:.3f}"

    ks_sec: List[Tuple[float, int]] = []
    for kq, fifths in score_grid.key_signatures_q:
        kt = float(np.interp(kq + q_off, uniq_q_mono, med_t_mono))
        if not ks_sec or ks_sec[-1][1] != fifths:
            ks_sec.append((kt, int(fifths)))

    s_dict, p2s, s2p = _link_perf_notes_to_score_refs(
        trimmed_notes, score_grid.score_notes, sq_full[good], rt_full[good], q_off, beats_sec, beat_types
    )
    med_ibi, cv_ibi, iqr_ibi, jitter = compute_tempo_steadiness(beats_sec)
    qual_full = AlignmentQuality(
        anchor_coverage=overall_cov,
        reliable_beat_frac=qual.reliable_beat_frac,
        supported_note_frac=sup_note_frac,
        num_beats=qual.num_beats,
        num_reliable_beats=qual.num_reliable_beats,
        num_br_beats=qual.num_br_beats,
        num_matched_notes=len(p2s),
        note_match_frac=float(len(p2s) / max(1, len(trimmed_notes))),
        median_anchor_residual_sec=qual.median_anchor_residual_sec,
    )

    piece = AsapPiece(
        piece_id=piece_id,
        composer=composer,
        title=title,
        folder=str(Path(piece_id).parent),
        maestro_split=None,
        maestro_audio_path=None,
        audio_start_sec=None,
        audio_end_sec=None,
        audio_padding_sec=0.0,
        robust_note_alignment=(qual_full.note_match_frac >= 0.50),
        score_and_performance_aligned=True,
        notes=trimmed_notes,
        pedals=trimmed_pedals,
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        beat_types=beat_types,
        time_signatures=time_sigs,
        key_signatures=ks_sec or [(0.0, 0)],
        ibi_median_sec=med_ibi,
        ibi_cv=cv_ibi,
        ibi_iqr_ratio=iqr_ibi,
        local_tempo_jitter=jitter,
        score_notes=s_dict,
        perf_to_score_id=p2s,
        score_to_perf_id=s2p,
        corpus_source="periscope",
        license_tag=license_tag,
    )
    return piece, qual_full, None


# ---------------------------------------------------------------------------
# Direct Parser 2: Vienna 4x22 Gold Human Match Alignments (CC BY 4.0)
# ---------------------------------------------------------------------------


def extract_vienna4x22_piece(
    *,
    piece_id: str,
    composer: str,
    title: str,
    xml_path: Path,
    match_path: Path,
    midi_path: Path,
    score_grid: UnfoldedScoreGrid,
    license_tag: str = "cc_by",
) -> Tuple[Optional[AsapPiece], Optional[AlignmentQuality], Optional[str]]:
    """Parse Vienna 4x22 `.match` + MusicXML + MIDI preserving EXACT gold note-to-score IDs (`cc_by`)."""
    import partitura as pt

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            perf, align = pt.load_match(str(match_path))
            pa = perf.note_array()
        pedals = parse_midi_pedals(midi_path)
    except Exception as exc:
        return None, None, f"vienna_parse_error:{exc}"

    if len(pa) < 20:
        return None, None, "too_short"

    # Build performance NoteEvents directly from Partitura's match performance so gold `performance_id`s
    # are preserved 1-to-1 with ZERO approximate re-matching!
    notes: List[NoteEvent] = []
    pa_by_id: Dict[str, Tuple[float, int]] = {}
    for row in pa:
        pitch = int(row["pitch"])
        if not (21 <= pitch <= 108):
            continue
        pid = str(row["id"])
        on_t = float(row["onset_sec"])
        dur_t = max(0.02, float(row["duration_sec"]))
        vel = max(1, min(127, int(row["velocity"])))
        notes.append(NoteEvent(on_t, on_t + dur_t, pitch, vel, pid))
        pa_by_id[pid] = (on_t, pitch)
    notes.sort(key=lambda n: (n.onset_sec, n.pitch, n.note_id))

    sn_by_id = {sn.score_id: sn for sn in score_grid.score_notes}
    m_starts = np.asarray([m.start_q for m in score_grid.measures], dtype=np.float64)
    m_tot: Dict[int, Set[float]] = defaultdict(set)
    m_mat: Dict[int, Set[float]] = defaultdict(set)
    for sn in score_grid.score_notes:
        mi = int(np.clip(np.searchsorted(m_starts, sn.onset_quarter + 1e-4) - 1, 0, len(score_grid.measures) - 1))
        m_tot[mi].add(round(sn.onset_quarter, 3))

    anchor_qs: List[float] = []
    anchor_ts: List[float] = []
    gold_pairs: List[Tuple[str, str]] = []
    for item in align:
        if item.get("label") != "match":
            continue
        sid = str(item.get("score_id", ""))
        pid = str(item.get("performance_id", ""))
        sn = sn_by_id.get(sid)
        pinfo = pa_by_id.get(pid)
        if sn is None or pinfo is None:
            continue
        anchor_qs.append(sn.onset_quarter)
        anchor_ts.append(pinfo[0])
        gold_pairs.append((pid, sid))
        mi = int(np.clip(np.searchsorted(m_starts, sn.onset_quarter + 1e-4) - 1, 0, len(score_grid.measures) - 1))
        m_mat[mi].add(round(sn.onset_quarter, 3))

    if len(anchor_qs) < 20:
        return None, None, "too_few_matches"

    a_qs = np.asarray(anchor_qs, dtype=np.float64)
    a_ts = np.asarray(anchor_ts, dtype=np.float64)
    measure_cov = {
        m.measure_idx: (len(m_mat.get(m.measure_idx, ())) / max(1, len(m_tot.get(m.measure_idx, ()))))
        for m in score_grid.measures
    }
    beats_sec, downbeats_sec, beat_types, time_sigs, qual = _finalize_beats_with_confidence_mask(
        score_grid.beat_qs,
        score_grid.beat_is_db,
        score_grid.beat_measure_idx,
        score_grid.beat_ts,
        a_qs,
        a_ts,
        measure_cov,
    )
    if len(beats_sec) < 8:
        return None, qual, "too_few_beats"

    # Preserve EXACT gold pairs, applying confidence masking strictly on reliable (non-bR) beats
    beats_arr = np.asarray(beats_sec, dtype=np.float64)
    rel_mask = _build_reliable_beat_intervals(beats_sec, beat_types)
    p2s: Dict[str, str] = {}
    s2p: Dict[str, str] = {}
    s_dict: Dict[str, ScoreNoteRef] = {}
    for pid, sid in gold_pairs:
        pt_sec = pa_by_id[pid][0]
        if not _is_time_in_reliable_zone(pt_sec, beats_arr, rel_mask):
            continue
        p2s[pid] = sid
        s2p[sid] = pid
        s_dict[sid] = sn_by_id[sid]

    med_ibi, cv_ibi, iqr_ibi, jitter = compute_tempo_steadiness(beats_sec)
    qual_full = AlignmentQuality(
        anchor_coverage=float(len(anchor_qs) / max(1, len(score_grid.score_notes))),
        reliable_beat_frac=qual.reliable_beat_frac,
        supported_note_frac=1.0,
        num_beats=qual.num_beats,
        num_reliable_beats=qual.num_reliable_beats,
        num_br_beats=qual.num_br_beats,
        num_matched_notes=len(p2s),
        note_match_frac=float(len(p2s) / max(1, len(notes))),
        median_anchor_residual_sec=qual.median_anchor_residual_sec,
    )
    ks_sec = [(beats_sec[0], score_grid.key_signatures_q[0][1])] if score_grid.key_signatures_q else [(0.0, 0)]

    piece = AsapPiece(
        piece_id=piece_id,
        composer=composer,
        title=title,
        folder="vienna4x22",
        maestro_split=None,
        maestro_audio_path=None,
        audio_start_sec=None,
        audio_end_sec=None,
        audio_padding_sec=0.0,
        robust_note_alignment=(qual_full.note_match_frac >= 0.50),
        score_and_performance_aligned=True,
        notes=notes,
        pedals=pedals,
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        beat_types=beat_types,
        time_signatures=time_sigs,
        key_signatures=ks_sec,
        ibi_median_sec=med_ibi,
        ibi_cv=cv_ibi,
        ibi_iqr_ratio=iqr_ibi,
        local_tempo_jitter=jitter,
        score_notes=s_dict,
        perf_to_score_id=p2s,
        score_to_perf_id=s2p,
        corpus_source="vienna4x22",
        license_tag=license_tag,
    )
    return piece, qual_full, None


# ---------------------------------------------------------------------------
# Jump-HMM / Repeat-Safe Symbolic Score-to-Performance Aligner (ATEPP / Unaligned)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ChordEvent:
    pos: float
    pitches: frozenset
    bass: int
    top: int
    measure_idx: int = 0


def _group_score_chords(score_grid: UnfoldedScoreGrid) -> List[_ChordEvent]:
    if not score_grid.score_notes:
        return []
    m_starts = np.asarray([m.start_q for m in score_grid.measures], dtype=np.float64)
    ordered = sorted(score_grid.score_notes, key=lambda n: n.onset_quarter)
    events: List[_ChordEvent] = []
    cur_q = ordered[0].onset_quarter
    cur_p: Set[int] = {ordered[0].pitch}
    for sn in ordered[1:]:
        if abs(sn.onset_quarter - cur_q) <= 1e-4:
            cur_p.add(sn.pitch)
        else:
            mi = int(np.clip(np.searchsorted(m_starts, cur_q + 1e-4) - 1, 0, len(score_grid.measures) - 1))
            events.append(_ChordEvent(cur_q, frozenset(cur_p), min(cur_p), max(cur_p), mi))
            cur_q = sn.onset_quarter
            cur_p = {sn.pitch}
    mi = int(np.clip(np.searchsorted(m_starts, cur_q + 1e-4) - 1, 0, len(score_grid.measures) - 1))
    events.append(_ChordEvent(cur_q, frozenset(cur_p), min(cur_p), max(cur_p), mi))
    return events


def _group_perf_chords(notes: Sequence[NoteEvent], chord_tol_sec: float = 0.040) -> List[_ChordEvent]:
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: n.onset_sec)
    events: List[_ChordEvent] = []
    cur_t = ordered[0].onset_sec
    cur_ts = [cur_t]
    cur_p: Set[int] = {ordered[0].pitch}
    for n in ordered[1:]:
        if n.onset_sec - cur_t <= chord_tol_sec:
            cur_ts.append(n.onset_sec)
            cur_p.add(n.pitch)
        else:
            events.append(_ChordEvent(float(np.median(cur_ts)), frozenset(cur_p), min(cur_p), max(cur_p), 0))
            cur_t = n.onset_sec
            cur_ts = [cur_t]
            cur_p = {n.pitch}
    events.append(_ChordEvent(float(np.median(cur_ts)), frozenset(cur_p), min(cur_p), max(cur_p), 0))
    return events


def _feature_vec_from_pitches(pitches: Iterable[int]) -> np.ndarray:
    v = np.zeros((16,), dtype=np.float32)
    for p in pitches:
        v[p % 12] += 1.0
        reg = min(3, max(0, (p - 24) // 21))
        v[12 + reg] += 0.35
    norm = float(np.linalg.norm(v))
    if norm > 1e-6:
        v /= norm
    return v


def _jump_hmm_measure_viterbi(
    score_events: Sequence[_ChordEvent],
    num_measures: int,
    perf_events: Sequence[_ChordEvent],
    repeat_jumps: Sequence[Tuple[int, int]] = (),
    *,
    jump_penalty: float = 3.2,
    repeat_jump_penalty: float = 1.6,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Stage 1: Measure-level Jump-HMM Viterbi handling repeats, da capo, and skipped repeats."""
    if num_measures < 2 or len(perf_events) < 8:
        return [], []

    m_pitches: List[List[int]] = [[] for _ in range(num_measures)]
    m_ev_counts = np.zeros((num_measures,), dtype=np.float64)
    for ev in score_events:
        if 0 <= ev.measure_idx < num_measures:
            m_pitches[ev.measure_idx].extend(ev.pitches)
            m_ev_counts[ev.measure_idx] += 1.0

    m_feats = np.stack([_feature_vec_from_pitches(ps) for ps in m_pitches], axis=0)
    nonzero_ev = m_ev_counts[m_ev_counts > 0]
    med_ev_per_bar = max(3, int(round(float(np.median(nonzero_ev)))) if nonzero_ev.size else 6)
    win_size = max(3, min(16, med_ev_per_bar))
    win_step = max(2, win_size // 2)

    w_spans: List[Tuple[int, int]] = []
    w_feats_list: List[np.ndarray] = []
    pos = 0
    n_pe = len(perf_events)
    while pos < n_pe:
        end = min(n_pe, pos + win_size)
        ps = [p for ev in perf_events[pos:end] for p in ev.pitches]
        w_feats_list.append(_feature_vec_from_pitches(ps))
        w_spans.append((pos, end))
        if end >= n_pe:
            break
        pos += win_step

    n_w = len(w_spans)
    if n_w < 2:
        return [0] * n_w, w_spans
    w_feats = np.stack(w_feats_list, axis=0)
    emit = (w_feats @ m_feats.T).astype(np.float64) * 2.2

    rep_sources: Dict[int, List[int]] = defaultdict(list)
    for from_m, to_m in repeat_jumps:
        if 0 <= from_m < num_measures and 0 <= to_m < num_measures:
            rep_sources[to_m].append(from_m)

    dp = np.full((n_w, num_measures), -1e9, dtype=np.float64)
    bp = np.zeros((n_w, num_measures), dtype=np.int32)

    init_prior = np.full((num_measures,), -1.5, dtype=np.float64)
    init_prior[: min(3, num_measures)] = 0.0
    dp[0] = emit[0] + init_prior

    stay_pen = 0.05
    step1_pen = 0.00
    step2_pen = 0.45

    for t in range(1, n_w):
        prev = dp[t - 1]
        best_prev_idx = int(np.argmax(prev))
        best_prev_val = float(prev[best_prev_idx])

        cand_score = np.full((num_measures,), best_prev_val - jump_penalty, dtype=np.float64)
        cand_bp = np.full((num_measures,), best_prev_idx, dtype=np.int32)

        s_stay = prev - stay_pen
        better = s_stay > cand_score
        cand_score = np.where(better, s_stay, cand_score)
        cand_bp = np.where(better, np.arange(num_measures, dtype=np.int32), cand_bp)

        s1 = prev[:-1] - step1_pen
        b1 = s1 > cand_score[1:]
        cand_score[1:] = np.where(b1, s1, cand_score[1:])
        cand_bp[1:] = np.where(b1, np.arange(num_measures - 1, dtype=np.int32), cand_bp[1:])

        if num_measures >= 3:
            s2 = prev[:-2] - step2_pen
            b2 = s2 > cand_score[2:]
            cand_score[2:] = np.where(b2, s2, cand_score[2:])
            cand_bp[2:] = np.where(b2, np.arange(num_measures - 2, dtype=np.int32), cand_bp[2:])

        for to_m, from_list in rep_sources.items():
            for fm in from_list:
                rj = prev[fm] - repeat_jump_penalty
                if rj > cand_score[to_m]:
                    cand_score[to_m] = rj
                    cand_bp[to_m] = fm

        dp[t] = cand_score + emit[t]
        bp[t] = cand_bp

    end_bonus = np.zeros((num_measures,), dtype=np.float64)
    end_bonus[max(0, num_measures - 3) :] = 0.6
    cur = int(np.argmax(dp[-1] + end_bonus))
    path = [0] * n_w
    path[-1] = cur
    for t in range(n_w - 1, 0, -1):
        cur = int(bp[t, cur])
        path[t - 1] = cur

    return path, w_spans


def _banded_chord_align(
    s_evs: Sequence[_ChordEvent],
    p_evs: Sequence[_ChordEvent],
    *,
    band_frac: float = 0.25,
    min_band: int = 28,
    max_band: int = 120,
) -> List[Tuple[int, int, float]]:
    """Stage 2: Banded pitch-set Needleman-Wunsch alignment within a monotonic segment."""
    n_s = len(s_evs)
    n_p = len(p_evs)
    if n_s == 0 or n_p == 0:
        return []

    band = max(min_band, min(max_band, int(max(n_s, n_p) * band_frac)))
    ratio = float(n_p) / float(max(1, n_s))

    gap_pen = -0.35
    neg_inf = -1e9
    rows_lo: List[int] = [0] * (n_s + 1)
    rows_bt: List[np.ndarray] = []

    j0_hi = min(n_p, band)
    prev_lo = 0
    prev_dp = np.arange(j0_hi + 1, dtype=np.float64) * gap_pen
    rows_bt.append(np.zeros((j0_hi + 1,), dtype=np.int8))

    for i in range(1, n_s + 1):
        center = int(round(i * ratio))
        j_lo = max(0, center - band)
        j_hi = min(n_p, center + band)
        width = j_hi - j_lo + 1
        cur_dp = np.full((width,), neg_inf, dtype=np.float64)
        cur_bt = np.zeros((width,), dtype=np.int8)

        se = s_evs[i - 1]
        se_p = se.pitches
        se_bass = se.bass
        se_top = se.top
        prev_hi = prev_lo + len(prev_dp) - 1

        for off in range(width):
            j = j_lo + off
            best = neg_inf
            bt_val = 0

            if prev_lo <= j <= prev_hi:
                v_up = prev_dp[j - prev_lo] + gap_pen
                if v_up > best:
                    best = v_up
                    bt_val = 2

            if off > 0:
                v_left = cur_dp[off - 1] + gap_pen
                if v_left > best:
                    best = v_left
                    bt_val = 3

            if j > 0 and prev_lo <= (j - 1) <= prev_hi:
                pe = p_evs[j - 1]
                inter = len(se_p & pe.pitches)
                if inter > 0:
                    union = len(se_p) + len(pe.pitches) - inter
                    jacc = float(inter) / float(max(1, union))
                    bonus = 0.15 * float(se_bass == pe.bass) + 0.15 * float(se_top == pe.top)
                    sim = 1.6 * jacc + bonus - 0.15
                else:
                    sim = -0.85
                v_diag = prev_dp[(j - 1) - prev_lo] + sim
                if v_diag > best:
                    best = v_diag
                    bt_val = 1

            cur_dp[off] = best
            cur_bt[off] = bt_val

        rows_lo[i] = j_lo
        rows_bt.append(cur_bt)
        prev_lo = j_lo
        prev_dp = cur_dp

    i = n_s
    if prev_lo <= n_p <= prev_lo + len(prev_dp) - 1:
        j = n_p
    else:
        j = prev_lo + int(np.argmax(prev_dp))

    matches: List[Tuple[int, int, float]] = []
    while i > 0 and j > 0:
        j_lo = rows_lo[i]
        off = j - j_lo
        if off < 0 or off >= len(rows_bt[i]):
            break
        code = int(rows_bt[i][off])
        if code == 1:
            se_p = s_evs[i - 1].pitches
            pe_p = p_evs[j - 1].pitches
            inter = len(se_p & pe_p)
            if inter > 0:
                jacc = float(inter) / float(len(se_p) + len(pe_p) - inter)
                matches.append((i - 1, j - 1, jacc))
            i -= 1
            j -= 1
        elif code == 2:
            i -= 1
        elif code == 3:
            j -= 1
        else:
            break
    matches.reverse()
    return matches


def align_score_to_performance_jump_hmm(
    *,
    piece_id: str,
    composer: str,
    title: str,
    score_grid: UnfoldedScoreGrid,
    perf_notes: Sequence[NoteEvent],
    perf_pedals: Sequence[PedalInterval],
    corpus_source: str = "atepp",
    license_tag: str = "cc_by",
    min_anchor_cov: float = 0.45,
    min_reliable_frac: float = 0.55,
    min_supported_note_frac: float = 0.70,
) -> Tuple[Optional[AsapPiece], Optional[AlignmentQuality], Optional[str]]:
    """Align an unaligned symbolic performance to a folded/unfolded MusicXML score via Jump-HMM + banded DTW.

    Stitches ONLY non-overlapping played performance segments with exact contiguous quarter-note
    coordinates (`zero +1.0 gap`, `zero duplicate padded bars`) so Model 1, BeatMetre, and Model 2
    `compute_piece_ref_pulses` remain exact across both repeat and skip jumps.
    """
    score_events = _group_score_chords(score_grid)
    perf_events = _group_perf_chords(perf_notes)
    num_m = len(score_grid.measures)
    if len(score_events) < 16 or len(perf_events) < 16 or num_m < 4:
        return None, None, "too_short_for_jump_hmm"

    # Stage 1: Measure-level Jump-HMM Viterbi
    m_path, w_spans = _jump_hmm_measure_viterbi(
        score_events, num_m, perf_events, repeat_jumps=score_grid.repeat_jumps
    )
    if not m_path:
        return None, None, "viterbi_failed"

    # Split decoded path into strictly non-overlapping performance segments on ANY backward repeat
    # (`m_path[t] < m_path[t-1]`) or forward skip (`m_path[t] > m_path[t-1] + 2` or `>= 2`-bar jump!).
    raw_segments: List[Tuple[int, int, int, int]] = []
    seg_w_start = 0
    for t in range(1, len(m_path) + 1):
        is_end = (t == len(m_path))
        is_jump = (not is_end) and (m_path[t] < m_path[t - 1] or m_path[t] > m_path[t - 1] + 1)
        if is_end or is_jump:
            m_lo = max(0, min(m_path[seg_w_start:t]) - 1)
            m_hi = min(num_m - 1, max(m_path[seg_w_start:t]) + 1)
            # Non-overlapping performance event partition using window midpoints at jump seams
            if seg_w_start == 0:
                pe_lo = 0
            else:
                pe_lo = (w_spans[seg_w_start - 1][0] + w_spans[seg_w_start - 1][1]) // 2
            if is_end:
                pe_hi = len(perf_events)
            else:
                pe_hi = (w_spans[t - 1][0] + w_spans[t - 1][1]) // 2
            if (m_hi - m_lo) >= 0 and (pe_hi - pe_lo) >= 4:
                raw_segments.append((m_lo, m_hi, pe_lo, pe_hi))
            seg_w_start = t

    if not raw_segments:
        return None, None, "no_monotonic_segments"

    # Stage 2: Exact banded chord alignment per segment, trimming to EXACT matched [play_m_lo, play_m_hi]
    # and stitching contiguous quarter coordinates with ZERO artificial gap!
    all_beat_qs: List[float] = []
    all_beat_db: List[bool] = []
    all_beat_midx: List[int] = []
    all_beat_ts: List[Tuple[int, int, int]] = []
    all_anchor_qs: List[float] = []
    all_anchor_ts: List[float] = []
    seg_measure_cov: Dict[int, float] = {}
    jump_boundary_midxs: Set[int] = set()
    stitched_score_notes: List[ScoreNoteRef] = []

    q_cursor = 0.0
    virtual_m_offset = 0
    total_s_evs = 0
    total_matched_evs = 0
    last_used_pe_idx = -1

    # First pass: align each segment and find exact played measure bounds & non-overlapping matches
    aligned_segs: List[Tuple[int, int, List[Tuple[_ChordEvent, _ChordEvent, float]], List[_ChordEvent]]] = []
    for m_lo, m_hi, pe_lo, pe_hi in raw_segments:
        # Enforce strict non-overlap on performance events
        eff_pe_lo = max(pe_lo, last_used_pe_idx + 1)
        if pe_hi - eff_pe_lo < 4:
            continue
        seg_s_evs = [ev for ev in score_events if m_lo <= ev.measure_idx <= m_hi]
        seg_p_evs = perf_events[eff_pe_lo:pe_hi]
        if len(seg_s_evs) < 4 or len(seg_p_evs) < 4:
            continue
        matches = _banded_chord_align(seg_s_evs, seg_p_evs)
        good_matches = [(seg_s_evs[si], seg_p_evs[pi], jacc, eff_pe_lo + pi) for si, pi, jacc in matches if jacc >= 0.34]
        if len(good_matches) < 4:
            continue

        # Trim measure range to ONLY measures that actually have strong matches (>= 30% of measure events)
        m_tot_tmp: Counter[int] = Counter(ev.measure_idx for ev in seg_s_evs)
        m_mat_tmp: Counter[int] = Counter(se.measure_idx for se, _, _, _ in good_matches)
        active_ms = [
            m_i for m_i in range(m_lo, m_hi + 1)
            if m_mat_tmp.get(m_i, 0) > 0 and (m_mat_tmp[m_i] / max(1, m_tot_tmp[m_i])) >= 0.25
        ]
        if not active_ms:
            continue
        play_m_lo, play_m_hi = min(active_ms), max(active_ms)
        kept_matches = [
            (se, pe, jacc) for se, pe, jacc, _ in good_matches if play_m_lo <= se.measure_idx <= play_m_hi
        ]
        if len(kept_matches) < 4:
            continue
        last_used_pe_idx = max(g_pi for se, _, _, g_pi in good_matches if play_m_lo <= se.measure_idx <= play_m_hi)
        played_s_evs = [ev for ev in seg_s_evs if play_m_lo <= ev.measure_idx <= play_m_hi]
        aligned_segs.append((play_m_lo, play_m_hi, kept_matches, played_s_evs))

    if not aligned_segs:
        return None, None, "too_few_jump_hmm_anchors"

    # Merge adjacent segments if they turned out to be contiguous (play_m_lo == prev_play_m_hi + 1)
    # so zero false seam "bR" markers are inserted when Viterbi merely jittered!
    merged_segs: List[Tuple[int, int, List[Tuple[_ChordEvent, _ChordEvent, float]], List[_ChordEvent]]] = []
    for seg in aligned_segs:
        if merged_segs and seg[0] == merged_segs[-1][1] + 1:
            p_lo, _, p_mat, p_sev = merged_segs[-1]
            merged_segs[-1] = (p_lo, seg[1], p_mat + seg[2], p_sev + seg[3])
        else:
            merged_segs.append(seg)

    for seg_idx, (play_m_lo, play_m_hi, kept_matches, played_s_evs) in enumerate(merged_segs):
        seg_q0 = score_grid.measures[play_m_lo].start_q
        seg_q1 = score_grid.measures[play_m_hi].end_q
        seg_shift = q_cursor - seg_q0

        m_tot_c: Counter[int] = Counter(se.measure_idx for se in played_s_evs)
        m_mat_c: Counter[int] = Counter()
        for se, pe, _ in kept_matches:
            all_anchor_qs.append(se.pos + seg_shift)
            all_anchor_ts.append(pe.pos)
            m_mat_c[se.measure_idx] += 1
            total_matched_evs += 1
        total_s_evs += len(played_s_evs)

        seg_m_map: Dict[int, int] = {}
        for m_i in range(play_m_lo, play_m_hi + 1):
            vm = virtual_m_offset + (m_i - play_m_lo)
            seg_m_map[m_i] = vm
            tot = m_tot_c.get(m_i, 0)
            seg_measure_cov[vm] = (float(m_mat_c.get(m_i, 0)) / float(tot)) if tot > 0 else 0.5

        if seg_idx > 0:
            jump_boundary_midxs.add(seg_m_map[play_m_lo])
        if seg_idx + 1 < len(merged_segs):
            jump_boundary_midxs.add(seg_m_map[play_m_hi])

        for bq, db, mi, ts_t in zip(
            score_grid.beat_qs, score_grid.beat_is_db, score_grid.beat_measure_idx, score_grid.beat_ts
        ):
            if play_m_lo <= int(mi) <= play_m_hi:
                all_beat_qs.append(float(bq) + seg_shift)
                all_beat_db.append(bool(db))
                all_beat_midx.append(seg_m_map[int(mi)])
                all_beat_ts.append(ts_t)

        for sn in score_grid.score_notes:
            if seg_q0 - 1e-4 <= sn.onset_quarter < seg_q1 - 1e-4:
                stitched_score_notes.append(
                    ScoreNoteRef(
                        score_id=f"s{seg_idx}_{sn.score_id}",
                        pitch=sn.pitch,
                        onset_beat=sn.onset_beat,
                        duration_beat=sn.duration_beat,
                        onset_quarter=sn.onset_quarter + seg_shift,
                        duration_quarter=sn.duration_quarter,
                        staff=sn.staff,
                        voice=sn.voice,
                        step=sn.step,
                        alter=sn.alter,
                        octave=sn.octave,
                        is_downbeat=sn.is_downbeat,
                        ottava_shift=int(getattr(sn, "ottava_shift", 0)),
                        ottava_mask=bool(getattr(sn, "ottava_mask", False)),
                    )
                )

        # EXACT contiguous quarter advance — ZERO artificial +1.0 quarter drift!
        q_cursor += max(0.0, seg_q1 - seg_q0)
        virtual_m_offset += (play_m_hi - play_m_lo) + 1

    if len(all_anchor_qs) < 16 or total_s_evs == 0:
        return None, None, "too_few_jump_hmm_anchors"

    overall_cov = float(total_matched_evs / max(1, total_s_evs))
    if overall_cov < min_anchor_cov:
        return None, None, f"low_jump_hmm_cov:{overall_cov:.3f}"

    a_qs = np.asarray(all_anchor_qs, dtype=np.float64)
    a_ts = np.asarray(all_anchor_ts, dtype=np.float64)

    beats_sec, downbeats_sec, beat_types, time_sigs, qual = _finalize_beats_with_confidence_mask(
        all_beat_qs,
        all_beat_db,
        all_beat_midx,
        all_beat_ts,
        a_qs,
        a_ts,
        seg_measure_cov,
        min_measure_cov=0.35,
        jump_boundary_midxs=jump_boundary_midxs,
        total_expected_beats=len(all_beat_qs),
    )
    if len(beats_sec) < 16 or qual.reliable_beat_frac < min_reliable_frac:
        return None, qual, f"low_reliable_beats:{qual.reliable_beat_frac:.3f}"

    trimmed_notes, trimmed_pedals, sup_note_frac = _trim_unaligned_performance_tails(
        perf_notes, perf_pedals, beats_sec, pad_sec=2.0
    )
    if sup_note_frac < min_supported_note_frac or len(trimmed_notes) < 20:
        return None, qual, f"unaligned_perf_tail:{sup_note_frac:.3f}"

    s_dict, p2s, s2p = _link_perf_notes_to_score_refs(
        trimmed_notes, stitched_score_notes, a_qs, a_ts, 0.0, beats_sec, beat_types
    )
    med_ibi, cv_ibi, iqr_ibi, jitter = compute_tempo_steadiness(beats_sec)
    qual_full = AlignmentQuality(
        anchor_coverage=overall_cov,
        reliable_beat_frac=qual.reliable_beat_frac,
        supported_note_frac=sup_note_frac,
        num_beats=qual.num_beats,
        num_reliable_beats=qual.num_reliable_beats,
        num_br_beats=qual.num_br_beats,
        num_matched_notes=len(p2s),
        note_match_frac=float(len(p2s) / max(1, len(trimmed_notes))),
        median_anchor_residual_sec=qual.median_anchor_residual_sec,
    )
    ks_sec = [(beats_sec[0], score_grid.key_signatures_q[0][1])] if score_grid.key_signatures_q else [(0.0, 0)]

    piece = AsapPiece(
        piece_id=piece_id,
        composer=composer,
        title=title,
        folder=str(Path(piece_id).parent),
        maestro_split=None,
        maestro_audio_path=None,
        audio_start_sec=None,
        audio_end_sec=None,
        audio_padding_sec=0.0,
        robust_note_alignment=(qual_full.note_match_frac >= 0.45),
        score_and_performance_aligned=True,
        notes=trimmed_notes,
        pedals=trimmed_pedals,
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        beat_types=beat_types,
        time_signatures=time_sigs,
        key_signatures=ks_sec,
        ibi_median_sec=med_ibi,
        ibi_cv=cv_ibi,
        ibi_iqr_ratio=iqr_ibi,
        local_tempo_jitter=jitter,
        score_notes=s_dict,
        perf_to_score_id=p2s,
        score_to_perf_id=s2p,
        corpus_source=corpus_source,
        license_tag=license_tag,
    )
    return piece, qual_full, None


# ---------------------------------------------------------------------------
# Compact Serialization / Deserialization & Verified Streaming Loaders
# ---------------------------------------------------------------------------


def serialize_asap_piece(
    piece: AsapPiece,
    *,
    canonical_wid: str,
    qual: Optional[AlignmentQuality] = None,
    include_score_alignment: bool = True,
) -> Dict[str, Any]:
    """Pack an `AsapPiece` (preserving pedal intensity!) into a compact JSON-serializable dict."""
    rec: Dict[str, Any] = {
        "piece_id": piece.piece_id,
        "canonical_work_id": canonical_wid,
        "composer": piece.composer,
        "title": piece.title,
        "corpus_source": piece.corpus_source,
        "license_tag": piece.license_tag,
        "robust_note_alignment": bool(piece.robust_note_alignment),
        "steadiness_bucket": tempo_steadiness_bucket(piece.ibi_iqr_ratio),
        "ibi_median_sec": round(float(piece.ibi_median_sec), 5),
        "ibi_cv": round(float(piece.ibi_cv), 5),
        "ibi_iqr_ratio": round(float(piece.ibi_iqr_ratio), 5),
        "local_tempo_jitter": round(float(piece.local_tempo_jitter), 5),
        "notes": [
            [round(n.onset_sec, 4), round(n.offset_sec, 4), int(n.pitch), int(n.velocity), n.note_id]
            for n in piece.notes
        ],
        "pedals": [
            [round(p.onset_sec, 4), round(p.offset_sec, 4), round(float(p.value), 3)]
            for p in piece.pedals
        ],
        "beats_sec": [round(float(b), 4) for b in piece.beats_sec],
        "downbeats_sec": [round(float(d), 4) for d in piece.downbeats_sec],
        "beat_types": list(piece.beat_types),
        "time_signatures": [
            [round(float(t), 4), int(ts.numerator), int(ts.denominator), int(bpb)]
            for t, ts, bpb in piece.time_signatures
        ],
        "key_signatures": [[round(float(t), 4), int(f)] for t, f in piece.key_signatures],
    }
    if qual is not None:
        rec["alignment_quality"] = asdict(qual)
    if include_score_alignment and piece.score_notes and piece.perf_to_score_id:
        include_ottava = any(sn.ottava_mask or sn.ottava_shift != 0 for sn in piece.score_notes.values())
        rec["score_notes"] = {
            sid: (
                [
                    int(sn.pitch),
                    round(float(sn.onset_beat), 5),
                    round(float(sn.duration_beat), 5),
                    round(float(sn.onset_quarter), 5),
                    round(float(sn.duration_quarter), 5),
                    int(sn.staff),
                    int(sn.voice),
                    sn.step,
                    int(sn.alter),
                    int(sn.octave),
                    int(sn.is_downbeat),
                    int(sn.ottava_shift),
                    int(sn.ottava_mask),
                ]
                if include_ottava
                else [
                    int(sn.pitch),
                    round(float(sn.onset_beat), 5),
                    round(float(sn.duration_beat), 5),
                    round(float(sn.onset_quarter), 5),
                    round(float(sn.duration_quarter), 5),
                    int(sn.staff),
                    int(sn.voice),
                    sn.step,
                    int(sn.alter),
                    int(sn.octave),
                    int(sn.is_downbeat),
                ]
            )
            for sid, sn in piece.score_notes.items()
        }
        rec["perf_to_score_id"] = dict(piece.perf_to_score_id)
    return rec


def deserialize_asap_piece(
    rec: Dict[str, Any],
    *,
    load_score_alignment: bool = True,
    ottava_sidecar: Optional[Any] = None,
) -> AsapPiece:
    """Reconstruct an `AsapPiece` from a compiled external corpus record."""
    notes = [
        NoteEvent(float(n[0]), float(n[1]), int(n[2]), int(n[3]), str(n[4]))
        for n in rec.get("notes", ())
    ]
    pedals = [
        PedalInterval(float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 else 1.0)
        for p in rec.get("pedals", ())
    ]
    beats = [float(b) for b in rec.get("beats_sec", ())]
    dbs = [float(d) for d in rec.get("downbeats_sec", ())]
    btypes = [str(bt) for bt in rec.get("beat_types", ())]
    tss = [
        (float(x[0]), TimeSignature(int(x[1]), int(x[2])), int(x[3]))
        for x in rec.get("time_signatures", ())
    ]
    kss = [(float(x[0]), int(x[1])) for x in rec.get("key_signatures", ())]

    score_notes: Dict[str, ScoreNoteRef] = {}
    p2s: Dict[str, str] = {}
    s2p: Dict[str, str] = {}
    if load_score_alignment and "score_notes" in rec and "perf_to_score_id" in rec:
        sidecar_entry: Optional[Dict[str, Any]] = None
        if ottava_sidecar is not None:
            cs = str(rec.get("corpus_source", ""))
            wid = str(rec.get("canonical_work_id", ""))
            sidecar_entry = ottava_sidecar.lookup(key=f"{cs}::{wid}")
        sidecar_id_map: Dict[str, Tuple[int, bool]] = sidecar_entry.get("by_id", {}) if sidecar_entry else {}
        sidecar_unif: Optional[Tuple[int, bool]] = sidecar_entry.get("uniform_label") if sidecar_entry else None
        lookup_fn = None
        if sidecar_entry is not None:
            from scorer.m2.ottava_labels import lookup_ottava_for_score_id

            lookup_fn = lookup_ottava_for_score_id

        for sid, arr in rec["score_notes"].items():
            sid_s = str(sid)
            if len(arr) >= 13:
                ott_sh = int(arr[11])
                ott_mk = bool(arr[12])
            elif lookup_fn is not None:
                ott_sh, ott_mk = lookup_fn(sidecar_id_map, sid_s, uniform_label=sidecar_unif)
            else:
                ott_sh, ott_mk = 0, False
            score_notes[sid_s] = ScoreNoteRef(
                score_id=sid_s,
                pitch=int(arr[0]),
                onset_beat=float(arr[1]),
                duration_beat=float(arr[2]),
                onset_quarter=float(arr[3]),
                duration_quarter=float(arr[4]),
                staff=int(arr[5]),
                voice=int(arr[6]),
                step=str(arr[7]),
                alter=int(arr[8]),
                octave=int(arr[9]),
                is_downbeat=bool(arr[10]),
                ottava_shift=ott_sh,
                ottava_mask=ott_mk,
            )
        p2s = {str(k): str(v) for k, v in rec["perf_to_score_id"].items()}
        s2p = {v: k for k, v in p2s.items()}

    return AsapPiece(
        piece_id=str(rec["piece_id"]),
        composer=str(rec.get("composer", "")),
        title=str(rec.get("title", "")),
        folder=str(Path(str(rec["piece_id"])).parent),
        maestro_split=None,
        maestro_audio_path=None,
        audio_start_sec=None,
        audio_end_sec=None,
        audio_padding_sec=0.0,
        robust_note_alignment=bool(rec.get("robust_note_alignment", False)),
        score_and_performance_aligned=True,
        notes=notes,
        pedals=pedals,
        beats_sec=beats,
        downbeats_sec=dbs,
        beat_types=btypes,
        time_signatures=tss,
        key_signatures=kss or [(0.0, 0)],
        ibi_median_sec=float(rec.get("ibi_median_sec", 0.5)),
        ibi_cv=float(rec.get("ibi_cv", 0.0)),
        ibi_iqr_ratio=float(rec.get("ibi_iqr_ratio", 0.15)),
        local_tempo_jitter=float(rec.get("local_tempo_jitter", 0.0)),
        score_notes=score_notes,
        perf_to_score_id=p2s,
        score_to_perf_id=s2p,
        corpus_source=str(rec.get("corpus_source", "external")),
        license_tag=str(rec.get("license_tag", "nc")),
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_verified_external_shards(
    compiled_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    verify_sha256: bool = False,
) -> List[Path]:
    """Validate `external_corpus_manifest.json`, shard inventory, and active split fingerprint."""
    compiled_dir = Path(compiled_dir)
    ext_manifest_p = compiled_dir / "external_corpus_manifest.json"
    if not ext_manifest_p.is_file():
        raise FileNotFoundError(
            f"Missing external_corpus_manifest.json in {compiled_dir}; refusing to load unverified shards."
        )
    mdata = json.loads(ext_manifest_p.read_text(encoding="utf-8"))
    listed_shards = mdata.get("shards")
    if not isinstance(listed_shards, list) or not listed_shards:
        raise ValueError(f"Invalid or empty shard inventory in {ext_manifest_p}")

    # Verify active split manifest fingerprint whenever manifest_path is supplied
    if manifest_path is not None:
        expected_fp = compute_protected_works_fingerprint(Path(manifest_path))
        actual_fp = str(mdata.get("anti_leakage_audit", {}).get("protected_works_fingerprint", "")).strip()
        if not actual_fp or actual_fp != expected_fp:
            raise ValueError(
                f"Anti-leakage split fingerprint mismatch for {compiled_dir}: "
                f"cache={actual_fp or '<missing>'} != active_manifest={expected_fp}. "
                f"Recompile the external corpus against {manifest_path}."
            )

    shard_sha256s = mdata.get("shard_sha256s")
    if verify_sha256 and (not isinstance(shard_sha256s, dict) or not shard_sha256s):
        raise ValueError(
            f"Missing or empty shard_sha256s in {ext_manifest_p} while verify_sha256=True"
        )
    shard_paths: List[Path] = []
    for sname in listed_shards:
        sp = compiled_dir / str(sname)
        if not sp.is_file():
            raise FileNotFoundError(f"Listed external corpus shard missing: {sp}")
        if verify_sha256:
            exp_hash = str(shard_sha256s.get(str(sname), "") or "").strip()  # type: ignore[union-attr]
            if not exp_hash:
                raise ValueError(
                    f"Missing SHA-256 entry for external corpus shard {sname!r} in {ext_manifest_p}"
                )
            if _file_sha256(sp) != exp_hash:
                raise ValueError(f"SHA-256 mismatch for external corpus shard: {sp}")
        shard_paths.append(sp)
    return shard_paths


def _license_allowed(license_tag: str, license_filter: str) -> bool:
    lf = (license_filter or "all").strip().lower()
    lt = (license_tag or "nc").strip().lower()
    if lf in ("all", "*"):
        return True
    if lf in ("cc_by", "commercial", "commercial_clean"):
        return lt in COMMERCIAL_CLEAN_LICENSES
    return lt == lf


def iter_external_asap_pieces(
    compiled_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    license_filter: str = "all",
    sources: Optional[Sequence[str]] = None,
    max_perfs_per_work: Optional[int] = None,
    max_pieces: Optional[int] = None,
    min_reliable_frac: float = 0.60,
    load_score_alignment: bool = False,
    verify_sha256: Optional[bool] = None,
    ottava_sidecar: Optional[Any] = None,
    exclude_works_manifest: Optional[Path] = None,
    split_policy_path: Optional[Path] = None,
) -> Iterator[AsapPiece]:
    """Stream manifest-verified external pieces one by one (low peak RAM)."""
    exclusion_filter = None
    if split_policy_path is not None or exclude_works_manifest is not None:
        if verify_sha256 is False:
            raise ValueError(
                "Cannot disable verify_sha256=False when split_policy_path or exclude_works_manifest is active."
            )
        from .split_policy import build_exclusion_filter

        exclusion_filter = build_exclusion_filter(
            split_policy_path=split_policy_path,
            exclude_works_manifest=exclude_works_manifest,
            manifest_path=manifest_path,
            external_manifest_path=Path(compiled_dir) / "external_corpus_manifest.json",
        )
    effective_verify_sha256 = True if exclusion_filter is not None else bool(verify_sha256)
    shard_paths = resolve_verified_external_shards(
        compiled_dir, manifest_path=manifest_path, verify_sha256=effective_verify_sha256
    )
    src_set = {s.strip().lower() for s in sources} if sources else None
    per_work_counts: Counter[str] = Counter()
    yielded = 0

    for sp in shard_paths:
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not _license_allowed(str(rec.get("license_tag", "nc")), license_filter):
                    continue
                if src_set is not None and str(rec.get("corpus_source", "")).lower() not in src_set:
                    continue
                if exclusion_filter is not None and exclusion_filter.is_record_excluded(rec):
                    continue
                aq = rec.get("alignment_quality", {})
                if aq and float(aq.get("reliable_beat_frac", 1.0)) < min_reliable_frac:
                    continue
                wid = str(rec.get("canonical_work_id", rec.get("piece_id", "")))
                if max_perfs_per_work is not None and per_work_counts[wid] >= max_perfs_per_work:
                    continue
                piece = deserialize_asap_piece(
                    rec,
                    load_score_alignment=load_score_alignment,
                    ottava_sidecar=ottava_sidecar,
                )
                if len(piece.beats_sec) < 8 or len(piece.notes) < 20:
                    continue
                yield piece
                per_work_counts[wid] += 1
                yielded += 1
                if max_pieces is not None and yielded >= max_pieces:
                    return


def load_external_asap_pieces(
    compiled_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    license_filter: str = "all",
    sources: Optional[Sequence[str]] = None,
    max_perfs_per_work: Optional[int] = None,
    max_pieces: Optional[int] = None,
    min_reliable_frac: float = 0.60,
    load_score_alignment: bool = False,
    verify_sha256: Optional[bool] = None,
    ottava_sidecar: Optional[Any] = None,
    exclude_works_manifest: Optional[Path] = None,
    split_policy_path: Optional[Path] = None,
) -> List[AsapPiece]:
    """Load manifest-verified external pieces as `AsapPiece` objects."""
    return list(
        iter_external_asap_pieces(
            compiled_dir,
            manifest_path=manifest_path,
            license_filter=license_filter,
            sources=sources,
            max_perfs_per_work=max_perfs_per_work,
            max_pieces=max_pieces,
            min_reliable_frac=min_reliable_frac,
            load_score_alignment=load_score_alignment,
            verify_sha256=verify_sha256,
            ottava_sidecar=ottava_sidecar,
            exclude_works_manifest=exclude_works_manifest,
            split_policy_path=split_policy_path,
        )
    )


def load_external_cached_pieces(
    compiled_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    license_filter: str = "all",
    sources: Optional[Sequence[str]] = None,
    max_perfs_per_work: Optional[int] = None,
    max_pieces: Optional[int] = None,
    min_reliable_frac: float = 0.60,
    verify_sha256: Optional[bool] = None,
    exclude_works_manifest: Optional[Path] = None,
    split_policy_path: Optional[Path] = None,
) -> List[Any]:
    """Stream manifest-verified external pieces directly into `CachedPieceData` for Model 1."""
    from .train_model1 import CachedPieceData

    out: List[CachedPieceData] = []
    for p in iter_external_asap_pieces(
        compiled_dir,
        manifest_path=manifest_path,
        license_filter=license_filter,
        sources=sources,
        max_perfs_per_work=max_perfs_per_work,
        max_pieces=max_pieces,
        min_reliable_frac=min_reliable_frac,
        load_score_alignment=False,
        verify_sha256=verify_sha256,
        exclude_works_manifest=exclude_works_manifest,
        split_policy_path=split_policy_path,
    ):
        dur = max(
            float(p.duration_sec),
            float(p.beats_sec[-1]) if p.beats_sec else 0.0,
            max((n.offset_sec for n in p.notes), default=0.0),
        )
        primary_ts = p.primary_time_signature.label
        out.append(
            CachedPieceData(
                piece_id=p.piece_id,
                canonical_work_id=canonical_work_id(p.composer, p.title),
                split="train",
                source_kind=f"ext_{p.corpus_source}",
                steadiness=tempo_steadiness_bucket(p.ibi_iqr_ratio),
                has_ts_change=len(p.time_signatures) > 1,
                is_rare_metre=primary_ts not in ("4/4", "3/4", "2/4"),
                offset_semantics=0.0,
                duration_sec=dur,
                notes=list(p.notes),
                pedals=list(p.pedals),
                x=None,
                targets=None,
                beats_sec=list(p.beats_sec),
                downbeats_sec=list(p.downbeats_sec),
                beat_types=list(p.beat_types),
                time_signatures=list(p.time_signatures),
                license_tag=p.license_tag,
                corpus_source=p.corpus_source,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Multiprocessing Compiler (Atomic Staged Build + Post-Extraction Dedup)
# ---------------------------------------------------------------------------

_WORK_GATE: Optional[ExternalAntiLeakageGate] = None


def _screen_perf_notes(piece: AsapPiece) -> Tuple[bool, Optional[str]]:
    """Screen extracted performance notes against Layer 2a + 2b to catch mislabeled/combined MIDIs."""
    assert _WORK_GATE is not None
    perf_sn = notes_events_to_score_notes(piece.notes)
    blocked, layer, detail = _WORK_GATE.check_content_only(perf_sn, reject_insufficient_evidence=False)
    if blocked:
        return True, f"perf_{layer}:{detail}"
    return False, None


def _process_periscope_work(task: Dict[str, Any]) -> Dict[str, Any]:
    assert _WORK_GATE is not None
    xml_path = Path(task["xml_path"])
    comp = str(task["composer"])
    title = str(task["title"])
    wid = canonical_work_id(comp, title)
    extra = (str(task["work_key"]),)

    l1 = _WORK_GATE.check_metadata(comp, title, extra_texts=extra)
    if l1 is not None:
        return {"status": "rejected", "layer": "layer1_metadata", "work_id": wid, "detail": l1}

    grid = extract_unfolded_score_grid(xml_path, unfold=True)
    if grid is None:
        return {"status": "error", "work_id": wid, "detail": "xml_parse_failed"}

    blocked, layer, detail = _WORK_GATE.check(comp, title, grid.fingerprint_notes, extra_texts=extra)
    if blocked:
        return {"status": "rejected", "layer": str(layer), "work_id": wid, "detail": str(detail)}

    records: List[Dict[str, Any]] = []
    errors: Counter[str] = Counter()
    perf_leaks: List[str] = []
    max_perfs = int(task["max_perfs"])

    for perf_item in task["perfs"]:
        if len(records) >= max_perfs:
            break
        piece, qual, err = extract_periscope_piece(
            piece_id=f"periscope/{perf_item['rel_perf']}",
            composer=comp,
            title=title,
            score_grid=grid,
            aligned_score_mid=Path(perf_item["al_score"]),
            aligned_perf_mid=Path(perf_item["al_perf"]),
            aligned_npy=Path(perf_item["al_npy"]),
            raw_perf_mid=Path(perf_item["raw_perf"]),
            license_tag="nc",
        )
        if piece is None or err is not None:
            errors[str(err).split(":")[0]] += 1
            continue
        p_blk, p_det = _screen_perf_notes(piece)
        if p_blk:
            perf_leaks.append(str(p_det))
            continue
        records.append(serialize_asap_piece(piece, canonical_wid=wid, qual=qual, include_score_alignment=True))

    return {
        "status": "ok",
        "work_id": wid,
        "source": "periscope",
        "records": records,
        "errors": dict(errors),
        "perf_leaks": perf_leaks,
    }


def _process_atepp_work(task: Dict[str, Any]) -> Dict[str, Any]:
    assert _WORK_GATE is not None
    xml_path = Path(task["xml_path"])
    comp = str(task["composer"])
    title = str(task["title"])
    wid = canonical_work_id(comp, title)
    extra = (str(task["work_key"]),)

    l1 = _WORK_GATE.check_metadata(comp, title, extra_texts=extra)
    if l1 is not None:
        return {"status": "rejected", "layer": "layer1_metadata", "work_id": wid, "detail": l1}

    grid = extract_unfolded_score_grid(xml_path, unfold=False)
    if grid is None:
        return {"status": "error", "work_id": wid, "detail": "xml_parse_failed"}

    blocked, layer, detail = _WORK_GATE.check(comp, title, grid.fingerprint_notes, extra_texts=extra)
    if blocked:
        return {"status": "rejected", "layer": str(layer), "work_id": wid, "detail": str(detail)}

    records: List[Dict[str, Any]] = []
    errors: Counter[str] = Counter()
    perf_leaks: List[str] = []
    max_perfs = int(task["max_perfs"])

    for perf_item in task["perfs"]:
        if len(records) >= max_perfs:
            break
        try:
            notes, pedals = parse_midi_notes_and_pedals(Path(perf_item["mid_path"]))
        except Exception:
            errors["midi_parse_error"] += 1
            continue
        piece, qual, err = align_score_to_performance_jump_hmm(
            piece_id=f"atepp/{perf_item['rel_mid']}",
            composer=comp,
            title=title,
            score_grid=grid,
            perf_notes=notes,
            perf_pedals=pedals,
            corpus_source="atepp",
            license_tag="cc_by",
        )
        if piece is None or err is not None:
            errors[str(err).split(":")[0]] += 1
            continue
        p_blk, p_det = _screen_perf_notes(piece)
        if p_blk:
            perf_leaks.append(str(p_det))
            continue
        records.append(serialize_asap_piece(piece, canonical_wid=wid, qual=qual, include_score_alignment=True))

    return {
        "status": "ok",
        "work_id": wid,
        "source": "atepp",
        "records": records,
        "errors": dict(errors),
        "perf_leaks": perf_leaks,
    }


def _process_vienna_work(task: Dict[str, Any]) -> Dict[str, Any]:
    assert _WORK_GATE is not None
    xml_path = Path(task["xml_path"])
    comp = str(task["composer"])
    title = str(task["title"])
    wid = canonical_work_id(comp, title)

    l1 = _WORK_GATE.check_metadata(comp, title)
    if l1 is not None:
        return {"status": "rejected", "layer": "layer1_metadata", "work_id": wid, "detail": l1}

    grid = extract_unfolded_score_grid(xml_path, unfold=False)
    if grid is None:
        return {"status": "error", "work_id": wid, "detail": "xml_parse_failed"}

    blocked, layer, detail = _WORK_GATE.check(comp, title, grid.fingerprint_notes)
    if blocked:
        return {"status": "rejected", "layer": str(layer), "work_id": wid, "detail": str(detail)}

    records: List[Dict[str, Any]] = []
    errors: Counter[str] = Counter()
    perf_leaks: List[str] = []
    max_perfs = int(task["max_perfs"])

    for perf_item in task["perfs"]:
        if len(records) >= max_perfs:
            break
        piece, qual, err = extract_vienna4x22_piece(
            piece_id=f"vienna4x22/{perf_item['stem']}",
            composer=comp,
            title=title,
            xml_path=xml_path,
            match_path=Path(perf_item["match_path"]),
            midi_path=Path(perf_item["mid_path"]),
            score_grid=grid,
            license_tag="cc_by",
        )
        if piece is None or err is not None:
            errors[str(err).split(":")[0]] += 1
            continue
        p_blk, p_det = _screen_perf_notes(piece)
        if p_blk:
            perf_leaks.append(str(p_det))
            continue
        records.append(serialize_asap_piece(piece, canonical_wid=wid, qual=qual, include_score_alignment=True))

    return {
        "status": "ok",
        "work_id": wid,
        "source": "vienna4x22",
        "records": records,
        "errors": dict(errors),
        "perf_leaks": perf_leaks,
    }


def _dispatch_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    kind = task["kind"]
    if kind == "periscope":
        return _process_periscope_work(task)
    if kind == "atepp":
        return _process_atepp_work(task)
    if kind == "vienna":
        return _process_vienna_work(task)
    return {"status": "error", "work_id": "unknown", "detail": f"unknown_kind:{kind}"}


def _build_nfc_path_index(root_dir: Path) -> Dict[str, Path]:
    """Index all files under `root_dir` by Unicode NFC-normalized relative POSIX path."""
    idx: Dict[str, Path] = {}
    for p in root_dir.rglob("*"):
        if p.is_file():
            rel = unicodedata.normalize("NFC", p.relative_to(root_dir).as_posix())
            idx[rel] = p
    return idx


def _resolve_unicode_path(root_dir: Path, raw_rel: str, nfc_index: Dict[str, Path]) -> Optional[Path]:
    direct = root_dir / raw_rel
    if direct.is_file():
        return direct
    key = unicodedata.normalize("NFC", raw_rel.replace("\\", "/"))
    return nfc_index.get(key)


def _collect_periscope_tasks(
    periscope_dir: Path,
    *,
    max_perfs_per_work: int,
    min_match_cleaner: float = 0.65,
    max_works: Optional[int] = None,
) -> List[Dict[str, Any]]:
    meta_p = periscope_dir / "metadata.csv"
    if not meta_p.is_file():
        return []
    by_work: Dict[str, Dict[str, Any]] = {}
    with meta_p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mc_s = (r.get("match_cleaner") or "").strip()
            if not mc_s:
                continue
            try:
                mc = float(mc_s)
            except ValueError:
                continue
            if mc < min_match_cleaner:
                continue
            rel_perf = r["performance"].strip()
            fname = Path(rel_perf).name
            if fname.startswith("ASAP_"):
                continue
            rel_xml = r["xml"].strip()
            rel_score = r["score"].strip()
            xml_p = periscope_dir / "data" / rel_xml
            raw_p = periscope_dir / "data" / rel_perf
            al_p = periscope_dir / "data_aligned" / rel_perf
            al_npy = al_p.with_suffix(".npy")
            al_sc = periscope_dir / "data_aligned" / rel_score
            if not (xml_p.is_file() and raw_p.is_file() and al_p.is_file() and al_npy.is_file() and al_sc.is_file()):
                continue
            parts = Path(rel_perf).parts
            comp = parts[0].replace("_", " ")
            title = " ".join(parts[1:-1]).replace("_", " ")
            wk = str(Path(rel_perf).parent)
            entry = by_work.setdefault(
                wk,
                {
                    "kind": "periscope",
                    "work_key": wk,
                    "composer": comp,
                    "title": title,
                    "xml_path": str(xml_p),
                    "max_perfs": max_perfs_per_work,
                    "perfs": [],
                },
            )
            entry["perfs"].append(
                {
                    "rel_perf": rel_perf,
                    "match_cleaner": mc,
                    "al_score": str(al_sc),
                    "al_perf": str(al_p),
                    "al_npy": str(al_npy),
                    "raw_perf": str(raw_p),
                }
            )
    tasks: List[Dict[str, Any]] = []
    for wk in sorted(by_work.keys()):
        item = by_work[wk]
        item["perfs"].sort(key=lambda x: (-x["match_cleaner"], x["rel_perf"]))
        item["perfs"] = item["perfs"][: max(max_perfs_per_work * 2, max_perfs_per_work + 3)]
        tasks.append(item)
        if max_works is not None and len(tasks) >= max_works:
            break
    return tasks


def _collect_atepp_tasks(
    atepp_dir: Path,
    *,
    max_perfs_per_work: int,
    max_works: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    meta_p = atepp_dir / "ATEPP-metadata-1.2.csv"
    data_root = atepp_dir / "ATEPP-1.2"
    if not meta_p.is_file() or not data_root.is_dir():
        return [], 0
    nfc_index = _build_nfc_path_index(data_root)
    bad_qual = {"low quality", "corrupted", "background noise"}
    by_work: Dict[str, Dict[str, Any]] = {}
    missing_paths = 0
    with meta_p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sp = (r.get("score_path") or "").strip()
            mp_rel = (r.get("midi_path") or "").strip()
            if not sp or not mp_rel:
                continue
            if (r.get("quality") or "").strip().lower() in bad_qual:
                continue
            xml_p = _resolve_unicode_path(data_root, sp, nfc_index)
            mid_p = _resolve_unicode_path(data_root, mp_rel, nfc_index)
            if xml_p is None or mid_p is None:
                missing_paths += 1
                continue
            comp = (r.get("composer") or "").strip()
            title = (r.get("track") or "").strip()
            sp_nfc = unicodedata.normalize("NFC", sp)
            entry = by_work.setdefault(
                sp_nfc,
                {
                    "kind": "atepp",
                    "work_key": sp_nfc,
                    "composer": comp,
                    "title": title,
                    "xml_path": str(xml_p),
                    "max_perfs": max_perfs_per_work,
                    "perfs": [],
                },
            )
            q_rank = 0 if (r.get("quality") or "").strip().lower() == "high quality" else 1
            entry["perfs"].append({"rel_mid": unicodedata.normalize("NFC", mp_rel), "mid_path": str(mid_p), "q_rank": q_rank})

    tasks: List[Dict[str, Any]] = []
    for sp_k in sorted(by_work.keys()):
        item = by_work[sp_k]
        item["perfs"].sort(key=lambda x: (x["q_rank"], x["rel_mid"]))
        item["perfs"] = item["perfs"][: max(max_perfs_per_work * 2, max_perfs_per_work + 3)]
        tasks.append(item)
        if max_works is not None and len(tasks) >= max_works:
            break
    return tasks, missing_paths


def _collect_vienna_tasks(vienna_dir: Path, *, max_perfs_per_work: int) -> List[Dict[str, Any]]:
    xml_dir = vienna_dir / "musicxml"
    match_dir = vienna_dir / "match"
    midi_dir = vienna_dir / "midi"
    if not (xml_dir.is_dir() and match_dir.is_dir() and midi_dir.is_dir()):
        return []

    specs = [
        ("Chopin_op10_no3", "Frédéric Chopin", "Etude Op. 10 No. 3"),
        ("Chopin_op38", "Frédéric Chopin", "Ballade No. 2 Op. 38"),
        ("Mozart_K331_1st-mov", "Wolfgang Amadeus Mozart", "Piano Sonata K. 331 1st movement"),
        ("Schubert_D783_no15", "Franz Schubert", "Deutsche Tanze D. 783 No. 15"),
    ]
    tasks: List[Dict[str, Any]] = []
    for prefix, comp, title in specs:
        xml_p = xml_dir / f"{prefix}.musicxml"
        if not xml_p.is_file():
            continue
        perfs = []
        for mp in sorted(match_dir.glob(f"{prefix}_p*.match")):
            mid_p = midi_dir / f"{mp.stem}.mid"
            if mid_p.is_file():
                perfs.append({"stem": mp.stem, "match_path": str(mp), "mid_path": str(mid_p)})
        if perfs:
            tasks.append(
                {
                    "kind": "vienna",
                    "work_key": prefix,
                    "composer": comp,
                    "title": title,
                    "xml_path": str(xml_p),
                    "max_perfs": max_perfs_per_work,
                    "perfs": perfs,
                }
            )
    return tasks


def compile_external_corpus(
    *,
    manifest_path: Path = DEFAULT_ASAP_MANIFEST,
    asap_dir: Path = DEFAULT_ASAP_DIR,
    periscope_dir: Optional[Path] = None,
    atepp_dir: Optional[Path] = None,
    vienna_dir: Optional[Path] = None,
    output_dir: Path = DEFAULT_EXTERNAL_OUTPUT,
    max_perfs_per_work: int = 6,
    max_periscope_works: Optional[int] = None,
    max_atepp_works: Optional[int] = None,
    shard_size: int = 250,
    workers: int = 12,
) -> Dict[str, Any]:
    """Build a strictly anti-leakage-audited, atomically published sharded external corpus cache."""
    global _WORK_GATE
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    print(f"Building ExternalAntiLeakageGate from {manifest_path} ...", flush=True)
    gate = ExternalAntiLeakageGate.from_asap_manifest(manifest_path, asap_dir, require_full_coverage=True)
    _WORK_GATE = gate
    print(
        f"Anti-leakage gate ready: {len(gate.base_gate.protected_works)} protected works "
        f"(fp={gate.protected_fingerprint[:12]}), {len(gate.base_gate.ref_index):,} 8-grams, "
        f"{len(gate.ref_minhashes)} MinHash signatures.",
        flush=True,
    )

    tasks: List[Dict[str, Any]] = []
    atepp_missing_paths = 0
    if vienna_dir is not None and Path(vienna_dir).is_dir():
        vt = _collect_vienna_tasks(Path(vienna_dir), max_perfs_per_work=max_perfs_per_work)
        print(f"Queued {len(vt)} Vienna 4x22 works (CC-BY-4.0).", flush=True)
        tasks.extend(vt)
    if atepp_dir is not None and Path(atepp_dir).is_dir():
        at, atepp_missing_paths = _collect_atepp_tasks(
            Path(atepp_dir), max_perfs_per_work=max_perfs_per_work, max_works=max_atepp_works
        )
        print(
            f"Queued {len(at)} ATEPP v1.2 score-bearing works (CC-BY-4.0; missing_paths={atepp_missing_paths}).",
            flush=True,
        )
        tasks.extend(at)
    if periscope_dir is not None and Path(periscope_dir).is_dir():
        pt_tasks = _collect_periscope_tasks(
            Path(periscope_dir),
            max_perfs_per_work=max_perfs_per_work,
            max_works=max_periscope_works,
        )
        print(f"Queued {len(pt_tasks)} PERiScoPe v1.1 non-ASAP aligned works (CC-BY-NC-SA-4.0).", flush=True)
        tasks.extend(pt_tasks)

    if not tasks:
        raise ValueError("No external dataset tasks queued; refusing to overwrite or create an empty cache.")

    audit = LeakageAudit()
    error_counts: Counter[str] = Counter()
    raw_results_by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    n_workers = max(1, int(workers))
    if n_workers == 1:
        results_iter: Iterable[Dict[str, Any]] = (_dispatch_worker(t) for t in tasks)
        pool = None
    else:
        mp_ctx = mp.get_context("fork")
        pool = mp_ctx.Pool(processes=n_workers)
        results_iter = pool.imap_unordered(_dispatch_worker, tasks, chunksize=2)

    done = 0
    try:
        for res in results_iter:
            done += 1
            audit.checked_works += 1
            st = res.get("status")
            if st == "rejected":
                audit.record_rejection(str(res["layer"]), str(res["work_id"]), str(res["detail"]))
            elif st == "error":
                error_counts[str(res.get("detail", "error"))] += 1
            elif st == "ok":
                for ek, ev in res.get("errors", {}).items():
                    error_counts[ek] += int(ev)
                for p_leak in res.get("perf_leaks", ()):
                    audit.record_rejection("perf_content", str(res["work_id"]), str(p_leak))
                recs = res.get("records", [])
                if recs:
                    audit.accepted_works += 1
                    raw_results_by_source[str(res["source"])].extend(recs)
            if done % 100 == 0 or done == len(tasks):
                n_rec = sum(len(v) for v in raw_results_by_source.values())
                print(
                    f"Processed {done}/{len(tasks)} works | accepted_works={audit.accepted_works} "
                    f"perfs={n_rec} | rejected(L1={audit.rejected_layer1_metadata}, "
                    f"L2a={audit.rejected_layer2_8gram}, L2b={audit.rejected_layer2_minhash}, "
                    f"perf={audit.rejected_perf_content}) [{time.perf_counter() - t0:.1f}s]",
                    flush=True,
                )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    # Post-extraction deduplication: keep CC-BY ATEPP records first, and only drop a PERiScoPe
    # `ATEPP_<id>` record if that EXACT recording ID actually succeeded in ATEPP v1.2!
    succeeded_atepp_ids: Set[str] = {
        Path(str(rec["piece_id"])).stem for rec in raw_results_by_source.get("atepp", ())
    }
    dedup_periscope_atepp = 0
    final_records: List[Dict[str, Any]] = []
    for src in ("vienna4x22", "atepp", "periscope"):
        for rec in raw_results_by_source.get(src, ()):
            if src == "periscope":
                fname = Path(str(rec["piece_id"])).name
                if fname.startswith("ATEPP_") and Path(fname[len("ATEPP_") :]).stem in succeeded_atepp_ids:
                    dedup_periscope_atepp += 1
                    continue
            final_records.append(rec)

    if not final_records:
        raise RuntimeError("Zero external performances passed quality and anti-leakage checks; aborting publish.")

    # Stage shards + manifest in a temporary directory and atomically publish
    staging_dir = output_dir.parent / f".{output_dir.name}.staging_{os.getpid()}_{int(time.time())}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    by_source_works: Dict[str, Set[str]] = defaultdict(set)
    by_source_perfs: Counter[str] = Counter()
    by_license_works: Dict[str, Set[str]] = defaultdict(set)
    by_license_perfs: Counter[str] = Counter()
    all_unique_works: Set[str] = set()
    cov_vals: List[float] = []
    rel_vals: List[float] = []
    sup_vals: List[float] = []
    nmatch_vals: List[float] = []
    total_beats = 0
    total_br_beats = 0
    total_hours = 0.0

    shard_names: List[str] = []
    shard_sha256s: Dict[str, str] = {}
    shard_counts: Dict[str, int] = {}

    try:
        for s_idx, start in enumerate(range(0, len(final_records), shard_size)):
            chunk = final_records[start : start + shard_size]
            sname = f"ext_shard_{s_idx:04d}.jsonl.gz"
            sp = staging_dir / sname
            with gzip.open(sp, "wt", encoding="utf-8") as f:
                for rec in chunk:
                    f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    src = str(rec["corpus_source"])
                    lic = str(rec["license_tag"])
                    wid = str(rec["canonical_work_id"])
                    by_source_works[src].add(wid)
                    by_source_perfs[src] += 1
                    by_license_works[lic].add(wid)
                    by_license_perfs[lic] += 1
                    all_unique_works.add(wid)
                    aq = rec.get("alignment_quality", {})
                    if aq:
                        cov_vals.append(float(aq.get("anchor_coverage", 0.0)))
                        rel_vals.append(float(aq.get("reliable_beat_frac", 0.0)))
                        sup_vals.append(float(aq.get("supported_note_frac", 1.0)))
                        nmatch_vals.append(float(aq.get("note_match_frac", 0.0)))
                        total_beats += int(aq.get("num_beats", 0))
                        total_br_beats += int(aq.get("num_br_beats", 0))
                    b_arr = rec.get("beats_sec", [])
                    if len(b_arr) >= 2:
                        total_hours += max(0.0, float(b_arr[-1]) - float(b_arr[0])) / 3600.0
            shard_names.append(sname)
            shard_sha256s[sname] = _file_sha256(sp)
            shard_counts[sname] = len(chunk)

        manifest = {
            "schema_version": 2,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "shards": shard_names,
            "shard_sha256s": shard_sha256s,
            "shard_record_counts": shard_counts,
            "source_provenance": {src: SOURCE_PROVENANCE[src] for src in sorted(by_source_perfs.keys()) if src in SOURCE_PROVENANCE},
            "anti_leakage_audit": {
                "protected_works_count": len(gate.base_gate.protected_works),
                "protected_works_indexed": len(gate.ref_minhashes),
                "protected_works_fingerprint": gate.protected_fingerprint,
                "checked_works": audit.checked_works,
                "accepted_works_with_perfs": audit.accepted_works,
                "rejected_layer1_metadata": audit.rejected_layer1_metadata,
                "rejected_layer2_8gram": audit.rejected_layer2_8gram,
                "rejected_layer2_minhash": audit.rejected_layer2_minhash,
                "rejected_insufficient_evidence": audit.rejected_insufficient_evidence,
                "rejected_perf_content": audit.rejected_perf_content,
                "dedup_periscope_atepp_overlap": dedup_periscope_atepp,
                "total_rejected_leakage": (
                    audit.rejected_layer1_metadata
                    + audit.rejected_layer2_8gram
                    + audit.rejected_layer2_minhash
                    + audit.rejected_insufficient_evidence
                    + audit.rejected_perf_content
                ),
                "rejected_examples": audit.rejected_examples[:25],
            },
            "summary": {
                "total_unique_canonical_works": len(all_unique_works),
                "total_performances": int(sum(by_source_perfs.values())),
                "total_hours": round(total_hours, 2),
                "by_source": {
                    src: {"unique_works": len(by_source_works[src]), "performances": int(by_source_perfs[src])}
                    for src in sorted(by_source_perfs.keys())
                },
                "by_license": {
                    lic: {"unique_works": len(by_license_works[lic]), "performances": int(by_license_perfs[lic])}
                    for lic in sorted(by_license_perfs.keys())
                },
            },
            "alignment_quality": {
                "median_anchor_coverage": round(float(np.median(cov_vals)), 4) if cov_vals else 0.0,
                "median_reliable_beat_frac": round(float(np.median(rel_vals)), 4) if rel_vals else 0.0,
                "median_supported_note_frac": round(float(np.median(sup_vals)), 4) if sup_vals else 0.0,
                "median_note_match_frac": round(float(np.median(nmatch_vals)), 4) if nmatch_vals else 0.0,
                "total_beats": total_beats,
                "total_br_beats": total_br_beats,
                "br_beat_frac": round(float(total_br_beats / max(1, total_beats)), 4),
            },
            "parse_and_filter_errors": dict(error_counts),
            "atepp_missing_paths": atepp_missing_paths,
        }

        (staging_dir / "external_corpus_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

        # Atomic directory swap (backup old dir -> move staging into place -> remove backup)
        backup_dir = output_dir.parent / f".{output_dir.name}.old_{os.getpid()}_{int(time.time())}"
        if output_dir.exists():
            output_dir.rename(backup_dir)
        try:
            staging_dir.rename(output_dir)
        except BaseException:
            if backup_dir.exists() and not output_dir.exists():
                backup_dir.rename(output_dir)
            raise
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except BaseException:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Compile anti-leakage-verified external aligned piano corpus.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_ASAP_MANIFEST)
    p.add_argument("--asap-dir", type=Path, default=DEFAULT_ASAP_DIR)
    p.add_argument("--periscope-dir", type=Path, default=None)
    p.add_argument("--atepp-dir", type=Path, default=None)
    p.add_argument("--vienna-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_EXTERNAL_OUTPUT)
    p.add_argument("--max-perfs-per-work", type=int, default=6)
    p.add_argument("--max-periscope-works", type=int, default=None)
    p.add_argument("--max-atepp-works", type=int, default=None)
    p.add_argument("--shard-size", type=int, default=250)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args(argv)

    report = compile_external_corpus(
        manifest_path=args.manifest,
        asap_dir=args.asap_dir,
        periscope_dir=args.periscope_dir,
        atepp_dir=args.atepp_dir,
        vienna_dir=args.vienna_dir,
        output_dir=args.output_dir,
        max_perfs_per_work=args.max_perfs_per_work,
        max_periscope_works=args.max_periscope_works,
        max_atepp_works=args.max_atepp_works,
        shard_size=args.shard_size,
        workers=args.workers,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

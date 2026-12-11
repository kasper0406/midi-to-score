"""MusicXML ottava extraction, strict label masking, sidecar caching, and corpus matching.

Ported from the verified Phase 0C MusicXML ottava audit & round-trip pipeline for
non-transposing grand-staff piano scores:
  - `8va` (`type="down"`, `size="8"`, `ottava_shift = +1`, `OTTAVA_8VA = 1`): written = sounding - 12
  - `8vb` (`type="up"`, `size="8"`, `ottava_shift = -1`, `OTTAVA_8VB = 2`): written = sounding + 12
  - `loco` (`ottava_shift = 0`, `OTTAVA_LOCO = 0`): written = sounding
  - `ottava_mask = False` excludes ambiguous/unsupported supervision (`size != 8`, `<transpose>`,
    `<clef-octave-change>`, orphan-stop/continue files outside spans, overlapping/unclosed spans,
    large visual offsets `sound="no"` altering note membership or `|offset| >= 0.5q`, `<cue/>`,
    and non-2-staff scores).
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import warnings
import xml.etree.ElementTree as ET
import zipfile

from scorer.m2.pdmx_filter import (
    DEFAULT_ASAP_MANIFEST,
    AntiLeakageGate,
    _canonical_surname,
    _norm_text,
    compute_protected_works_fingerprint,
    resolve_pdmx_shards,
)
from scorer.m2.splits import canonical_work_id
from scorer.m2.synth import ScoreNote
from scorer.types import ScoreNoteRef

_STEP_TO_SEMITONE: Dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_VALID_TS_DENOMS: Set[int] = {1, 2, 4, 8, 16, 32, 64}
PIANO_GM_PROGRAMS_ONE_BASED: Set[int] = set(range(1, 9))

# Explicit catalogue/opus aliases matching ASAP canonical naming -> cross-corpus equivalence
_EXPLICIT_WORK_ALIASES: Dict[Tuple[str, str], str] = {
    ("chopin", "op_23"): "chopin::ballades_1",
    ("chopin", "op_38"): "chopin::ballades_2",
    ("chopin", "op_47"): "chopin::ballades_3",
    ("chopin", "op_52"): "chopin::ballades_4",
    ("chopin", "op_60"): "chopin::barcarolle",
    ("chopin", "op_20"): "chopin::scherzos_1",
    ("chopin", "op_31"): "chopin::scherzos_2",
    ("chopin", "op_39"): "chopin::scherzos_3",
    ("chopin", "op_54"): "chopin::scherzos_4",
    ("chopin", "op_53"): "chopin::polonaises_6",
    ("chopin", "op_44"): "chopin::polonaises_5",
    ("chopin", "op_61"): "chopin::polonaises_7",
    ("chopin", "op_49"): "chopin::fantaisie_op_49",
    ("ravel", "m_40"): "ravel::sonatine",
    ("ravel", "m_55"): "ravel::gaspard_de_la_nuit",
    ("ravel", "m_43"): "ravel::miroirs",
    ("ravel", "m_7"): "ravel::menuet_antique",
    ("debussy", "l_100"): "debussy::estampes",
    ("debussy", "l_106"): "debussy::l_isle_joyeuse",
    ("debussy", "l_110"): "debussy::images_1",
    ("debussy", "l_111"): "debussy::images_2",
    ("liszt", "s_178"): "liszt::sonata",
    ("beethoven", "op_53"): "beethoven::piano_sonatas_21",
    ("beethoven", "op_57"): "beethoven::piano_sonatas_23",
    ("beethoven", "op_106"): "beethoven::piano_sonatas_29",
    ("beethoven", "op_111"): "beethoven::piano_sonatas_32",
    ("scriabin", "op_53"): "scriabin::sonatas_5",
}


def work_equiv_key(wid: str) -> str:
    """Return a cross-corpus work-equivalence key combining surname, catalogue/opus, and normalized title."""
    comp, tit = wid.split("::", 1) if "::" in wid else ("", wid)
    sc = _canonical_surname(comp)
    raw_t = _norm_text(tit)

    for pat, tag in (
        (r"\bbwv\s*(\d+[a-z]?)\b", "bwv"),
        (r"\b(?:kv?|k)\s*(\d+[a-z]?)\b", "k"),
        (r"\bhob\s*([ivx]+)\s*(\d+)\b", "hob"),
        (r"\b(?:s|r)\s*(\d{2,3})\b(?:\s*(?:no|n)?\s*(\d+[a-z]?))?", "s"),
        (r"\bl\s*(\d{2,3})\b(?:\s*(?:no|n)?\s*(\d+[a-z]?))?", "l"),
        (r"\bd\s*(\d{2,3})\b(?:\s*(?:no|n)?\s*(\d+[a-z]?))?", "d"),
        (r"\bm\s*(\d{1,3})\b", "m"),
    ):
        m = re.search(pat, raw_t)
        if m and sc:
            grps = [g for g in m.groups() if g]
            cat = f"{tag}_{'_'.join(grps)}"
            if len(grps) == 1 and (sc, cat) in _EXPLICIT_WORK_ALIASES:
                return _EXPLICIT_WORK_ALIASES[(sc, cat)]
            if sc == "liszt" and tag == "s" and grps[0] == "139" and len(grps) >= 2:
                return f"liszt::transcendental_etudes_{grps[1]}"
            return f"{sc}::{cat}"

    if sc == "liszt":
        m_te = re.search(r"transcendental\s+etudes?\s*(\d+)", raw_t)
        if m_te:
            return f"liszt::transcendental_etudes_{m_te.group(1)}"
    if sc == "chopin":
        m_bal = re.search(r"\bballades?\s*(?:no\s*)?(\d+)\b", raw_t)
        if m_bal:
            return f"chopin::ballades_{m_bal.group(1)}"
        m_sch = re.search(r"\bscherzos?\s*(?:no\s*)?(\d+)\b", raw_t)
        if m_sch:
            return f"chopin::scherzos_{m_sch.group(1)}"
        m_bar = re.search(r"\bbarcarolle\b", raw_t)
        if m_bar:
            return "chopin::barcarolle"
    if sc == "ravel":
        if "gaspard" in raw_t:
            m_mv = re.search(r"\b(ondine|gibet|scarbo|[123])\b", raw_t)
            return f"ravel::gaspard_{m_mv.group(1) if m_mv else 'all'}"
        if "miroirs" in raw_t:
            m_mv = re.search(r"\b(noctuelles|oiseaux|barque|alborada|cloches|[1-5])\b", raw_t)
            return f"ravel::miroirs_{m_mv.group(1) if m_mv else 'all'}"
        if "sonatine" in raw_t:
            return "ravel::sonatine"

    m_op = re.search(r"\bop\s*(\d+)\b(?:\s*(?:no|n)?\s*(\d+[a-z]?))?", raw_t)
    if m_op and sc:
        op_n = m_op.group(1)
        no_n = m_op.group(2) or ""
        if not no_n and (sc, f"op_{op_n}") in _EXPLICIT_WORK_ALIASES:
            return _EXPLICIT_WORK_ALIASES[(sc, f"op_{op_n}")]
        if sc == "chopin" and op_n in ("10", "25") and no_n:
            return f"chopin::etudes_op_{op_n}_{no_n}"
        if sc == "chopin" and op_n == "28" and no_n:
            return f"chopin::preludes_op_28_{no_n}"
        return f"{sc}::op_{op_n}_{no_n}"

    nt = re.sub(r"\b(live|remastered|version|arr|arranged|transcribed|by|piano|solo)\b", " ", raw_t)
    nt = " ".join(nt.split())
    return f"{sc}::{nt}"


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _child_text(el: ET.Element, name: str) -> Optional[str]:
    for ch in el:
        if _local_tag(ch.tag) == name:
            return ch.text
    return None


def _parse_int(val: Optional[str], default: int = 0) -> int:
    if val is None:
        return default
    s = val.strip()
    if not s or s.lower() in ("na", "none", "nan"):
        return default
    try:
        return int(float(s))
    except ValueError:
        return default


def _parse_fraction(text: Optional[str]) -> Optional[Fraction]:
    if text is None:
        return None
    s = text.strip()
    if not s:
        return None
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        try:
            return Fraction(float(s)).limit_denominator(1024)
        except ValueError:
            return None


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_xml_bytes(path: Path) -> Tuple[Optional[bytes], Optional[str]]:
    """Read raw MusicXML bytes from an `.xml`, `.musicxml`, or `.mxl` container."""
    path = Path(path)
    if not path.is_file():
        return None, "missing_file"
    if path.suffix.lower() in (".xml", ".musicxml"):
        try:
            return path.read_bytes(), None
        except OSError:
            return None, "read_error"
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            root_path: Optional[str] = None
            if "META-INF/container.xml" in names:
                try:
                    croot = ET.fromstring(zf.read("META-INF/container.xml"))
                    for elem in croot.iter():
                        if _local_tag(elem.tag) == "rootfile":
                            fp = elem.attrib.get("full-path")
                            if fp and fp in names:
                                root_path = fp
                                break
                except ET.ParseError:
                    root_path = None
            if root_path is None:
                cands = [
                    n for n in names
                    if not n.startswith("META-INF/")
                    and not n.endswith("/")
                    and n.lower().endswith((".musicxml", ".xml"))
                ]
                if not cands:
                    return None, "no_xml_in_mxl"
                cands.sort(key=lambda n: (0 if n.lower().endswith(".musicxml") else 1, n.count("/"), -zf.getinfo(n).file_size))
                root_path = cands[0]
            return zf.read(root_path), None
    except (zipfile.BadZipFile, OSError, KeyError, RuntimeError):
        return None, "zip_error"


@dataclass
class RawOctaveEvent:
    part_idx: int
    raw_staff: int
    canon_staff: int
    raw_voice: Optional[int]
    eff_q: float
    eff_q_frac: Fraction
    visual_q: float
    visual_q_frac: Fraction
    measure_idx: int
    measure_num: str
    os_type: str
    os_size: int
    size_omitted: bool
    os_number: str
    doc_idx: int
    has_offset: bool
    offset_sound: str
    offset_q: float
    dir_missing_staff: bool


@dataclass
class ParsedOttavaSpan:
    part_idx: int
    raw_staff: int
    canon_staff: int
    os_number: str
    shift_type: str  # "down" | "up"
    size: int
    start_q: float
    end_q: float
    start_visual_q: float
    end_visual_q: float
    start_measure_idx: int
    end_measure_idx: int
    start_measure_num: str
    end_measure_num: str
    start_doc_idx: int
    end_doc_idx: int
    n_continues: int
    n_notes_inside: int
    n_graces_inside: int
    n_cues_inside: int
    cross_measure: bool
    any_sound_no_offset: bool = False
    max_abs_offset_q: float = 0.0
    visual_diff_notes: int = 0
    ambiguous_reasons: List[str] = field(default_factory=list)

    @property
    def direction_label(self) -> str:
        if self.shift_type == "down":
            return f"{self.size}va" if self.size == 8 else (f"{self.size}ma" if self.size == 15 else f"down_size{self.size}")
        if self.shift_type == "up":
            return f"{self.size}vb" if self.size == 8 else (f"{self.size}mb" if self.size == 15 else f"up_size{self.size}")
        return f"{self.shift_type}_size{self.size}"

    @property
    def ottava_shift(self) -> Optional[int]:
        if self.ambiguous_reasons:
            return None
        if self.size != 8:
            return None
        if self.shift_type == "down":
            return 1
        if self.shift_type == "up":
            return -1
        return None

    @property
    def is_clean_supported(self) -> bool:
        return len(self.ambiguous_reasons) == 0 and self.size == 8 and self.shift_type in ("down", "up")


@dataclass
class RawNoteRec:
    part_idx: int
    raw_staff: int
    canon_staff: int
    voice: int
    onset_q: float
    onset_q_frac: Fraction
    dur_q: float
    pitch: int
    step: str
    alter: int
    octave: int
    is_grace: bool
    is_cue: bool
    measure_idx: int
    doc_idx: int
    clef_oct_change: int
    transpose_chrom: int
    transpose_oct: int
    beat_in_measure_q: float = 0.0
    measure_start_q_raw: float = 0.0
    has_tie_start: bool = False
    has_tie_stop: bool = False
    xml_id: Optional[str] = None


def parse_musicxml_ottava(xml_bytes: bytes) -> Dict[str, Any]:
    """Parse MusicXML `<octave-shift>` spans, attributes, notes, and strict masking diagnostics."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return {"ok": False, "error": "xml_parse_error"}

    if _local_tag(root.tag) != "score-partwise":
        return {"ok": False, "error": "not_score_partwise"}

    part_list = next((ch for ch in root if _local_tag(ch.tag) == "part-list"), None)
    non_piano_parts: List[str] = []
    if part_list is not None:
        for sp in part_list:
            if _local_tag(sp.tag) != "score-part":
                continue
            for ch in sp:
                if _local_tag(ch.tag) == "midi-instrument":
                    ch_t = _child_text(ch, "midi-channel")
                    if ch_t is not None and _parse_int(ch_t, 0) == 10:
                        non_piano_parts.append(sp.attrib.get("id", ""))
                    pr_t = _child_text(ch, "midi-program")
                    if pr_t is not None and _parse_int(pr_t, 1) not in PIANO_GM_PROGRAMS_ONE_BASED:
                        non_piano_parts.append(sp.attrib.get("id", ""))

    parts = [ch for ch in root if _local_tag(ch.tag) == "part"]
    n_parts = len(parts)
    if n_parts == 0:
        return {"ok": False, "error": "zero_parts"}

    part_max_staves: List[int] = [1] * n_parts
    for p_idx, p_el in enumerate(parts):
        mx = 1
        for m_el in p_el:
            if _local_tag(m_el.tag) != "measure":
                continue
            for el in m_el:
                lt = _local_tag(el.tag)
                if lt == "attributes":
                    st_txt = _child_text(el, "staves")
                    if st_txt is not None:
                        mx = max(mx, _parse_int(st_txt, 1))
                elif lt in ("note", "direction"):
                    st_txt = _child_text(el, "staff")
                    if st_txt is not None:
                        mx = max(mx, _parse_int(st_txt, 1))
        part_max_staves[p_idx] = mx

    total_staves = sum(part_max_staves)
    two_part_single_staff = (n_parts == 2 and part_max_staves[0] == 1 and part_max_staves[1] == 1)
    is_two_staff_piano = (n_parts <= 2 and total_staves == 2 and not non_piano_parts)
    is_single_staff_piano = (n_parts == 1 and total_staves == 1 and not non_piano_parts)

    def _canon_staff(p_idx: int, raw_st: int) -> int:
        if two_part_single_staff:
            return 1 if p_idx == 0 else 2
        if n_parts == 1:
            return raw_st
        return raw_st if p_idx == 0 else (part_max_staves[0] + raw_st)

    events: List[RawOctaveEvent] = []
    notes: List[RawNoteRec] = []
    hidden_note_ids: Set[str] = set()
    part_measure_lens: List[Fraction] = []
    schema_flags: Counter[str] = Counter()
    transposes: List[Tuple[int, int, int, int]] = []
    clef_oct_changes: List[Tuple[int, int, int]] = []
    neg_backup_measures: Set[Tuple[int, int]] = set()
    part_len_mismatch_measures: Set[Tuple[int, int]] = set()
    doc_idx = 0

    for p_idx, p_el in enumerate(parts):
        measures = [ch for ch in p_el if _local_tag(ch.tag) == "measure"]
        divisions = Fraction(1)
        ts_num, ts_den = 4, 4
        measure_start_q = Fraction(0)
        cur_clef_oct: Dict[int, int] = defaultdict(int)
        cur_tr_diat, cur_tr_chrom, cur_tr_oct = 0, 0, 0

        for m_idx, m_el in enumerate(measures):
            m_num = str(m_el.attrib.get("number", str(m_idx + 1)))
            cursor_q = Fraction(0)
            max_cursor_q = Fraction(0)
            prev_onset_q = measure_start_q

            for el in m_el:
                doc_idx += 1
                lt = _local_tag(el.tag)
                if lt == "attributes":
                    for ach in el:
                        atag = _local_tag(ach.tag)
                        if atag == "divisions":
                            dv = _parse_fraction(ach.text)
                            if dv is not None and dv > 0:
                                divisions = dv
                        elif atag == "time":
                            beats_vals: List[int] = []
                            bt_val: Optional[int] = None
                            for tch in ach:
                                tlt = _local_tag(tch.tag)
                                if tlt == "beats" and tch.text:
                                    try:
                                        beats_vals.append(sum(int(x.strip()) for x in tch.text.split("+") if x.strip()))
                                    except ValueError:
                                        pass
                                elif tlt == "beat-type" and tch.text:
                                    try:
                                        bt_val = int(tch.text.strip())
                                    except ValueError:
                                        pass
                            if beats_vals and bt_val in _VALID_TS_DENOMS and sum(beats_vals) > 0:
                                ts_num, ts_den = sum(beats_vals), int(bt_val)
                        elif atag == "clef":
                            st_num = _parse_int(ach.attrib.get("number"), 1)
                            co_txt = _child_text(ach, "clef-octave-change")
                            co_val = _parse_int(co_txt, 0) if co_txt is not None else 0
                            cur_clef_oct[st_num] = co_val
                            if co_val != 0:
                                clef_oct_changes.append((p_idx, st_num, co_val))
                        elif atag == "transpose":
                            diat = _parse_int(_child_text(ach, "diatonic"), 0)
                            chrom = _parse_int(_child_text(ach, "chromatic"), 0)
                            oct_c = _parse_int(_child_text(ach, "octave-change"), 0)
                            cur_tr_diat, cur_tr_chrom, cur_tr_oct = diat, chrom, oct_c
                            if diat != 0 or chrom != 0 or oct_c != 0:
                                transposes.append((p_idx, diat, chrom, oct_c))

                elif lt == "backup":
                    dv = _parse_fraction(_child_text(el, "duration"))
                    if dv is not None and dv > 0:
                        new_cur = cursor_q - dv / divisions
                        if new_cur < Fraction(0):
                            neg_backup_measures.add((p_idx, m_idx))
                            schema_flags["negative_backup_clamp"] += 1
                            cursor_q = Fraction(0)
                        else:
                            cursor_q = new_cur

                elif lt == "forward":
                    dv = _parse_fraction(_child_text(el, "duration"))
                    if dv is not None and dv > 0:
                        cursor_q += dv / divisions
                        if cursor_q > max_cursor_q:
                            max_cursor_q = cursor_q

                elif lt == "direction":
                    os_els: List[ET.Element] = []
                    for dt in el:
                        if _local_tag(dt.tag) == "direction-type":
                            for k in dt:
                                if _local_tag(k.tag) == "octave-shift":
                                    os_els.append(k)
                    if os_els:
                        st_txt = _child_text(el, "staff")
                        dir_missing_staff = st_txt is None
                        raw_st = max(1, _parse_int(st_txt, 1))
                        vo_txt = _child_text(el, "voice")
                        raw_vo = _parse_int(vo_txt, 1) if vo_txt is not None else None
                        off_el = next((c for c in el if _local_tag(c.tag) == "offset"), None)
                        has_offset = off_el is not None
                        off_sound = off_el.attrib.get("sound", "no").strip().lower() if off_el is not None else "no"
                        off_frac = _parse_fraction(off_el.text) if off_el is not None else None
                        off_q_frac = (off_frac / divisions) if (off_frac is not None and divisions > 0) else Fraction(0)
                        visual_q_frac = measure_start_q + cursor_q + (off_q_frac if has_offset else Fraction(0))
                        if has_offset and off_sound == "yes":
                            eff_q_frac = measure_start_q + cursor_q + off_q_frac
                        else:
                            eff_q_frac = measure_start_q + cursor_q

                        if len(os_els) > 1:
                            schema_flags["multi_os_in_single_direction"] += 1
                        if raw_vo is not None:
                            schema_flags["dir_has_voice"] += 1
                        if dir_missing_staff:
                            schema_flags["dir_missing_staff"] += 1
                        if has_offset:
                            schema_flags[f"dir_has_offset_sound_{off_sound}"] += 1

                        for os_el in os_els:
                            os_type = (os_el.attrib.get("type") or "").strip().lower()
                            size_omitted = "size" not in os_el.attrib
                            raw_size_str = (os_el.attrib.get("size") or "").strip()
                            if size_omitted:
                                os_size = 8
                            else:
                                try:
                                    os_size = int(float(raw_size_str))
                                except ValueError:
                                    os_size = -1
                            os_num = (os_el.attrib.get("number") or "1").strip() or "1"
                            schema_flags[f"os_type:{os_type or 'missing'}"] += 1
                            schema_flags[f"os_size:{os_size}"] += 1
                            schema_flags[f"os_num:{os_num}"] += 1
                            events.append(
                                RawOctaveEvent(
                                    part_idx=p_idx,
                                    raw_staff=raw_st,
                                    canon_staff=_canon_staff(p_idx, raw_st),
                                    raw_voice=raw_vo,
                                    eff_q=float(eff_q_frac),
                                    eff_q_frac=eff_q_frac,
                                    visual_q=float(visual_q_frac),
                                    visual_q_frac=visual_q_frac,
                                    measure_idx=m_idx,
                                    measure_num=m_num,
                                    os_type=os_type,
                                    os_size=os_size,
                                    size_omitted=size_omitted,
                                    os_number=os_num,
                                    doc_idx=doc_idx,
                                    has_offset=has_offset,
                                    offset_sound=off_sound,
                                    offset_q=float(off_q_frac),
                                    dir_missing_staff=dir_missing_staff,
                                )
                            )

                elif lt == "note":
                    is_grace = False
                    is_chord = False
                    is_rest = False
                    is_cue = False
                    is_unpitched = False
                    has_tie_start = False
                    has_tie_stop = False
                    dur_raw: Optional[Fraction] = None
                    step: Optional[str] = None
                    alter = 0
                    octave: Optional[int] = None
                    raw_st = 1
                    voice = 1
                    xml_id = el.attrib.get("id") or el.attrib.get("ID")
                    for nch in el:
                        ntag = _local_tag(nch.tag)
                        if ntag == "grace":
                            is_grace = True
                        elif ntag == "chord":
                            is_chord = True
                        elif ntag == "rest":
                            is_rest = True
                        elif ntag == "cue":
                            is_cue = True
                        elif ntag == "unpitched":
                            is_unpitched = True
                        elif ntag == "tie":
                            tt = (nch.attrib.get("type") or "").strip().lower()
                            if tt == "start":
                                has_tie_start = True
                            elif tt == "stop":
                                has_tie_stop = True
                        elif ntag == "notations":
                            for no_ch in nch:
                                if _local_tag(no_ch.tag) == "tied":
                                    tt = (no_ch.attrib.get("type") or "").strip().lower()
                                    if tt == "start":
                                        has_tie_start = True
                                    elif tt == "stop":
                                        has_tie_stop = True
                        elif ntag == "duration":
                            dur_raw = _parse_fraction(nch.text)
                        elif ntag == "staff" and nch.text:
                            raw_st = max(1, _parse_int(nch.text, 1))
                        elif ntag == "voice" and nch.text:
                            voice = max(1, _parse_int(nch.text, 1))
                        elif ntag == "pitch":
                            for pch in nch:
                                ptag = _local_tag(pch.tag)
                                if ptag == "step" and pch.text:
                                    step = pch.text.strip().upper()
                                elif ptag == "alter" and pch.text:
                                    try:
                                        alter = int(round(float(pch.text.strip())))
                                    except ValueError:
                                        alter = 0
                                elif ptag == "octave" and pch.text:
                                    try:
                                        octave = int(pch.text.strip())
                                    except ValueError:
                                        octave = None
                    dur_q = (dur_raw / divisions) if (not is_grace and dur_raw is not None and dur_raw > 0) else Fraction(0)
                    if is_chord:
                        onset_q_frac = prev_onset_q
                    elif is_grace:
                        onset_q_frac = measure_start_q + cursor_q
                        prev_onset_q = onset_q_frac
                    else:
                        onset_q_frac = measure_start_q + cursor_q
                        prev_onset_q = onset_q_frac
                        cursor_q += dur_q
                        if cursor_q > max_cursor_q:
                            max_cursor_q = cursor_q

                    if el.attrib.get("print-object") == "no" and xml_id:
                        hidden_note_ids.add(xml_id)
                    if is_rest or is_unpitched or el.attrib.get("print-object") == "no":
                        continue
                    if step is None or octave is None or step not in _STEP_TO_SEMITONE:
                        continue
                    pitch = _STEP_TO_SEMITONE[step] + alter + (octave + 1) * 12
                    notes.append(
                        RawNoteRec(
                            part_idx=p_idx,
                            raw_staff=raw_st,
                            canon_staff=_canon_staff(p_idx, raw_st),
                            voice=voice,
                            onset_q=float(onset_q_frac),
                            onset_q_frac=onset_q_frac,
                            dur_q=float(dur_q),
                            pitch=pitch,
                            step=step,
                            alter=alter,
                            octave=octave,
                            is_grace=is_grace,
                            is_cue=is_cue,
                            measure_idx=m_idx,
                            doc_idx=doc_idx,
                            clef_oct_change=cur_clef_oct.get(raw_st, 0),
                            transpose_chrom=cur_tr_chrom,
                            transpose_oct=cur_tr_oct,
                            beat_in_measure_q=float(onset_q_frac - measure_start_q),
                            measure_start_q_raw=float(measure_start_q),
                            has_tie_start=has_tie_start,
                            has_tie_stop=has_tie_stop,
                            xml_id=xml_id,
                        )
                    )

            nominal_len_q = Fraction(ts_num * 4, ts_den)
            if p_idx == 0:
                is_pickup_or_tail = (
                    m_idx == 0
                    or m_idx == len(measures) - 1
                    or m_el.attrib.get("implicit") == "yes"
                    or m_num == "0"
                )
                if Fraction(0) < max_cursor_q < nominal_len_q and is_pickup_or_tail:
                    bar_len_q = max_cursor_q
                else:
                    bar_len_q = max(nominal_len_q, max_cursor_q) if max_cursor_q > nominal_len_q else nominal_len_q
                part_measure_lens.append(bar_len_q)
                measure_start_q += bar_len_q
            else:
                bar_len_q = part_measure_lens[m_idx] if m_idx < len(part_measure_lens) else nominal_len_q
                if max_cursor_q > bar_len_q:
                    part_len_mismatch_measures.add((p_idx, m_idx))
                    schema_flags["part_measure_len_mismatch"] += 1
                measure_start_q += bar_len_q

    events_by_ps: Dict[Tuple[int, int], List[RawOctaveEvent]] = defaultdict(list)
    for ev in events:
        events_by_ps[(ev.part_idx, ev.raw_staff)].append(ev)

    spans: List[ParsedOttavaSpan] = []
    orphan_stops = 0
    orphan_continues = 0
    malformed_events = 0

    for (p_idx, raw_st), ev_list in sorted(events_by_ps.items()):
        by_q: Dict[Fraction, List[RawOctaveEvent]] = defaultdict(list)
        for ev in ev_list:
            by_q[ev.eff_q_frac].append(ev)

        open_by_num: Dict[str, Dict[str, Any]] = {}
        for q_tick in sorted(by_q.keys()):
            tick_evs = sorted(by_q[q_tick], key=lambda e: e.doc_idx)
            earlier_stops: List[RawOctaveEvent] = []
            rest_evs: List[RawOctaveEvent] = []
            for ev in tick_evs:
                if (
                    ev.os_type == "stop"
                    and ev.os_number in open_by_num
                    and open_by_num[ev.os_number]["start"].eff_q_frac < q_tick
                ):
                    earlier_stops.append(ev)
                else:
                    rest_evs.append(ev)
            ordered_tick_evs = earlier_stops + rest_evs
            open_before_tick = set(open_by_num.keys())

            def _ev_flags(ev_obj: RawOctaveEvent) -> Tuple[List[str], float, bool]:
                rs: List[str] = []
                if ev_obj.raw_voice is not None:
                    rs.append("voice_scoped")
                if ev_obj.dir_missing_staff and total_staves == 2 and not two_part_single_staff:
                    rs.append("dir_missing_staff_ambig")
                is_sno = ev_obj.has_offset and ev_obj.offset_sound != "yes"
                abs_off = abs(ev_obj.offset_q) if is_sno else 0.0
                if is_sno and abs_off >= 0.5:
                    rs.append("large_visual_offset")
                return rs, abs_off, is_sno

            for ev in ordered_tick_evs:
                ev_rs, ev_abs_off, ev_is_sno = _ev_flags(ev)
                if ev.os_type in ("down", "up"):
                    if ev.os_number in open_by_num:
                        prev = open_by_num.pop(ev.os_number)
                        st_ev = prev["start"]
                        reasons = list(prev["reasons"]) + ev_rs + ["duplicate_number_open"]
                        spans.append(
                            ParsedOttavaSpan(
                                part_idx=p_idx,
                                raw_staff=raw_st,
                                canon_staff=st_ev.canon_staff,
                                os_number=ev.os_number,
                                shift_type=st_ev.os_type,
                                size=st_ev.os_size,
                                start_q=st_ev.eff_q,
                                end_q=ev.eff_q,
                                start_visual_q=st_ev.visual_q,
                                end_visual_q=ev.visual_q,
                                start_measure_idx=st_ev.measure_idx,
                                end_measure_idx=ev.measure_idx,
                                start_measure_num=st_ev.measure_num,
                                end_measure_num=ev.measure_num,
                                start_doc_idx=st_ev.doc_idx,
                                end_doc_idx=ev.doc_idx,
                                n_continues=prev["continues"],
                                n_notes_inside=0,
                                n_graces_inside=0,
                                n_cues_inside=0,
                                cross_measure=(st_ev.measure_idx != ev.measure_idx),
                                any_sound_no_offset=(prev["any_sno"] or ev_is_sno),
                                max_abs_offset_q=max(prev["max_off"], ev_abs_off),
                                ambiguous_reasons=reasons,
                            )
                        )
                        open_by_num[ev.os_number] = {
                            "start": ev,
                            "continues": 0,
                            "reasons": list(ev_rs) + ["duplicate_number_open"],
                            "any_sno": ev_is_sno,
                            "max_off": ev_abs_off,
                        }
                    else:
                        open_by_num[ev.os_number] = {
                            "start": ev,
                            "continues": 0,
                            "reasons": list(ev_rs),
                            "any_sno": ev_is_sno,
                            "max_off": ev_abs_off,
                        }
                elif ev.os_type == "continue":
                    if ev.os_number not in open_by_num:
                        orphan_continues += 1
                    else:
                        open_by_num[ev.os_number]["continues"] += 1
                        open_by_num[ev.os_number]["reasons"].extend(ev_rs)
                        open_by_num[ev.os_number]["any_sno"] = open_by_num[ev.os_number]["any_sno"] or ev_is_sno
                        open_by_num[ev.os_number]["max_off"] = max(open_by_num[ev.os_number]["max_off"], ev_abs_off)
                        if (not ev.size_omitted) and ev.os_size != open_by_num[ev.os_number]["start"].os_size:
                            open_by_num[ev.os_number]["reasons"].append("size_mismatch")
                elif ev.os_type == "stop":
                    if ev.os_number not in open_by_num:
                        orphan_stops += 1
                    else:
                        prev = open_by_num.pop(ev.os_number)
                        st_ev = prev["start"]
                        reasons = list(prev["reasons"]) + ev_rs
                        if (not ev.size_omitted) and ev.os_size != st_ev.os_size:
                            reasons.append("size_mismatch")
                        if ev.eff_q_frac <= st_ev.eff_q_frac:
                            reasons.append("zero_or_neg_dur")
                            if st_ev.os_number not in open_before_tick and ev.doc_idx < st_ev.doc_idx:
                                reasons.append("same_tick_order_ambig")
                        spans.append(
                            ParsedOttavaSpan(
                                part_idx=p_idx,
                                raw_staff=raw_st,
                                canon_staff=st_ev.canon_staff,
                                os_number=ev.os_number,
                                shift_type=st_ev.os_type,
                                size=st_ev.os_size,
                                start_q=st_ev.eff_q,
                                end_q=ev.eff_q,
                                start_visual_q=st_ev.visual_q,
                                end_visual_q=ev.visual_q,
                                start_measure_idx=st_ev.measure_idx,
                                end_measure_idx=ev.measure_idx,
                                start_measure_num=st_ev.measure_num,
                                end_measure_num=ev.measure_num,
                                start_doc_idx=st_ev.doc_idx,
                                end_doc_idx=ev.doc_idx,
                                n_continues=prev["continues"],
                                n_notes_inside=0,
                                n_graces_inside=0,
                                n_cues_inside=0,
                                cross_measure=(st_ev.measure_idx != ev.measure_idx),
                                any_sound_no_offset=(prev["any_sno"] or ev_is_sno),
                                max_abs_offset_q=max(prev["max_off"], ev_abs_off),
                                ambiguous_reasons=reasons,
                            )
                        )
                else:
                    malformed_events += 1

        end_q_part = float(sum(part_measure_lens)) if part_measure_lens else 0.0
        for num, prev in sorted(open_by_num.items()):
            st_ev = prev["start"]
            reasons = list(prev["reasons"])
            reasons.append("unclosed")
            spans.append(
                ParsedOttavaSpan(
                    part_idx=p_idx,
                    raw_staff=raw_st,
                    canon_staff=st_ev.canon_staff,
                    os_number=num,
                    shift_type=st_ev.os_type,
                    size=st_ev.os_size,
                    start_q=st_ev.eff_q,
                    end_q=max(st_ev.eff_q, end_q_part),
                    start_visual_q=st_ev.visual_q,
                    end_visual_q=max(st_ev.visual_q, end_q_part),
                    start_measure_idx=st_ev.measure_idx,
                    end_measure_idx=max(0, len(part_measure_lens) - 1),
                    start_measure_num=st_ev.measure_num,
                    end_measure_num=str(len(part_measure_lens)),
                    start_doc_idx=st_ev.doc_idx,
                    end_doc_idx=doc_idx + 1,
                    n_continues=prev["continues"],
                    n_notes_inside=0,
                    n_graces_inside=0,
                    n_cues_inside=0,
                    cross_measure=True,
                    any_sound_no_offset=prev["any_sno"],
                    max_abs_offset_q=prev["max_off"],
                    ambiguous_reasons=reasons,
                )
            )

    spans_by_ps: Dict[Tuple[int, int], List[ParsedOttavaSpan]] = defaultdict(list)
    for sp in spans:
        if sp.size != 8:
            sp.ambiguous_reasons.append(f"unsupported_size_{sp.size}")
        if not is_two_staff_piano or sp.canon_staff not in (1, 2):
            sp.ambiguous_reasons.append("non_grand_staff")
        if non_piano_parts:
            sp.ambiguous_reasons.append("non_piano_instrument")
        if sp.shift_type not in ("down", "up"):
            sp.ambiguous_reasons.append("malformed_type")
        for m_i in range(sp.start_measure_idx, sp.end_measure_idx + 1):
            if (sp.part_idx, m_i) in neg_backup_measures:
                sp.ambiguous_reasons.append("negative_backup_clamp")
            if (sp.part_idx, m_i) in part_len_mismatch_measures:
                sp.ambiguous_reasons.append("part_measure_len_mismatch")
        spans_by_ps[(sp.part_idx, sp.raw_staff)].append(sp)

    for s_list in spans_by_ps.values():
        s_list.sort(key=lambda s: (s.start_q, s.end_q, s.start_doc_idx))
        for i in range(len(s_list)):
            for j in range(i + 1, len(s_list)):
                if s_list[j].start_q < s_list[i].end_q - 1e-6:
                    if "overlapping_same_staff" not in s_list[i].ambiguous_reasons:
                        s_list[i].ambiguous_reasons.append("overlapping_same_staff")
                    if "overlapping_same_staff" not in s_list[j].ambiguous_reasons:
                        s_list[j].ambiguous_reasons.append("overlapping_same_staff")
                else:
                    break

    notes_by_ps: Dict[Tuple[int, int], List[RawNoteRec]] = defaultdict(list)
    for n in notes:
        notes_by_ps[(n.part_idx, n.raw_staff)].append(n)

    for sp in spans:
        p_notes = notes_by_ps.get((sp.part_idx, sp.raw_staff), ())
        n_reg = 0
        n_gr = 0
        n_cue = 0
        has_tr = False
        has_co = False
        cursor_covered_ids: Set[int] = set()
        visual_covered_ids: Set[int] = set()
        for n in p_notes:
            in_span = False
            if n.is_grace:
                if sp.start_q + 1e-6 < n.onset_q < sp.end_q - 1e-6:
                    in_span = True
            else:
                if sp.start_q - 1e-6 <= n.onset_q < sp.end_q - 1e-6:
                    in_span = True
            if sp.any_sound_no_offset and not n.is_cue:
                if sp.start_visual_q - 1e-6 <= n.onset_q < sp.end_visual_q - 1e-6:
                    visual_covered_ids.add(n.doc_idx)
            if in_span:
                if n.is_cue:
                    n_cue += 1
                    continue
                cursor_covered_ids.add(n.doc_idx)
                if n.is_grace:
                    n_gr += 1
                else:
                    n_reg += 1
                if n.transpose_chrom != 0 or n.transpose_oct != 0:
                    has_tr = True
                if n.clef_oct_change != 0:
                    has_co = True
        sp.n_notes_inside = n_reg
        sp.n_graces_inside = n_gr
        sp.n_cues_inside = n_cue
        if sp.any_sound_no_offset:
            sym_diff = len(cursor_covered_ids ^ visual_covered_ids)
            sp.visual_diff_notes = sym_diff
            if sym_diff > 0:
                sp.ambiguous_reasons.append("visual_offset_note_diff")
        if has_tr:
            sp.ambiguous_reasons.append("nonzero_transpose")
        if has_co:
            sp.ambiguous_reasons.append("nonzero_clef_octave_change")
        if n_reg == 0 and n_gr == 0 and "zero_or_neg_dur" not in sp.ambiguous_reasons:
            sp.ambiguous_reasons.append("empty_span")
        seen_r: Set[str] = set()
        sp.ambiguous_reasons = [r for r in sp.ambiguous_reasons if not (r in seen_r or seen_r.add(r))]

    spans.sort(key=lambda s: (s.part_idx, s.raw_staff, s.start_q, s.end_q))
    return {
        "ok": True,
        "n_parts": n_parts,
        "total_staves": total_staves,
        "is_two_staff_piano": is_two_staff_piano,
        "is_single_staff_piano": is_single_staff_piano,
        "two_part_single_staff": two_part_single_staff,
        "max_staff": max(part_max_staves) if part_max_staves else 1,
        "non_piano_parts": non_piano_parts,
        "transposes": transposes,
        "clef_oct_changes": clef_oct_changes,
        "neg_backup_measures": sorted(neg_backup_measures),
        "part_len_mismatch_measures": sorted(part_len_mismatch_measures),
        "schema_flags": dict(schema_flags),
        "orphan_stops": orphan_stops,
        "orphan_continues": orphan_continues,
        "malformed_events": malformed_events,
        "spans": spans,
        "notes": notes,
        "hidden_note_ids": hidden_note_ids,
    }


def _pdmx_bar_starts(xml_bytes: bytes) -> List[float]:
    """Compute nominal bar start quarter positions matching `pdmx_filter.parse_musicxml_bytes`."""
    root = ET.fromstring(xml_bytes)
    parts = [ch for ch in root if _local_tag(ch.tag) == "part"]
    if not parts:
        return []
    p0_meas = [ch for ch in parts[0] if _local_tag(ch.tag) == "measure"]
    divs = Fraction(1)
    ts_n, ts_d = 4, 4
    ms = Fraction(0)
    starts: List[float] = []
    for mi, mel in enumerate(p0_meas):
        starts.append(float(ms))
        cur, mx = Fraction(0), Fraction(0)
        for el in mel:
            lt = _local_tag(el.tag)
            if lt == "attributes":
                dv = _parse_fraction(_child_text(el, "divisions"))
                if dv and dv > 0:
                    divs = dv
                tm = next((c for c in el if _local_tag(c.tag) == "time"), None)
                if tm is not None:
                    bv = [
                        sum(int(x) for x in c.text.split("+") if x.strip())
                        for c in tm
                        if _local_tag(c.tag) == "beats" and c.text
                    ]
                    bt = next(
                        (_parse_int(c.text, 0) for c in tm if _local_tag(c.tag) == "beat-type" and c.text),
                        0,
                    )
                    if bv and bt in _VALID_TS_DENOMS and sum(bv) > 0:
                        ts_n, ts_d = sum(bv), bt
            elif lt == "backup":
                dv = _parse_fraction(_child_text(el, "duration"))
                if dv and dv > 0:
                    cur = max(Fraction(0), cur - dv / divs)
            elif lt == "forward":
                dv = _parse_fraction(_child_text(el, "duration"))
                if dv and dv > 0:
                    cur += dv / divs
                    mx = max(mx, cur)
            elif lt == "note":
                is_gr = any(_local_tag(c.tag) == "grace" for c in el)
                is_ch = any(_local_tag(c.tag) == "chord" for c in el)
                dur = _parse_fraction(_child_text(el, "duration"))
                if not is_gr and not is_ch and dur and dur > 0:
                    cur += dur / divs
                    mx = max(mx, cur)
        nom = Fraction(ts_n * 4, ts_d)
        mnum = str(mel.attrib.get("number", str(mi + 1)))
        is_pt = mi == 0 or mi == len(p0_meas) - 1 or mel.attrib.get("implicit") == "yes" or mnum == "0"
        ms += mx if (Fraction(0) < mx < nom and is_pt) else nom
    return starts


def _merge_label_slot(
    table: Dict[Any, Tuple[int, bool]],
    key: Any,
    label: Tuple[int, bool],
) -> None:
    """Conservatively combine multiple note entries sharing a key: mask False on any conflict."""
    prev = table.get(key)
    if prev is None:
        table[key] = label
        return
    if prev != label:
        table[key] = (0, False)


def extract_ottava_note_labels(
    xml_path_or_bytes: Any,
    *,
    include_pdmx_keys: bool = True,
) -> Dict[str, Any]:
    """Extract note-level `(ottava_shift, ottava_mask)` labels and lookup tables from MusicXML."""
    if isinstance(xml_path_or_bytes, (bytes, bytearray)):
        xml_bytes = bytes(xml_path_or_bytes)
        err = None
    else:
        xml_bytes, err = extract_xml_bytes(Path(xml_path_or_bytes))
    if xml_bytes is None:
        return {"ok": False, "error": err or "read_failed"}

    parsed = parse_musicxml_ottava(xml_bytes)
    if not parsed.get("ok"):
        return {"ok": False, "error": parsed.get("error", "parse_failed")}

    notes: List[RawNoteRec] = parsed["notes"]
    spans: List[ParsedOttavaSpan] = parsed["spans"]
    is_two_staff_piano = bool(parsed["is_two_staff_piano"])
    has_file_orphans = (int(parsed["orphan_stops"]) > 0 or int(parsed["orphan_continues"]) > 0)

    spans_by_ps: Dict[Tuple[int, int], List[ParsedOttavaSpan]] = defaultdict(list)
    for sp in spans:
        spans_by_ps[(sp.part_idx, sp.raw_staff)].append(sp)

    note_labels_by_doc: Dict[int, Tuple[int, bool]] = {}
    note_labels_list: List[Tuple[int, bool]] = []
    by_xml_id: Dict[str, Tuple[int, bool]] = {}
    by_bar_coord: Dict[Tuple[int, float, int, int], Tuple[int, bool]] = {}

    pdmx_bar_st: List[float] = _pdmx_bar_starts(xml_bytes) if include_pdmx_keys else []
    by_pdmx_key: Dict[Tuple[float, int, int], Tuple[int, bool]] = {}

    n_clean_8va = 0
    n_clean_8vb = 0
    n_clean_loco = 0
    n_masked = 0

    for n in notes:
        if n.is_cue:
            lbl = (0, False)
        elif (
            (not is_two_staff_piano)
            or n.canon_staff not in (1, 2)
            or n.clef_oct_change != 0
            or n.transpose_chrom != 0
            or n.transpose_oct != 0
        ):
            lbl = (0, False)
        else:
            covering: List[ParsedOttavaSpan] = []
            for sp in spans_by_ps.get((n.part_idx, n.raw_staff), ()):
                in_sp = (
                    (sp.start_q + 1e-6 < n.onset_q < sp.end_q - 1e-6)
                    if n.is_grace
                    else (sp.start_q - 1e-6 <= n.onset_q < sp.end_q - 1e-6)
                )
                in_vis = False
                if (not sp.is_clean_supported) and sp.any_sound_no_offset:
                    in_vis = (
                        (sp.start_visual_q + 1e-6 < n.onset_q < sp.end_visual_q - 1e-6)
                        if n.is_grace
                        else (sp.start_visual_q - 1e-6 <= n.onset_q < sp.end_visual_q - 1e-6)
                    )
                if in_sp or in_vis:
                    covering.append(sp)

            if any(not sp.is_clean_supported for sp in covering) or len(covering) > 1:
                lbl = (0, False)
            elif len(covering) == 1:
                sh = covering[0].ottava_shift
                lbl = (int(sh), True) if sh in (-1, 1) else (0, False)
            elif has_file_orphans:
                lbl = (0, False)
            else:
                lbl = (0, True)

        note_labels_by_doc[n.doc_idx] = lbl
        note_labels_list.append(lbl)
        if not lbl[1]:
            n_masked += 1
        elif lbl[0] == 1:
            n_clean_8va += 1
        elif lbl[0] == -1:
            n_clean_8vb += 1
        else:
            n_clean_loco += 1

        if n.xml_id:
            _merge_label_slot(by_xml_id, n.xml_id, lbl)

        bcoord = (int(n.measure_idx), round(float(n.beat_in_measure_q), 4), int(n.canon_staff), int(n.pitch))
        _merge_label_slot(by_bar_coord, bcoord, lbl)

        if include_pdmx_keys and not n.is_grace and 0 <= n.measure_idx < len(pdmx_bar_st):
            pdmx_oq = round(float(n.onset_q - n.measure_start_q_raw + pdmx_bar_st[n.measure_idx]), 3)
            _merge_label_slot(by_pdmx_key, (pdmx_oq, int(n.canon_staff), int(n.pitch)), lbl)

    for hid in parsed.get("hidden_note_ids", ()):
        by_xml_id[str(hid)] = (0, False)

    has_hidden_notes = bool(parsed.get("hidden_note_ids"))
    all_clean_loco = (
        len(notes) > 0
        and not has_hidden_notes
        and n_masked == 0
        and n_clean_8va == 0
        and n_clean_8vb == 0
        and len(spans) == 0
    )
    all_masked = len(notes) > 0 and n_masked == len(notes)
    uniform_label: Optional[Tuple[int, bool]] = None
    if all_clean_loco:
        uniform_label = (0, True)
    elif all_masked:
        uniform_label = (0, False)

    return {
        "ok": True,
        "parsed": parsed,
        "note_labels_by_doc": note_labels_by_doc,
        "note_labels_list": note_labels_list,
        "by_xml_id": by_xml_id,
        "by_bar_coord": by_bar_coord,
        "by_pdmx_key": by_pdmx_key,
        "uniform_label": uniform_label,
        "counts": {
            "n_notes": len(notes),
            "n_clean_8va": n_clean_8va,
            "n_clean_8vb": n_clean_8vb,
            "n_clean_loco": n_clean_loco,
            "n_masked": n_masked,
            "clean_8va_spans": sum(1 for sp in spans if sp.is_clean_supported and sp.ottava_shift == 1),
            "clean_8vb_spans": sum(1 for sp in spans if sp.is_clean_supported and sp.ottava_shift == -1),
        },
    }


def extract_partitura_id_ottava_map(
    xml_path: Path,
    ottava_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Tuple[int, bool]]:
    """Map Partitura note IDs (e.g. `p0n0`, `n1`) -> `(ottava_shift, ottava_mask)` for XMLs without `<note id>`.

    Uses `(measure_idx, raw_staff, pitch)` FIFO matching against `orig_pt.parts[p_idx].notes` and
    propagates labels conservatively across tied chains (`tie_next`).
    """
    info = ottava_info if ottava_info is not None else extract_ottava_note_labels(xml_path, include_pdmx_keys=False)
    if not info.get("ok"):
        return {}
    by_xml = info.get("by_xml_id", {})
    if by_xml:
        return dict(by_xml)

    import partitura as pt

    parsed = info["parsed"]
    notes: List[RawNoteRec] = parsed["notes"]
    lbl_by_doc: Dict[int, Tuple[int, bool]] = info["note_labels_by_doc"]

    # Group RawNoteRec queues by (part_idx, measure_idx, raw_staff, pitch)
    queues: Dict[Tuple[int, int, int, int], Deque[Tuple[int, bool]]] = defaultdict(deque)
    # Fallback queue ignoring raw_staff if Partitura normalizes missing <staff> differently
    queues_nostaff: Dict[Tuple[int, int, int], Deque[Tuple[int, bool]]] = defaultdict(deque)
    for n in notes:
        lbl = lbl_by_doc.get(n.doc_idx, (0, False))
        queues[(n.part_idx, n.measure_idx, n.raw_staff, n.pitch)].append(lbl)
        queues_nostaff[(n.part_idx, n.measure_idx, n.pitch)].append(lbl)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score_pt = pt.load_score(str(xml_path))

    out: Dict[str, Tuple[int, bool]] = {}
    for p_idx, part in enumerate(score_pt.parts):
        measures = list(part.iter_all(pt.score.Measure))
        m_starts_t = [m.start.t for m in measures]
        pn_label: Dict[int, Tuple[int, bool]] = {}
        for pn in part.notes:
            m_idx = max(0, bisect_right(m_starts_t, pn.start.t) - 1) if m_starts_t else 0
            st = int(pn.staff or 1)
            key = (p_idx, m_idx, st, int(pn.midi_pitch))
            q = queues.get(key)
            if q:
                lbl = q.popleft()
            else:
                qn = queues_nostaff.get((p_idx, m_idx, int(pn.midi_pitch)))
                lbl = qn.popleft() if qn else (0, False)
            pn_label[id(pn)] = lbl
            if pn.id:
                _merge_label_slot(out, str(pn.id), lbl)
        for pn in part.notes_tied:
            chain_lbls: List[Tuple[int, bool]] = []
            cur = pn
            while cur is not None:
                chain_lbls.append(pn_label.get(id(cur), (0, False)))
                cur = getattr(cur, "tie_next", None)
            if chain_lbls and all(c == chain_lbls[0] for c in chain_lbls):
                merged_lbl = chain_lbls[0]
            else:
                merged_lbl = (0, False)
            if pn.id:
                _merge_label_slot(out, str(pn.id), merged_lbl)
    return out


def lookup_ottava_for_score_id(
    id_map: Mapping[str, Tuple[int, bool]],
    score_id: str,
    *,
    uniform_label: Optional[Tuple[int, bool]] = None,
) -> Tuple[int, bool]:
    """Resolve an ASAP/external `ScoreNoteRef.score_id` (including tied/unfolded tokens) to `(shift, mask)`."""
    if uniform_label is not None and not id_map:
        return int(uniform_label[0]), bool(uniform_label[1])
    tok = str(score_id)
    if tok.startswith("s") and "_" in tok:
        # Check external merged `s0_p0n0` variant both raw and stripped
        if tok in id_map:
            return id_map[tok]
        tok = tok.split("_", 1)[1]
    parts = [p.strip() for p in tok.split(",") if p.strip()]
    matched: List[Tuple[int, bool]] = []
    for p in parts:
        base0 = p.split("-")[0]
        if p in id_map:
            matched.append(id_map[p])
        elif base0 in id_map:
            matched.append(id_map[base0])
    if matched:
        if all(m == matched[0] for m in matched):
            return int(matched[0][0]), bool(matched[0][1])
        return (0, False)
    if uniform_label is not None:
        return int(uniform_label[0]), bool(uniform_label[1])
    return (0, False)


def attach_ottava_to_asap_score_notes(
    score_notes: Dict[str, ScoreNoteRef],
    xml_path: Path,
) -> Dict[str, ScoreNoteRef]:
    """Attach XML-verified `(ottava_shift, ottava_mask)` labels onto ASAP `ScoreNoteRef` objects."""
    if not score_notes:
        return score_notes
    info = extract_ottava_note_labels(xml_path, include_pdmx_keys=False)
    if not info.get("ok"):
        return score_notes
    by_xml: Dict[str, Tuple[int, bool]] = info["by_xml_id"]
    unif: Optional[Tuple[int, bool]] = info.get("uniform_label")
    updated: Dict[str, ScoreNoteRef] = {}
    for sid, sn in score_notes.items():
        sh, mk = lookup_ottava_for_score_id(by_xml, sid, uniform_label=unif)
        updated[sid] = ScoreNoteRef(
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
    return updated


def attach_ottava_to_pdmx_notes(
    pdmx_notes: Sequence[ScoreNote],
    entry: Mapping[str, Any],
) -> List[ScoreNote]:
    """Attach sidecar or parsed XML ottava `(ottava_shift, ottava_mask)` onto PDMX `ScoreNote` objects."""
    unif = entry.get("uniform_label")
    pdmx_map: Optional[Dict[Tuple[float, int, int], Tuple[int, bool]]] = entry.get("by_pdmx_key")
    if unif is not None and (pdmx_map is None or len(pdmx_map) == 0):
        sh_u, mk_u = int(unif[0]), bool(unif[1])
        return [
            ScoreNote(n.onset_q, n.dur_q, n.pitch, n.staff, n.voice, sh_u, mk_u)
            for n in pdmx_notes
        ]
    if pdmx_map is None:
        pdmx_map = {}
    out: List[ScoreNote] = []
    for n in pdmx_notes:
        key = (round(float(n.onset_q), 3), int(n.staff), int(n.pitch))
        sh, mk = pdmx_map.get(key, (0, False))
        out.append(ScoreNote(n.onset_q, n.dur_q, n.pitch, n.staff, n.voice, int(sh), bool(mk)))
    return out


# ---------------------------------------------------------------------------
# Sidecar Label Cache Builder / Loader & 20-Work Non-ASAP 8vb Dev Reservation
# ---------------------------------------------------------------------------


def _serialize_ottava_entry(
    *,
    corpus: str,
    key: str,
    rel_path: str,
    xml_path: Path,
    canonical_wid: str,
    eq_key: str,
    include_pdmx: bool = False,
    include_partitura_ids: bool = False,
) -> Optional[Dict[str, Any]]:
    xml_bytes, err = extract_xml_bytes(Path(xml_path))
    if xml_bytes is None or err is not None:
        return None
    has_os = b"octave-shift" in xml_bytes
    info = extract_ottava_note_labels(xml_bytes, include_pdmx_keys=(include_pdmx and has_os))
    if not info.get("ok"):
        return None
    parsed = info["parsed"]
    spans: List[ParsedOttavaSpan] = parsed["spans"]
    unif = info["uniform_label"]
    cnts = dict(info["counts"])

    rec: Dict[str, Any] = {
        "corpus": corpus,
        "key": key,
        "rel_path": rel_path,
        "file_sha256": compute_file_sha256(Path(xml_path)),
        "xml_sha256": hashlib.sha256(xml_bytes).hexdigest(),
        "canonical_work_id": canonical_wid,
        "work_equiv_key": eq_key,
        "is_two_staff_piano": bool(parsed["is_two_staff_piano"]),
        "orphan_stops": int(parsed["orphan_stops"]),
        "orphan_continues": int(parsed["orphan_continues"]),
        "counts": cnts,
        "uniform_label": [int(unif[0]), bool(unif[1])] if unif is not None else None,
        "spans_clean": [
            {
                "canon_staff": int(sp.canon_staff),
                "ottava_shift": int(sp.ottava_shift),
                "start_q": round(float(sp.start_q), 5),
                "end_q": round(float(sp.end_q), 5),
                "n_notes": int(sp.n_notes_inside),
            }
            for sp in spans
            if sp.is_clean_supported
        ],
    }
    if unif is None:
        if include_pdmx:
            if not info["by_pdmx_key"] and include_pdmx:
                info = extract_ottava_note_labels(xml_bytes, include_pdmx_keys=True)
            rec["pdmx_keys"] = [
                [float(k[0]), int(k[1]), int(k[2]), int(v[0]), bool(v[1])]
                for k, v in info["by_pdmx_key"].items()
            ]
        elif include_partitura_ids:
            pt_map = extract_partitura_id_ottava_map(xml_path, info)
            rec["id_labels"] = [[str(k), int(v[0]), bool(v[1])] for k, v in pt_map.items()]
        else:
            rec["id_labels"] = [[str(k), int(v[0]), bool(v[1])] for k, v in info["by_xml_id"].items()]
    return rec


def _serialize_ottava_candidate_worker(c: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    rec = _serialize_ottava_entry(
        corpus=str(c["corpus"]),
        key=str(c["key"]),
        rel_path=str(c["rel_path"]),
        xml_path=Path(c["xml_path"]),
        canonical_wid=str(c["canonical_wid"]),
        eq_key=str(c["work_equiv_key"]),
        include_pdmx=bool(c["include_pdmx"]),
        include_partitura_ids=bool(c["include_partitura_ids"]),
    )
    return c, rec


def _scan_8vb_candidate_worker(c: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    xml_bytes, err = extract_xml_bytes(Path(c["xml_path"]))
    if xml_bytes is None or err is not None or b"octave-shift" not in xml_bytes:
        return None
    res = extract_ottava_note_labels(xml_bytes, include_pdmx_keys=False)
    if not res.get("ok"):
        return None
    parsed = res["parsed"]
    spans: List[ParsedOttavaSpan] = parsed["spans"]
    clean_8vb = int(res["counts"]["clean_8vb_spans"])
    if clean_8vb <= 0:
        return None
    n_orp = int(parsed["orphan_stops"]) + int(parsed["orphan_continues"])
    return {
        "corpus": str(c["corpus"]),
        "split": str(c["split"]),
        "key": str(c["key"]),
        "rel_path": str(c["rel_path"]),
        "wid": str(c["canonical_wid"]),
        "work_equiv_key": str(c["work_equiv_key"]),
        "orphan_count": n_orp,
        "n_clean_spans": sum(1 for sp in spans if sp.is_clean_supported),
        "clean_8va": int(res["counts"]["clean_8va_spans"]),
        "clean_8vb": clean_8vb,
        "clean_8vb_notes": int(res["counts"]["n_clean_8vb"]),
        "clean_8va_notes": int(res["counts"]["n_clean_8va"]),
    }


def _collect_corpus_xml_candidates(
    *,
    manifest_path: Path,
    asap_dir: Optional[Path] = None,
    external_dir: Optional[Path] = None,
    pdmx_dir: Optional[Path] = None,
    pdmx_clean_dir: Optional[Path] = None,
    exclude_asap_splits: Set[str] = frozenset({"heldout_eval", "excluded_overlap"}),  # type: ignore[assignment]
) -> Tuple[List[Dict[str, Any]], AntiLeakageGate]:
    """Collect strict anti-leakage XML score candidates across ASAP, external_aligned, and pdmx_clean."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    protected_wids: Set[str] = set()
    protected_eq: Set[str] = set()
    protected_meta_works: Dict[str, Dict[str, object]] = {}
    for r in manifest.get("rows", []):
        if str(r.get("split", "")) in exclude_asap_splits:
            comp_s = str(r.get("composer", ""))
            tit_s = str(r.get("title", ""))
            wid = str(r.get("canonical_work_id") or canonical_work_id(comp_s, tit_s))
            protected_wids.add(wid)
            protected_eq.add(work_equiv_key(wid))
            protected_meta_works.setdefault(
                wid,
                {"canonical_work_id": wid, "composer": comp_s, "title": tit_s, "xml_rels": set()},
            )
    # Build Layer-1 metadata gate strictly from manifest text without touching any heldout MusicXML files!
    gate = AntiLeakageGate(list(protected_meta_works.values()), {})

    candidates: List[Dict[str, Any]] = []

    # 1. ASAP non-heldout/non-excluded XMLs (1 per unique source_score_id)
    if asap_dir is not None and asap_dir.is_dir():
        seen_asap: Set[str] = set()
        for r in manifest.get("rows", []):
            split = str(r.get("split", ""))
            if split in exclude_asap_splits:
                continue
            sid = str(r.get("source_score_id", ""))
            if not sid or sid in seen_asap:
                continue
            xp = asap_dir / sid
            if not xp.is_file():
                continue
            seen_asap.add(sid)
            wid = canonical_work_id(str(r.get("composer", "")), str(r.get("title", "")))
            eq_k = work_equiv_key(wid)
            if wid in protected_wids or eq_k in protected_eq:
                continue
            candidates.append(
                {
                    "corpus": "asap",
                    "split": split,
                    "key": f"asap::{sid}",
                    "rel_path": sid,
                    "xml_path": xp,
                    "canonical_wid": wid,
                    "work_equiv_key": eq_k,
                    "include_pdmx": False,
                    "include_partitura_ids": False,
                }
            )

    # 2. External_aligned canonical XMLs (excluding anything matching protected ASAP heldout/excluded)
    if external_dir is not None and external_dir.is_dir():
        from scorer.m2.external_corpus import (
            _collect_atepp_tasks,
            _collect_periscope_tasks,
            _collect_vienna_tasks,
        )

        ext_raw_tasks: List[Dict[str, Any]] = []
        ext_raw_tasks.extend(_collect_vienna_tasks(external_dir / "vienna4x22", max_perfs_per_work=999))
        if (external_dir / "atepp_v1.2").is_dir():
            at_tasks, _ = _collect_atepp_tasks(external_dir / "atepp_v1.2", max_perfs_per_work=999)
            ext_raw_tasks.extend(at_tasks)
        per_root = external_dir / "periscope_v1.1" / "PERiScoPe-1.1"
        if not per_root.is_dir():
            per_root = external_dir / "periscope_v1.1"
        if per_root.is_dir():
            ext_raw_tasks.extend(_collect_periscope_tasks(per_root, max_perfs_per_work=999))

        seen_ext_keys: Set[Tuple[str, str]] = set()
        for t in ext_raw_tasks:
            kind = str(t["kind"])
            norm_kind = "vienna4x22" if kind == "vienna" else kind
            xp = Path(t["xml_path"])
            if not xp.is_file():
                continue
            wid = canonical_work_id(str(t.get("composer", "")), str(t.get("title", "")))
            eq_k = work_equiv_key(wid)
            if wid in protected_wids or eq_k in protected_eq or gate.check_metadata(str(t.get("composer", "")), str(t.get("title", ""))) is not None:
                continue
            ck = (norm_kind, wid)
            if ck in seen_ext_keys:
                continue
            seen_ext_keys.add(ck)
            try:
                rel_p = str(xp.relative_to(external_dir))
            except ValueError:
                rel_p = str(xp)
            candidates.append(
                {
                    "corpus": f"ext_{norm_kind}",
                    "split": "external",
                    "key": f"{norm_kind}::{wid}",
                    "rel_path": rel_p,
                    "xml_path": xp,
                    "canonical_wid": wid,
                    "work_equiv_key": eq_k,
                    "include_pdmx": False,
                    "include_partitura_ids": (norm_kind in ("atepp", "periscope")),
                }
            )

    # 3. pdmx_clean manifest-verified scores (already passed AntiLeakageGate + Stage-B/C)
    if pdmx_clean_dir is not None and pdmx_clean_dir.is_dir() and pdmx_dir is not None and pdmx_dir.is_dir():
        seen_pdmx: Set[str] = set()
        for shard in resolve_pdmx_shards(pdmx_clean_dir, manifest_path=manifest_path):
            with gzip.open(shard, "rt", encoding="utf-8") as gz:
                for line in gz:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    sid = str(rec.get("score_id", ""))
                    if not sid or sid in seen_pdmx:
                        continue
                    seen_pdmx.add(sid)
                    xp = pdmx_dir / sid
                    if not xp.is_file():
                        continue
                    wid = str(rec.get("canonical_work_id") or canonical_work_id(str(rec.get("composer", "")), str(rec.get("title", ""))))
                    eq_k = work_equiv_key(wid)
                    if wid in protected_wids or eq_k in protected_eq:
                        continue
                    candidates.append(
                        {
                            "corpus": "pdmx_clean",
                            "split": "pdmx",
                            "key": f"pdmx::{sid}",
                            "rel_path": sid,
                            "xml_path": xp,
                            "canonical_wid": wid,
                            "work_equiv_key": eq_k,
                            "include_pdmx": True,
                            "include_partitura_ids": False,
                        }
                    )

    return candidates, gate


def build_ottava_sidecar_cache(
    output_path: Path,
    *,
    manifest_path: Path = DEFAULT_ASAP_MANIFEST,
    asap_dir: Optional[Path] = None,
    external_dir: Optional[Path] = None,
    pdmx_dir: Optional[Path] = None,
    pdmx_clean_dir: Optional[Path] = None,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Build manifest-bound multi-corpus ottava sidecar cache (strictly excluding heldout/excluded)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidates, _gate = _collect_corpus_xml_candidates(
        manifest_path=Path(manifest_path),
        asap_dir=Path(asap_dir) if asap_dir else None,
        external_dir=Path(external_dir) if external_dir else None,
        pdmx_dir=Path(pdmx_dir) if pdmx_dir else None,
        pdmx_clean_dir=Path(pdmx_clean_dir) if pdmx_clean_dir else None,
    )

    entries: Dict[str, Dict[str, Any]] = {}
    stats_by_corpus: Dict[str, Counter[str]] = defaultdict(Counter)
    if max_workers > 1 and len(candidates) >= 64:
        with ProcessPoolExecutor(max_workers=int(max_workers)) as pool:
            results = pool.map(_serialize_ottava_candidate_worker, candidates, chunksize=32)
            for c, rec in results:
                if rec is None:
                    stats_by_corpus[str(c["corpus"])]["parse_failed"] += 1
                    continue
                entries[str(c["key"])] = rec
                sc = stats_by_corpus[str(c["corpus"])]
                sc["files"] += 1
                cnts = rec["counts"]
                sc["notes"] += int(cnts["n_notes"])
                sc["clean_8va_notes"] += int(cnts["n_clean_8va"])
                sc["clean_8vb_notes"] += int(cnts["n_clean_8vb"])
                sc["clean_loco_notes"] += int(cnts["n_clean_loco"])
                sc["masked_notes"] += int(cnts["n_masked"])
                sc["clean_8va_spans"] += int(cnts["clean_8va_spans"])
                sc["clean_8vb_spans"] += int(cnts["clean_8vb_spans"])
                if rec["orphan_stops"] > 0 or rec["orphan_continues"] > 0:
                    sc["orphan_files"] += 1
    else:
        for c in candidates:
            _, rec = _serialize_ottava_candidate_worker(c)
            if rec is None:
                stats_by_corpus[str(c["corpus"])]["parse_failed"] += 1
                continue
            entries[str(c["key"])] = rec
            sc = stats_by_corpus[str(c["corpus"])]
            sc["files"] += 1
            cnts = rec["counts"]
            sc["notes"] += int(cnts["n_notes"])
            sc["clean_8va_notes"] += int(cnts["n_clean_8va"])
            sc["clean_8vb_notes"] += int(cnts["n_clean_8vb"])
            sc["clean_loco_notes"] += int(cnts["n_clean_loco"])
            sc["masked_notes"] += int(cnts["n_masked"])
            sc["clean_8va_spans"] += int(cnts["clean_8va_spans"])
            sc["clean_8vb_spans"] += int(cnts["clean_8vb_spans"])
            if rec["orphan_stops"] > 0 or rec["orphan_continues"] > 0:
                sc["orphan_files"] += 1

    payload = {
        "schema_version": 1,
        "protected_manifest_sha256": compute_protected_works_fingerprint(Path(manifest_path)),
        "stats_by_corpus": {k: dict(v) for k, v in sorted(stats_by_corpus.items())},
        "entries": entries,
    }
    if str(output_path).endswith(".gz"):
        with gzip.open(output_path, "wt", encoding="utf-8") as gz:
            json.dump(payload, gz)
    else:
        output_path.write_text(json.dumps(payload), encoding="utf-8")
    return {"output_path": str(output_path), "n_entries": len(entries), "stats_by_corpus": payload["stats_by_corpus"]}


class OttavaSidecarCache:
    """Verified in-memory ottava sidecar cache with path/key lookup and SHA checks."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.protected_manifest_sha256: str = str(payload.get("protected_manifest_sha256", ""))
        self.stats_by_corpus: Dict[str, Any] = dict(payload.get("stats_by_corpus", {}))
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.by_rel_path: Dict[str, Dict[str, Any]] = {}
        raw_entries = payload.get("entries", {})
        for k, v in raw_entries.items():
            rec = dict(v)
            if "id_labels" in rec and "by_id" not in rec:
                rec["by_id"] = {str(x[0]): (int(x[1]), bool(x[2])) for x in rec["id_labels"]}
            if "pdmx_keys" in rec and "by_pdmx_key" not in rec:
                rec["by_pdmx_key"] = {
                    (round(float(x[0]), 3), int(x[1]), int(x[2])): (int(x[3]), bool(x[4]))
                    for x in rec["pdmx_keys"]
                }
            if isinstance(rec.get("uniform_label"), list):
                rec["uniform_label"] = (int(rec["uniform_label"][0]), bool(rec["uniform_label"][1]))
            self.entries[str(k)] = rec
            rp = str(rec.get("rel_path", ""))
            if rp:
                self.by_rel_path[rp] = rec

    def lookup(
        self,
        *,
        key: Optional[str] = None,
        rel_path: Optional[str] = None,
        xml_path: Optional[Path] = None,
        verify_sha256: bool = False,
    ) -> Optional[Dict[str, Any]]:
        rec: Optional[Dict[str, Any]] = None
        if key is not None:
            rec = self.entries.get(str(key))
        if rec is None and rel_path is not None:
            rec = self.by_rel_path.get(str(rel_path))
        if rec is not None and verify_sha256 and xml_path is not None:
            file_exp = str(rec.get("file_sha256", ""))
            if file_exp:
                if compute_file_sha256(Path(xml_path)) != file_exp:
                    raise ValueError(f"Ottava sidecar container SHA-256 mismatch for {xml_path}")
            else:
                exp = str(rec.get("xml_sha256", ""))
                if exp:
                    xml_bytes, err = extract_xml_bytes(Path(xml_path))
                    if xml_bytes is None or err is not None or hashlib.sha256(xml_bytes).hexdigest() != exp:
                        raise ValueError(f"Ottava sidecar XML SHA-256 mismatch for {xml_path}")
        return rec


def load_ottava_sidecar_cache(
    sidecar_path: Path,
    *,
    manifest_path: Optional[Path] = None,
) -> OttavaSidecarCache:
    """Load and verify a manifest-bound ottava sidecar cache JSON(.gz)."""
    sidecar_path = Path(sidecar_path)
    if str(sidecar_path).endswith(".gz"):
        with gzip.open(sidecar_path, "rt", encoding="utf-8") as gz:
            payload = json.load(gz)
    else:
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if manifest_path is not None:
        exp_fp = compute_protected_works_fingerprint(Path(manifest_path))
        act_fp = str(payload.get("protected_manifest_sha256", ""))
        if act_fp != exp_fp:
            raise ValueError(
                f"Ottava sidecar anti-leakage fingerprint mismatch ({act_fp[:12]} != {exp_fp[:12]}) "
                f"against manifest {manifest_path}"
            )
    return OttavaSidecarCache(payload)


def generate_reserved_dev_8vb_manifest(
    output_path: Path,
    *,
    manifest_path: Path = DEFAULT_ASAP_MANIFEST,
    asap_dir: Optional[Path] = None,
    external_dir: Optional[Path] = None,
    pdmx_dir: Optional[Path] = None,
    pdmx_clean_dir: Optional[Path] = None,
    n_reserve: int = 20,
    min_8vb_spans_per_work: int = 2,
    min_remaining_train_works: int = 20,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Deterministically reserve `n_reserve` work-disjoint non-ASAP clean `8vb` works for Phase 1D dev eval.

    Matches Phase 0C `build_report.py` equivalence-group deduplication (`work_equiv_key`),
    strictly excludes all `heldout_eval` and `excluded_overlap` works as well as any equivalence
    group represented anywhere in the ASAP split manifest (`manifest_path`), requires zero orphans
    and `>= min_8vb_spans_per_work` clean `8vb` spans, and verifies `>= min_remaining_train_works`
    clean non-orphan `8vb` works remain for training.
    """
    output_path = Path(output_path)
    manifest_data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    asap_eq_keys: Set[str] = {
        work_equiv_key(
            str(
                r.get("canonical_work_id")
                or canonical_work_id(str(r.get("composer", "")), str(r.get("title", "")))
            )
        )
        for r in manifest_data.get("rows", [])
    }

    candidates, _gate = _collect_corpus_xml_candidates(
        manifest_path=Path(manifest_path),
        asap_dir=Path(asap_dir) if asap_dir else None,
        external_dir=Path(external_dir) if external_dir else None,
        pdmx_dir=Path(pdmx_dir) if pdmx_dir else None,
        pdmx_clean_dir=Path(pdmx_clean_dir) if pdmx_clean_dir else None,
    )

    asap_eq_keys |= {str(c["work_equiv_key"]) for c in candidates if str(c["corpus"]) == "asap"}
    corpus_priority = {"asap": 0, "ext_atepp": 1, "ext_periscope": 2, "ext_vienna4x22": 3, "pdmx_clean": 4}
    rows_by_eq: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    if max_workers > 1 and len(candidates) >= 64:
        with ProcessPoolExecutor(max_workers=int(max_workers)) as pool:
            for item in pool.map(_scan_8vb_candidate_worker, candidates, chunksize=32):
                if item is not None:
                    rows_by_eq[str(item["work_equiv_key"])].append(item)
    else:
        for c in candidates:
            item = _scan_8vb_candidate_worker(c)
            if item is not None:
                rows_by_eq[str(item["work_equiv_key"])].append(item)

    dev_candidates: List[Dict[str, Any]] = []
    all_clean_8vb_no_orp_eq: List[Dict[str, Any]] = []

    for eq_k, rlist in sorted(rows_by_eq.items()):
        # Same single representative choice as 0C build_report.py
        rep = sorted(
            rlist,
            key=lambda x: (
                0 if x["orphan_count"] == 0 else 1,
                -int(x["n_clean_spans"]),
                corpus_priority.get(x["corpus"], 9),
                x["rel_path"],
            ),
        )[0]
        if rep["orphan_count"] != 0 or rep["clean_8vb"] <= 0:
            continue
        all_clean_8vb_no_orp_eq.append(rep)
        has_any_asap_member = (eq_k in asap_eq_keys) or any(x["corpus"] == "asap" for x in rlist)
        if (not has_any_asap_member) and rep["corpus"] != "asap" and rep["clean_8vb"] >= min_8vb_spans_per_work:
            dev_candidates.append(rep)

    reserved = dev_candidates[: int(n_reserve)]
    reserved_eq_set = {r["work_equiv_key"] for r in reserved}
    remaining_train_8vb = [r for r in all_clean_8vb_no_orp_eq if r["work_equiv_key"] not in reserved_eq_set]
    if len(reserved) < int(n_reserve):
        raise ValueError(
            f"Insufficient non-ASAP clean 8vb dev candidates: found {len(dev_candidates)} < n_reserve={n_reserve}"
        )
    if len(remaining_train_8vb) < int(min_remaining_train_works):
        raise ValueError(
            f"Insufficient remaining clean 8vb training works after reserving {len(reserved)}: "
            f"{len(remaining_train_8vb)} < min_remaining_train_works={min_remaining_train_works}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": 1,
        "protected_manifest_sha256": compute_protected_works_fingerprint(Path(manifest_path)),
        "selection_rule": (
            f"Deterministic sorted work_equiv_key top-{n_reserve} non-ASAP equiv works "
            f"with zero orphans and >={min_8vb_spans_per_work} clean 8vb spans (disjoint from ASAP & heldout/excluded)"
        ),
        "n_reserved_works": len(reserved),
        "n_reserved_8vb_spans": sum(int(r["clean_8vb"]) for r in reserved),
        "n_reserved_8va_spans": sum(int(r["clean_8va"]) for r in reserved),
        "n_reserved_8vb_notes": sum(int(r["clean_8vb_notes"]) for r in reserved),
        "n_candidate_non_asap_8vb_works": len(dev_candidates),
        "n_remaining_train_8vb_works": len(remaining_train_8vb),
        "n_remaining_train_8vb_spans": sum(int(r["clean_8vb"]) for r in remaining_train_8vb),
        "min_remaining_train_works": int(min_remaining_train_works),
        "reserved_works": [
            {
                "corpus": r["corpus"],
                "key": r["key"],
                "rel_path": r["rel_path"],
                "canonical_work_id": r["wid"],
                "work_equiv_key": r["work_equiv_key"],
                "clean_8vb_spans": int(r["clean_8vb"]),
                "clean_8va_spans": int(r["clean_8va"]),
                "clean_8vb_notes": int(r["clean_8vb_notes"]),
            }
            for r in reserved
        ],
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload

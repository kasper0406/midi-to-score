"""Fast multiprocessing PDMX filter, MusicXML parser, and two-layer anti-leakage gate.

Filters and deduplicates PDMX (`PDMX.csv` + `.mxl` archives) into a compact sharded
`.jsonl.gz` solo-piano score cache for Milestone 2 training, while strictly preventing
any work-level leakage against ALL `(n)ASAP` `heldout_eval` (60 works) and
`internal_dev` (24 works).

Usage:
    python -m scorer.m2.pdmx_filter \
        --pdmx-dir /path/to/pdmx \
        --output-dir scorer/results/m2/pdmx_clean \
        --max-scores 25000 \
        --workers 16
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import re
import struct
import time
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..types import TimeSignature
from .splits import DEFAULT_ASAP_DIR, canonical_work_id
from .synth import ScoreBar, ScoreNote, clean_spurious_short_ts_bars

DEFAULT_PDMX_DIR = Path("./datasets/pdmx")
DEFAULT_OUTPUT_DIR = Path("scorer/results/m2/pdmx_clean")
DEFAULT_ASAP_MANIFEST = Path("scorer/results/m2/asap_splits_manifest.json")

PIANO_GM_PROGRAMS_ZERO_BASED: Set[int] = set(range(0, 8))   # 0..7 (Acoustic Grand .. Clavinet)
PIANO_GM_PROGRAMS_ONE_BASED: Set[int] = set(range(1, 9))    # 1..8 in MusicXML <midi-program>
MIN_PIANO_PITCH: int = 21   # A0
MAX_PIANO_PITCH: int = 108  # C8

_STEP_TO_SEMITONE: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

_VALID_TS_DENOMS: Set[int] = {1, 2, 4, 8, 16, 32, 64}
_TINY_REST_MAX_Q: Fraction = Fraction(1, 16)  # 0.0625 quarters
_GRID_TICKS_PER_QUARTER: int = 24             # 1/24 quarter (covers 32nds & 16th-triplets)
_MAX_GARBAGE_FRAC: float = 0.02
_MIN_TINY_REST_BARS: int = 3
_MIN_NOTES: int = 64
_MIN_BARS: int = 8

_COMPOSER_ALIASES: Dict[str, str] = {
    "rachmaninov": "rachmaninoff",
    "rachmaninoff": "rachmaninoff",
    "skryabin": "scriabin",
    "scriabine": "scriabin",
    "scriabin": "scriabin",
    "chaikovsky": "tchaikovsky",
    "tschaikowsky": "tchaikovsky",
    "tchaikovsky": "tchaikovsky",
    "chopin": "chopin",
    "beethoven": "beethoven",
    "bach": "bach",
    "balakirev": "balakirev",
    "debussy": "debussy",
    "haydn": "haydn",
    "liszt": "liszt",
    "schubert": "schubert",
    "schumann": "schumann",
    "mozart": "mozart",
}

# Known opus/nickname equivalences for protected ASAP works whose ASAP titles use
# sonata/collection numbers rather than opus numbers (e.g. Beethoven Piano_Sonatas_21-3 -> Op. 53).
_PROTECTED_WORK_ALIASES: Dict[str, List[Tuple[str, ...]]] = {
    "beethoven::piano_sonatas_3-1": [("op 2", "3"), ("op 2 no 3",), ("sonata 3",)],
    "beethoven::piano_sonatas_3-2": [("op 2", "3"), ("op 2 no 3",), ("sonata 3",)],
    "beethoven::piano_sonatas_5-1": [("op 10", "1"), ("op 10 no 1",), ("sonata 5",)],
    "beethoven::piano_sonatas_8-1": [("op 13",), ("pathetique",), ("sonata 8",)],
    "beethoven::piano_sonatas_8-3": [("op 13",), ("pathetique",), ("sonata 8",)],
    "beethoven::piano_sonatas_9-1": [("op 14", "1"), ("op 14 no 1",), ("sonata 9",)],
    "beethoven::piano_sonatas_9-3": [("op 14", "1"), ("op 14 no 1",), ("sonata 9",)],
    "beethoven::piano_sonatas_10-1": [("op 14", "2"), ("op 14 no 2",), ("sonata 10",)],
    "beethoven::piano_sonatas_11-1": [("op 22",), ("sonata 11",)],
    "beethoven::piano_sonatas_12-1": [("op 26",), ("sonata 12",)],
    "beethoven::piano_sonatas_16-1": [("op 31", "1"), ("op 31 no 1",), ("sonata 16",)],
    "beethoven::piano_sonatas_16-2": [("op 31", "1"), ("op 31 no 1",), ("sonata 16",)],
    "beethoven::piano_sonatas_17-2": [("op 31", "2"), ("op 31 no 2",), ("tempest",), ("sturm",), ("sonata 17",)],
    "beethoven::piano_sonatas_18-1": [("op 31", "3"), ("op 31 no 3",), ("sonata 18",)],
    "beethoven::piano_sonatas_18-4": [("op 31", "3"), ("op 31 no 3",), ("sonata 18",)],
    "beethoven::piano_sonatas_21-3": [("op 53",), ("waldstein",), ("sonata 21",)],
    "beethoven::piano_sonatas_24-1": [("op 78",), ("sonata 24",)],
    "beethoven::piano_sonatas_26-2": [("op 81",), ("op 81a",), ("adieux",), ("sonata 26",)],
    "beethoven::piano_sonatas_27-1": [("op 90",), ("sonata 27",)],
    "beethoven::piano_sonatas_27-2": [("op 90",), ("sonata 27",)],
    "beethoven::piano_sonatas_29-4": [("op 106",), ("hammerklavier",), ("sonata 29",)],
    "beethoven::piano_sonatas_31-2": [("op 110",), ("sonata 31",)],
    "beethoven::piano_sonatas_32-1": [("op 111",), ("sonata 32",)],
    "chopin::ballades_1": [("ballade", "1"), ("op 23",)],
    "chopin::barcarolle": [("barcarolle",), ("op 60",)],
    "chopin::berceuse_op_57": [("berceuse",), ("op 57",)],
    "chopin::etudes_op_10_5": [("op 10", "5"), ("black key",)],
    "chopin::etudes_op_10_12": [("op 10", "12"), ("revolutionary",)],
    "chopin::etudes_op_25_10": [("op 25", "10")],
    "chopin::etudes_op_25_11": [("op 25", "11"), ("winter wind",)],
    "chopin::polonaises_53": [("op 53",), ("polonaise", "53"), ("heroic polonaise",)],
    "chopin::scherzos_20": [("op 20",), ("scherzo", "1"), ("scherzo", "20")],
    "chopin::scherzos_31": [("op 31",), ("scherzo", "2"), ("scherzo", "31")],
    "chopin::sonata_2_4th": [("op 35",), ("sonata", "2")],
    "chopin::sonata_3_4th": [("op 58",), ("sonata", "3")],
    "debussy::pour_le_piano_1": [("pour le piano",)],
    "debussy::images_book_1_1_reflets_dans_leau": [("reflets dans l eau",), ("images", "1")],
    "haydn::keyboard_sonatas_31-1": [("sonata 31",), ("hob xvi 46",)],
    "haydn::keyboard_sonatas_39-1": [("sonata 39",), ("hob xvi 24",)],
    "haydn::keyboard_sonatas_39-3": [("sonata 39",), ("hob xvi 24",)],
    "liszt::concert_etude_s145_1": [("s 145",), ("waldesrauschen",)],
    "liszt::concert_etude_s145_2": [("s 145",), ("gnomenreigen",)],
    "liszt::transcendental_etudes_1": [("s 139", "1"), ("preludio",), ("transcendental", "1")],
    "liszt::transcendental_etudes_3": [("s 139", "3"), ("paysage",), ("transcendental", "3")],
    "liszt::transcendental_etudes_5": [("s 139", "5"), ("feux follets",), ("transcendental", "5")],
    "liszt::transcendental_etudes_10": [("s 139", "10"), ("transcendental", "10")],
    "liszt::transcendental_etudes_11": [("s 139", "11"), ("harmonies du soir",), ("transcendental", "11")],
    "rachmaninoff::preludes_op_23_6": [("op 23", "6")],
    "rachmaninoff::preludes_op_32_5": [("op 32", "5")],
    "schubert::impromptu_op.90_d.899_4": [("d 899",), ("op 90", "4")],
    "schubert::impromptu_op142_1": [("d 935",), ("op 142", "1")],
    "schubert::moment_musical_no_1": [("d 780", "1"), ("op 94", "1"), ("moment musical", "1")],
    "schubert::moment_musical_no_3": [("d 780", "3"), ("op 94", "3"), ("moment musical", "3")],
    "schubert::piano_sonatas_664-1": [("d 664",), ("op 120",)],
    "schubert::piano_sonatas_664-3": [("d 664",), ("op 120",)],
    "schubert::wanderer_fantasie": [("wanderer",), ("d 760",), ("op 15",)],
    "schumann::arabeske": [("arabeske",), ("arabesque",), ("op 18",)],
    "schumann::toccata": [("toccata",), ("op 7",)],
    "schumann::toccata_repeat": [("toccata",), ("op 7",)],
    "scriabin::sonatas_5": [("sonata 5",), ("op 53",)],
}

_UNIQUE_TITLE_TOKENS: Tuple[str, ...] = ("islamey",)


@dataclass(frozen=True)
class PdmxCandidate:
    """Metadata row passing Stage A CSV prefiltering."""

    score_id: str
    mxl_path: Path
    license_tag: str
    composer: str
    title: str
    song_name: str
    subtitle: str
    artist_name: str
    canonical_work_id: str
    best_arrangement_key: str
    is_best_unique_arrangement: bool
    n_ratings: int
    rating: float


@dataclass(frozen=True)
class ParsedBar:
    """Exact rational bar boundary parsed from MusicXML."""

    start_q: float
    len_q: float
    ts_num: int
    ts_den: int
    beats_per_bar: int

    def to_compact_list(self) -> List[object]:
        return [round(self.start_q, 8), round(self.len_q, 8), int(self.ts_num), int(self.ts_den)]

    def to_score_bar(self) -> ScoreBar:
        return ScoreBar(self.start_q, self.len_q, self.ts_num, self.ts_den)


@dataclass(frozen=True)
class ParsedScore:
    """Parsed solo-piano MusicXML score with rational notes, bars, and quality stats."""

    bars: List[ParsedBar]
    notes: List[ScoreNote]
    n_parts: int
    total_rests: int
    tiny_rests: int
    tiny_rest_bars: int
    off_grid_notes: int


# ---------------------------------------------------------------------------
# Stage A: Dynamic CSV prefilter on PDMX.csv
# ---------------------------------------------------------------------------

def _parse_bool(val: Optional[str], default: bool = False) -> bool:
    if val is None:
        return default
    s = val.strip().lower()
    if s in ("true", "1", "yes", "t", "y"):
        return True
    if s in ("false", "0", "no", "f", "n", "", "na", "none", "nan"):
        return False
    return default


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


def _parse_float(val: Optional[str], default: float = 0.0) -> float:
    if val is None:
        return default
    s = val.strip()
    if not s or s.lower() in ("na", "none", "nan"):
        return default
    try:
        v = float(s)
        return default if v != v else v
    except ValueError:
        return default


def _clean_meta_str(val: Optional[str]) -> str:
    if val is None:
        return ""
    s = val.strip()
    if s.lower() in ("na", "none", "nan"):
        return ""
    return s


def _is_piano_tracks_field(tracks_raw: Optional[str]) -> bool:
    """Check whether a PDMX `tracks` column value represents piano/keyboard-only tracks."""
    if tracks_raw is None:
        return True
    s = tracks_raw.strip()
    if not s or s.lower() in ("na", "none", "nan"):
        return True

    # Support PDMX hyphenated GM program format (`0`, `0-0`), comma/pipe/bracket lists, or text names.
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    tokens = [tok.strip().strip("'\"") for tok in re.split(r"[-,;|/]+", s) if tok.strip()]
    if not tokens:
        return True

    piano_keywords = ("piano", "keyboard", "harpsichord", "clavinet", "grand", "upright", "electric piano")
    for tok in tokens:
        if tok.isdigit():
            if int(tok) not in PIANO_GM_PROGRAMS_ZERO_BASED:
                return False
        else:
            low = tok.lower()
            if not any(kw in low for kw in piano_keywords):
                return False
    return True


def _resolve_pdmx_mxl_path(pdmx_dir: Path, raw_path: str) -> Path:
    clean = raw_path.strip()
    if clean.startswith("./"):
        clean = clean[2:]
    return pdmx_dir / clean


def stage_a_prefilter_csv(
    pdmx_dir: Path,
    *,
    csv_path: Optional[Path] = None,
) -> Tuple[List[PdmxCandidate], Dict[str, int]]:
    """Run Stage A CSV prefilter and quality ranking on `PDMX.csv`."""
    pdmx_dir = Path(pdmx_dir)
    csv_file = Path(csv_path) if csv_path is not None else (pdmx_dir / "PDMX.csv")
    if not csv_file.is_file():
        raise FileNotFoundError(f"PDMX.csv not found at {csv_file}")

    stats: Counter[str] = Counter()
    candidates: List[PdmxCandidate] = []

    with csv_file.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])

        has_subset_nolic = "subset:no_license_conflict" in fields
        has_lic_conflict = "license_conflict" in fields
        has_n_tracks = "n_tracks" in fields
        has_has_lyrics = "has_lyrics" in fields
        has_n_notes = "n_notes" in fields
        bars_col = next((c for c in ("song_length.bars", "bars", "n_bars") if c in fields), None)
        has_tracks = "tracks" in fields
        mxl_col = "mxl" if "mxl" in fields else ("path" if "path" in fields else None)
        if mxl_col is None:
            raise ValueError(f"PDMX CSV missing `mxl` / `path` column; found {sorted(fields)}")

        for row in reader:
            stats["total_rows"] += 1

            if has_subset_nolic and not _parse_bool(row.get("subset:no_license_conflict"), default=False):
                stats["reject_license_conflict"] += 1
                continue
            if has_lic_conflict and _parse_bool(row.get("license_conflict"), default=False):
                stats["reject_license_conflict"] += 1
                continue

            if has_n_tracks:
                n_tracks = _parse_int(row.get("n_tracks"), default=-1)
                if n_tracks not in (1, 2):
                    stats["reject_n_tracks"] += 1
                    continue

            if has_has_lyrics and _parse_bool(row.get("has_lyrics"), default=False):
                stats["reject_has_lyrics"] += 1
                continue

            if has_tracks and not _is_piano_tracks_field(row.get("tracks")):
                stats["reject_non_piano_tracks"] += 1
                continue

            if has_n_notes and _parse_int(row.get("n_notes"), default=0) < _MIN_NOTES:
                stats["reject_too_few_notes"] += 1
                continue

            if bars_col is not None and _parse_int(row.get(bars_col), default=0) < _MIN_BARS:
                stats["reject_too_few_bars"] += 1
                continue

            raw_mxl = _clean_meta_str(row.get(mxl_col))
            if not raw_mxl:
                stats["reject_missing_path"] += 1
                continue

            # If fallback `path` column pointed to `.json` metadata, derive `.mxl` if `mxl` missing
            if mxl_col == "path" and raw_mxl.endswith(".json") and "mxl" not in fields:
                raw_mxl = raw_mxl[:-5] + ".mxl"

            score_id = raw_mxl[2:] if raw_mxl.startswith("./") else raw_mxl
            mxl_path = _resolve_pdmx_mxl_path(pdmx_dir, raw_mxl)

            composer = _clean_meta_str(row.get("composer_name")) or _clean_meta_str(row.get("composer"))
            artist_name = _clean_meta_str(row.get("artist_name"))
            if not composer:
                composer = artist_name
            title = _clean_meta_str(row.get("title")) or _clean_meta_str(row.get("song_name"))
            song_name = _clean_meta_str(row.get("song_name"))
            subtitle = _clean_meta_str(row.get("subtitle"))
            license_tag = _clean_meta_str(row.get("license")) or "unknown"

            is_best_unique = _parse_bool(row.get("is_best_unique_arrangement"), default=False)
            best_arr_key = _clean_meta_str(row.get("best_unique_arrangement")) or _clean_meta_str(row.get("path")) or score_id
            n_ratings = _parse_int(row.get("n_ratings"), default=0)
            rating = _parse_float(row.get("rating"), default=0.0)

            candidates.append(
                PdmxCandidate(
                    score_id=score_id,
                    mxl_path=mxl_path,
                    license_tag=license_tag,
                    composer=composer,
                    title=title,
                    song_name=song_name,
                    subtitle=subtitle,
                    artist_name=artist_name,
                    canonical_work_id=canonical_work_id(composer, title),
                    best_arrangement_key=best_arr_key,
                    is_best_unique_arrangement=is_best_unique,
                    n_ratings=n_ratings,
                    rating=rating,
                )
            )
            stats["passed_stage_a"] += 1

    # Rank highest-quality unique arrangements first
    candidates.sort(
        key=lambda c: (
            1 if c.is_best_unique_arrangement else 0,
            c.n_ratings,
            c.rating,
        ),
        reverse=True,
    )
    return candidates, dict(stats)


# ---------------------------------------------------------------------------
# Stage B: Fast MusicXML (.mxl / .musicxml) parser & structural sanity pass
# ---------------------------------------------------------------------------

def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _child_text(el: ET.Element, name: str) -> Optional[str]:
    for ch in el:
        if _local_tag(ch.tag) == name:
            return ch.text
    return None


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


def extract_mxl_xml_bytes(path: Path) -> Tuple[Optional[bytes], Optional[str]]:
    """Extract the root MusicXML bytes from a `.mxl` zip archive or plain `.xml`/`.musicxml`."""
    path = Path(path)
    if not path.is_file():
        return None, "missing_mxl"

    if path.suffix.lower() in (".xml", ".musicxml"):
        try:
            return path.read_bytes(), None
        except OSError:
            return None, "zip_or_xml_error"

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
                xml_candidates = [
                    n for n in names
                    if not n.startswith("META-INF/")
                    and not n.endswith("/")
                    and n.lower().endswith((".musicxml", ".xml"))
                ]
                if not xml_candidates:
                    return None, "zip_or_xml_error"
                # Prefer .musicxml over .xml, then shortest path / largest uncompressed size
                xml_candidates.sort(
                    key=lambda n: (
                        0 if n.lower().endswith(".musicxml") else 1,
                        n.count("/"),
                        -zf.getinfo(n).file_size,
                    )
                )
                root_path = xml_candidates[0]

            return zf.read(root_path), None
    except (zipfile.BadZipFile, OSError, KeyError, RuntimeError):
        return None, "zip_or_xml_error"


def _check_part_list_piano(root: ET.Element, *, allow_extra_parts: bool = False) -> Tuple[int, Optional[str]]:
    """Validate 1-2 parts (unless `allow_extra_parts=True`) and solo piano/keyboard instrumentation from `<part-list>`."""
    part_list = None
    for ch in root:
        if _local_tag(ch.tag) == "part-list":
            part_list = ch
            break

    if part_list is None:
        return 0, None

    score_parts = [ch for ch in part_list if _local_tag(ch.tag) == "score-part"]
    if len(score_parts) > 2 and not allow_extra_parts:
        return len(score_parts), "invalid_part_count"

    for sp in score_parts:
        for ch in sp:
            if _local_tag(ch.tag) == "midi-instrument":
                chan_txt = _child_text(ch, "midi-channel")
                if chan_txt is not None:
                    try:
                        if int(float(chan_txt.strip())) == 10:
                            return len(score_parts), "unpitched_or_percussion"
                    except ValueError:
                        pass
                prog_txt = _child_text(ch, "midi-program")
                if prog_txt is not None:
                    try:
                        prog = int(float(prog_txt.strip()))
                        if prog not in PIANO_GM_PROGRAMS_ONE_BASED:
                            return len(score_parts), "non_piano_instrument"
                    except ValueError:
                        pass
    return len(score_parts), None


def _parse_time_signature_elem(time_el: ET.Element, cur_num: int, cur_den: int) -> Tuple[int, int]:
    beats_vals: List[int] = []
    beat_type_val: Optional[int] = None
    for ch in time_el:
        lt = _local_tag(ch.tag)
        if lt == "beats" and ch.text:
            # Handle compound additive strings like "3+2+3"
            parts = [p.strip() for p in ch.text.split("+") if p.strip()]
            try:
                beats_vals.append(sum(int(p) for p in parts))
            except ValueError:
                pass
        elif lt == "beat-type" and ch.text:
            try:
                beat_type_val = int(ch.text.strip())
            except ValueError:
                pass
        elif lt == "senza-misura":
            return cur_num, cur_den

    if beats_vals and beat_type_val is not None:
        num = sum(beats_vals)
        if num > 0 and beat_type_val in _VALID_TS_DENOMS:
            return num, beat_type_val
    return cur_num, cur_den


def parse_musicxml_bytes(
    xml_bytes: bytes,
    *,
    enforce_sanity: bool = True,
) -> Tuple[Optional[ParsedScore], Optional[str]]:
    """Fast exact rational MusicXML parser & structural sanity pass.

    Extracts tie-collapsed written note spans `(onset_q, dur_q, pitch, staff, voice)`
    and measure boundaries `(start_q, len_q, ts_num, ts_den, beats_per_bar)`.
    """
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return None, "zip_or_xml_error"

    if _local_tag(root.tag) != "score-partwise":
        return None, "zip_or_xml_error"

    _, pl_err = _check_part_list_piano(root, allow_extra_parts=not enforce_sanity)
    if pl_err is not None:
        return None, pl_err

    parts = [ch for ch in root if _local_tag(ch.tag) == "part"]
    n_parts = len(parts)
    if n_parts < 1 or (enforce_sanity and n_parts > 2):
        return None, "invalid_part_count"

    # Detect whether each part has 1 or 2 staves so 2-part RH+LH maps cleanly to staff 1 and staff 2
    two_part_single_staff = n_parts == 2
    if two_part_single_staff:
        for p in parts:
            for m in p:
                if _local_tag(m.tag) != "measure":
                    continue
                for ch in m:
                    if _local_tag(ch.tag) == "attributes":
                        st = _child_text(ch, "staves")
                        if st is not None and _parse_int(st, 1) > 1:
                            two_part_single_staff = False
                            break
                break

    bars: List[ParsedBar] = []
    raw_notes: List[List[object]] = []  # [onset_q: Fraction, dur_q: Fraction, pitch: int, staff: int, voice: int]
    open_ties: Dict[Tuple[int, int, int, int], Tuple[int, Fraction]] = {}  # (part, staff, voice, pitch) -> (idx, end_q)

    total_rests = 0
    tiny_rests = 0
    tiny_rest_bar_idxs: Set[int] = set()
    has_unpitched = False

    for part_idx, part_el in enumerate(parts):
        measures = [ch for ch in part_el if _local_tag(ch.tag) == "measure"]
        if part_idx == 0 and not measures:
            return None, "too_few_bars"

        divisions = Fraction(1)
        ts_num, ts_den = 4, 4
        measure_start_q = Fraction(0)

        for m_idx, m_el in enumerate(measures):
            cursor_q = Fraction(0)
            max_cursor_q = Fraction(0)
            prev_onset_q = Fraction(0)

            for el in m_el:
                ltag = _local_tag(el.tag)
                if ltag == "attributes":
                    for attr_ch in el:
                        atag = _local_tag(attr_ch.tag)
                        if atag == "divisions":
                            dv = _parse_fraction(attr_ch.text)
                            if dv is not None and dv > 0:
                                divisions = dv
                        elif atag == "time":
                            ts_num, ts_den = _parse_time_signature_elem(attr_ch, ts_num, ts_den)

                elif ltag == "backup":
                    dur_val = _parse_fraction(_child_text(el, "duration"))
                    if dur_val is not None and dur_val > 0:
                        cursor_q = max(Fraction(0), cursor_q - (dur_val / divisions))

                elif ltag == "forward":
                    dur_val = _parse_fraction(_child_text(el, "duration"))
                    if dur_val is not None and dur_val > 0:
                        cursor_q += dur_val / divisions
                        if cursor_q > max_cursor_q:
                            max_cursor_q = cursor_q

                elif ltag == "note":
                    is_grace = False
                    is_chord = False
                    is_rest = False
                    is_cue = False
                    is_unpitched = False
                    dur_raw: Optional[Fraction] = None
                    step: Optional[str] = None
                    alter = 0
                    octave: Optional[int] = None
                    staff = 1
                    voice = 1
                    tie_start = False
                    tie_stop = False
                    tied_start = False
                    tied_stop = False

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
                        elif ntag == "duration":
                            dur_raw = _parse_fraction(nch.text)
                        elif ntag == "staff" and nch.text:
                            staff = max(1, min(2, _parse_int(nch.text, 1)))
                        elif ntag == "voice" and nch.text:
                            voice = max(1, _parse_int(nch.text, 1))
                        elif ntag == "tie":
                            tt = nch.attrib.get("type", "")
                            if tt == "start":
                                tie_start = True
                            elif tt == "stop":
                                tie_stop = True
                        elif ntag == "notations":
                            for not_ch in nch:
                                if _local_tag(not_ch.tag) == "tied":
                                    tt = not_ch.attrib.get("type", "")
                                    if tt == "start":
                                        tied_start = True
                                    elif tt == "stop":
                                        tied_stop = True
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

                    if is_grace:
                        continue

                    dur_q = (dur_raw / divisions) if (dur_raw is not None and dur_raw > 0) else Fraction(0)
                    if is_chord:
                        onset_q = prev_onset_q
                    else:
                        onset_q = measure_start_q + cursor_q
                        prev_onset_q = onset_q
                        cursor_q += dur_q
                        if cursor_q > max_cursor_q:
                            max_cursor_q = cursor_q

                    if is_cue or el.attrib.get("print-object") == "no":
                        continue

                    if is_rest:
                        total_rests += 1
                        if Fraction(0) < dur_q <= _TINY_REST_MAX_Q:
                            tiny_rests += 1
                            tiny_rest_bar_idxs.add(m_idx)
                        continue

                    if is_unpitched:
                        has_unpitched = True
                        continue

                    if step is None or octave is None or step not in _STEP_TO_SEMITONE or dur_q <= 0:
                        continue

                    pitch = _STEP_TO_SEMITONE[step] + alter + (octave + 1) * 12
                    if two_part_single_staff:
                        staff = 1 if part_idx == 0 else 2

                    has_tie_start = tie_start or tied_start
                    has_tie_stop = tie_stop or tied_stop

                    tie_key = (part_idx, staff, voice, pitch)
                    matched_key: Optional[Tuple[int, int, int, int]] = None
                    if has_tie_stop:
                        if tie_key in open_ties:
                            matched_key = tie_key
                        else:
                            # Fallback if voice/staff label drifted across a tie
                            for k, (_, end_q) in open_ties.items():
                                if k[0] == part_idx and k[3] == pitch and end_q == onset_q:
                                    matched_key = k
                                    break

                    if matched_key is not None:
                        idx, _ = open_ties.pop(matched_key)
                        rec = raw_notes[idx]
                        rec_onset: Fraction = rec[0]  # type: ignore[assignment]
                        rec_dur: Fraction = rec[1]    # type: ignore[assignment]
                        new_end = max(rec_onset + rec_dur + dur_q, onset_q + dur_q)
                        rec[1] = new_end - rec_onset
                        if has_tie_start:
                            open_ties[tie_key] = (idx, new_end)
                    else:
                        idx = len(raw_notes)
                        raw_notes.append([onset_q, dur_q, pitch, staff, voice])
                        if has_tie_start:
                            open_ties[tie_key] = (idx, onset_q + dur_q)

            # Compute measure duration
            nominal_len_q = Fraction(ts_num * 4, ts_den)
            if part_idx == 0:
                is_pickup_or_tail = (
                    m_idx == 0
                    or m_idx == len(measures) - 1
                    or m_el.attrib.get("implicit") == "yes"
                    or m_el.attrib.get("number") == "0"
                )
                if Fraction(0) < max_cursor_q < nominal_len_q and is_pickup_or_tail:
                    bar_len_q = max_cursor_q
                else:
                    bar_len_q = nominal_len_q
                bpb = TimeSignature(ts_num, ts_den).beats_per_bar
                bars.append(
                    ParsedBar(
                        start_q=float(measure_start_q),
                        len_q=float(bar_len_q),
                        ts_num=int(ts_num),
                        ts_den=int(ts_den),
                        beats_per_bar=int(bpb),
                    )
                )
                measure_start_q += bar_len_q
            else:
                if m_idx < len(bars):
                    measure_start_q += Fraction(bars[m_idx].len_q).limit_denominator(1024)
                else:
                    measure_start_q += nominal_len_q

    if has_unpitched and enforce_sanity:
        return None, "unpitched_or_percussion"

    # Filter/merge spurious isolated 1-bar 1/4 and 1/8 MuseScore pickup/coda TS switches
    if len(bars) >= 2:
        cleaned_sb = clean_spurious_short_ts_bars([b.to_score_bar() for b in bars])
        bars = [
            ParsedBar(
                start_q=sb.start_q,
                len_q=sb.len_q,
                ts_num=sb.ts_num,
                ts_den=sb.ts_den,
                beats_per_bar=sb.beats_per_bar,
            )
            for sb in cleaned_sb
        ]

    # Sort tie-collapsed notes by (onset_q, staff, -pitch) and validate pitch/grid invariants
    raw_notes.sort(key=lambda r: (r[0], r[3], -int(r[2])))  # type: ignore[arg-type]

    notes: List[ScoreNote] = []
    off_grid = 0
    for rec in raw_notes:
        on_q: Fraction = rec[0]   # type: ignore[assignment]
        du_q: Fraction = rec[1]   # type: ignore[assignment]
        pitch = int(rec[2])       # type: ignore[arg-type]
        staff = int(rec[3])       # type: ignore[arg-type]
        voice = int(rec[4])       # type: ignore[arg-type]

        if enforce_sanity and (pitch < MIN_PIANO_PITCH or pitch > MAX_PIANO_PITCH):
            return None, "pitch_out_of_range"

        if (on_q * _GRID_TICKS_PER_QUARTER).denominator != 1:
            off_grid += 1

        notes.append(ScoreNote(onset_q=float(on_q), dur_q=float(du_q), pitch=pitch, staff=staff, voice=voice))

    if enforce_sanity:
        if len(notes) < _MIN_NOTES:
            return None, "too_few_notes"
        if len(bars) < _MIN_BARS:
            return None, "too_few_bars"
        if total_rests > 0 and (tiny_rests / total_rests) > _MAX_GARBAGE_FRAC and len(tiny_rest_bar_idxs) >= _MIN_TINY_REST_BARS:
            return None, "tiny_rest_garbage"
        if (off_grid / len(notes)) > _MAX_GARBAGE_FRAC:
            return None, "unquantized_grid_garbage"

    return ParsedScore(
        bars=bars,
        notes=notes,
        n_parts=n_parts,
        total_rests=total_rests,
        tiny_rests=tiny_rests,
        tiny_rest_bars=len(tiny_rest_bar_idxs),
        off_grid_notes=off_grid,
    ), None


def parse_score_file(
    path: Path,
    *,
    enforce_sanity: bool = True,
) -> Tuple[Optional[ParsedScore], Optional[str]]:
    """Extract and parse a `.mxl`, `.musicxml`, or `.xml` score file."""
    xml_bytes, err = extract_mxl_xml_bytes(path)
    if err is not None or xml_bytes is None:
        return None, err or "zip_or_xml_error"
    return parse_musicxml_bytes(xml_bytes, enforce_sanity=enforce_sanity)


def transpose_parsed_score(score: ParsedScore, semitones: int) -> ParsedScore:
    """Return a copy of `score` with all note pitches transposed by `semitones`."""
    shift = int(semitones)
    return ParsedScore(
        bars=list(score.bars),
        notes=[
            ScoreNote(n.onset_q, n.dur_q, n.pitch + shift, n.staff, n.voice)
            for n in score.notes
        ],
        n_parts=score.n_parts,
        total_rests=score.total_rests,
        tiny_rests=score.tiny_rests,
        tiny_rest_bars=score.tiny_rest_bars,
        off_grid_notes=score.off_grid_notes,
    )


# ---------------------------------------------------------------------------
# Stage C: Two-layer Anti-Leakage Gate against heldout_eval + internal_dev
# ---------------------------------------------------------------------------

def _norm_text(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s or "")
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9]+", " ", ascii_str.lower())
    return " ".join(cleaned.split())


def _canonical_surname(composer_str: str) -> str:
    norm = _norm_text(composer_str)
    if not norm:
        return ""
    tokens = norm.split()
    for tok in reversed(tokens):
        if tok in _COMPOSER_ALIASES:
            return _COMPOSER_ALIASES[tok]
    return tokens[-1]


def _extract_dynamic_work_patterns(composer: str, title: str) -> List[Tuple[str, ...]]:
    """Extract normalized catalogue/opus/title patterns from an ASAP work entry."""
    norm_title = _norm_text(title)
    patterns: List[Tuple[str, ...]] = []

    # BWV numbers (e.g. `bwv 858`)
    for m in re.finditer(r"\bbwv\s*0*(\d+)\b", norm_title):
        patterns.append((f"bwv {m.group(1)}",))

    # Köchel numbers (`k 331`, `kv 331`)
    for m in re.finditer(r"\bkv?\s*0*(\d+)\b", norm_title):
        patterns.append((f"k {m.group(1)}",))

    # Deutsch numbers (`d 899`, `d 664`)
    for m in re.finditer(r"\bd\s*0*(\d+)\b", norm_title):
        patterns.append((f"d {m.group(1)}",))

    # Searle numbers (`s 145`)
    for m in re.finditer(r"\bs\s*0*(\d+)\b", norm_title):
        patterns.append((f"s {m.group(1)}",))

    # Opus numbers (`op 57`, `op 10 12`, `op 23 6`)
    for m in re.finditer(r"\bop\s*0*(\d+)(?:\s+(?:no\s+)?(\d+))?\b", norm_title):
        op_tok = f"op {m.group(1)}"
        if m.group(2):
            patterns.append((op_tok, m.group(2)))
        else:
            patterns.append((op_tok,))

    # Sonata numbers (`piano sonatas 16 1` -> `sonata 16`, `sonata 2 4th` -> `sonata 2`)
    m_son = re.search(r"\bsonatas?\s*0*(\d+)\b", norm_title)
    if m_son:
        patterns.append((f"sonata {m_son.group(1)}",))

    # Unique distinctive titles
    for uniq in _UNIQUE_TITLE_TOKENS:
        if uniq in norm_title:
            patterns.append((uniq,))

    return patterns


def _build_text_variants(norm_title: str) -> str:
    """Normalize common spacing/prefix variants so `BWV858`, `Op.10 No.5`, `Sonata No. 16` match uniformly."""
    s = f" {norm_title} "
    s = re.sub(r"\bbwv\s*0*(\d+)\b", r"bwv \1", s)
    s = re.sub(r"\bkv?\s*0*(\d+)\b", r"k \1", s)
    s = re.sub(r"\bd\s*0*(\d+)\b", r"d \1", s)
    s = re.sub(r"\bs\s*0*(\d+)\b", r"s \1", s)
    s = re.sub(r"\bop(?:us)?\s*0*(\d+)\b", r"op \1", s)
    s = re.sub(r"\bsonat[ae]s?\s*(?:no|nr|num|number)?\s*0*(\d+)\b", r"sonata \1", s)
    s = re.sub(r"\bhob\s*(?:xvi|16)\s*(?:no)?\s*0*(\d+)\b", r"hob xvi \1", s)
    return " ".join(s.split())


def _token_present(haystack: str, needle: str) -> bool:
    """Match `needle` inside `haystack` on word boundaries."""
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack))


def _onset_groups_top_bass(notes: Sequence[ScoreNote]) -> Tuple[List[int], List[int]]:
    """Group tie-collapsed notes by `onset_q` and return `(top_pitches, bass_pitches)`."""
    if not notes:
        return [], []

    ordered = sorted(notes, key=lambda n: n.onset_q)
    top_pitches: List[int] = []
    bass_pitches: List[int] = []

    cur_q = ordered[0].onset_q
    cur_max = ordered[0].pitch
    cur_min = ordered[0].pitch
    for nt in ordered[1:]:
        if abs(nt.onset_q - cur_q) <= 1e-6:
            if nt.pitch > cur_max:
                cur_max = nt.pitch
            if nt.pitch < cur_min:
                cur_min = nt.pitch
        else:
            top_pitches.append(cur_max)
            bass_pitches.append(cur_min)
            cur_q = nt.onset_q
            cur_max = nt.pitch
            cur_min = nt.pitch

    top_pitches.append(cur_max)
    bass_pitches.append(cur_min)
    return top_pitches, bass_pitches


def extract_interval_8grams(notes: Sequence[ScoreNote]) -> List[Tuple[int, int, bytes]]:
    """Extract transposition-invariant `(stream_id, group_idx, packed_8gram)` tuples.

    `stream_id`: 0 = top-line pitch intervals, 1 = bass-line pitch intervals.
    Skips degenerate constant/oscillating 8-grams (`len(set(g)) <= 2`) and pure monotonic
    diatonic scale runs so generic accompaniments and scales do not cause spurious collisions.
    """
    top_p, bass_p = _onset_groups_top_bass(notes)
    out: List[Tuple[int, int, bytes]] = []
    for stream_id, seq in ((0, top_p), (1, bass_p)):
        if len(seq) < 9:
            continue
        ivs = [max(-127, min(127, seq[i + 1] - seq[i])) for i in range(len(seq) - 1)]
        for pos in range(len(ivs) - 7):
            g = ivs[pos : pos + 8]
            if len(set(g)) <= 2:
                continue
            if all(x in (1, 2) for x in g) or all(x in (-1, -2) for x in g):
                continue
            out.append((stream_id, pos, struct.pack("8b", *g)))
    return out


class AntiLeakageGate:
    """Two-layer anti-leakage gate blocking matches against `(n)ASAP` heldout_eval + internal_dev."""

    def __init__(
        self,
        protected_works: Sequence[Dict[str, object]],
        ref_index: Dict[Tuple[int, bytes], List[Tuple[int, int]]],
    ) -> None:
        self.protected_works = list(protected_works)
        self.ref_index = ref_index

        # Precompute Layer 1 rules per protected work
        self._meta_rules: List[Tuple[str, str, List[Tuple[str, ...]]]] = []
        for w in self.protected_works:
            wid = str(w["canonical_work_id"])
            comp = _canonical_surname(str(w["composer"]))
            title = str(w["title"])
            pats = list(_PROTECTED_WORK_ALIASES.get(wid, []))
            for dp in _extract_dynamic_work_patterns(comp, title):
                if dp not in pats:
                    pats.append(dp)
            self._meta_rules.append((wid, comp, pats))

    @classmethod
    def from_asap_manifest(
        cls,
        manifest_path: Path = DEFAULT_ASAP_MANIFEST,
        asap_dir: Path = DEFAULT_ASAP_DIR,
        *,
        splits: Tuple[str, ...] = ("heldout_eval", "internal_dev"),
        require_full_coverage: bool = True,
    ) -> "AntiLeakageGate":
        """Build Layer 1 denylist and Layer 2 8-gram index from `asap_splits_manifest.json`."""
        manifest_path = Path(manifest_path)
        asap_dir = Path(asap_dir)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))

        target_splits = set(splits)
        work_scores: Dict[str, Dict[str, object]] = {}
        for row in data.get("rows", []):
            if row.get("split") not in target_splits:
                continue
            wid = str(row["canonical_work_id"])
            entry = work_scores.setdefault(
                wid,
                {
                    "canonical_work_id": wid,
                    "composer": str(row.get("composer", "")),
                    "title": str(row.get("title", "")),
                    "xml_rels": set(),
                },
            )
            rel = str(row.get("source_score_id", "")).strip()
            if rel:
                entry["xml_rels"].add(rel)  # type: ignore[attr-defined]

        # Also pull any repeat-variant xml_scores in `excluded_overlap` for those same works
        protected_wids = set(work_scores.keys())
        for row in data.get("rows", []):
            wid = str(row.get("canonical_work_id"))
            if wid in protected_wids:
                rel = str(row.get("source_score_id", "")).strip()
                if rel:
                    work_scores[wid]["xml_rels"].add(rel)  # type: ignore[attr-defined]

        protected_works: List[Dict[str, object]] = []
        ref_index: Dict[Tuple[int, bytes], List[Tuple[int, int]]] = defaultdict(list)

        for work_idx, wid in enumerate(sorted(work_scores.keys())):
            info = work_scores[wid]
            protected_works.append(
                {
                    "work_idx": work_idx,
                    "canonical_work_id": wid,
                    "composer": info["composer"],
                    "title": info["title"],
                }
            )
            for rel in sorted(info["xml_rels"]):  # type: ignore[arg-type]
                xml_path = asap_dir / rel
                if not xml_path.is_file():
                    continue
                parsed, err = parse_score_file(xml_path, enforce_sanity=False)
                if parsed is None or err is not None:
                    continue
                for stream_id, pos, gram_bytes in extract_interval_8grams(parsed.notes):
                    ref_index[(stream_id, gram_bytes)].append((work_idx, pos))

        if require_full_coverage and protected_works:
            indexed_work_idxs: Set[int] = set()
            for hits in ref_index.values():
                for w_idx, _ in hits:
                    indexed_work_idxs.add(w_idx)
            missing_works = [
                str(w["canonical_work_id"])
                for w in protected_works
                if int(w["work_idx"]) not in indexed_work_idxs
            ]
            if missing_works:
                raise RuntimeError(
                    f"Incomplete AntiLeakageGate 8-gram index: {len(missing_works)}/{len(protected_works)} "
                    f"protected works lack usable XML fingerprints (e.g. {missing_works[:5]}). "
                    f"Verify --asap-dir ({asap_dir}) and --manifest ({manifest_path})."
                )

        return cls(protected_works=protected_works, ref_index=dict(ref_index))

    def check_metadata(
        self,
        composer: str,
        title: str,
        extra_texts: Sequence[str] = (),
    ) -> Optional[str]:
        """Layer 1 check: return matched `canonical_work_id` if metadata matches denylist."""
        cand_comp_norm = _norm_text(composer)
        cand_surname = _canonical_surname(composer)
        joined_text = _build_text_variants(
            _norm_text(" ".join([composer, title, *extra_texts]))
        )
        title_only = _build_text_variants(_norm_text(" ".join([title, *extra_texts])))

        for wid, prot_comp, patterns in self._meta_rules:
            # Check composer compatibility: either composer surname matches, or appears in title/extra,
            # or candidate composer is missing/unknown and a highly specific catalogue ID appears.
            comp_match = (
                (cand_surname == prot_comp and bool(prot_comp))
                or (bool(prot_comp) and _token_present(cand_comp_norm, prot_comp))
                or (bool(prot_comp) and _token_present(title_only, prot_comp))
            )

            for tup in patterns:
                # Unique work tokens (e.g. `islamey`, `bwv 858`) can block even without composer string
                is_unique_id = any(
                    tok in _UNIQUE_TITLE_TOKENS or tok.startswith("bwv ") or tok.startswith("d ") or tok.startswith("s ")
                    for tok in tup
                )
                if not comp_match and not (not cand_surname and is_unique_id):
                    continue
                if all(_token_present(joined_text, tok) for tok in tup):
                    return wid
        return None

    def check_content(self, notes: Sequence[ScoreNote]) -> Optional[Tuple[str, str]]:
        """Layer 2 check: return `(canonical_work_id, reason)` if 8-gram overlap exceeds threshold."""
        grams = extract_interval_8grams(notes)
        if not grams:
            return None

        distinct_grams: Dict[int, Set[Tuple[int, bytes]]] = defaultdict(set)
        diag_positions: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)

        for stream_id, cand_pos, gram_bytes in grams:
            matches = self.ref_index.get((stream_id, gram_bytes))
            if not matches:
                continue
            for work_idx, ref_pos in matches:
                distinct_grams[work_idx].add((stream_id, gram_bytes))
                diag_positions[(work_idx, stream_id, cand_pos - ref_pos)].append(cand_pos)

        for work_idx, gram_set in distinct_grams.items():
            if len(gram_set) >= 12:
                wid = str(self.protected_works[work_idx]["canonical_work_id"])
                return wid, f"distinct_hits={len(gram_set)}"

        for (work_idx, stream_id, _diag), pos_list in diag_positions.items():
            uniq_pos = sorted(set(pos_list))
            if len(uniq_pos) < 3:
                continue
            # Split diagonal into local runs (gaps <= 12 onset groups) so unrelated distant
            # arpeggio hits on the same random diagonal do not combine into a fake span.
            run_start = uniq_pos[0]
            run_count = 1
            for prev_p, cur_p in zip(uniq_pos, uniq_pos[1:]):
                if cur_p - prev_p <= 12:
                    run_count += 1
                    span_groups = (cur_p - run_start) + 9
                    if run_count >= 3 and span_groups >= 24:
                        wid = str(self.protected_works[work_idx]["canonical_work_id"])
                        return wid, f"collinear={run_count}_span={span_groups}_stream={stream_id}"
                else:
                    run_start = cur_p
                    run_count = 1

        return None

    def check(
        self,
        composer: str,
        title: str,
        notes: Sequence[ScoreNote],
        extra_texts: Sequence[str] = (),
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Run Layer 1 + Layer 2 gate. Returns `(blocked, layer, detail)`."""
        l1 = self.check_metadata(composer, title, extra_texts=extra_texts)
        if l1 is not None:
            return True, "layer1_metadata", l1
        l2 = self.check_content(notes)
        if l2 is not None:
            return True, "layer2_fingerprint", f"{l2[0]} ({l2[1]})"
        return False, None, None


# ---------------------------------------------------------------------------
# Multiprocessing worker & pipeline orchestration
# ---------------------------------------------------------------------------

_WORKER_GATE: Optional[AntiLeakageGate] = None


def _init_worker(gate: AntiLeakageGate) -> None:
    global _WORKER_GATE
    _WORKER_GATE = gate


def _process_candidate(cand: PdmxCandidate) -> Tuple[str, str, Optional[dict]]:
    """Worker entrypoint: run Stage B parse/sanity and Stage C anti-leakage on one candidate."""
    parsed, err = parse_score_file(cand.mxl_path, enforce_sanity=True)
    if parsed is None or err is not None:
        return "reject_b", err or "unknown_parse_error", None

    gate = _WORKER_GATE
    if gate is not None:
        blocked, layer, detail = gate.check(
            cand.composer,
            cand.title,
            parsed.notes,
            extra_texts=(cand.song_name, cand.subtitle, cand.artist_name),
        )
        if blocked:
            return (
                "quarantine",
                layer or "anti_leakage",
                {
                    "score_id": cand.score_id,
                    "composer": cand.composer,
                    "title": cand.title,
                    "layer": layer,
                    "detail": detail,
                },
            )

    # Compact content hash for exact musical duplicate removal across PDMX re-uploads
    h = hashlib.sha1()
    for n in parsed.notes[:512]:
        h.update(f"{round(n.onset_q, 4)}:{round(n.dur_q, 4)}:{n.pitch};".encode("ascii"))
    content_hash = f"{len(parsed.notes)}:{len(parsed.bars)}:{h.hexdigest()[:16]}"

    record = {
        "score_id": cand.score_id,
        "corpus_source": "pdmx",
        "license_tag": cand.license_tag,
        "license_conflict": False,
        "canonical_work_id": cand.canonical_work_id,
        "composer": cand.composer,
        "title": cand.title,
        "bars": [b.to_compact_list() for b in parsed.bars],
        "notes": [
            [round(n.onset_q, 8), round(n.dur_q, 8), int(n.pitch), int(n.staff), int(n.voice)]
            for n in parsed.notes
        ],
        "_best_arrangement_key": cand.best_arrangement_key,
        "_content_hash": content_hash,
    }
    return "accept", "ok", record


PDMX_SHARDS_MANIFEST_NAME = "pdmx_shards_manifest.json"


def compute_protected_works_fingerprint(
    manifest_path: Path = DEFAULT_ASAP_MANIFEST,
    *,
    splits: Tuple[str, ...] = ("heldout_eval", "internal_dev"),
) -> str:
    """Deterministic SHA-256 fingerprint of protected works & score IDs in `asap_splits_manifest.json`."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    target_splits = set(splits)
    work_scores: Dict[str, Set[str]] = {}
    for row in data.get("rows", []):
        if row.get("split") in target_splits:
            wid = str(row["canonical_work_id"])
            s = work_scores.setdefault(wid, set())
            rel = str(row.get("source_score_id", "")).strip()
            if rel:
                s.add(rel)
    protected_wids = set(work_scores.keys())
    for row in data.get("rows", []):
        wid = str(row.get("canonical_work_id"))
        if wid in protected_wids:
            rel = str(row.get("source_score_id", "")).strip()
            if rel:
                work_scores[wid].add(rel)
    canonical = [[wid, sorted(work_scores[wid])] for wid in sorted(work_scores.keys())]
    payload = json.dumps({"splits": sorted(target_splits), "works": canonical}, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_pdmx_filter(
    pdmx_dir: Path = DEFAULT_PDMX_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    asap_manifest: Path = DEFAULT_ASAP_MANIFEST,
    asap_dir: Path = DEFAULT_ASAP_DIR,
    max_scores: int = 25000,
    workers: int = 16,
    shard_size: int = 2000,
) -> dict:
    """Run full Stages A -> B -> C PDMX filtering and write sharded `.jsonl.gz` + `filter_report.json`."""
    t0 = time.time()
    pdmx_dir = Path(pdmx_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates, stage_a_stats = stage_a_prefilter_csv(pdmx_dir)
    protected_fp = compute_protected_works_fingerprint(asap_manifest)
    gate = AntiLeakageGate.from_asap_manifest(asap_manifest, asap_dir)

    stage_b_rejects: Counter[str] = Counter()
    quarantine_counts: Counter[str] = Counter()
    quarantine_samples: List[dict] = []
    dedup_skipped = 0

    seen_arrangements: Set[str] = set()
    seen_content_hashes: Set[str] = set()

    shard_files: List[str] = []
    shard_sha256s: Dict[str, str] = {}
    shard_idx = 0
    shard_buf: List[str] = []
    accepted_count = 0
    attempted_count = 0

    def _file_sha256(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as rf:
            for chunk in iter(lambda: rf.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _flush_shard() -> None:
        nonlocal shard_idx, shard_buf
        if not shard_buf:
            return
        fname = f"pdmx_clean_{shard_idx:04d}.jsonl.gz"
        tmp_path = output_dir / f".{fname}.tmp"
        final_path = output_dir / fname
        with gzip.open(tmp_path, "wt", encoding="utf-8") as gz:
            gz.write("\n".join(shard_buf) + "\n")
        tmp_path.replace(final_path)
        shard_files.append(fname)
        shard_sha256s[fname] = _file_sha256(final_path)
        shard_idx += 1
        shard_buf = []

    chunk_size = max(256, min(2048, max(1, max_scores)))
    n_workers = max(1, int(workers))

    def _handle_result(status: str, reason: str, payload: Optional[dict]) -> None:
        nonlocal accepted_count, dedup_skipped
        if status == "reject_b":
            stage_b_rejects[reason] += 1
            return
        if status == "quarantine":
            quarantine_counts[reason] += 1
            if payload is not None and len(quarantine_samples) < 200:
                quarantine_samples.append(payload)
            return
        if status == "accept" and payload is not None:
            if accepted_count >= max_scores:
                return
            arr_key = str(payload.pop("_best_arrangement_key", ""))
            chash = str(payload.pop("_content_hash", ""))
            if (arr_key and arr_key in seen_arrangements) or (chash and chash in seen_content_hashes):
                dedup_skipped += 1
                return
            if arr_key:
                seen_arrangements.add(arr_key)
            if chash:
                seen_content_hashes.add(chash)

            shard_buf.append(json.dumps(payload, separators=(",", ":")))
            accepted_count += 1
            if len(shard_buf) >= shard_size:
                _flush_shard()

    if n_workers == 1:
        _init_worker(gate)
        for cand in candidates:
            if accepted_count >= max_scores:
                break
            attempted_count += 1
            status, reason, payload = _process_candidate(cand)
            _handle_result(status, reason, payload)
    else:
        with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=(gate,)) as pool:
            for start in range(0, len(candidates), chunk_size):
                if accepted_count >= max_scores:
                    break
                batch = candidates[start : start + chunk_size]
                attempted_count += len(batch)
                for status, reason, payload in pool.map(_process_candidate, batch):
                    _handle_result(status, reason, payload)
                    if accepted_count >= max_scores:
                        break

    _flush_shard()

    shards_manifest = {
        "schema_version": 1,
        "protected_manifest_sha256": protected_fp,
        "protected_works_count": len(gate.protected_works),
        "accepted": accepted_count,
        "shards": shard_files,
        "shard_sha256s": shard_sha256s,
    }
    inv_tmp = output_dir / f".{PDMX_SHARDS_MANIFEST_NAME}.tmp"
    inv_tmp.write_text(json.dumps(shards_manifest, indent=2), encoding="utf-8")
    inv_tmp.replace(output_dir / PDMX_SHARDS_MANIFEST_NAME)

    report = {
        "schema_version": 1,
        "pdmx_dir": str(pdmx_dir),
        "output_dir": str(output_dir),
        "protected_manifest_sha256": protected_fp,
        "max_scores": int(max_scores),
        "workers": int(n_workers),
        "elapsed_sec": round(time.time() - t0, 2),
        "stage_a": stage_a_stats,
        "stage_b": {
            "attempted": attempted_count,
            "rejected_total": int(sum(stage_b_rejects.values())),
            "reject_reasons": dict(stage_b_rejects),
        },
        "stage_c_anti_leakage": {
            "protected_works_count": len(gate.protected_works),
            "quarantined_total": int(sum(quarantine_counts.values())),
            "quarantine_by_layer": dict(quarantine_counts),
            "quarantine_samples": quarantine_samples,
        },
        "dedup_skipped": dedup_skipped,
        "summary": {
            "accepted": accepted_count,
            "rejected": int(stage_a_stats.get("total_rows", 0) - stage_a_stats.get("passed_stage_a", 0))
            + int(sum(stage_b_rejects.values())),
            "quarantined": int(sum(quarantine_counts.values())),
            "shards": shard_files,
        },
    }
    (output_dir / "filter_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def resolve_pdmx_shards(
    output_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
) -> List[Path]:
    """Return the exact shard paths listed in `pdmx_shards_manifest.json`, enforcing anti-leakage fingerprint match."""
    output_dir = Path(output_dir)
    inv_path = output_dir / PDMX_SHARDS_MANIFEST_NAME
    if not inv_path.is_file():
        raise FileNotFoundError(
            f"Missing PDMX shard inventory {inv_path}; rerun pdmx_filter to generate a manifest-bound inventory."
        )
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    if manifest_path is not None:
        expected_fp = compute_protected_works_fingerprint(Path(manifest_path))
        actual_fp = str(inv.get("protected_manifest_sha256", ""))
        if actual_fp != expected_fp:
            raise ValueError(
                f"PDMX shard inventory fingerprint mismatch ({actual_fp[:12]} != {expected_fp[:12]}) "
                f"against active split manifest {manifest_path}. Refusing to load potentially leaky shards."
            )
    shard_names = inv.get("shards")
    if not isinstance(shard_names, list):
        raise ValueError(f"Invalid `shards` entry in {inv_path}")
    expected_hashes = inv.get("shard_sha256s")
    if not isinstance(expected_hashes, dict):
        raise ValueError(f"Missing `shard_sha256s` integrity map in {inv_path}")
    paths: List[Path] = []
    for name in shard_names:
        sname = str(name)
        sp = output_dir / sname
        if not sp.is_file():
            raise FileNotFoundError(f"PDMX shard listed in {inv_path} is missing: {sp}")
        exp_h = expected_hashes.get(sname)
        if not exp_h:
            raise ValueError(f"Missing SHA-256 entry for shard {sname} in {inv_path}")
        h = hashlib.sha256()
        with open(sp, "rb") as rf:
            for chunk in iter(lambda: rf.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != str(exp_h):
            raise ValueError(
                f"PDMX shard {sp} SHA-256 mismatch ({h.hexdigest()[:12]} != {str(exp_h)[:12]}); "
                f"shard may have been partially overwritten by an interrupted rebuild."
            )
        paths.append(sp)
    return paths


def load_pdmx_clean_scores(
    output_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
) -> Iterable[Tuple[dict, List[ScoreBar], List[ScoreNote]]]:
    """Stream `(meta_dict, bars, notes)` strictly from manifest-verified shards under `output_dir`."""
    for shard in resolve_pdmx_shards(output_dir, manifest_path=manifest_path):
        with gzip.open(shard, "rt", encoding="utf-8") as gz:
            for line in gz:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                bars = clean_spurious_short_ts_bars(
                    [ScoreBar(float(b[0]), float(b[1]), int(b[2]), int(b[3])) for b in rec["bars"]]
                )
                notes = [
                    ScoreNote(float(n[0]), float(n[1]), int(n[2]), int(n[3]), int(n[4]))
                    for n in rec["notes"]
                ]
                yield rec, bars, notes


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def test_anti_leakage_gate(
    manifest_path: Path = DEFAULT_ASAP_MANIFEST,
    asap_dir: Path = DEFAULT_ASAP_DIR,
) -> dict:
    """Self-test: transpose a held-out `(n)ASAP` score by +3 semitones, rename its title,
    and assert Layer 2 fingerprint gate blocks it while Layer 1 does not trigger on the fake title.
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    heldout_row = next(r for r in manifest["rows"] if r["split"] == "heldout_eval")
    xml_path = Path(asap_dir) / heldout_row["source_score_id"]

    parsed, err = parse_score_file(xml_path, enforce_sanity=True)
    assert parsed is not None and err is None, f"Failed to parse heldout score {xml_path}: {err}"

    transposed = transpose_parsed_score(parsed, semitones=3)
    gate = AntiLeakageGate.from_asap_manifest(manifest_path, asap_dir)

    fake_composer = "Anonymous Arranger"
    fake_title = "Completely Unrelated Original Waltz No. 999"

    # Layer 1 must NOT trigger on the disguised metadata
    l1_hit = gate.check_metadata(fake_composer, fake_title)
    assert l1_hit is None, f"Expected Layer 1 miss on disguised metadata, got {l1_hit}"

    # Layer 2 MUST block the +3-semitone transposed score
    blocked, layer, detail = gate.check(fake_composer, fake_title, transposed.notes)
    assert blocked, "Expected AntiLeakageGate to block +3 semitone transposed held-out score!"
    assert layer == "layer2_fingerprint", f"Expected layer2_fingerprint block, got {layer} ({detail})"

    return {
        "tested_work": heldout_row["canonical_work_id"],
        "source_score_id": heldout_row["source_score_id"],
        "parsed_notes": len(parsed.notes),
        "parsed_bars": len(parsed.bars),
        "blocked": blocked,
        "layer": layer,
        "detail": detail,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Filter & deduplicate PDMX into clean solo-piano cache.")
    p.add_argument("--pdmx-dir", type=Path, default=DEFAULT_PDMX_DIR, help="Path to PDMX dataset root.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for shards & report.")
    p.add_argument("--asap-manifest", type=Path, default=DEFAULT_ASAP_MANIFEST, help="Path to ASAP splits manifest.")
    p.add_argument("--asap-dir", type=Path, default=DEFAULT_ASAP_DIR, help="Path to ASAP dataset root.")
    p.add_argument("--max-scores", type=int, default=25000, help="Maximum accepted scores to write.")
    p.add_argument("--workers", type=int, default=16, help="Multiprocessing worker count.")
    p.add_argument("--shard-size", type=int, default=2000, help="Scores per .jsonl.gz shard.")
    p.add_argument("--self-test", action="store_true", help="Run anti-leakage self-test and exit.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    if args.self_test:
        res = test_anti_leakage_gate(args.asap_manifest, args.asap_dir)
        print(json.dumps(res, indent=2))
        return

    report = run_pdmx_filter(
        pdmx_dir=args.pdmx_dir,
        output_dir=args.output_dir,
        asap_manifest=args.asap_manifest,
        asap_dir=args.asap_dir,
        max_scores=args.max_scores,
        workers=args.workers,
        shard_size=args.shard_size,
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

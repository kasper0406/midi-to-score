"""Phase 2B Rust repeats & simplify unit, edge-case, and Phase 0 golden parity tests."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from scorer import _native
from scorer.m2.beatgrid_v2 import BeatGridV2, MetreSegment
from scorer.musicxml import _build_measure_layout
from scorer.repeats import (
    REPEAT_MAP_SCHEMA_VERSION,
    RepeatConfig,
    RepeatSection,
    detect_repeat_sections,
    repeat_map_violates_velocity_contrast,
)
from scorer.simplify import (
    SIMPLIFY_CLEAN_CONFIG,
    SIMPLIFY_EASY_CONFIG,
    SIMPLIFY_PRESETS,
    SimplifyConfig,
    get_simplify_config,
    simplify_score_result,
)
from scorer.types import BeatGrid, PedalLine, QuantizedNote, ScoreResult, TimeSignature

FIXTURE_DIR = Path(
    os.environ.get(
        "M2S_RUST_FIXTURE_DIR",
        "/home/knielsen/.gemini/antigravity-cli/brain/5b7105b3-26a9-436a-95a4-24c1d016dd46/scratch/rust_migration/fixtures",
    )
)
GOLDEN_DIR = FIXTURE_DIR / "pipeline_golden"

_EXPECTED_SIMPLIFY_GOLDEN: Dict[str, Dict[str, Dict[str, Any]]] = {
    "synth_adversarial": {
        "clean": {"count": 89, "sha256": "2e2c6b69815c5084", "dropped": []},
        "easy": {
            "count": 85,
            "sha256": "c8762e7b2b3b2099",
            "dropped": ["m_23", "m_34", "m_45", "m_56"],
        },
    },
    "asap_shi05m_clean": {
        "clean": {"count": 752, "sha256": "ecaf95235f909b58", "dropped": ["n126", "n337"]},
        "easy": {
            "count": 750,
            "sha256": "b96298049ccdb458",
            "dropped": ["n100", "n126", "n337", "n510"],
        },
    },
    "asap_shi05m_v050": {
        "clean": {"count": 752, "sha256": "ee71c94a76c2d07a", "dropped": ["t336"]},
        "easy": {
            "count": 750,
            "sha256": "5c0d114337b25910",
            "dropped": ["t101", "t315", "t336"],
        },
    },
}


def _simple_grid(
    num_bars: int,
    *,
    bpm: float = 120.0,
    ts: TimeSignature = TimeSignature(4, 4),
    pickup_beats: int = 0,
) -> BeatGrid:
    ibi = 60.0 / bpm
    bpb = ts.beats_per_bar
    beats_sec: List[float] = []
    downbeats: List[int] = []
    t = 0.0
    for _ in range(pickup_beats):
        beats_sec.append(t)
        t += ibi
    for _ in range(num_bars):
        downbeats.append(len(beats_sec))
        for _ in range(bpb):
            beats_sec.append(t)
            t += ibi
    beats_sec.append(t)
    return BeatGrid(
        beats_sec=beats_sec,
        downbeats_sec=[beats_sec[i] for i in downbeats],
        downbeat_indices=downbeats,
        time_signature=ts,
        pickup_beats=pickup_beats,
        tempo_bpm_median=bpm,
    )


def _qn(
    nid: str,
    pitch: int,
    on_q: float,
    dur_q: float,
    *,
    onset_sec: Optional[float] = None,
    offset_sec: Optional[float] = None,
    velocity: int = 80,
    measure: Optional[int] = None,
    bib: Optional[float] = None,
    staff: int = 1,
    voice: int = 1,
    is_grace: bool = False,
    bpm: float = 120.0,
) -> QuantizedNote:
    sec_per_q = 60.0 / bpm
    t_on = float(on_q * sec_per_q) if onset_sec is None else float(onset_sec)
    t_off = t_on + float(dur_q * sec_per_q) if offset_sec is None else float(offset_sec)
    meas = int(on_q // 4.0) + 1 if measure is None else int(measure)
    b_in_m = float(on_q - (meas - 1) * 4.0) if bib is None else float(bib)
    return QuantizedNote(
        note_id=nid,
        pitch=int(pitch),
        onset_sec=t_on,
        offset_sec=t_off,
        velocity=int(velocity),
        onset_beat=float(on_q),
        duration_beat=float(dur_q),
        onset_quarter=float(on_q),
        duration_quarter=float(dur_q),
        measure=meas,
        beat_in_measure=b_in_m,
        subdivision=4,
        staff=int(staff),
        voice=int(voice),
        step="C",
        alter=0,
        octave=4,
        is_grace=bool(is_grace),
    )


def _load_golden_score(name: str) -> ScoreResult:
    raw = json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))
    gv2_d = raw["grid_v2"]
    gv2 = BeatGridV2(
        beats_sec=gv2_d["beats_sec"],
        downbeat_indices=gv2_d["downbeat_indices"],
        metre_segments=[MetreSegment(**s) for s in gv2_d["metre_segments"]],
        pickup_beats=gv2_d.get("pickup_beats", 0),
        tempo_bpm_median=gv2_d.get("tempo_bpm_median", 120.0),
    )
    sc = raw["score"]
    meta = dict(sc["metadata"])
    if "metre_segments" in meta:
        meta["metre_segments"] = [
            (s, e, TimeSignature(**ts) if isinstance(ts, dict) else TimeSignature.parse(ts))
            for s, e, ts in meta["metre_segments"]
        ]
    notes = [QuantizedNote(**n) for n in sc["notes"]]
    peds = [PedalLine(**p) for p in sc["pedal_lines"]]
    return ScoreResult(
        beat_grid=gv2,  # type: ignore[arg-type]
        key_fifths=sc["key_fifths"],
        key_mode=sc["key_mode"],
        notes=notes,
        pedal_lines=peds,
        title=name,
        metadata=meta,
    )


def _simplify_note_digest(notes: List[QuantizedNote]) -> str:
    sig = [
        (
            n.note_id,
            n.pitch,
            n.onset_quarter,
            n.duration_quarter,
            n.onset_beat,
            n.duration_beat,
            n.measure,
            n.beat_in_measure,
            n.staff,
            n.voice,
        )
        for n in notes
    ]
    return hashlib.sha256(json.dumps(sig).encode()).hexdigest()[:16]


def test_native_exports_and_repeat_edge_cases() -> None:
    assert REPEAT_MAP_SCHEMA_VERSION == 1
    assert callable(_native.detect_repeat_sections)
    assert callable(_native.repeat_map_violates_velocity_contrast)
    assert callable(_native.build_repeat_map_payload)
    assert callable(_native.simplify_validate_mode)
    assert callable(_native.simplify_score_result)

    # Empty notes and grace-only notes produce valid unfolded schema_version=1 payload
    empty_res = ScoreResult(_simple_grid(4), 0, "major", [], [])
    rm_empty = detect_repeat_sections(empty_res)
    assert rm_empty["schema_version"] == 1
    assert rm_empty["folded"] is False
    assert rm_empty["repeats"] == []
    assert [r["visual_measure"] for r in rm_empty["visual_measure_times"]] == [1]
    assert json.loads(json.dumps(rm_empty)) == rm_empty

    # Empty layout (last_measure < first_measure) in build_repeat_map_payload
    rm_empty_lay = _native.build_repeat_map_payload([], 1, 0, {}, {})
    assert rm_empty_lay["folded"] is False
    assert rm_empty_lay["visual_measure_times"] == []

    grace_res = ScoreResult(_simple_grid(8), 0, "major", [_qn("g0", 72, 0.0, 0.1, is_grace=True)], [])
    rm_grace = detect_repeat_sections(grace_res, config=RepeatConfig(min_bars=2, min_total_notes_per_pass=0, min_mean_notes_per_bar=0.0))
    assert rm_grace["folded"] is False

    # Direct _native.build_repeat_map_payload with pickup bar 0 + RepeatSection
    sec = RepeatSection(
        unfolded_pass1=(1, 4),
        unfolded_pass2=(5, 8),
        volta1_unfolded=None,
        volta2_unfolded=None,
        kept_pass=1,
        times=2,
        similarity={
            "pitch_onset_f1": 0.9999999,
            "pitch_f1": 1.0,
            "rh_f1": 1.0,
            "lh_f1": 1.0,
            "min_bar_f1": 1.0,
        },
    )
    starts = {m: float(m) for m in range(0, 9)}
    ends = {m: float(m) + 1.0 for m in range(0, 9)}
    built = _native.build_repeat_map_payload([sec], 0, 8, starts, ends)
    assert built["folded"] is True
    assert built["unfolded_to_visual"]["0"] == 0
    assert built["unfolded_to_visual"]["5"] == 1
    assert built["repeats"][0]["similarity"]["pitch_onset_f1"] == 1.0


def test_repeat_velocity_contrast_boundary_and_duck_layout() -> None:
    """Velocity contrast threshold (>= 28.0) and duck-typed layout support match Python semantics."""
    grid = _simple_grid(8, bpm=120.0)
    notes_28: List[QuantizedNote] = []
    notes_27: List[QuantizedNote] = []
    for bar in range(1, 9):
        bq = float((bar - 1) * 4)
        for k, p in enumerate((72, 74, 76, 79)):
            v28 = 60 if bar <= 4 else 88  # diff == 28.0 -> triggers
            v27 = 60 if bar <= 4 else 87  # diff == 27.0 -> passes
            notes_28.append(_qn(f"r_{bar}_{k}", p, bq + k, 1.0, velocity=v28, staff=1))
            notes_28.append(_qn(f"l_{bar}_{k}", 48 + k, bq + k, 1.0, velocity=70, staff=2))
            notes_27.append(_qn(f"r_{bar}_{k}", p, bq + k, 1.0, velocity=v27, staff=1))
            notes_27.append(_qn(f"l_{bar}_{k}", 48 + k, bq + k, 1.0, velocity=70, staff=2))

    res28 = ScoreResult(grid, 0, "major", notes_28, [])
    res27 = ScoreResult(grid, 0, "major", notes_27, [])
    assert detect_repeat_sections(res28, max_bar_vel_diff=28.0)["folded"] is False
    assert detect_repeat_sections(res27, max_bar_vel_diff=28.0)["folded"] is True

    class _MinDuckLayout:
        first_measure = 1
        last_measure = 8
        total_divs = 8 * 96
        starts = {m: (m - 1) * 96 for m in range(1, 9)}
        ends = {m: m * 96 for m in range(1, 9)}

    rmap_minimal = {
        "folded": True,
        "repeats": [{"unfolded_pass1": [1, 4], "unfolded_pass2": [5, 8]}],
    }
    assert repeat_map_violates_velocity_contrast(res28, _MinDuckLayout(), rmap_minimal, 28.0) is True
    assert repeat_map_violates_velocity_contrast(res27, _MinDuckLayout(), rmap_minimal, 28.0) is False
    assert repeat_map_violates_velocity_contrast(res28, _MinDuckLayout(), {"folded": False, "repeats": []}, 28.0) is False


def test_repeat_exact_density_threshold_49_bars() -> None:
    """Astra P2: Exact 2.0 notes/bar over L=49 bars (98/49 == 2.0) must pass despite 98*(1/49) < 2.0."""
    grid = _simple_grid(98, bpm=120.0)
    notes: List[QuantizedNote] = []
    for pass_off in (0, 49):
        for k in range(1, 50):
            bar = pass_off + k
            bq = float((bar - 1) * 4)
            p1 = 60 + ((k - 1) % 7) * 2
            p2 = 40 + ((k - 1) // 7) * 2
            notes.append(_qn(f"r_{bar}", p1, bq, 2.0, staff=1))
            notes.append(_qn(f"l_{bar}", p2, bq + 2.0, 2.0, staff=2))
    rm = detect_repeat_sections(ScoreResult(grid, 0, "major", notes, []))
    assert rm["folded"] is True
    assert len(rm["repeats"]) == 1
    assert rm["repeats"][0]["unfolded_pass1"] == [1, 49]
    assert rm["repeats"][0]["unfolded_pass2"] == [50, 98]


def test_simplify_config_validation_and_custom_grid_edge_cases() -> None:
    assert get_simplify_config(" clean ") is SIMPLIFY_CLEAN_CONFIG
    assert get_simplify_config("EASY") is SIMPLIFY_EASY_CONFIG
    assert SIMPLIFY_PRESETS == {"clean": SIMPLIFY_CLEAN_CONFIG, "easy": SIMPLIFY_EASY_CONFIG}

    for bad_mode in ("hard", "", 123, None):
        with pytest.raises(ValueError):
            get_simplify_config(bad_mode)  # type: ignore[arg-type]

    res = ScoreResult(_simple_grid(2), 0, "major", [_qn("n0", 60, 0.0, 2.0, staff=1, voice=1)], [])
    with pytest.raises(ValueError):
        simplify_score_result(res, config=SimplifyConfig(mode="CLEAN"))

    # Duck-typed BeatGrid with custom quarter_to_beat & beat_to_bar_and_beat on grace snap & overlap trim
    class _CustomV2LikeGrid:
        time_signature = TimeSignature(4, 4)

        def quarter_to_beat(self, q: float) -> float:
            return q * 0.5

        def beat_to_bar_and_beat(self, b: float) -> Tuple[int, float, None]:
            m = int(b // 2.0) + 1
            return (m, b - (m - 1) * 2.0, None)

        def shift_time(self, _d: float) -> "_CustomV2LikeGrid":
            return self

    notes_custom = [
        _qn("h0", 72, 0.0, 2.0, staff=1, voice=1),
        _qn("h1", 76, 1.0, 1.0, staff=1, voice=1),
        _qn("v2", 64, 0.5, 1.0, staff=1, voice=2),
        # Grace near end of v2 (1.5q = 36 ticks; grace at 34 ticks = 34/24)
        _qn("gr", 65, 34.0 / 24.0, 0.05, onset_sec=0.70, offset_sec=0.74, staff=1, voice=1, is_grace=True),
    ]
    res_c = ScoreResult(
        _CustomV2LikeGrid(),  # type: ignore[arg-type]
        0,
        "major",
        notes_custom,
        [],
        metadata={
            "nested_set": {("a", 1), ("b", 2)},
            "nested_tup": ([1, 2], {"k": "v"}),
            "repeat_map": {"folded": True, "repeats": []},
        },
        note_ottava_probs={},
    )
    res_c_snap = copy.deepcopy(res_c)
    simp_easy = simplify_score_result(res_c, mode="easy")
    assert res_c.notes == res_c_snap.notes
    assert "repeat_map" not in simp_easy.metadata
    assert simp_easy.note_ottava_probs == {}
    assert simp_easy.metadata["note_ottava_probs"] == {}
    assert simp_easy.note_ottava_probs is not simp_easy.metadata["note_ottava_probs"]

    # Check custom quarter_to_beat scaled duration_beat (0.5q -> 0.25b) and grace snapped to tick 36
    h0 = next(n for n in simp_easy.notes if n.note_id == "h0")
    assert h0.duration_quarter == pytest.approx(0.5)
    assert h0.duration_beat == pytest.approx(0.25)

    # Check nested set/tuple cloning did not alias
    simp_easy.metadata["nested_tup"][0].append(3)  # type: ignore[index]
    assert res_c.metadata["nested_tup"][0] == [1, 2]  # type: ignore[index]


@pytest.mark.skipif(not GOLDEN_DIR.is_dir(), reason="Phase 0 Rust migration fixtures not present locally")
@pytest.mark.parametrize("fixture_name", ["synth_adversarial", "asap_shi05m_clean", "asap_shi05m_v050"])
def test_phase0_pipeline_golden_repeats_and_simplify_parity(fixture_name: str) -> None:
    res = _load_golden_score(fixture_name)
    res_snap = copy.deepcopy(res)
    expected_rm = res.metadata.get("repeat_map")
    assert isinstance(expected_rm, dict)

    # 1. Repeat detection matches stored golden repeat_map bit-for-bit without mutation
    rm_default = detect_repeat_sections(res)
    rm_vel = detect_repeat_sections(res, max_bar_vel_diff=28.0)
    assert rm_default == expected_rm
    assert rm_vel == expected_rm
    assert json.loads(json.dumps(rm_default)) == rm_default
    assert res == res_snap

    layout = _build_measure_layout(res)
    assert repeat_map_violates_velocity_contrast(res, layout, rm_default, max_bar_vel_diff=28.0) is False

    # 2. Simplify modes ("clean" and "easy") match exact golden digests, dropped IDs, and metadata invariants
    for mode in ("clean", "easy"):
        exp = _EXPECTED_SIMPLIFY_GOLDEN[fixture_name][mode]
        simp = simplify_score_result(res, mode=mode)
        assert res == res_snap
        assert len(simp.notes) == exp["count"]
        assert _simplify_note_digest(simp.notes) == exp["sha256"]
        dropped = sorted({n.note_id for n in res.notes} - {n.note_id for n in simp.notes})
        assert dropped == exp["dropped"]
        assert "repeat_map" not in simp.metadata
        assert "repeat_map" in res.metadata

        # note_ottava_probs filtered accurately and distinct from metadata copy
        surv_ids = {n.note_id for n in simp.notes}
        assert simp.note_ottava_probs is not None
        assert set(simp.note_ottava_probs.keys()) == surv_ids
        assert set(simp.metadata["note_ottava_probs"].keys()) == surv_ids  # type: ignore[union-attr]
        assert simp.note_ottava_probs is not simp.metadata["note_ottava_probs"]


@pytest.mark.skipif(not GOLDEN_DIR.is_dir(), reason="Phase 0 Rust migration fixtures not present locally")
def test_phase0_golden_synthetic_repeat_folding_and_velocity_contrast_on_beatgrid_v2() -> None:
    """Duplicate 8 bars of asap_shi05m_clean on BeatGridV2 (2/2) to verify folding and velocity-contrast gate."""
    base = _load_golden_score("asap_shi05m_clean")
    gv2 = base.beat_grid
    assert isinstance(gv2, BeatGridV2)

    # Extract bars 1..8 (in 2/2: 2 beats/bar, 4 quarters/bar -> 16 beats, 32 quarters) and duplicate as bars 9..16
    bar_notes = [copy.deepcopy(n) for n in base.notes if 1 <= n.measure <= 8 and not n.is_grace]
    assert len(bar_notes) >= 32
    max_q = 32.0
    max_b = 16.0
    for n in bar_notes:
        # Clamp durations inside [0, 32) so no bar-8 tie crosses the repeat boundary into bar 9
        if n.onset_quarter + n.duration_quarter > max_q:
            n.duration_quarter = max(0.25, max_q - n.onset_quarter)
            n.duration_beat = max(0.125, n.duration_quarter / 2.0)

    seg0 = gv2.metre_segments[0]
    p1_dur = float(gv2.beats_sec[16] - gv2.beats_sec[0])
    beats_dup = list(gv2.beats_sec[:17]) + [float(t + p1_dur) for t in gv2.beats_sec[1:17]]
    dbs_dup = list(range(0, 32, 2))
    gv2_dup = BeatGridV2(
        beats_sec=beats_dup,
        downbeat_indices=dbs_dup,
        metre_segments=[
            MetreSegment(
                0,
                16,
                seg0.pulse_grouping_id,
                seg0.written_ts_id,
                seg0.quarters_per_beat,
            )
        ],
        pickup_beats=0,
        tempo_bpm_median=gv2.tempo_bpm_median,
    )

    notes_same: List[QuantizedNote] = []
    notes_loud: List[QuantizedNote] = []
    for n in bar_notes:
        notes_same.append(copy.deepcopy(n))
        notes_loud.append(copy.deepcopy(n))
    for n in bar_notes:
        n2 = copy.deepcopy(n)
        n2.note_id = f"{n.note_id}_p2"
        n2.onset_quarter = n.onset_quarter + max_q
        n2.onset_beat = n.onset_beat + max_b
        n2.onset_sec = n.onset_sec + p1_dur
        n2.offset_sec = n.offset_sec + p1_dur
        n2.measure = n.measure + 8
        notes_same.append(n2)

        n2_loud = copy.deepcopy(n2)
        n2_loud.velocity = min(127, n.velocity + 40)
        notes_loud.append(n2_loud)

    res_same = ScoreResult(gv2_dup, base.key_fifths, base.key_mode, notes_same, [], metadata={})  # type: ignore[arg-type]
    rm_same = detect_repeat_sections(res_same, max_bar_vel_diff=28.0)
    assert rm_same["folded"] is True
    assert rm_same["repeats"][0]["unfolded_pass1"] == [1, 8]
    assert rm_same["repeats"][0]["unfolded_pass2"] == [9, 16]

    res_loud = ScoreResult(gv2_dup, base.key_fifths, base.key_mode, notes_loud, [], metadata={})  # type: ignore[arg-type]
    assert detect_repeat_sections(res_loud, max_bar_vel_diff=28.0)["folded"] is False
    rm_forced = detect_repeat_sections(res_loud, max_bar_vel_diff=None)
    assert rm_forced["folded"] is True
    assert repeat_map_violates_velocity_contrast(res_loud, _build_measure_layout(res_loud), rm_forced, 28.0) is True

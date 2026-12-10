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
import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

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
from ..types import AsapPiece, NoteEvent, PedalInterval, ScoreResult
from ..voices import assign_voices_in_staves
from .beat_metre_nnx import (
    load_beat_metre_checkpoint,
    predict_beat_metre,
    refine_grid_with_beat_metre,
    repair_grid_local_octaves_two_pass,
    score_candidate_grid_with_beat_metre,
)
from .beatgrid_v2 import BeatGridV2, MetreSegment, UserOverrideLock, shift_user_locks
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
    prepend_opening_beats_for_notes,
    reconcile_beats_semi_markov,
    reconcile_beats_topk,
    score_beatgrid_under_emissions,
)
from .rerank import (
    RerankConfig,
    beat_sequence_key,
    make_model2_scorer_fn,
    rerank_beatgrids_with_model2,
    select_best_written_scale_sibling,
)
from .splits import canonical_work_id
from .train_model1 import load_model1_checkpoint, predict_piece_model1
from .train_model2 import (
    build_oracle_beatgrid_v2,
    decode_piece_with_model2,
    load_model2_checkpoint,
)
from .vocab import FRAME_HOP_SEC, M1_INPUT_DIM_V7


def score_piece_m2(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    model1,
    model1_extra: dict,
    model2=None,
    beat_metre_model=None,
    topk_rerank: int = 1,
    written_scale_check: bool = False,
    local_octave_repair: bool = False,
    rerank_cfg: Optional[RerankConfig] = None,
    offset_semantics: float = 0.0,
    reconciler_cfg: Optional[ReconcilerConfig] = None,
    locks: Sequence[UserOverrideLock] = (),
    title: str = "",
    composer: str = "",
    trim_silence: bool = True,
    lead_margin_sec: float = DEFAULT_LEAD_MARGIN_SEC,
    tail_margin_sec: float = DEFAULT_TAIL_MARGIN_SEC,
) -> Tuple[ScoreResult, BeatGridV2]:
    """Run the full v0.1.0 neural + semi-Markov reconciler (+ beat-metre + Top-K rerank) pipeline."""
    ordered = sorted(
        sanitize_note_events(notes),
        key=lambda n: (n.onset_sec, n.pitch, n.note_id),
    )
    ordered_p = sorted(
        sanitize_pedal_intervals(pedals),
        key=lambda p: (p.onset_sec, p.offset_sec),
    )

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
        empty_res = ScoreResult(
            beat_grid=empty_grid_v2.to_legacy_beat_grid(),
            key_fifths=0,
            key_mode="major",
            notes=[],
            pedal_lines=[],
            title=title,
            composer=composer,
            metadata={
                "metre_segments": empty_grid_v2.measure_time_signatures(),
                "metre_qpb_segments": [(0, 1, 1.0)],
                "pickup_quarters": 0.0,
                "key_segments": [],
                "tempo_segments": [],
                "measure_map": [],
                "trim_offset_sec": 0.0,
            },
        )
        return empty_res, empty_grid_v2

    cal = model1_extra.get("calibration", {}) if isinstance(model1_extra, dict) else {}
    ev_temp = float(cal.get("event_temp", 1.0))
    ev_bias = cal.get("event_bias", None)
    if reconciler_cfg is None:
        rc_dict = cal.get("reconciler_config")
        if isinstance(rc_dict, dict):
            valid_fields = set(ReconcilerConfig.__dataclass_fields__.keys())
            reconciler_cfg = ReconcilerConfig(**{k: v for k, v in rc_dict.items() if k in valid_fields})
        else:
            reconciler_cfg = ReconcilerConfig()

    use_cluster_per = bool(
        model1 is not None and int(getattr(getattr(model1, "config", None), "input_dim", 0)) >= M1_INPUT_DIM_V7
    )
    x_full = encode_piece_frames(
        work_notes,
        work_pedals,
        offset_semantics=offset_semantics,
        include_cluster_periodicity=use_cluster_per,
    )
    trimmed_horizon_sec = float(len(x_full)) * FRAME_HOP_SEC
    if locks:
        work_locks: Sequence[UserOverrideLock] = shift_user_locks(
            locks, -trim_offset_sec, active_horizon_sec=trimmed_horizon_sec
        )
    else:
        work_locks = ()

    emissions = predict_piece_model1(
        model1,
        x_full,
        batch_size=8,
        event_temp=ev_temp,
        event_bias=np.asarray(ev_bias, dtype=np.float32) if ev_bias else None,
    )

    use_topk = int(topk_rerank) > 1 and (model2 is not None or beat_metre_model is not None)
    if use_topk:
        cand_grids = reconcile_beats_topk(
            emissions, notes=work_notes, k=int(topk_rerank), locks=work_locks, config=reconciler_cfg
        )
    else:
        cand_grids = [reconcile_beats_semi_markov(emissions, locks=work_locks, config=reconciler_cfg)]

    # Backward-extrapolate opening beat(s) when real opening attacks precede beats_sec[0]
    # BEFORE BeatMetre and Model 2 so pickups/sparse intros never collapse onto beat 0.0.
    cand_grids = [prepend_opening_beats_for_notes(g, work_notes, locks=work_locks) for g in cand_grids]

    has_metre_or_phase_lock = any(
        lk.kind in ("downbeat", "beat", "grouping", "written_ts") for lk in work_locks
    )
    bm_scores: Optional[List[float]] = None
    if beat_metre_model is not None:
        refined_cands: List[BeatGridV2] = []
        bm_scores = []
        bm_cache: Dict[bytes, Dict[str, np.ndarray]] = {}
        for g in cand_grids:
            hyp = str(g.debug.get("hypothesis_kind", g.debug.get("hypothesis", "primary")))
            bkey = beat_sequence_key(g.beats_sec)
            bm_preds = bm_cache.get(bkey)
            if bm_preds is None:
                bm_preds = predict_beat_metre(beat_metre_model, work_notes, work_pedals, g.beats_sec, m1_preds=emissions)
                bm_cache[bkey] = bm_preds
            # Preserve explicit grouping/written-scale alternatives and user locks without overwriting them
            if has_metre_or_phase_lock or hyp.startswith("written_ts_") or hyp.startswith("grouping_"):
                g_ref = g
            else:
                g_cur = g
                bm_cur = bm_preds
                if local_octave_repair and hyp == "primary":
                    g_rep, bm_rep, did_repair = repair_grid_local_octaves_two_pass(
                        g_cur,
                        bm_cur,
                        emissions,
                        work_notes,
                        work_pedals,
                        beat_metre_model,
                        reconciler_cfg,
                        locks=work_locks,
                    )
                    if did_repair:
                        g_cur = g_rep
                        bm_cur = bm_rep
                        bm_cache[beat_sequence_key(g_cur.beats_sec)] = bm_cur
                g_ref = refine_grid_with_beat_metre(g_cur, bm_cur, m1_preds=emissions)
                g_ref.debug["dp_score"] = g_cur.debug.get("dp_score", 0.0)
                if "dp_score_per_beat" in g_cur.debug:
                    g_ref.debug["dp_score_per_beat"] = g_cur.debug["dp_score_per_beat"]
                g_ref.debug["hypothesis_kind"] = hyp
                if len(cand_grids) > 1:
                    comp_tot, comp_pb = score_beatgrid_under_emissions(g_ref, emissions, reconciler_cfg)
                    g_ref.debug["comparable_dp_score"] = comp_tot
                    g_ref.debug["comparable_dp_score_per_beat"] = comp_pb
                bm_preds = bm_cur
            # Score the candidate's ACTUAL assigned phase, grouping, written TS, and 1x octave!
            bm_scores.append(score_candidate_grid_with_beat_metre(g_ref, bm_preds))
            refined_cands.append(g_ref)
        cand_grids = refined_cands

    scorer_fn = make_model2_scorer_fn(model2, offset_semantics=offset_semantics) if model2 is not None else None
    if len(cand_grids) > 1 and scorer_fn is not None:
        grid_v2, _diag = rerank_beatgrids_with_model2(
            work_notes,
            work_pedals,
            cand_grids,
            scorer_fn,
            beat_metre_scores=bm_scores,
            config=rerank_cfg if rerank_cfg is not None else RerankConfig(),
        )
    elif len(cand_grids) > 1 and bm_scores is not None:
        best_idx = int(np.argmax(np.asarray(bm_scores, dtype=np.float64)))
        grid_v2 = cand_grids[best_idx]
    else:
        grid_v2 = cand_grids[0]
        if written_scale_check and scorer_fn is not None and not has_metre_or_phase_lock and len(grid_v2.beats_sec) >= 2:
            grid_v2, _wdiag = select_best_written_scale_sibling(
                work_notes,
                work_pedals,
                grid_v2,
                scorer_fn,
                emissions=emissions,
                config=rerank_cfg if rerank_cfg is not None else RerankConfig(),
            )

    # Ensure nonempty ultra-short pieces have a valid beat grid anchor so restored timestamps stay consistent
    if not grid_v2.beats_sec:
        t0 = float(work_notes[0].onset_sec)
        t1 = max(t0 + 0.5, max(float(n.offset_sec) for n in work_notes))
        fb_beats = [float(t) for t in np.arange(t0, t1 + 0.5, 0.5)]
        if len(fb_beats) < 2:
            fb_beats = [t0, t0 + 0.5]
        fb_dbs = list(range(0, len(fb_beats), 4))
        grid_v2 = BeatGridV2(
            beats_sec=fb_beats,
            downbeat_indices=fb_dbs,
            metre_segments=[MetreSegment(0, max(1, len(fb_dbs)), 2, 0, 1.0)],
            pickup_beats=0,
            tempo_bpm_median=120.0,
            beat_confidences=[1.0] * len(fb_beats),
            locks=list(work_locks),
            debug=dict(grid_v2.debug),
        )

    if model2 is not None:
        res, grid_v2 = decode_piece_with_model2(
            model2,
            work_notes,
            work_pedals,
            grid_v2,
            offset_semantics=offset_semantics,
            title=title,
            composer=composer,
            return_effective_grid=True,
        )
    else:
        # Model 1 + Reconciler paired with M1 rule-based downstream stages (clean ablation!)
        legacy_grid = grid_v2.to_legacy_beat_grid()
        staves = assign_staves(work_notes)
        qnotes = quantize_notes(work_notes, work_pedals, legacy_grid, staves)
        legacy_qpb = max(0.0625, float(legacy_grid.time_signature.quarters_per_beat))
        for qn in qnotes:
            meas, bib, seg = grid_v2.beat_to_bar_and_beat(qn.onset_beat)
            qn.onset_quarter = float(grid_v2.beat_to_quarter(qn.onset_beat))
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
        plines = simplify_pedals(work_pedals, grid_v2)
        tempo_segments = estimate_tempo_segments(grid_v2)
        metre_qpb_segments = [
            (int(seg.start_bar), int(seg.end_bar), float(seg.quarters_per_beat))
            for seg in grid_v2.metre_segments
        ]
        res = ScoreResult(
            legacy_grid,
            open_kf,
            open_km,
            qnotes,
            plines,
            title=title,
            composer=composer,
            metadata={
                "metre_segments": grid_v2.measure_time_signatures(),
                "metre_qpb_segments": metre_qpb_segments,
                "pickup_quarters": float(grid_v2.beat_to_quarter(float(grid_v2.pickup_beats))),
                "key_segments": key_segments,
                "tempo_segments": tempo_segments,
            },
        )

    final_bm: Optional[Dict[str, np.ndarray]] = None
    if beat_metre_model is not None and len(grid_v2.beats_sec) > 0:
        final_bkey = beat_sequence_key(grid_v2.beats_sec)
        final_bm = bm_cache.get(final_bkey) if beat_metre_model is not None else None
        if final_bm is None:
            final_bm = predict_beat_metre(
                beat_metre_model,
                work_notes,
                work_pedals,
                grid_v2.beats_sec,
                m1_preds=emissions,
            )

    grid_v2 = grid_v2.shift_time(trim_offset_sec)
    res = restore_score_timestamps(res, trim_offset_sec)
    if isinstance(res.metadata, dict):
        mmap = build_measure_map(res, grid_v2=grid_v2)
        res.metadata["measure_map"] = mmap
        if final_bm is not None and "octave_probs" in final_bm:
            res.metadata["beat_level_confidence"] = build_beat_level_confidence(
                grid_v2, final_bm["octave_probs"], measure_map=mmap
            )
    return res, grid_v2


def run_m2_evaluation(
    *,
    model1_ckpt: Path,
    model2_ckpt: Optional[Path],
    beat_metre_ckpt: Optional[Path] = None,
    topk_rerank: int = 1,
    written_scale_check: bool = False,
    asap_dir: Path,
    maestro_dir: Path,
    v040_cache_dir: Path,
    v040_ckpt_dir: Path,
    output_dir: Path,
    splits: Sequence[str] = ("validation", "test"),
    export_examples_count: int = 5,
    run_oracle_m2_ablation: bool = True,
    finger_release: bool = False,
) -> dict:
    """Evaluate Milestone 2 pipeline on all 120 held-out (n)ASAP pieces (`clean_midi` & audio transcription)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model1, m1_extra = load_model1_checkpoint(model1_ckpt)
    model2 = None
    if model2_ckpt is not None:
        if not Path(model2_ckpt).is_file():
            raise FileNotFoundError(f"Model 2 checkpoint not found: {model2_ckpt}")
        model2 = load_model2_checkpoint(model2_ckpt)[0]
    beat_metre_model = None
    if beat_metre_ckpt is not None:
        if not Path(beat_metre_ckpt).is_file():
            raise FileNotFoundError(f"BeatMetre checkpoint not found: {beat_metre_ckpt}")
        beat_metre_model = load_beat_metre_checkpoint(beat_metre_ckpt)[0]

    anns = load_annotations_json(asap_dir)
    entries = list_asap_entries(
        asap_dir,
        maestro_dir,
        annotations=anns,
        maestro_splits=splits,
        require_audio=True,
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
                beat_metre_model=beat_metre_model,
                topk_rerank=topk_rerank,
                written_scale_check=written_scale_check,
                offset_semantics=sem,
                title=f"{piece.title} (M2 {src})",
                composer=piece.composer,
            )
            dt = time.perf_counter() - t0
            rec = evaluate_score_result(piece, res, input_source=src, runtime_sec=dt)
            records.append(rec)
            results_by_key[(piece.piece_id, src)] = res

            oct_d = compute_beat_octave_diagnostics(piece.beats_sec, grid_v2.beats_sec)
            oct_cls, oct_ratio = classify_piece_tempo_octave(piece.beats_sec, grid_v2.beats_sec)
            met_d = compute_metre_diagnostics(piece.beats_sec, piece.time_signatures, grid_v2)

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
    md_summary = format_markdown_summary(summary)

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

    payload = {
        "run_config": {
            "model1_ckpt": str(model1_ckpt),
            "model2_ckpt": str(model2_ckpt) if model2_ckpt is not None else None,
            "beat_metre_ckpt": str(beat_metre_ckpt) if beat_metre_ckpt is not None else None,
            "topk_rerank": int(topk_rerank),
            "written_scale_check": bool(written_scale_check),
            "splits": list(splits),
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
    p.add_argument("--written-scale-check", action="store_true")
    p.add_argument("--asap-dir", type=Path, default=Path("./datasets/asap-dataset"))
    p.add_argument("--maestro-dir", type=Path, default=Path("./datasets/maestro-v3.0.0"))
    p.add_argument("--a2m-cache", "--v040-cache", dest="v040_cache", type=Path, default=Path.home() / ".cache" / "midi-to-score" / "transcriptions_v050_fr")
    p.add_argument("--a2m-ckpt", "--v040-ckpt", dest="v040_ckpt", type=Path, default=Path("./audio_to_midi_checkpoints"))
    p.add_argument("--finger-release", action="store_true", help="Use audio-to-midi v0.5.0 calibrated --finger-release key-up decoding (offset_semantics=0.0).")
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/eval"))
    p.add_argument("--examples", type=int, default=5)
    args = p.parse_args()

    run_m2_evaluation(
        model1_ckpt=args.model1_ckpt,
        model2_ckpt=args.model2_ckpt,
        beat_metre_ckpt=args.beat_metre_ckpt,
        topk_rerank=args.topk_rerank,
        written_scale_check=args.written_scale_check,
        asap_dir=args.asap_dir,
        maestro_dir=args.maestro_dir,
        v040_cache_dir=args.v040_cache,
        v040_ckpt_dir=args.v040_ckpt,
        output_dir=args.output_dir,
        export_examples_count=args.examples,
        finger_release=args.finger_release,
    )


if __name__ == "__main__":
    main()

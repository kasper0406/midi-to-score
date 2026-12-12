//! PyO3 bindings for `score-decode::pitch` and `score-baseline`.

use std::collections::BTreeMap;

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyMapping;

use score_baseline::beats::{
    build_onset_clusters as rs_build_onset_clusters,
    estimate_beats_and_metre as rs_estimate_beats_and_metre,
    estimate_candidate_periods as rs_estimate_candidate_periods,
    track_beats_dp as rs_track_beats_dp, OnsetCluster,
};
use score_baseline::quantize::{
    choose_subdivisions_per_beat as rs_choose_subdivisions_per_beat,
    quantize_notes as rs_quantize_notes, snap_duration_quarter as rs_snap_duration_quarter,
};
use score_baseline::staff::assign_staves as rs_assign_staves;
use score_baseline::voices::assign_voices_in_staves as rs_assign_voices_in_staves;
use score_decode::pitch::{
    estimate_key_segments_summary as rs_estimate_key_segments_summary,
    estimate_key_signature as rs_estimate_key_signature,
    fix_simultaneous_augmented_unisons as rs_fix_simultaneous_augmented_unisons,
    key_fifths_for_measures as rs_key_fifths_for_measures,
    key_signature_pc_to_step_id as rs_key_signature_pc_to_step_id,
    resolve_chord_augmented_unison_spellings as rs_resolve_chord_augmented_unison_spellings,
    spell_pitches_ps13 as rs_spell_pitches_ps13, KeyNoteSummary, KeySegment, KeySegmentConfig,
};
use score_domain::events::{NoteEvent, PedalInterval, QuantizedNote, TimeSignature};

fn extract_notes(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<NoteEvent>> {
    let a_on = intern!(py, "onset_sec");
    let a_off = intern!(py, "offset_sec");
    let a_pitch = intern!(py, "pitch");
    let a_vel = intern!(py, "velocity");
    let a_id = intern!(py, "note_id");
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        if let Ok(tup) = obj.extract::<(f64, f64, i32, i32, String)>() {
            out.push(NoteEvent {
                onset_sec: tup.0,
                offset_sec: tup.1,
                pitch: tup.2,
                velocity: tup.3,
                note_id: tup.4,
            });
        } else {
            let note_id = match obj.getattr(a_id) {
                Ok(v) => v.extract()?,
                Err(_) => String::new(),
            };
            out.push(NoteEvent {
                onset_sec: obj.getattr(a_on)?.extract()?,
                offset_sec: obj.getattr(a_off)?.extract()?,
                pitch: obj.getattr(a_pitch)?.extract()?,
                velocity: obj.getattr(a_vel)?.extract()?,
                note_id,
            });
        }
    }
    Ok(out)
}

fn extract_pedals(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<PedalInterval>> {
    let a_on = intern!(py, "onset_sec");
    let a_off = intern!(py, "offset_sec");
    let a_val = intern!(py, "value");
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        if let Ok(tup) = obj.extract::<(f64, f64, f64)>() {
            out.push(PedalInterval {
                onset_sec: tup.0,
                offset_sec: tup.1,
                value: tup.2,
            });
        } else {
            let val = match obj.getattr(a_val) {
                Ok(v) => v.extract()?,
                Err(_) => 1.0,
            };
            out.push(PedalInterval {
                onset_sec: obj.getattr(a_on)?.extract()?,
                offset_sec: obj.getattr(a_off)?.extract()?,
                value: val,
            });
        }
    }
    Ok(out)
}

fn extract_f64_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f64).collect());
    }
    if let Ok(seq) = obj.extract::<Vec<f64>>() {
        return Ok(seq);
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a 1D numeric sequence/array"
    )))
}

fn extract_i32_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<i32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as i32).collect());
    }
    if let Ok(seq) = obj.extract::<Vec<i32>>() {
        return Ok(seq);
    }
    let mut out = Vec::with_capacity(obj.len().unwrap_or(0));
    for item in obj.try_iter().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a 1D integer sequence/array"))
    })? {
        out.push(item?.extract::<i32>()?);
    }
    Ok(out)
}

fn extract_bool_opt_1d(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<bool>>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        return Ok(Some(arr.as_array().iter().copied().collect()));
    }
    if let Ok(seq) = obj.extract::<Vec<bool>>() {
        return Ok(Some(seq));
    }
    let mut out = Vec::with_capacity(obj.len().unwrap_or(0));
    for item in obj.try_iter()? {
        out.push(item?.is_truthy()?);
    }
    Ok(Some(out))
}

fn extract_key_note_summaries(
    py: Python<'_>,
    seq: &Bound<'_, PyAny>,
) -> PyResult<Vec<KeyNoteSummary>> {
    let a_meas = intern!(py, "measure");
    let a_pitch = intern!(py, "pitch");
    let a_dur = intern!(py, "duration_quarter");
    let a_vel = intern!(py, "velocity");
    let a_on = intern!(py, "onset_sec");
    let a_off = intern!(py, "offset_sec");
    let a_grace = intern!(py, "is_grace");
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        let onset_sec: f64 = match obj.getattr(a_on) {
            Ok(v) => v.extract()?,
            Err(_) => 0.0,
        };
        let offset_sec: f64 = match obj.getattr(a_off) {
            Ok(v) => v.extract()?,
            Err(_) => onset_sec,
        };
        let velocity: i32 = match obj.getattr(a_vel) {
            Ok(v) => v.extract()?,
            Err(_) => 64,
        };
        let is_grace: bool = match obj.getattr(a_grace) {
            Ok(v) => v.extract()?,
            Err(_) => false,
        };
        out.push(KeyNoteSummary {
            measure: obj.getattr(a_meas)?.extract()?,
            pitch: obj.getattr(a_pitch)?.extract()?,
            velocity,
            duration_quarter: obj.getattr(a_dur)?.extract()?,
            onset_sec,
            offset_sec,
            is_grace,
        });
    }
    Ok(out)
}

fn extract_key_segments(segs: Option<Vec<(i32, i32, i32, String)>>) -> Option<Vec<KeySegment>> {
    segs.map(|rows| {
        rows.into_iter()
            .map(|(sb, eb, kf, km)| KeySegment {
                start_bar: sb.max(0) as usize,
                end_bar: eb.max(0) as usize,
                fifths: kf,
                mode: km,
            })
            .collect()
    })
}

fn extract_onset_clusters(py: Python<'_>, seq: &Bound<'_, PyAny>) -> PyResult<Vec<OnsetCluster>> {
    let a_t = intern!(py, "time");
    let a_p = intern!(py, "pitches");
    let a_mv = intern!(py, "max_vel");
    let a_mean = intern!(py, "mean_vel");
    let a_low = intern!(py, "lowest_pitch");
    let a_sal = intern!(py, "salience");
    let a_db = intern!(py, "downbeat_salience");
    let a_ped = intern!(py, "under_pedal");
    let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
    for item in seq.try_iter()? {
        let obj = item?;
        if let Ok(tup) = obj.extract::<(f64, Vec<i32>, i32, f64, i32, f64, f64, bool)>() {
            out.push(OnsetCluster {
                time: tup.0,
                pitches: tup.1,
                max_vel: tup.2,
                mean_vel: tup.3,
                lowest_pitch: tup.4,
                salience: tup.5,
                downbeat_salience: tup.6,
                under_pedal: tup.7,
            });
        } else {
            out.push(OnsetCluster {
                time: obj.getattr(a_t)?.extract()?,
                pitches: obj.getattr(a_p)?.extract()?,
                max_vel: obj.getattr(a_mv)?.extract()?,
                mean_vel: obj.getattr(a_mean)?.extract()?,
                lowest_pitch: obj.getattr(a_low)?.extract()?,
                salience: obj.getattr(a_sal)?.extract()?,
                downbeat_salience: obj.getattr(a_db)?.extract()?,
                under_pedal: obj.getattr(a_ped)?.extract()?,
            });
        }
    }
    Ok(out)
}

#[pyfunction]
fn pitch_estimate_key_signature(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
) -> PyResult<(i32, &'static str)> {
    let n_vec = extract_notes(py, notes)?;
    Ok(py.allow_threads(|| rs_estimate_key_signature(&n_vec)))
}

#[pyfunction]
#[pyo3(signature = (notes, initial_key=None, num_bars=None, min_segment_bars=8, switch_penalty=3.2, rel_mode_penalty=0.25, global_prior_weight=0.03, silence_break_sec=4.5))]
#[allow(clippy::too_many_arguments)]
fn pitch_estimate_key_segments(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    initial_key: Option<(i32, String)>,
    num_bars: Option<isize>,
    min_segment_bars: isize,
    switch_penalty: f64,
    rel_mode_penalty: f64,
    global_prior_weight: f64,
    silence_break_sec: f64,
) -> PyResult<Vec<(usize, usize, i32, String)>> {
    let summaries = extract_key_note_summaries(py, notes)?;
    let cfg = KeySegmentConfig {
        initial_key,
        num_bars: num_bars.map(|v| v.max(1) as usize),
        min_segment_bars: min_segment_bars.max(1) as usize,
        switch_penalty,
        rel_mode_penalty,
        global_prior_weight,
        silence_break_sec,
    };
    let segs = py.allow_threads(|| rs_estimate_key_segments_summary(&summaries, &cfg));
    Ok(segs
        .into_iter()
        .map(|s| (s.start_bar, s.end_bar, s.fifths, s.mode))
        .collect())
}

#[pyfunction]
#[pyo3(signature = (notes, key_segments, default_fifths=0))]
fn pitch_key_fifths_for_notes(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    key_segments: Vec<(i32, i32, i32, String)>,
    default_fifths: i32,
) -> PyResult<Vec<i32>> {
    let a_meas = intern!(py, "measure");
    let mut measures = Vec::with_capacity(notes.len().unwrap_or(0));
    for item in notes.try_iter()? {
        let obj = item?;
        measures.push(obj.getattr(a_meas)?.extract::<i32>()?);
    }
    let segs = extract_key_segments(Some(key_segments)).unwrap_or_default();
    Ok(py.allow_threads(|| rs_key_fifths_for_measures(&measures, &segs, default_fifths)))
}

#[pyfunction]
fn pitch_key_signature_pc_to_step_id(key_fifths: i32) -> [i32; 12] {
    rs_key_signature_pc_to_step_id(key_fifths)
}

#[pyfunction]
#[pyo3(signature = (pitches, key_fifths=0, note_key_fifths=None, k_pre=10, k_post=40, key_prior_weight=2.0))]
fn pitch_spell_pitches_ps13(
    py: Python<'_>,
    pitches: &Bound<'_, PyAny>,
    key_fifths: i32,
    note_key_fifths: Option<&Bound<'_, PyAny>>,
    k_pre: isize,
    k_post: isize,
    key_prior_weight: f64,
) -> PyResult<Vec<(&'static str, i32, i32)>> {
    let p_vec = extract_i32_1d(pitches, "pitches")?;
    let nkf_vec = match note_key_fifths {
        Some(obj) if !obj.is_none() => Some(extract_i32_1d(obj, "note_key_fifths")?),
        _ => None,
    };
    py.allow_threads(|| {
        rs_spell_pitches_ps13(
            &p_vec,
            key_fifths,
            nkf_vec.as_deref(),
            k_pre,
            k_post,
            key_prior_weight,
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (pitches, spellings, key_fifths=0, key_mode="major", mutable_mask=None))]
fn pitch_resolve_chord_augmented_unison_spellings(
    py: Python<'_>,
    pitches: &Bound<'_, PyAny>,
    spellings: Vec<(String, i32, i32)>,
    key_fifths: i32,
    key_mode: &str,
    mutable_mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<(String, i32, i32)>> {
    let p_vec = extract_i32_1d(pitches, "pitches")?;
    let mut_vec = extract_bool_opt_1d(mutable_mask)?;
    let key_mode_own = key_mode.to_string();
    py.allow_threads(|| {
        rs_resolve_chord_augmented_unison_spellings(
            &p_vec,
            &spellings,
            key_fifths,
            &key_mode_own,
            mut_vec.as_deref(),
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (notes, default_fifths=0, default_mode="major", key_segments=None, divisions_per_quarter=24))]
fn pitch_fix_simultaneous_augmented_unisons(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    default_fifths: i32,
    default_mode: &str,
    key_segments: Option<Vec<(i32, i32, i32, String)>>,
    divisions_per_quarter: i32,
) -> PyResult<Vec<(usize, String, i32, i32)>> {
    let a_meas = intern!(py, "measure");
    let a_staff = intern!(py, "staff");
    let a_voice = intern!(py, "voice");
    let a_oq = intern!(py, "onset_quarter");
    let a_os = intern!(py, "onset_sec");
    let a_pitch = intern!(py, "pitch");
    let a_step = intern!(py, "step");
    let a_alt = intern!(py, "alter");
    let a_oct = intern!(py, "octave");
    let a_grace = intern!(py, "is_grace");

    let mut qnotes = Vec::with_capacity(notes.len().unwrap_or(0));
    for item in notes.try_iter()? {
        let obj = item?;
        let onset_sec: f64 = match obj.getattr(a_os) {
            Ok(v) => v.extract()?,
            Err(_) => 0.0,
        };
        let is_grace: bool = match obj.getattr(a_grace) {
            Ok(v) => v.extract()?,
            Err(_) => false,
        };
        qnotes.push(QuantizedNote {
            note_id: String::new(),
            pitch: obj.getattr(a_pitch)?.extract()?,
            onset_sec,
            offset_sec: onset_sec,
            velocity: 64,
            onset_beat: 0.0,
            duration_beat: 0.0,
            onset_quarter: obj.getattr(a_oq)?.extract()?,
            duration_quarter: 0.0,
            measure: obj.getattr(a_meas)?.extract()?,
            beat_in_measure: 0.0,
            subdivision: 1,
            staff: obj.getattr(a_staff)?.extract()?,
            voice: obj.getattr(a_voice)?.extract()?,
            step: obj.getattr(a_step)?.extract()?,
            alter: obj.getattr(a_alt)?.extract()?,
            octave: obj.getattr(a_oct)?.extract()?,
            is_grace,
            is_staccato: false,
            under_pedal: false,
        });
    }

    let orig_spellings: Vec<(String, i32, i32)> = qnotes
        .iter()
        .map(|n| (n.step.clone(), n.alter, n.octave))
        .collect();
    let segs = extract_key_segments(key_segments);
    let mode_own = default_mode.to_string();

    py.allow_threads(|| {
        rs_fix_simultaneous_augmented_unisons(
            &mut qnotes,
            default_fifths,
            &mode_own,
            segs.as_deref(),
            divisions_per_quarter,
        );
    });

    let mut updates = Vec::new();
    for (idx, (qn, (os, oa, oo))) in qnotes.into_iter().zip(orig_spellings).enumerate() {
        if qn.step != os || qn.alter != oa || qn.octave != oo {
            updates.push((idx, qn.step, qn.alter, qn.octave));
        }
    }
    Ok(updates)
}

type ClusterTuple = (f64, Vec<i32>, i32, f64, i32, f64, f64, bool);

#[pyfunction]
#[pyo3(signature = (notes, pedals, cluster_tol_sec=0.038))]
fn baseline_build_onset_clusters(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    pedals: &Bound<'_, PyAny>,
    cluster_tol_sec: f64,
) -> PyResult<Vec<ClusterTuple>> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let cls = py.allow_threads(|| rs_build_onset_clusters(&n_vec, &p_vec, cluster_tol_sec));
    Ok(cls
        .into_iter()
        .map(|c| {
            (
                c.time,
                c.pitches,
                c.max_vel,
                c.mean_vel,
                c.lowest_pitch,
                c.salience,
                c.downbeat_salience,
                c.under_pedal,
            )
        })
        .collect())
}

#[pyfunction]
#[pyo3(signature = (clusters, min_period=0.26, max_period=1.45, max_candidates=8))]
fn baseline_estimate_candidate_periods(
    py: Python<'_>,
    clusters: &Bound<'_, PyAny>,
    min_period: f64,
    max_period: f64,
    max_candidates: usize,
) -> PyResult<Vec<f64>> {
    let cl_vec = extract_onset_clusters(py, clusters)?;
    Ok(py.allow_threads(|| {
        rs_estimate_candidate_periods(&cl_vec, min_period, max_period, max_candidates)
    }))
}

#[pyfunction]
#[pyo3(signature = (clusters, base_period, tempo_penalty=55.0, smooth_penalty=28.0))]
fn baseline_track_beats_dp(
    py: Python<'_>,
    clusters: &Bound<'_, PyAny>,
    base_period: f64,
    tempo_penalty: f64,
    smooth_penalty: f64,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let cl_vec = extract_onset_clusters(py, clusters)?;
    Ok(py.allow_threads(|| rs_track_beats_dp(&cl_vec, base_period, tempo_penalty, smooth_penalty)))
}

type BeatGridPyTuple = (
    Vec<f64>,
    Vec<f64>,
    Vec<usize>,
    (i32, i32),
    usize,
    f64,
    BTreeMap<String, f64>,
);

#[pyfunction]
fn baseline_estimate_beats_and_metre(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    pedals: &Bound<'_, PyAny>,
) -> PyResult<BeatGridPyTuple> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let g = py.allow_threads(|| rs_estimate_beats_and_metre(&n_vec, &p_vec));
    Ok((
        g.beats_sec,
        g.downbeats_sec,
        g.downbeat_indices,
        (g.time_signature.numerator, g.time_signature.denominator),
        g.pickup_beats,
        g.tempo_bpm_median,
        g.debug,
    ))
}

#[pyfunction]
#[pyo3(signature = (notes, cluster_tol_sec=0.035, jump_weight=0.45, jump_time_scale_sec=0.75, crossing_penalty=6.0))]
fn baseline_assign_staves(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    cluster_tol_sec: f64,
    jump_weight: f64,
    jump_time_scale_sec: f64,
    crossing_penalty: f64,
) -> PyResult<Vec<i32>> {
    let n_vec = extract_notes(py, notes)?;
    Ok(py.allow_threads(|| {
        rs_assign_staves(
            &n_vec,
            cluster_tol_sec,
            jump_weight,
            jump_time_scale_sec,
            crossing_penalty,
        )
    }))
}

#[pyfunction]
fn baseline_assign_voices_in_staves(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
) -> PyResult<Vec<i32>> {
    let a_staff = intern!(py, "staff");
    let a_meas = intern!(py, "measure");
    let a_oq = intern!(py, "onset_quarter");
    let a_dq = intern!(py, "duration_quarter");
    let a_pitch = intern!(py, "pitch");

    let mut qnotes = Vec::with_capacity(notes.len().unwrap_or(0));
    for item in notes.try_iter()? {
        let obj = item?;
        qnotes.push(QuantizedNote {
            note_id: String::new(),
            pitch: obj.getattr(a_pitch)?.extract()?,
            onset_sec: 0.0,
            offset_sec: 0.0,
            velocity: 64,
            onset_beat: 0.0,
            duration_beat: 0.0,
            onset_quarter: obj.getattr(a_oq)?.extract()?,
            duration_quarter: obj.getattr(a_dq)?.extract()?,
            measure: obj.getattr(a_meas)?.extract()?,
            beat_in_measure: 0.0,
            subdivision: 1,
            staff: obj.getattr(a_staff)?.extract()?,
            voice: 1,
            step: String::new(),
            alter: 0,
            octave: 4,
            is_grace: false,
            is_staccato: false,
            under_pedal: false,
        });
    }

    py.allow_threads(|| rs_assign_voices_in_staves(&mut qnotes));
    Ok(qnotes.into_iter().map(|n| n.voice).collect())
}

#[pyfunction]
#[pyo3(signature = (beat_fractions, num_beats, is_compound, switch_penalty=0.009))]
fn baseline_choose_subdivisions_per_beat(
    py: Python<'_>,
    beat_fractions: &Bound<'_, PyMapping>,
    num_beats: isize,
    is_compound: bool,
    switch_penalty: f64,
) -> PyResult<Vec<i32>> {
    if num_beats <= 0 {
        return Ok(Vec::new());
    }
    let mut map: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for item in beat_fractions.items()?.try_iter()? {
        let pair = item?;
        let (k, v): (isize, Vec<f64>) = pair.extract()?;
        if k >= 0 {
            map.insert(k as usize, v);
        }
    }
    let nb = num_beats as usize;
    Ok(py.allow_threads(|| {
        rs_choose_subdivisions_per_beat(&map, nb, is_compound, switch_penalty)
    }))
}

#[pyfunction]
fn baseline_snap_duration_quarter(target_q: f64, allow_triplets: bool, max_q: f64) -> f64 {
    rs_snap_duration_quarter(target_q, allow_triplets, max_q)
}

type QuantizedNoteTuple = (
    (String, i32, f64, f64, i32),
    (f64, f64, f64, f64, i32, f64, i32, i32, i32, bool),
);

#[pyfunction]
#[pyo3(signature = (notes, pedals, beats_sec, tempo_bpm_median, ts_num, ts_den, pickup_beats, staves, chord_tol_sec=0.035, chord_tol_beats=0.075))]
#[allow(clippy::too_many_arguments)]
fn baseline_quantize_notes(
    py: Python<'_>,
    notes: &Bound<'_, PyAny>,
    pedals: &Bound<'_, PyAny>,
    beats_sec: &Bound<'_, PyAny>,
    tempo_bpm_median: f64,
    ts_num: i32,
    ts_den: i32,
    pickup_beats: isize,
    staves: &Bound<'_, PyAny>,
    chord_tol_sec: f64,
    chord_tol_beats: f64,
) -> PyResult<Vec<QuantizedNoteTuple>> {
    let n_vec = extract_notes(py, notes)?;
    let p_vec = extract_pedals(py, pedals)?;
    let b_vec = extract_f64_1d(beats_sec, "beats_sec")?;
    let s_vec = extract_i32_1d(staves, "staves")?;
    if s_vec.len() < n_vec.len() {
        return Err(PyValueError::new_err(format!(
            "staves length ({}) < notes length ({})",
            s_vec.len(),
            n_vec.len()
        )));
    }
    let ts = TimeSignature {
        numerator: ts_num,
        denominator: ts_den,
    };
    let qnotes = py.allow_threads(|| {
        rs_quantize_notes(
            &n_vec,
            &p_vec,
            &b_vec,
            tempo_bpm_median,
            ts,
            pickup_beats.max(0) as usize,
            &s_vec,
            chord_tol_sec,
            chord_tol_beats,
        )
    });
    Ok(qnotes
        .into_iter()
        .map(|q| {
            (
                (q.note_id, q.pitch, q.onset_sec, q.offset_sec, q.velocity),
                (
                    q.onset_beat,
                    q.duration_beat,
                    q.onset_quarter,
                    q.duration_quarter,
                    q.measure,
                    q.beat_in_measure,
                    q.subdivision,
                    q.staff,
                    q.voice,
                    q.under_pedal,
                ),
            )
        })
        .collect())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pitch_estimate_key_signature, m)?)?;
    m.add_function(wrap_pyfunction!(pitch_estimate_key_segments, m)?)?;
    m.add_function(wrap_pyfunction!(pitch_key_fifths_for_notes, m)?)?;
    m.add_function(wrap_pyfunction!(pitch_key_signature_pc_to_step_id, m)?)?;
    m.add_function(wrap_pyfunction!(pitch_spell_pitches_ps13, m)?)?;
    m.add_function(wrap_pyfunction!(
        pitch_resolve_chord_augmented_unison_spellings,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(pitch_fix_simultaneous_augmented_unisons, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_build_onset_clusters, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_estimate_candidate_periods, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_track_beats_dp, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_estimate_beats_and_metre, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_assign_staves, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_assign_voices_in_staves, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_choose_subdivisions_per_beat, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_snap_duration_quarter, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_quantize_notes, m)?)?;
    Ok(())
}

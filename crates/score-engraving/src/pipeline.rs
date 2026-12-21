//! End-to-end native MusicXML 3.1 engraving pipeline uniting simplify, arpeggio rollback,
//! repeat detection, interpretation, layout, planning, and streaming XML serialization.

use std::collections::{BTreeMap, HashMap, HashSet};

use score_domain::events::{PedalLine, QuantizedNote, TimeSignature};
use score_domain::grid::BeatGridV2;
use score_domain::numeric::round_ties_even;

use crate::interpretation::ottava::{ClefSegment, OttavaConfig};
use crate::interpretation::ornaments::{BeatGridContext, RolledChordConfig};
use crate::interpretation::clefs::clef_lock_signature;
use crate::interpretation::repeats::{
    detect_repeat_sections_with_clef_locks, repeat_map_violates_clef_locks,
    repeat_map_violates_velocity_contrast, unfolded_repeat_map, ArpeggiateDirection, ClefLockSigs,
    RepeatBarInput, RepeatConfig, RepeatMapPayload, RepeatSpan,
};
use crate::interpretation::simplify::{
    get_simplify_config, simplify_notes_with_indices, SimplifyConfig, SimplifyGrid,
    SimplifyGridCallbacks,
};
use crate::interpretation::tempo::{
    format_sound_tempo, metronome_beat_unit, resolve_tempo_by_measure_with,
};
use crate::interpretation::{EngravingError, DIVISIONS_PER_QUARTER};
use crate::layout::bar_positions::{beat_to_sec_with, GridInput};
use crate::layout::measure_map::{build_measure_map_with, MeasureMapEntry};
use crate::layout::measures::{build_measure_layout, LayoutMetadata, UnfoldedLayout};
use crate::layout::metre::{key_for_bar, time_sig_for_bar};
use crate::musicxml::{write_musicxml, write_musicxml_with_notes};
use crate::rendition::{build_engraving_layout, EngravingLayout};
use crate::planning::{
    apply_arpeggio_detection_with, build_engraving_document_with, EngravingInput, RepeatMapSpec,
    RepeatSectionSpec,
};

/// Optional precomputed metadata consumed by [`engrave_score_to_musicxml_bytes`].
#[derive(Debug, Clone, Default)]
pub struct EngravingPipelineMetadata {
    pub metre_segments: Option<Vec<(i32, i32, TimeSignature)>>,
    pub metre_qpb_segments: Option<Vec<(i32, i32, f64)>>,
    pub pickup_quarters: Option<f64>,
    pub bar_start_quarters: Option<Vec<f64>>,
    pub key_segments: Option<Vec<(i32, i32, i32, String)>>,
    pub tempo_segments: Option<Vec<(i32, i32, f64)>>,
    pub explicit_clef_segments: Option<BTreeMap<i32, Vec<ClefSegment>>>,
    pub note_ottava_probs: Option<HashMap<String, [f64; 3]>>,
    pub ottava_config: Option<OttavaConfig>,
    pub repeat_map: Option<RepeatMapPayload>,
    pub measure_map: Option<Vec<MeasureMapEntry>>,
    /// User clef pins per staff (0-based half-open bars, bar 0 = measure 1 of the *unfolded* piece);
    /// overlaid on the estimated/explicit clefs and honoured by repeat folding.
    pub clef_locks: Option<BTreeMap<i32, Vec<ClefSegment>>>,
    /// Set when user key locks apply: a mode-only key change (same fifths) prints a new `<key>`.
    /// Off by default so output without locks is unchanged.
    pub mode_aware_key_changes: bool,
}

/// Optional engraving modes and detector overrides for MusicXML rendering.
#[derive(Debug, Clone)]
pub struct EngravingOptions {
    pub custom_repeat_config: Option<RepeatConfig>,
    pub arpeggio_config: RolledChordConfig,
    pub simplify: Option<String>,
    pub simplify_config: Option<SimplifyConfig>,
    pub ottava_config: Option<OttavaConfig>,
    pub max_bar_vel_diff: f64,
    /// `false`: no repeat detection and no reuse of a cached repeat map; the document is the
    /// unfolded engraving. Cannot be combined with `custom_repeat_config`.
    pub detect_repeats: bool,
    /// Also return an [`EngravingLayout`] describing this rendition.
    pub describe_layout: bool,
    /// With `describe_layout`: include one entry per written note in the layout.
    pub layout_notes: bool,
}

impl Default for EngravingOptions {
    fn default() -> Self {
        Self {
            custom_repeat_config: None,
            arpeggio_config: RolledChordConfig::default(),
            simplify: None,
            simplify_config: None,
            ottava_config: None,
            max_bar_vel_diff: 28.0,
            detect_repeats: true,
            describe_layout: false,
            layout_notes: false,
        }
    }
}

/// Result of [`engrave_score_to_musicxml_bytes_with`]: UTF-8 MusicXML document bytes, an
/// optional updated `repeat_map` payload when `repeat_config` was default and simplify was
/// inactive (for caching in score metadata), and the rendition's layout when requested.
#[derive(Debug, Clone, PartialEq)]
pub struct EngravedMusicXmlOutput {
    pub xml_bytes: Vec<u8>,
    pub updated_repeat_map: Option<RepeatMapPayload>,
    pub layout: Option<EngravingLayout>,
}

/// Callback bridge for non-native beat grids passed from external callers (e.g. duck-typed Python grids).
pub trait PipelineGridCallbacks: SimplifyGridCallbacks {
    fn beat_to_sec(&mut self, beat: f64) -> Option<f64>;
    fn has_beat_to_sec(&self) -> bool;
}

/// Detect repeat sections and volta endings directly from unfolded layout & score events.
#[allow(clippy::too_many_arguments)]
pub fn detect_repeat_sections_native_with<F>(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    key_fifths: i32,
    key_mode: &str,
    grid: &GridInput<'_>,
    layout_meta: &LayoutMetadata<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    key_segments: Option<&[(i32, i32, i32, String)]>,
    tempo_segments: Option<&[(i32, i32, f64)]>,
    config: &RepeatConfig,
    arpeggiate_by_index: Option<&HashMap<usize, String>>,
    max_bar_vel_diff: Option<f64>,
    custom_beat_to_sec: Option<F>,
) -> RepeatMapPayload
where
    F: FnMut(f64) -> Option<f64>,
{
    repeat_map_native_with(
        notes,
        pedal_lines,
        key_fifths,
        key_mode,
        grid,
        layout_meta,
        explicit_grid_v2,
        key_segments,
        tempo_segments,
        config,
        arpeggiate_by_index,
        max_bar_vel_diff,
        custom_beat_to_sec,
        None,
        true,
    )
}

/// Per-measure clef-lock signatures for repeat detection; `None` without (non-empty) clef locks.
fn clef_lock_sigs_for(
    clef_locks: Option<&BTreeMap<i32, Vec<ClefSegment>>>,
    first_m: i32,
    last_m: i32,
) -> Option<ClefLockSigs> {
    let locks = clef_locks.filter(|l| l.values().any(|v| !v.is_empty()))?;
    Some(
        (first_m..=last_m)
            .map(|m| (m, clef_lock_signature(locks, m)))
            .collect(),
    )
}

/// [`detect_repeat_sections_native_with`] that never folds passes (or endings) whose clef-lock
/// assignment differs (`clef_locks`: 0-based unfolded bars per staff, `None` = no locks).
#[allow(clippy::too_many_arguments)]
pub fn detect_repeat_sections_native_locked<F>(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    key_fifths: i32,
    key_mode: &str,
    grid: &GridInput<'_>,
    layout_meta: &LayoutMetadata<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    key_segments: Option<&[(i32, i32, i32, String)]>,
    tempo_segments: Option<&[(i32, i32, f64)]>,
    config: &RepeatConfig,
    arpeggiate_by_index: Option<&HashMap<usize, String>>,
    max_bar_vel_diff: Option<f64>,
    custom_beat_to_sec: Option<F>,
    clef_locks: Option<&BTreeMap<i32, Vec<ClefSegment>>>,
) -> RepeatMapPayload
where
    F: FnMut(f64) -> Option<f64>,
{
    repeat_map_native_with(
        notes,
        pedal_lines,
        key_fifths,
        key_mode,
        grid,
        layout_meta,
        explicit_grid_v2,
        key_segments,
        tempo_segments,
        config,
        arpeggiate_by_index,
        max_bar_vel_diff,
        custom_beat_to_sec,
        clef_locks,
        true,
    )
}

/// Repeat payload of the unfolded layout: with `detect`, repeat detection under `config`
/// (respecting `clef_locks`); without, the payload that folds nothing (every measure once).
#[allow(clippy::too_many_arguments)]
fn repeat_map_native_with<F>(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    key_fifths: i32,
    key_mode: &str,
    grid: &GridInput<'_>,
    layout_meta: &LayoutMetadata<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    key_segments: Option<&[(i32, i32, i32, String)]>,
    tempo_segments: Option<&[(i32, i32, f64)]>,
    config: &RepeatConfig,
    arpeggiate_by_index: Option<&HashMap<usize, String>>,
    max_bar_vel_diff: Option<f64>,
    mut custom_beat_to_sec: Option<F>,
    clef_locks: Option<&BTreeMap<i32, Vec<ClefSegment>>>,
    detect: bool,
) -> RepeatMapPayload
where
    F: FnMut(f64) -> Option<f64>,
{
    let layout: UnfoldedLayout = build_measure_layout(notes, pedal_lines, grid, layout_meta);
    let first_m = layout.first_measure;
    let last_m = layout.last_measure;

    let grid_v2_obj = explicit_grid_v2.or(grid.grid_v2);
    let v2_metre_segs: Vec<(i32, i32, TimeSignature)> = if layout_meta.metre_segments.is_none() {
        grid_v2_obj
            .map(|gv2| gv2.measure_time_signatures())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let nominal_metre_segments: Option<&[(i32, i32, TimeSignature)]> =
        if let Some(ms) = layout_meta.metre_segments.filter(|s| !s.is_empty()) {
            Some(ms)
        } else if !v2_metre_segs.is_empty() {
            Some(&v2_metre_segs)
        } else {
            None
        };

    let min_bars = config.min_bars.max(1);
    let need_detect =
        detect && (last_m.max(0) as usize) >= min_bars.saturating_mul(2) && !notes.is_empty();

    let tempo_by_measure: BTreeMap<i32, f64> = if need_detect {
        let pairs: Vec<(i32, i32)> = (first_m..=last_m).map(|m| (m, m)).collect();
        resolve_tempo_by_measure_with(
            grid,
            explicit_grid_v2,
            &layout,
            &pairs,
            tempo_segments,
            custom_beat_to_sec.as_mut(),
        )
    } else {
        BTreeMap::new()
    };

    let div_q = DIVISIONS_PER_QUARTER as f64;
    let mut boundary_beats: BTreeMap<i32, f64> = BTreeMap::new();
    if last_m >= first_m {
        if let Some(gv2) = grid_v2_obj {
            for m in first_m..=last_m {
                boundary_beats.insert(m, gv2.quarter_to_beat((layout.starts[&m] as f64) / div_q));
            }
            boundary_beats.insert(
                last_m + 1,
                gv2.quarter_to_beat((layout.total_divs as f64) / div_q),
            );
        } else {
            let first_qpb = layout
                .grid_qpb_for(if first_m == 1 { 0 } else { first_m })
                .max(0.0625);
            let mut cur_beat = ((layout.starts[&first_m] as f64) / div_q) / first_qpb;
            boundary_beats.insert(first_m, cur_beat);
            for m in first_m..=last_m {
                let qpb = layout.grid_qpb_for(m).max(0.0625);
                cur_beat += ((layout.length(m) as f64) / div_q) / qpb;
                boundary_beats.insert(m + 1, cur_beat);
            }
        }
    }

    let mut bars: Vec<RepeatBarInput> = Vec::new();
    for m in first_m..=last_m {
        let mut cb_start = custom_beat_to_sec.as_mut().map(|f| |bp: f64| f(bp));
        let start_sec = beat_to_sec_with(grid, boundary_beats[&m], &mut cb_start);
        let mut cb_end = custom_beat_to_sec.as_mut().map(|f| |bp: f64| f(bp));
        let end_sec = beat_to_sec_with(grid, boundary_beats[&(m + 1)], &mut cb_end);
        let ts_m = layout.time_sigs[&m];
        let qpb_m = layout.tempo_qpb_for(m);
        if need_detect && m >= 1 {
            let raw_tempo_m = tempo_by_measure
                .get(&m)
                .copied()
                .unwrap_or(120.0)
                .clamp(5.0, 1200.0);
            let nom_ts_m = time_sig_for_bar(m - 1, grid.time_signature, nominal_metre_segments);
            let (kf_m, km_m) = key_for_bar(m - 1, key_fifths, key_mode, key_segments);
            let (beat_unit, dotted) = metronome_beat_unit(ts_m, Some(qpb_m));
            let sound_tempo = format_sound_tempo(raw_tempo_m, qpb_m);
            bars.push(RepeatBarInput {
                measure: m,
                start_sec,
                end_sec,
                time_sig: ts_m,
                nominal_time_sig: nom_ts_m,
                qpb: qpb_m,
                key_fifths: kf_m,
                key_mode: km_m,
                tempo_bpm: raw_tempo_m,
                beat_unit: Some(beat_unit.to_string()),
                dotted: Some(dotted),
                sound_tempo: Some(sound_tempo),
            });
        } else {
            bars.push(RepeatBarInput {
                measure: m,
                start_sec,
                end_sec,
                time_sig: ts_m,
                nominal_time_sig: ts_m,
                qpb: qpb_m,
                key_fifths,
                key_mode: key_mode.to_string(),
                tempo_bpm: 120.0,
                beat_unit: None,
                dotted: None,
                sound_tempo: None,
            });
        }
    }

    let m_layout = layout.to_measure_layout();
    if !detect {
        return unfolded_repeat_map(&m_layout, &bars);
    }
    let arp_dirs: Option<HashMap<usize, ArpeggiateDirection>> = arpeggiate_by_index.map(|raw| {
        raw.iter()
            .filter_map(|(&idx, s)| ArpeggiateDirection::parse(s).map(|d| (idx, d)))
            .collect()
    });

    let clef_sigs = clef_lock_sigs_for(clef_locks, first_m.max(1), last_m);
    detect_repeat_sections_with_clef_locks(
        notes,
        &m_layout,
        &bars,
        config,
        arp_dirs.as_ref(),
        max_bar_vel_diff,
        clef_sigs.as_ref(),
    )
}

/// Non-callback convenience wrapper for [`detect_repeat_sections_native_with`].
#[allow(clippy::too_many_arguments)]
pub fn detect_repeat_sections_native(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    key_fifths: i32,
    key_mode: &str,
    grid: &GridInput<'_>,
    layout_meta: &LayoutMetadata<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    key_segments: Option<&[(i32, i32, i32, String)]>,
    tempo_segments: Option<&[(i32, i32, f64)]>,
    config: &RepeatConfig,
    arpeggiate_by_index: Option<&HashMap<usize, String>>,
    max_bar_vel_diff: Option<f64>,
) -> RepeatMapPayload {
    detect_repeat_sections_native_with(
        notes,
        pedal_lines,
        key_fifths,
        key_mode,
        grid,
        layout_meta,
        explicit_grid_v2,
        key_segments,
        tempo_segments,
        config,
        arpeggiate_by_index,
        max_bar_vel_diff,
        None::<fn(f64) -> Option<f64>>,
    )
}

/// Validate whether an existing [`RepeatMapPayload`] violates melodic velocity contrast under
/// unfolded layout without invoking Python layout builders.
pub fn repeat_map_violates_velocity_contrast_native(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    grid: &GridInput<'_>,
    layout_meta: &LayoutMetadata<'_>,
    repeat_map: &RepeatMapPayload,
    max_bar_vel_diff: f64,
) -> bool {
    if !repeat_map.folded || repeat_map.repeats.is_empty() || notes.is_empty() {
        return false;
    }
    let m_layout = build_measure_layout(notes, pedal_lines, grid, layout_meta).to_measure_layout();
    let spans: Vec<RepeatSpan> = repeat_map
        .repeats
        .iter()
        .map(|r| RepeatSpan {
            unfolded_pass1: (r.unfolded_pass1[0], r.unfolded_pass1[1]),
            unfolded_pass2: (r.unfolded_pass2[0], r.unfolded_pass2[1]),
        })
        .collect();
    repeat_map_violates_velocity_contrast(notes, &m_layout, &spans, max_bar_vel_diff)
}

#[inline]
fn note_moved(a: &QuantizedNote, b: &QuantizedNote) -> bool {
    let dq = DIVISIONS_PER_QUARTER as f64;
    (round_ties_even(a.onset_quarter * dq) as i64) != (round_ties_even(b.onset_quarter * dq) as i64)
        || (round_ties_even(a.duration_quarter * dq) as i64)
            != (round_ties_even(b.duration_quarter * dq) as i64)
}

#[inline]
fn note_identity_key(nt: &QuantizedNote) -> (String, i64, i32, i32) {
    (
        nt.note_id.clone(),
        round_ties_even(nt.onset_sec * 1_000_000.0) as i64,
        nt.pitch,
        nt.staff,
    )
}

fn rollback_non_surviving_rolls(
    base_notes: &[QuantizedNote],
    snapped_notes: &[QuantizedNote],
    snapped_gid_by_idx: Option<&HashMap<usize, i32>>,
    final_notes: &[QuantizedNote],
    final_arp_by_idx: Option<&HashMap<usize, String>>,
) -> (Option<Vec<QuantizedNote>>, HashSet<(String, i64, i32, i32)>) {
    let Some(gids_map) = snapped_gid_by_idx else {
        return (None, HashSet::new());
    };
    if gids_map.is_empty() {
        return (None, HashSet::new());
    }
    let surviving_keys: HashSet<(String, i64, i32, i32)> = final_arp_by_idx
        .map(|m| {
            m.keys()
                .filter_map(|&idx| final_notes.get(idx).map(note_identity_key))
                .collect()
        })
        .unwrap_or_default();

    let mut by_gid: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (&idx_p, &g_p) in gids_map {
        by_gid.entry(g_p).or_default().push(idx_p);
    }

    let mut revert_idxs: HashSet<usize> = HashSet::new();
    for (_g_p, idxs_p) in by_gid {
        if idxs_p
            .iter()
            .any(|&i| note_moved(&base_notes[i], &snapped_notes[i]))
        {
            let kept_cnt = idxs_p
                .iter()
                .filter(|&&i| surviving_keys.contains(&note_identity_key(&snapped_notes[i])))
                .count();
            if kept_cnt < 2 {
                revert_idxs.extend(idxs_p);
            }
        }
    }
    if revert_idxs.is_empty() {
        return (None, HashSet::new());
    }

    let mut restored = snapped_notes.to_vec();
    let mut reverted_keys = HashSet::with_capacity(revert_idxs.len());
    for idx_r in revert_idxs {
        restored[idx_r] = base_notes[idx_r].clone();
        reverted_keys.insert(note_identity_key(&base_notes[idx_r]));
    }
    (Some(restored), reverted_keys)
}

fn repeat_payload_to_spec(payload: &RepeatMapPayload) -> RepeatMapSpec {
    RepeatMapSpec {
        folded: payload.folded,
        repeats: payload
            .repeats
            .iter()
            .map(|r| RepeatSectionSpec {
                unfolded_pass1: (r.unfolded_pass1[0], r.unfolded_pass1[1]),
                unfolded_pass2: (r.unfolded_pass2[0], r.unfolded_pass2[1]),
                volta1_unfolded: r.volta1_unfolded.map(|v| (v[0], v[1])),
                volta2_unfolded: r.volta2_unfolded.map(|v| (v[0], v[1])),
                kept_pass: r.kept_pass,
            })
            .collect(),
    }
}

fn make_beat_grid_ctx(
    grid: &GridInput<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    has_beat_to_sec_cb: bool,
) -> Option<BeatGridContext> {
    if let Some(gv2) = explicit_grid_v2.or(grid.grid_v2) {
        return Some(BeatGridContext {
            beats_sec: Some(gv2.beats_sec.clone()),
            downbeats_sec: Some(gv2.downbeats_sec()),
            tempo_bpm_median: Some(gv2.tempo_bpm_median),
            has_beat_to_sec: true,
        });
    }
    if grid.beats_sec.is_empty() && grid.downbeat_indices.is_empty() {
        return None;
    }
    let downbeats_sec: Vec<f64> = grid
        .downbeat_indices
        .iter()
        .filter_map(|&idx| grid.beats_sec.get(idx).copied())
        .collect();
    Some(BeatGridContext {
        beats_sec: Some(grid.beats_sec.to_vec()),
        downbeats_sec: Some(downbeats_sec),
        tempo_bpm_median: Some(grid.tempo_bpm_median),
        has_beat_to_sec: has_beat_to_sec_cb,
    })
}

/// Run simplify (with rolled-chord preservation/rollback), repeat detection/validation,
/// engraving planning, and MusicXML 3.1 serialization in pure Rust.
#[allow(clippy::too_many_arguments)]
pub fn engrave_score_to_musicxml_bytes_with(
    orig_notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    key_fifths: i32,
    key_mode: &str,
    title: Option<&str>,
    composer: Option<&str>,
    grid: &GridInput<'_>,
    layout_meta: &LayoutMetadata<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    meta: &EngravingPipelineMetadata,
    options: &EngravingOptions,
    mut callbacks: Option<&mut dyn PipelineGridCallbacks>,
) -> Result<EngravedMusicXmlOutput, EngravingError> {
    if !options.detect_repeats && options.custom_repeat_config.is_some() {
        return Err(EngravingError::InvalidLayout(
            "detect_repeats=false cannot be combined with a custom repeat config".to_string(),
        ));
    }
    let has_simplify = options.simplify.is_some() || options.simplify_config.is_some();
    let eff_simp_cfg = if has_simplify {
        if let Some(ref mode_override) = options.simplify {
            let _ = get_simplify_config(mode_override)?;
        }
        if let Some(ref cfg) = options.simplify_config {
            cfg.clone()
        } else {
            get_simplify_config(options.simplify.as_deref().unwrap_or("clean"))?
        }
    } else {
        SimplifyConfig::clean()
    };

    let simp_grid = if let Some(gv2) = explicit_grid_v2.or(grid.grid_v2) {
        SimplifyGrid::BeatGridV2(gv2)
    } else {
        SimplifyGrid::TimeSignature(grid.time_signature)
    };

    let mmap_pairs: Vec<(i32, f64)> = meta
        .measure_map
        .as_ref()
        .map(|rows| rows.iter().map(|r| (r.measure, r.start_sec)).collect())
        .unwrap_or_default();
    let has_custom_cb = callbacks.as_ref().is_some_and(|c| c.has_beat_to_sec());
    let bg_ctx = make_beat_grid_ctx(grid, explicit_grid_v2, has_custom_cb);

    let run_simplify = |in_notes: &[QuantizedNote],
                        cbs: &mut Option<&mut dyn PipelineGridCallbacks>|
     -> Result<Vec<QuantizedNote>, EngravingError> {
        let cb_dyn: Option<&mut dyn SimplifyGridCallbacks> = match cbs.as_deref_mut() {
            Some(c) => Some(c as &mut dyn SimplifyGridCallbacks),
            None => None,
        };
        let out = simplify_notes_with_indices(in_notes, &eff_simp_cfg, simp_grid, cb_dyn)?;
        Ok(out.notes)
    };

    let run_arp = |in_notes: &[QuantizedNote],
                   cbs: &mut Option<&mut dyn PipelineGridCallbacks>| {
        let cb_opt = cbs
            .as_deref_mut()
            .map(|c| move |bp: f64| c.beat_to_sec(bp));
        apply_arpeggio_detection_with(
            in_notes,
            grid,
            layout_meta,
            bg_ctx.as_ref(),
            pedal_lines,
            &mmap_pairs,
            Some(options.arpeggio_config),
            cb_opt,
        )
    };

    let mut work_notes = orig_notes.to_vec();
    let mut pre_simp_notes: Option<Vec<QuantizedNote>> = None;
    let mut pre_gid_by_idx: Option<HashMap<usize, i32>> = None;

    if has_simplify {
        let (p_notes, _, p_gid) = run_arp(orig_notes, &mut callbacks);
        work_notes = run_simplify(&p_notes, &mut callbacks)?;
        pre_simp_notes = Some(p_notes);
        pre_gid_by_idx = p_gid;
    }

    let mut pre_res_notes = work_notes.clone();
    let (arp_notes, mut arpeggiate_by_index, mut arpeggiate_group_by_index) =
        run_arp(&work_notes, &mut callbacks);
    work_notes = arp_notes;

    if has_simplify {
        if let (Some(ref p_notes), Some(ref p_gid)) = (pre_simp_notes, pre_gid_by_idx) {
            if !p_gid.is_empty() {
                let (rebuilt_pre, _) = rollback_non_surviving_rolls(
                    orig_notes,
                    p_notes,
                    Some(p_gid),
                    &work_notes,
                    arpeggiate_by_index.as_ref(),
                );
                if let Some(reb) = rebuilt_pre {
                    work_notes = run_simplify(&reb, &mut callbacks)?;
                    pre_res_notes = work_notes.clone();
                    let (a2, arp2, gid2) = run_arp(&work_notes, &mut callbacks);
                    work_notes = a2;
                    arpeggiate_by_index = arp2;
                    arpeggiate_group_by_index = gid2;
                }
            }
        }
    }

    if has_simplify && arpeggiate_by_index.is_some() {
        let moved = pre_res_notes
            .iter()
            .zip(work_notes.iter())
            .any(|(a, b)| note_moved(a, b));
        if moved {
            let snapped_notes = work_notes;
            let snapped_gids = arpeggiate_group_by_index;
            work_notes = run_simplify(&snapped_notes, &mut callbacks)?;
            let (a2, arp2, gid2) = run_arp(&work_notes, &mut callbacks);
            work_notes = a2;
            arpeggiate_by_index = arp2;
            arpeggiate_group_by_index = gid2;

            let (rolled_back, reverted_keys) = rollback_non_surviving_rolls(
                &pre_res_notes,
                &snapped_notes,
                snapped_gids.as_ref(),
                &work_notes,
                arpeggiate_by_index.as_ref(),
            );
            if let Some(rb_notes) = rolled_back {
                let base_post = run_simplify(&rb_notes, &mut callbacks)?;
                let (mut cand_notes, mut cand_arp, mut cand_gid) =
                    run_arp(&base_post, &mut callbacks);
                if let (Some(c_arp), Some(c_gid)) = (cand_arp.as_ref(), cand_gid.as_ref()) {
                    if !reverted_keys.is_empty() {
                        let drop_gids: HashSet<i32> = c_gid
                            .iter()
                            .filter_map(|(&idx_c, &gid_c)| {
                                base_post.get(idx_c).and_then(|nt| {
                                    if reverted_keys.contains(&note_identity_key(nt)) {
                                        Some(gid_c)
                                    } else {
                                        None
                                    }
                                })
                            })
                            .collect();
                        if !drop_gids.is_empty() {
                            let mut kept_notes = cand_notes;
                            let mut new_arp = c_arp.clone();
                            let mut new_gid = c_gid.clone();
                            for (&idx_c, &gid_c) in c_gid {
                                if drop_gids.contains(&gid_c) {
                                    kept_notes[idx_c] = base_post[idx_c].clone();
                                    new_arp.remove(&idx_c);
                                    new_gid.remove(&idx_c);
                                }
                            }
                            cand_notes = kept_notes;
                            cand_arp = if new_arp.is_empty() {
                                None
                            } else {
                                Some(new_arp)
                            };
                            cand_gid = if new_gid.is_empty() {
                                None
                            } else {
                                Some(new_gid)
                            };
                        }
                    }
                }
                work_notes = cand_notes;
                arpeggiate_by_index = cand_arp;
                arpeggiate_group_by_index = cand_gid;
            }
        }
    }

    let existing_rm = if has_simplify {
        None
    } else {
        meta.repeat_map.as_ref()
    };
    let mut cached_dyn_compatible = true;
    if let Some(ex_rm) = existing_rm.filter(|r| r.folded && options.detect_repeats) {
        if repeat_map_violates_velocity_contrast_native(
            &work_notes,
            pedal_lines,
            grid,
            layout_meta,
            ex_rm,
            options.max_bar_vel_diff,
        ) {
            cached_dyn_compatible = false;
        }
    }

    // A cached fold must not pair up bars whose clef locks differ (locks may postdate the cache).
    let mut cached_clef_compatible = true;
    if let (Some(ex_rm), Some(locks)) = (
        existing_rm.filter(|r| r.folded),
        meta.clef_locks.as_ref().filter(|l| l.values().any(|v| !v.is_empty())),
    ) {
        let sig = |m: i32| clef_lock_signature(locks, m);
        cached_clef_compatible = !repeat_map_violates_clef_locks(ex_rm, &sig);
    }
    // With user key locks a cached fold is never reused: re-detecting applies the key-uniformity
    // rule (fifths and mode per pass) exactly as for a fresh map. Lock-free behaviour is unchanged.
    if meta.mode_aware_key_changes {
        cached_clef_compatible = false;
    }

    let active_repeat_spec: Option<RepeatMapSpec>;
    let mut updated_repeat_map: Option<RepeatMapPayload> = None;
    // The repeat payload this document is planned with (only kept when a layout is requested).
    let mut effective_repeat_map: Option<RepeatMapPayload> = None;

    if !options.detect_repeats {
        let cb_rep = callbacks
            .as_deref_mut()
            .map(|c| move |bp: f64| c.beat_to_sec(bp));
        let unfolded_rm = repeat_map_native_with(
            &work_notes,
            pedal_lines,
            key_fifths,
            key_mode,
            grid,
            layout_meta,
            explicit_grid_v2,
            meta.key_segments.as_deref(),
            meta.tempo_segments.as_deref(),
            &RepeatConfig::default(),
            arpeggiate_by_index.as_ref(),
            Some(options.max_bar_vel_diff),
            cb_rep,
            meta.clef_locks.as_ref(),
            false,
        );
        active_repeat_spec = Some(repeat_payload_to_spec(&unfolded_rm));
        effective_repeat_map = Some(unfolded_rm);
    } else if options.custom_repeat_config.is_none()
        && arpeggiate_by_index.is_none()
        && options.arpeggio_config == RolledChordConfig::default()
        && cached_dyn_compatible
        && cached_clef_compatible
        && existing_rm.is_some_and(|r| r.folded)
    {
        active_repeat_spec = existing_rm.map(repeat_payload_to_spec);
        if options.describe_layout {
            effective_repeat_map = existing_rm.cloned();
        }
    } else {
        let rep_cfg = options.custom_repeat_config.unwrap_or_default();
        let cb_rep = callbacks
            .as_deref_mut()
            .map(|c| move |bp: f64| c.beat_to_sec(bp));
        let computed_rm = detect_repeat_sections_native_locked(
            &work_notes,
            pedal_lines,
            key_fifths,
            key_mode,
            grid,
            layout_meta,
            explicit_grid_v2,
            meta.key_segments.as_deref(),
            meta.tempo_segments.as_deref(),
            &rep_cfg,
            arpeggiate_by_index.as_ref(),
            Some(options.max_bar_vel_diff),
            cb_rep,
            meta.clef_locks.as_ref(),
        );
        active_repeat_spec = Some(repeat_payload_to_spec(&computed_rm));
        if options.describe_layout {
            effective_repeat_map = Some(computed_rm.clone());
        }
        if !has_simplify && options.custom_repeat_config.is_none() {
            updated_repeat_map = Some(computed_rm);
        }
    }

    if let Some(ref ecs) = meta.explicit_clef_segments {
        let layout_for_clefs = build_measure_layout(&work_notes, pedal_lines, grid, layout_meta);
        let num_bars = layout_for_clefs.last_measure.max(1);
        crate::interpretation::clefs::validate_clef_segments(ecs.clone(), num_bars)
            .map_err(EngravingError::InvalidLayout)?;
    }

    let resolved_ottava_cfg = options
        .ottava_config
        .as_ref()
        .or(meta.ottava_config.as_ref());

    let cb_doc = callbacks
        .as_deref_mut()
        .map(|c| move |bp: f64| c.beat_to_sec(bp));
    let doc = build_engraving_document_with(
        &EngravingInput {
            notes: &work_notes,
            arpeggiate_by_index: arpeggiate_by_index.as_ref(),
            arpeggiate_group_by_index: arpeggiate_group_by_index.as_ref(),
            pedal_lines,
            key_fifths,
            key_mode,
            title,
            composer,
            grid,
            layout_meta,
            explicit_grid_v2,
            key_segments: meta.key_segments.as_deref(),
            tempo_segments: meta.tempo_segments.as_deref(),
            explicit_clef_segments: meta.explicit_clef_segments.clone(),
            clef_locks: meta.clef_locks.as_ref(),
            mode_aware_key_changes: meta.mode_aware_key_changes,
            note_ottava_probs: meta.note_ottava_probs.as_ref(),
            ottava_config: resolved_ottava_cfg,
            repeat_map: active_repeat_spec.as_ref(),
        },
        cb_doc,
    );

    if !options.describe_layout {
        let xml_bytes =
            write_musicxml(&doc).map_err(|e| EngravingError::InvalidLayout(e.to_string()))?;
        return Ok(EngravedMusicXmlOutput {
            xml_bytes,
            updated_repeat_map,
            layout: None,
        });
    }

    let (xml_bytes, written) = if options.layout_notes {
        let (xml, rows) = write_musicxml_with_notes(&doc)
            .map_err(|e| EngravingError::InvalidLayout(e.to_string()))?;
        (xml, Some(rows))
    } else {
        let xml = write_musicxml(&doc).map_err(|e| EngravingError::InvalidLayout(e.to_string()))?;
        (xml, None)
    };
    let cb_mm = callbacks
        .as_deref_mut()
        .map(|c| move |bp: f64| c.beat_to_sec(bp));
    let measure_map = build_measure_map_with(
        &work_notes,
        pedal_lines,
        grid,
        explicit_grid_v2,
        layout_meta,
        cb_mm,
    );
    let Some(repeat_map) = effective_repeat_map else {
        return Err(EngravingError::InvalidLayout(
            "internal: no repeat map recorded for the layout".to_string(),
        ));
    };
    let layout = build_engraving_layout(
        &doc,
        written.as_deref(),
        &work_notes,
        orig_notes,
        repeat_map,
        measure_map,
    );
    Ok(EngravedMusicXmlOutput {
        xml_bytes,
        updated_repeat_map,
        layout: Some(layout),
    })
}

/// Non-callback convenience wrapper for [`engrave_score_to_musicxml_bytes_with`].
#[allow(clippy::too_many_arguments)]
pub fn engrave_score_to_musicxml_bytes(
    notes: &[QuantizedNote],
    pedal_lines: &[PedalLine],
    key_fifths: i32,
    key_mode: &str,
    title: Option<&str>,
    composer: Option<&str>,
    grid: &GridInput<'_>,
    layout_meta: &LayoutMetadata<'_>,
    explicit_grid_v2: Option<&BeatGridV2>,
    meta: &EngravingPipelineMetadata,
    options: &EngravingOptions,
) -> Result<EngravedMusicXmlOutput, EngravingError> {
    engrave_score_to_musicxml_bytes_with(
        notes,
        pedal_lines,
        key_fifths,
        key_mode,
        title,
        composer,
        grid,
        layout_meta,
        explicit_grid_v2,
        meta,
        options,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use score_domain::grid::BeatGridV2;
    use score_domain::metre::MetreSegment;
    use score_domain::vocabulary::ts_to_written_id;

    #[test]
    fn native_engraving_pipeline_emits_valid_musicxml_and_supports_simplify() {
        let grid = BeatGridV2::new(
            (0..20).map(|i| i as f64 * 0.5).collect(),
            vec![0, 4, 8, 12, 16],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 5,
                pulse_grouping_id: 2,
                written_ts_id: ts_to_written_id(4, 4),
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 10.0,
            }],
            0,
            120.0,
            vec![0.9; 20],
            Vec::new(),
            BTreeMap::new(),
        );
        let notes = vec![
            QuantizedNote {
                note_id: "n0".to_string(),
                pitch: 60,
                onset_sec: 0.0,
                offset_sec: 0.5,
                velocity: 80,
                onset_beat: 0.0,
                duration_beat: 1.0,
                onset_quarter: 0.0,
                duration_quarter: 1.0,
                measure: 1,
                beat_in_measure: 0.0,
                subdivision: 4,
                staff: 1,
                voice: 1,
                under_pedal: false,
                is_grace: false,
                is_staccato: false,
                step: "C".to_string(),
                alter: 0,
                octave: 4,
            },
            QuantizedNote {
                note_id: "n1".to_string(),
                pitch: 64,
                onset_sec: 0.5,
                offset_sec: 1.0,
                velocity: 80,
                onset_beat: 1.0,
                duration_beat: 1.0,
                onset_quarter: 1.0,
                duration_quarter: 1.0,
                measure: 1,
                beat_in_measure: 1.0,
                subdivision: 4,
                staff: 1,
                voice: 1,
                under_pedal: false,
                is_grace: false,
                is_staccato: false,
                step: "E".to_string(),
                alter: 0,
                octave: 4,
            },
        ];

        let grid_inp = GridInput::from_v2(&grid);
        let lmeta = LayoutMetadata {
            metre_segments: None,
            metre_qpb_segments: None,
            pickup_quarters: None,
            bar_start_quarters: None,
        };
        let meta = EngravingPipelineMetadata::default();
        let out = engrave_score_to_musicxml_bytes(
            &notes,
            &[],
            0,
            "major",
            Some("Test"),
            Some("Tester"),
            &grid_inp,
            &lmeta,
            Some(&grid),
            &meta,
            &EngravingOptions::default(),
        )
        .unwrap();
        let xml = String::from_utf8(out.xml_bytes).unwrap();
        assert!(xml.contains("<score-partwise version=\"3.1\">"));
        assert!(xml.contains("<work-title>Test</work-title>"));
        assert!(out.updated_repeat_map.is_some());

        let simp_out = engrave_score_to_musicxml_bytes(
            &notes,
            &[],
            0,
            "major",
            Some("Test"),
            None,
            &grid_inp,
            &lmeta,
            Some(&grid),
            &meta,
            &EngravingOptions {
                simplify: Some("clean".to_string()),
                ..EngravingOptions::default()
            },
        )
        .unwrap();
        assert!(simp_out.updated_repeat_map.is_none());
        assert!(!simp_out.xml_bytes.is_empty());

        // Short explicit clef_segments must return Err(InvalidLayout)
        let mut notes_3bars = notes.clone();
        notes_3bars.push(QuantizedNote {
            note_id: "n2".to_string(),
            measure: 3,
            onset_beat: 8.0,
            onset_quarter: 8.0,
            onset_sec: 4.0,
            offset_sec: 4.5,
            ..notes[0].clone()
        });
        let mut bad_meta = EngravingPipelineMetadata::default();
        bad_meta.explicit_clef_segments = Some(BTreeMap::from([(
            2,
            vec![ClefSegment {
                start_bar: 0,
                end_bar: 2,
                clef: "bass".to_string(),
            }],
        )]));
        assert!(engrave_score_to_musicxml_bytes(
            &notes_3bars,
            &[],
            0,
            "major",
            None,
            None,
            &grid_inp,
            &lmeta,
            Some(&grid),
            &bad_meta,
            &EngravingOptions::default(),
        )
        .is_err());
    }

    /// Eight 4/4 bars played twice: a melody (staff 1) over a bass dyad (staff 2) on every beat.
    fn repeated_piece() -> (BeatGridV2, Vec<QuantizedNote>) {
        let melody = [60, 62, 64, 65, 67, 69, 71, 72];
        piece_of_bars(16, |bar, beat| {
            let bar_in_pass = (bar - 1) % 8;
            (melody[(bar_in_pass + beat) % 8] + 12, 36 + bar_in_pass as i32)
        })
    }

    /// `bars` 4/4 bars at 120 bpm, one melody note (staff 1) and one bass note (staff 2) per beat;
    /// `pitches(bar, beat_in_bar)` gives (melody, bass) and the bass gets a fifth above it; bars
    /// counted from 1.
    fn piece_of_bars(
        bars: usize,
        pitches: impl Fn(usize, usize) -> (i32, i32),
    ) -> (BeatGridV2, Vec<QuantizedNote>) {
        let n_beats = bars * 4;
        let grid = BeatGridV2::new(
            (0..n_beats).map(|i| i as f64 * 0.5).collect(),
            (0..bars).map(|b| b * 4).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: bars as _,
                pulse_grouping_id: 2,
                written_ts_id: ts_to_written_id(4, 4),
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 10.0,
            }],
            0,
            120.0,
            vec![0.9; n_beats],
            Vec::new(),
            BTreeMap::new(),
        );
        let spell = |p: i32| -> (&'static str, i32) {
            let names = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"];
            let alters = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0];
            let pc = p.rem_euclid(12) as usize;
            (names[pc], alters[pc])
        };
        let mut notes = Vec::new();
        for beat in 0..n_beats {
            let b = beat as f64;
            let mut push = |pitch: i32, staff: i32| {
                let (step, alter) = spell(pitch);
                notes.push(QuantizedNote {
                    note_id: format!("n{}", notes.len()),
                    pitch,
                    onset_sec: b * 0.5,
                    offset_sec: b * 0.5 + 0.45,
                    velocity: 70,
                    onset_beat: b,
                    duration_beat: 1.0,
                    onset_quarter: b,
                    duration_quarter: 1.0,
                    measure: (beat / 4 + 1) as i32,
                    beat_in_measure: (beat % 4) as f64,
                    subdivision: 4,
                    staff,
                    voice: if staff == 1 { 1 } else { 5 },
                    under_pedal: false,
                    is_grace: false,
                    is_staccato: false,
                    step: step.to_string(),
                    alter,
                    octave: pitch / 12 - 1,
                });
            };
            let (mel, bass) = pitches(beat / 4 + 1, beat % 4);
            push(mel, 1);
            push(bass, 2);
            push(bass + 7, 2);
        }
        (grid, notes)
    }

    /// One-beat pickup, then eight 4/4 bars: a melody with a note tied over the bar line 2|3 and a
    /// grace note before bar 4; a bass line that climbs high in bars 5-6 (clef change), and
    /// four-note chords in bars 7-8 (which simplification thins).
    fn notation_piece() -> (BeatGridV2, Vec<QuantizedNote>) {
        let n_beats = 33;
        let grid = BeatGridV2::new(
            (0..n_beats).map(|i| i as f64 * 0.5).collect(),
            (0..8).map(|b| 1 + b * 4).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 9,
                pulse_grouping_id: 2,
                written_ts_id: ts_to_written_id(4, 4),
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 10.0,
            }],
            1,
            120.0,
            vec![0.9; n_beats],
            Vec::new(),
            BTreeMap::new(),
        );
        let spell = |p: i32| -> (&'static str, i32) {
            let names = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"];
            let alters = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0];
            let pc = p.rem_euclid(12) as usize;
            (names[pc], alters[pc])
        };
        let mut notes: Vec<QuantizedNote> = Vec::new();
        let mut push = |pitch: i32, staff: i32, beat: f64, dur: f64, grace: bool| {
            let (step, alter) = spell(pitch);
            let measure = if beat < 1.0 { 0 } else { ((beat - 1.0) / 4.0).floor() as i32 + 1 };
            let bar_start = if measure == 0 { 0.0 } else { 1.0 + (measure - 1) as f64 * 4.0 };
            notes.push(QuantizedNote {
                note_id: format!("p{}", notes.len()),
                pitch,
                onset_sec: beat * 0.5,
                offset_sec: (beat + dur) * 0.5 - 0.02,
                velocity: 60 + (notes.len() % 30) as i32,
                onset_beat: beat,
                duration_beat: dur,
                onset_quarter: beat,
                duration_quarter: dur,
                measure,
                beat_in_measure: beat - bar_start,
                subdivision: 4,
                staff,
                voice: if staff == 1 { 1 } else { 5 },
                under_pedal: false,
                is_grace: grace,
                is_staccato: false,
                step: step.to_string(),
                alter,
                octave: pitch / 12 - 1,
            });
        };
        push(67, 1, 0.0, 1.0, false); // pickup
        let melody = [72, 74, 76, 77, 79, 77, 76, 74];
        for bar in 0..8 {
            for k in 0..4 {
                let beat = 1.0 + (bar * 4 + k) as f64;
                if bar == 1 && k == 3 {
                    push(81, 1, beat, 2.0, false); // tied over the bar line
                    continue;
                }
                if bar == 2 && k == 0 {
                    continue;
                }
                if bar == 3 && k == 0 {
                    push(83, 1, beat - 0.125, 0.125, true); // grace note
                }
                let p = melody[(bar + k) % 8];
                push(p, 1, beat, 1.0, false);
                if bar >= 6 {
                    push(p - 4, 1, beat, 1.0, false);
                    push(p - 7, 1, beat, 1.0, false);
                    push(p - 12, 1, beat, 1.0, false);
                }
            }
            let bass = if (4..6).contains(&bar) { 69 + bar as i32 } else { 43 + bar as i32 };
            push(bass, 2, 1.0 + (bar * 4) as f64, 2.0, false);
            push(bass + 4, 2, 3.0 + (bar * 4) as f64, 2.0, false);
        }
        (grid, notes)
    }

    /// A `<measure>` as written: number, implicit flag and the clef in force on staves 1 and 2.
    #[derive(Debug, Clone, PartialEq)]
    struct ParsedMeasure {
        number: i32,
        implicit: bool,
        clefs: [String; 2],
    }

    /// A pitched `<note>` as written; `onset_div` reconstructed from durations, chords,
    /// `<backup>` and `<forward>`.
    #[derive(Debug, Clone, PartialEq, Default)]
    struct ParsedNote {
        measure_index: usize,
        measure: i32,
        staff: i32,
        voice: i32,
        onset_div: i32,
        duration_div: i32,
        step: String,
        alter: i32,
        octave: i32,
        grace: bool,
        chord: bool,
        tie_start: bool,
        tie_stop: bool,
    }

    fn parse_document(xml: &[u8]) -> (Vec<ParsedMeasure>, Vec<ParsedNote>) {
        use quick_xml::events::Event;
        let mut rd = quick_xml::Reader::from_reader(xml);
        let mut buf = Vec::new();
        let (mut measures, mut notes) = (Vec::<ParsedMeasure>::new(), Vec::new());
        let mut clefs = [String::new(), String::new()];
        let mut path: Vec<String> = Vec::new();
        let mut note: Option<(ParsedNote, bool)> = None; // (note, is_rest)
        let (mut cursor, mut last_onset) = (0i32, 0i32);
        let mut clef_no = 1usize;
        let mut move_dur = 0i32;
        loop {
            let ev = rd.read_event_into(&mut buf).unwrap();
            match ev {
                Event::Eof => break,
                Event::Start(ref e) | Event::Empty(ref e) => {
                    let name = String::from_utf8(e.name().as_ref().to_vec()).unwrap();
                    let attr = |k: &str| {
                        e.try_get_attribute(k)
                            .unwrap()
                            .map(|a| String::from_utf8(a.value.to_vec()).unwrap())
                    };
                    match name.as_str() {
                        "measure" => {
                            measures.push(ParsedMeasure {
                                number: attr("number").unwrap().parse().unwrap(),
                                implicit: attr("implicit").as_deref() == Some("yes"),
                                clefs: clefs.clone(),
                            });
                            cursor = 0;
                        }
                        "note" => {
                            let m = measures.last().unwrap();
                            note = Some((
                                ParsedNote {
                                    measure_index: measures.len() - 1,
                                    measure: m.number,
                                    staff: 1,
                                    voice: 1,
                                    ..ParsedNote::default()
                                },
                                false,
                            ));
                        }
                        "clef" => clef_no = attr("number").map_or(1, |n| n.parse().unwrap()),
                        "rest" => note.as_mut().unwrap().1 = true,
                        "chord" => note.as_mut().unwrap().0.chord = true,
                        "grace" => note.as_mut().unwrap().0.grace = true,
                        "tie" => {
                            if let Some((n, _)) = note.as_mut() {
                                match attr("type").as_deref() {
                                    Some("start") => n.tie_start = true,
                                    Some("stop") => n.tie_stop = true,
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                    if matches!(ev, Event::Start(_)) {
                        path.push(name);
                    }
                }
                Event::Text(t) => {
                    let v = t.unescape().unwrap().to_string();
                    let tag = path.last().map(String::as_str).unwrap_or("");
                    let parent = path.iter().rev().nth(1).map(String::as_str).unwrap_or("");
                    if let Some((n, _)) = note.as_mut() {
                        match tag {
                            "step" => n.step = v,
                            "alter" => n.alter = v.parse().unwrap(),
                            "octave" => n.octave = v.parse().unwrap(),
                            "staff" => n.staff = v.parse().unwrap(),
                            "voice" => n.voice = v.parse().unwrap(),
                            "duration" => n.duration_div = v.parse().unwrap(),
                            _ => {}
                        }
                    } else if tag == "sign" && parent == "clef" {
                        clefs[clef_no - 1] = match v.as_str() {
                            "G" => "treble".to_string(),
                            "F" => "bass".to_string(),
                            other => other.to_string(),
                        };
                        // A clef at the start of a measure is in force for the whole measure.
                        if cursor == 0 {
                            measures.last_mut().unwrap().clefs = clefs.clone();
                        }
                    } else if tag == "duration" && (parent == "backup" || parent == "forward") {
                        move_dur = v.parse().unwrap();
                    }
                }
                Event::End(e) => {
                    path.pop();
                    match e.name().as_ref() {
                        b"note" => {
                            let (mut n, rest) = note.take().unwrap();
                            if n.chord {
                                n.onset_div = last_onset;
                            } else {
                                n.onset_div = cursor;
                                last_onset = cursor;
                                cursor += n.duration_div;
                            }
                            if !rest {
                                notes.push(n);
                            }
                        }
                        b"backup" => cursor -= move_dur,
                        b"forward" => cursor += move_dur,
                        _ => {}
                    }
                }
                _ => {}
            }
            buf.clear();
        }
        (measures, notes)
    }

    /// Check `lay` against the document it describes, field by field.
    fn assert_layout_matches_document(lay: &EngravingLayout, xml: &[u8]) {
        let (measures, written) = parse_document(xml);
        assert_eq!(lay.printed_measures.len(), measures.len());
        for (pm, m) in lay.printed_measures.iter().zip(&measures) {
            assert_eq!(
                (pm.number, pm.implicit, pm.clefs.clone()),
                (m.number, m.implicit, m.clefs.clone()),
                "measure {}",
                m.number
            );
        }
        let rows = lay.notes.as_ref().unwrap();
        assert_eq!(rows.len(), written.len());
        for (k, (r, w)) in rows.iter().zip(&written).enumerate() {
            let got = ParsedNote {
                measure_index: r.measure_index,
                measure: r.measure,
                staff: r.staff,
                voice: r.voice,
                onset_div: r.onset_div,
                duration_div: r.duration_div,
                step: r.step.clone(),
                alter: r.alter,
                octave: r.octave,
                grace: r.grace,
                chord: r.chord,
                tie_start: r.tie_start,
                tie_stop: r.tie_stop,
            };
            assert_eq!(&got, w, "note {k}");
            assert_eq!(r.index, k);
        }
    }

    #[test]
    fn layout_matches_a_notation_rich_document_written_as_before() {
        // The fixtures were written by the engraver before the layout existed (same input).
        const BEFORE_DEFAULT: &[u8] =
            include_bytes!("../tests/fixtures/notation_piece_default.musicxml");
        const BEFORE_EASY: &[u8] = include_bytes!("../tests/fixtures/notation_piece_easy.musicxml");
        let (grid, notes) = notation_piece();
        let grid_inp = GridInput::from_v2(&grid);
        let lmeta = LayoutMetadata {
            metre_segments: None,
            metre_qpb_segments: None,
            pickup_quarters: None,
            bar_start_quarters: None,
        };
        let meta = EngravingPipelineMetadata::default();
        let engrave = |opts: &EngravingOptions| {
            engrave_score_to_musicxml_bytes(
                &notes,
                &[],
                0,
                "major",
                Some("Notation"),
                None,
                &grid_inp,
                &lmeta,
                Some(&grid),
                &meta,
                opts,
            )
            .unwrap()
        };
        let easy = EngravingOptions {
            simplify: Some("easy".to_string()),
            ..EngravingOptions::default()
        };
        assert_eq!(engrave(&EngravingOptions::default()).xml_bytes, BEFORE_DEFAULT);
        assert_eq!(engrave(&easy).xml_bytes, BEFORE_EASY);

        for (base, before) in [
            (EngravingOptions::default(), Some(BEFORE_DEFAULT)),
            (easy, Some(BEFORE_EASY)),
            (
                EngravingOptions {
                    simplify: Some("clean".to_string()),
                    detect_repeats: false,
                    ..EngravingOptions::default()
                },
                None,
            ),
        ] {
            let out = engrave(&EngravingOptions {
                describe_layout: true,
                layout_notes: true,
                ..base.clone()
            });
            if let Some(before) = before {
                assert_eq!(out.xml_bytes, before);
            }
            let lay = out.layout.unwrap();
            assert_layout_matches_document(&lay, &out.xml_bytes);
            let pm = &lay.printed_measures;
            assert!(pm[0].implicit && pm[0].number == 0, "pickup");
            assert_eq!(pm[0].passes[0].unfolded_measure, 0);
            assert!(pm.iter().any(|m| m.clefs[1] == "treble"), "clef change on staff 2");
            let rows = lay.notes.as_ref().unwrap();
            assert!(rows.iter().any(|r| r.grace));
            assert!(rows.iter().any(|r| r.tie_start) && rows.iter().any(|r| r.tie_stop));
            // Identity survives simplification (which drops chord notes here): the row's
            // note_index and note_id name the same input note, with the written pitch.
            for r in rows {
                let src = &notes[r.note_index.unwrap()];
                assert_eq!(r.note_id.as_deref(), Some(src.note_id.as_str()));
                assert_eq!(r.pitch, src.pitch);
            }
            if base.simplify.as_deref() == Some("easy") {
                let kept: std::collections::BTreeSet<usize> =
                    rows.iter().filter_map(|r| r.note_index).collect();
                assert!(kept.len() < notes.len(), "easy drops notes");
            }
        }
    }

    #[test]
    fn layout_passes_and_measure_map_share_one_timing_grid() {
        // An explicit grid whose times differ from the timing grid: the layout's passes and its
        // measure map still report the same boundaries.
        // Two explicit grids: one with shifted times, one with two quarters per beat.
        let (grid, notes) = notation_piece();
        let mut shifted = grid.clone();
        for b in shifted.beats_sec.iter_mut() {
            *b += 10.0;
        }
        let mut half_note_beats = grid.clone();
        for s in half_note_beats.metre_segments.iter_mut() {
            s.quarters_per_beat = 2.0;
        }
        let grid_inp = GridInput::from_v2(&grid);
        let lmeta = LayoutMetadata {
            metre_segments: None,
            metre_qpb_segments: None,
            pickup_quarters: None,
            bar_start_quarters: None,
        };
        for (explicit, detect_repeats) in [
            (&shifted, true),
            (&shifted, false),
            (&half_note_beats, true),
            (&half_note_beats, false),
        ] {
            let out = engrave_score_to_musicxml_bytes(
                &notes,
                &[],
                0,
                "major",
                None,
                None,
                &grid_inp,
                &lmeta,
                Some(explicit),
                &EngravingPipelineMetadata::default(),
                &EngravingOptions {
                    describe_layout: true,
                    detect_repeats,
                    ..EngravingOptions::default()
                },
            )
            .unwrap();
            let lay = out.layout.unwrap();
            let mm: HashMap<i32, &MeasureMapEntry> =
                lay.measure_map.iter().map(|e| (e.measure, e)).collect();
            for m in &lay.printed_measures {
                for p in &m.passes {
                    let e = mm[&p.unfolded_measure];
                    assert!((e.start_sec - p.start_sec).abs() < 1e-9, "measure {}", m.number);
                    assert!((e.end_sec - p.end_sec).abs() < 1e-9, "measure {}", m.number);
                }
            }
        }
    }

    #[test]
    fn layout_note_index_is_none_for_ambiguous_ids() {
        let (grid, mut notes) = notation_piece();
        notes[2].note_id = notes[1].note_id.clone();
        notes[3].note_id.clear();
        let grid_inp = GridInput::from_v2(&grid);
        let lmeta = LayoutMetadata {
            metre_segments: None,
            metre_qpb_segments: None,
            pickup_quarters: None,
            bar_start_quarters: None,
        };
        let out = engrave_score_to_musicxml_bytes(
            &notes,
            &[],
            0,
            "major",
            None,
            None,
            &grid_inp,
            &lmeta,
            Some(&grid),
            &EngravingPipelineMetadata::default(),
            &EngravingOptions {
                describe_layout: true,
                layout_notes: true,
                ..EngravingOptions::default()
            },
        )
        .unwrap();
        let rows = out.layout.unwrap().notes.unwrap();
        let ambiguous = [notes[1].note_id.clone(), String::new()];
        let mut seen = 0;
        for r in &rows {
            let id = r.note_id.clone().unwrap();
            if ambiguous.contains(&id) {
                assert_eq!(r.note_index, None, "{id:?}");
                seen += 1;
            } else {
                assert_eq!(notes[r.note_index.unwrap()].note_id, id);
            }
        }
        assert!(seen >= 3, "the three affected notes are written");
    }

    #[test]
    fn layout_of_an_empty_score_agrees_with_its_repeat_map() {
        // With a few beats, and with no beats at all (what the engine hands over for an empty
        // piece): the printed measure's passes are the repeat payload's, never contradicting it.
        for beats in [vec![0.0, 0.5, 1.0, 1.5], Vec::new()] {
            let n = beats.len();
            let grid = BeatGridV2::new(
                beats,
                if n > 0 { vec![0] } else { Vec::new() },
                Vec::new(),
                0,
                120.0,
                vec![0.9; n],
                Vec::new(),
                BTreeMap::new(),
            );
            let grid_inp = GridInput::from_v2(&grid);
            let lmeta = LayoutMetadata {
                metre_segments: None,
                metre_qpb_segments: None,
                pickup_quarters: None,
                bar_start_quarters: None,
            };
            let out = engrave_score_to_musicxml_bytes(
                &[],
                &[],
                0,
                "major",
                None,
                None,
                &grid_inp,
                &lmeta,
                Some(&grid),
                &EngravingPipelineMetadata::default(),
                &EngravingOptions {
                    describe_layout: true,
                    layout_notes: true,
                    ..EngravingOptions::default()
                },
            )
            .unwrap();
            let lay = out.layout.unwrap();
            assert_layout_matches_document(&lay, &out.xml_bytes);
            assert!(!lay.printed_measures.is_empty(), "{n} beats");
            if n == 0 {
                assert!(lay.measure_map.is_empty());
            }
            for m in &lay.printed_measures {
                let v = lay
                    .repeat_map
                    .visual_measure_times
                    .iter()
                    .find(|v| v.visual_measure == m.number);
                if let Some(v) = v {
                    assert!(!v.passes.is_empty());
                    assert_eq!(v.passes, m.passes, "{n} beats");
                }
            }
            assert!(lay.notes.unwrap().is_empty());
        }
    }

    #[test]
    fn folded_layout_with_endings_maps_printed_measures_to_their_sources() {
        // Bars 1-8 played twice (9-16) with different last bars (8 vs 16), then two bars of coda:
        // printed and unfolded measure numbers diverge after the repeat.
        let melody = [60, 62, 64, 65, 67, 69, 71, 72];
        let (grid, notes) = piece_of_bars(18, |bar, beat| match bar {
            8 => (74 + beat as i32, 41),
            16 => (79 - beat as i32, 31),
            17 | 18 => (84 - 2 * beat as i32 - bar as i32, 50 + bar as i32),
            _ => {
                let p = (bar - 1) % 8;
                (melody[(p + beat) % 8] + 12, 36 + p as i32)
            }
        });
        let grid_inp = GridInput::from_v2(&grid);
        let lmeta = LayoutMetadata {
            metre_segments: None,
            metre_qpb_segments: None,
            pickup_quarters: None,
            bar_start_quarters: None,
        };
        let out = engrave_score_to_musicxml_bytes(
            &notes,
            &[],
            0,
            "major",
            None,
            None,
            &grid_inp,
            &lmeta,
            Some(&grid),
            &EngravingPipelineMetadata::default(),
            &EngravingOptions {
                describe_layout: true,
                layout_notes: true,
                ..EngravingOptions::default()
            },
        )
        .unwrap();
        let lay = out.layout.unwrap();
        assert_layout_matches_document(&lay, &out.xml_bytes);
        assert!(lay.folded, "the passage folds");
        let rep = &lay.repeat_map.repeats[0];
        assert!(rep.volta1_unfolded.is_some(), "with endings: {rep:?}");
        assert!(lay.printed_measures.len() < 18);

        let unfolded_of = |pm: &crate::rendition::PrintedMeasure| -> Vec<(i32, i32)> {
            pm.passes.iter().map(|p| (p.pass_index, p.unfolded_measure)).collect()
        };
        let mut seen = Vec::new();
        for pm in &lay.printed_measures {
            assert_eq!(pm.time_signature, "4/4", "measure {}", pm.number);
            let passes = unfolded_of(pm);
            assert!(!passes.is_empty(), "measure {}", pm.number);
            // Passes in playing order (a second ending is played only in pass 2); the printed
            // notes are those of the first unfolded measure it plays.
            assert!(passes.windows(2).all(|w| w[0].0 < w[1].0), "measure {}", pm.number);
            assert!(passes.iter().all(|p| p.0 == 1 || p.0 == 2), "measure {}", pm.number);
            assert_eq!(pm.source_measure, passes[0].1, "measure {}", pm.number);
            seen.extend(passes.iter().map(|p| p.1));
        }
        // Every unfolded measure is played exactly once across the printed measures.
        seen.sort_unstable();
        assert_eq!(seen, (1..=18).collect::<Vec<i32>>());
        // The coda's printed number is below its unfolded number, and it shows the coda's notes.
        let coda = lay.printed_measures.last().unwrap();
        assert_eq!(coda.source_measure, 18);
        assert!(coda.number < 18);
        let rows = lay.notes.as_ref().unwrap();
        let by_index: Vec<&crate::rendition::PrintedMeasure> = lay.printed_measures.iter().collect();
        for r in rows {
            let pm = by_index[r.measure_index];
            let src = &notes[r.note_index.expect("unique ids")];
            assert_eq!(Some(&src.note_id), r.note_id.as_ref());
            assert_eq!(src.measure, pm.source_measure, "note {:?} in printed {}", r.note_id, pm.number);
            assert_eq!(src.pitch, r.pitch);
        }
    }

    #[test]
    fn layout_describes_the_written_document_and_detect_repeats_off_unfolds() {
        let (grid, notes) = repeated_piece();
        let grid_inp = GridInput::from_v2(&grid);
        let lmeta = LayoutMetadata {
            metre_segments: None,
            metre_qpb_segments: None,
            pickup_quarters: None,
            bar_start_quarters: None,
        };
        let meta = EngravingPipelineMetadata::default();
        let engrave = |opts: &EngravingOptions| {
            engrave_score_to_musicxml_bytes(
                &notes,
                &[],
                0,
                "major",
                Some("T"),
                None,
                &grid_inp,
                &lmeta,
                Some(&grid),
                &meta,
                opts,
            )
        };
        let with_layout = |o: EngravingOptions| EngravingOptions {
            describe_layout: true,
            layout_notes: true,
            ..o
        };

        for base in [
            EngravingOptions::default(),
            EngravingOptions {
                simplify: Some("easy".to_string()),
                ..EngravingOptions::default()
            },
            EngravingOptions {
                detect_repeats: false,
                ..EngravingOptions::default()
            },
        ] {
            let plain = engrave(&base).unwrap();
            assert!(plain.layout.is_none());
            let out = engrave(&with_layout(base.clone())).unwrap();
            // Describing the layout never changes the document or the cached repeat map.
            assert_eq!(out.xml_bytes, plain.xml_bytes);
            assert_eq!(out.updated_repeat_map, plain.updated_repeat_map);
            let lay = out.layout.unwrap();
            assert_eq!(lay.schema_version, 1);
            assert_eq!(lay.divisions, DIVISIONS_PER_QUARTER);

            assert_layout_matches_document(&lay, &out.xml_bytes);
            let rows = lay.notes.as_ref().unwrap();
            assert!(rows.iter().all(|r| r.note_id.is_some() && r.note_index.is_some()));
            // Every written note maps back to the input note it was written from.
            for row in rows {
                let src = &notes[row.note_index.unwrap()];
                assert_eq!(Some(&src.note_id), row.note_id.as_ref());
                assert_eq!(src.pitch, row.pitch);
            }
            // Every unfolded measure is played by exactly one printed measure, in time order.
            let mut played: Vec<(i32, f64)> = lay
                .printed_measures
                .iter()
                .flat_map(|m| m.passes.iter().map(|p| (p.unfolded_measure, p.start_sec)))
                .collect();
            played.sort_by_key(|p| p.0);
            assert_eq!(played.iter().map(|p| p.0).collect::<Vec<_>>(), (1..=16).collect::<Vec<_>>());
            assert!(played.windows(2).all(|w| w[0].1 < w[1].1));
            assert!(lay.printed_measures.iter().all(|m| m.clefs[0] == "treble" && m.clefs[1] == "bass"));

            if base.detect_repeats {
                assert!(lay.folded, "the repeated passage folds");
                assert_eq!(lay.printed_measures.len(), 8);
                assert!(lay.printed_measures.iter().all(|m| m.passes.len() == 2));
                assert_eq!(lay.printed_measures[2].passes[1].unfolded_measure, 11);
            } else {
                assert!(!lay.folded && !lay.repeat_map.folded);
                assert_eq!(lay.printed_measures.len(), 16);
                assert!(lay
                    .printed_measures
                    .iter()
                    .all(|m| m.passes.len() == 1 && m.source_measure == m.number));
            }
        }

        // detect_repeats=false is the engraving a repeat config that never qualifies produces.
        let off = engrave(&EngravingOptions {
            detect_repeats: false,
            ..EngravingOptions::default()
        })
        .unwrap();
        let never = engrave(&EngravingOptions {
            custom_repeat_config: Some(RepeatConfig {
                min_bars: 1_000_000,
                ..RepeatConfig::default()
            }),
            ..EngravingOptions::default()
        })
        .unwrap();
        assert_eq!(off.xml_bytes, never.xml_bytes);
        assert!(off.updated_repeat_map.is_none());
        assert!(engrave(&EngravingOptions {
            detect_repeats: false,
            custom_repeat_config: Some(RepeatConfig::default()),
            ..EngravingOptions::default()
        })
        .is_err());

        // A cached folded map is not reused when detection is off.
        let folded_rm = engrave(&EngravingOptions::default()).unwrap().updated_repeat_map.unwrap();
        assert!(folded_rm.folded);
        let cached_meta = EngravingPipelineMetadata {
            repeat_map: Some(folded_rm),
            ..EngravingPipelineMetadata::default()
        };
        let off_cached = engrave_score_to_musicxml_bytes(
            &notes,
            &[],
            0,
            "major",
            Some("T"),
            None,
            &grid_inp,
            &lmeta,
            Some(&grid),
            &cached_meta,
            &EngravingOptions {
                detect_repeats: false,
                ..EngravingOptions::default()
            },
        )
        .unwrap();
        assert_eq!(off_cached.xml_bytes, off.xml_bytes);
    }

    #[test]
    fn native_engraving_pipeline_applies_custom_ottava_config() {
        let grid = BeatGridV2::new(
            (0..20).map(|i| i as f64 * 0.5).collect(),
            vec![0, 4, 8, 12, 16],
            vec![MetreSegment {
                start_bar: 0,
                end_bar: 5,
                pulse_grouping_id: 2,
                written_ts_id: ts_to_written_id(4, 4),
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 10.0,
            }],
            0,
            120.0,
            vec![0.9; 20],
            Vec::new(),
            BTreeMap::new(),
        );
        let notes: Vec<QuantizedNote> = (0..8)
            .map(|i| QuantizedNote {
                note_id: format!("hi_{i}"),
                pitch: 91 + (i % 3),
                onset_sec: i as f64 * 0.5,
                offset_sec: (i + 1) as f64 * 0.5,
                velocity: 80,
                onset_beat: i as f64,
                duration_beat: 1.0,
                onset_quarter: i as f64,
                duration_quarter: 1.0,
                measure: 1 + (i / 4),
                beat_in_measure: (i % 4) as f64,
                subdivision: 4,
                staff: 1,
                voice: 1,
                under_pedal: false,
                is_grace: false,
                is_staccato: false,
                step: "G".to_string(),
                alter: 0,
                octave: 6,
            })
            .collect();
        let grid_inp = GridInput::from_v2(&grid);
        let lmeta = LayoutMetadata {
            metre_segments: None,
            metre_qpb_segments: None,
            pickup_quarters: None,
            bar_start_quarters: None,
        };
        let meta = EngravingPipelineMetadata::default();
        let def_xml = String::from_utf8(
            engrave_score_to_musicxml_bytes(
                &notes,
                &[],
                0,
                "major",
                None,
                None,
                &grid_inp,
                &lmeta,
                Some(&grid),
                &meta,
                &EngravingOptions::default(),
            )
            .unwrap()
            .xml_bytes,
        )
        .unwrap();
        assert!(def_xml.contains("<octave-shift type=\"down\" size=\"8\""));

        let suppress_cfg = OttavaConfig {
            bias_8va: -100.0,
            ..OttavaConfig::default()
        };
        let no_ott_xml = String::from_utf8(
            engrave_score_to_musicxml_bytes(
                &notes,
                &[],
                0,
                "major",
                None,
                None,
                &grid_inp,
                &lmeta,
                Some(&grid),
                &meta,
                &EngravingOptions {
                    ottava_config: Some(suppress_cfg),
                    ..EngravingOptions::default()
                },
            )
            .unwrap()
            .xml_bytes,
        )
        .unwrap();
        assert!(!no_ott_xml.contains("<octave-shift"));
    }

    /// Eight 4/4 bars (0.5 s per quarter): bars 1-4 and 5-8 carry the same two-hand motif.
    fn repeated_piece_for_layout() -> (BeatGridV2, Vec<QuantizedNote>) {
        repeated_piece_with_tail(0)
    }

    /// [`repeated_piece_for_layout`] followed by `tail_bars` (0 or 1) distinct bars after the repeat.
    fn repeated_piece_with_tail(tail_bars: usize) -> (BeatGridV2, Vec<QuantizedNote>) {
        let n_bars = 8 + tail_bars;
        let grid = BeatGridV2::new(
            (0..4 * n_bars).map(|i| i as f64 * 0.5).collect(),
            (0..n_bars).map(|b| 4 * b).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: n_bars as i32,
                pulse_grouping_id: 2,
                written_ts_id: ts_to_written_id(4, 4),
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 10.0,
            }],
            0,
            120.0,
            vec![0.9; 4 * n_bars],
            Vec::new(),
            BTreeMap::new(),
        );
        let rh = [[72, 74, 76, 79], [77, 76, 74, 72], [74, 76, 77, 81], [79, 77, 76, 74]];
        let lh = [[48, 55, 52, 55], [53, 57, 55, 57], [50, 57, 53, 57], [43, 50, 47, 50]];
        let tail_rh = [81, 79, 77, 76];
        let tail_lh = [38, 40, 41, 43];
        let natural = |p: i32| -> (&'static str, i32) {
            let pc = p.rem_euclid(12);
            let step = match pc {
                0 => "C",
                2 => "D",
                4 => "E",
                5 => "F",
                7 => "G",
                9 => "A",
                11 => "B",
                _ => unreachable!(),
            };
            (step, p / 12 - 1)
        };
        let mut notes = Vec::new();
        for bar in 0..n_bars {
            for k in 0..4usize {
                let pair = if bar >= 8 {
                    [(1, tail_rh[k]), (2, tail_lh[k])]
                } else {
                    [(1, rh[bar % 4][k]), (2, lh[bar % 4][k])]
                };
                for (staff, pitch) in pair {
                    let q = (bar * 4 + k) as f64;
                    let (step, octave) = natural(pitch);
                    notes.push(QuantizedNote {
                        note_id: format!("n_{bar}_{k}_{staff}"),
                        pitch,
                        onset_sec: q * 0.5,
                        offset_sec: (q + 1.0) * 0.5,
                        velocity: 75,
                        onset_beat: q,
                        duration_beat: 1.0,
                        onset_quarter: q,
                        duration_quarter: 1.0,
                        measure: bar as i32 + 1,
                        beat_in_measure: k as f64,
                        subdivision: 4,
                        staff,
                        voice: 1,
                        under_pedal: false,
                        is_grace: false,
                        is_staccato: false,
                        step: step.to_string(),
                        alter: 0,
                        octave,
                    });
                }
            }
        }
        (grid, notes)
    }

    fn engrave_piece(
        grid: &BeatGridV2,
        notes: &[QuantizedNote],
        meta: &EngravingPipelineMetadata,
        options: &EngravingOptions,
    ) -> EngravedMusicXmlOutput {
        let grid_inp = GridInput::from_v2(grid);
        let lmeta = LayoutMetadata {
            metre_segments: None,
            metre_qpb_segments: None,
            pickup_quarters: None,
            bar_start_quarters: None,
        };
        engrave_score_to_musicxml_bytes(
            notes,
            &[],
            0,
            "major",
            None,
            None,
            &grid_inp,
            &lmeta,
            Some(grid),
            meta,
            options,
        )
        .unwrap()
    }

    /// Text of `<measure number="n">` (up to the next measure).
    fn measure_xml(xml: &str, n: i32) -> &str {
        let tag = format!("<measure number=\"{n}\">");
        let start = xml.find(&tag).unwrap_or_else(|| panic!("no measure {n}"));
        let rest = &xml[start + tag.len()..];
        &rest[..rest.find("<measure number=").unwrap_or(rest.len())]
    }

    fn staff2_clef_sign(m: &str) -> Option<&str> {
        let at = m.find("<clef number=\"2\">")?;
        let rest = &m[at..];
        let s = rest.find("<sign>")? + "<sign>".len();
        Some(&rest[s..s + 1])
    }

    fn clef_lock(staff: i32, clef: &str, start_bar: i32, end_bar: i32) -> BTreeMap<i32, Vec<ClefSegment>> {
        BTreeMap::from([(
            staff,
            vec![ClefSegment { start_bar, end_bar, clef: clef.to_string() }],
        )])
    }

    #[test]
    fn clef_locks_overlay_only_locked_bars_and_gate_repeat_folding() {
        let (grid, notes) = repeated_piece_for_layout();
        let opts = EngravingOptions::default();
        let plain = engrave_piece(&grid, &notes, &EngravingPipelineMetadata::default(), &opts);
        let plain_xml = String::from_utf8(plain.xml_bytes.clone()).unwrap();
        let plain_map = plain.updated_repeat_map.clone().unwrap();
        // baseline: the repeat folds to four printed bars; staff 2 is estimated as bass
        assert!(plain_map.folded);
        assert!(plain_xml.contains("<repeat direction=\"forward\" />"));
        assert_eq!(plain_xml.matches("<measure number=").count(), 4);
        assert_eq!(staff2_clef_sign(measure_xml(&plain_xml, 1)), Some("F"));

        // no locks (None or empty map) leave the output untouched
        let empty = EngravingPipelineMetadata {
            clef_locks: Some(BTreeMap::new()),
            ..EngravingPipelineMetadata::default()
        };
        assert_eq!(engrave_piece(&grid, &notes, &empty, &opts).xml_bytes, plain.xml_bytes);

        // lock covers one pass only: not folded, only the locked bars change
        let one_pass = EngravingPipelineMetadata {
            clef_locks: Some(clef_lock(2, "treble", 4, 8)),
            ..EngravingPipelineMetadata::default()
        };
        let out = engrave_piece(&grid, &notes, &one_pass, &opts);
        let xml = String::from_utf8(out.xml_bytes).unwrap();
        assert!(!out.updated_repeat_map.unwrap().folded);
        assert!(!xml.contains("<repeat direction="));
        assert_eq!(xml.matches("<measure number=").count(), 8);
        assert_eq!(staff2_clef_sign(measure_xml(&xml, 1)), Some("F"));
        assert!(staff2_clef_sign(measure_xml(&xml, 4)).is_none());
        assert_eq!(staff2_clef_sign(measure_xml(&xml, 5)), Some("G"));
        assert!(staff2_clef_sign(measure_xml(&xml, 6)).is_none());

        // identical lock on both passes still folds and prints the locked clef once
        let both = EngravingPipelineMetadata {
            clef_locks: Some(BTreeMap::from([(
                2,
                vec![
                    ClefSegment { start_bar: 0, end_bar: 4, clef: "treble".to_string() },
                    ClefSegment { start_bar: 4, end_bar: 8, clef: "treble".to_string() },
                ],
            )])),
            ..EngravingPipelineMetadata::default()
        };
        let out = engrave_piece(&grid, &notes, &both, &opts);
        let xml = String::from_utf8(out.xml_bytes).unwrap();
        assert!(out.updated_repeat_map.unwrap().folded);
        assert_eq!(xml.matches("<measure number=").count(), 4);
        assert_eq!(staff2_clef_sign(measure_xml(&xml, 1)), Some("G"));

        // a lock inside the first pass only (bars 1-2) also blocks folding
        let first_half = EngravingPipelineMetadata {
            clef_locks: Some(clef_lock(1, "bass", 1, 3)),
            ..EngravingPipelineMetadata::default()
        };
        let out = engrave_piece(&grid, &notes, &first_half, &opts);
        assert!(!out.updated_repeat_map.unwrap().folded);

        // a cached folded repeat_map is reused without locks, dropped when locks differ per pass
        let cached = EngravingPipelineMetadata {
            repeat_map: Some(plain_map.clone()),
            ..EngravingPipelineMetadata::default()
        };
        let reused = engrave_piece(&grid, &notes, &cached, &opts);
        assert!(reused.updated_repeat_map.is_none());
        assert_eq!(reused.xml_bytes, plain.xml_bytes);
        let cached_locked = EngravingPipelineMetadata {
            repeat_map: Some(plain_map.clone()),
            clef_locks: Some(clef_lock(2, "treble", 4, 8)),
            ..EngravingPipelineMetadata::default()
        };
        let out = engrave_piece(&grid, &notes, &cached_locked, &opts);
        let xml = String::from_utf8(out.xml_bytes).unwrap();
        assert!(!out.updated_repeat_map.unwrap().folded);
        assert_eq!(xml.matches("<measure number=").count(), 8);
        let cached_same = EngravingPipelineMetadata {
            repeat_map: Some(plain_map),
            clef_locks: both.clef_locks.clone(),
            ..EngravingPipelineMetadata::default()
        };
        let out = engrave_piece(&grid, &notes, &cached_same, &opts);
        assert!(out.updated_repeat_map.is_none());
        let xml = String::from_utf8(out.xml_bytes).unwrap();
        assert_eq!(xml.matches("<measure number=").count(), 4);
        assert_eq!(staff2_clef_sign(measure_xml(&xml, 1)), Some("G"));

        // simplify (no cached map, fresh detection) honours locks too
        let simp = EngravingOptions { simplify: Some("easy".to_string()), ..EngravingOptions::default() };
        let out = engrave_piece(&grid, &notes, &one_pass, &simp);
        let xml = String::from_utf8(out.xml_bytes).unwrap();
        assert_eq!(staff2_clef_sign(measure_xml(&xml, 5)), Some("G"));
        assert!(!xml.contains("<repeat direction=\"forward\""));
    }

    #[test]
    fn folded_print_maps_locked_clefs_through_unfolded_bars() {
        // Fold a repeat that starts after an unrelated bar so visual != unfolded numbering.
        let (grid, notes) = repeated_piece_for_layout();
        let folded_spec = engrave_piece(&grid, &notes, &EngravingPipelineMetadata::default(), &EngravingOptions::default())
            .updated_repeat_map
            .unwrap();
        assert!(folded_spec.folded);
        // lock on the kept first pass bars 3-4 (0-based 2..4) and the dropped second pass equally
        let locks = BTreeMap::from([(
            1,
            vec![
                ClefSegment { start_bar: 2, end_bar: 4, clef: "bass".to_string() },
                ClefSegment { start_bar: 6, end_bar: 8, clef: "bass".to_string() },
            ],
        )]);
        let meta = EngravingPipelineMetadata {
            clef_locks: Some(locks),
            ..EngravingPipelineMetadata::default()
        };
        let out = engrave_piece(&grid, &notes, &meta, &EngravingOptions::default());
        assert!(out.updated_repeat_map.unwrap().folded);
        let xml = String::from_utf8(out.xml_bytes).unwrap();
        assert_eq!(xml.matches("<measure number=").count(), 4);
        let staff1_sign = |m: &str| -> Option<String> {
            let at = m.find("<clef number=\"1\">")?;
            let rest = &m[at..];
            let sg = rest.find("<sign>")? + "<sign>".len();
            Some(rest[sg..sg + 1].to_string())
        };
        // printed measures 3-4 are the locked ones: bass clef is printed at 3 and kept through 4
        assert_eq!(staff1_sign(measure_xml(&xml, 1)).as_deref(), Some("G"));
        assert!(staff1_sign(measure_xml(&xml, 2)).is_none());
        assert_eq!(staff1_sign(measure_xml(&xml, 3)).as_deref(), Some("F"));
        assert!(staff1_sign(measure_xml(&xml, 4)).is_none());
    }

    fn staff_clef_sign(m: &str, staff: i32) -> Option<&str> {
        let at = m.find(&format!("<clef number=\"{staff}\">"))?;
        let rest = &m[at..];
        let sg = rest.find("<sign>")? + "<sign>".len();
        Some(&rest[sg..sg + 1])
    }

    #[test]
    fn folded_clef_lock_after_the_repeat_is_mapped_to_the_renumbered_measure() {
        // 9 unfolded bars: repeat of bars 1-4 / 5-8 folds to printed 1-4, bar 9 prints as measure 5.
        let (grid, notes) = repeated_piece_with_tail(1);
        let opts = EngravingOptions::default();
        let base = EngravingPipelineMetadata::default();
        let plain = engrave_piece(&grid, &notes, &base, &opts);
        let plain_map = plain.updated_repeat_map.clone().unwrap();
        assert!(plain_map.folded);
        let plain_xml = String::from_utf8(plain.xml_bytes.clone()).unwrap();
        assert_eq!(plain_xml.matches("<measure number=").count(), 5);
        assert_eq!(staff_clef_sign(measure_xml(&plain_xml, 1), 2), Some("F"));
        assert!(staff_clef_sign(measure_xml(&plain_xml, 5), 2).is_none());

        // pin staff 2 to treble on unfolded bar 9 only (0-based bar 8)
        let lock = Some(clef_lock(2, "treble", 8, 9));
        let check = |xml: &str| {
            assert_eq!(xml.matches("<measure number=").count(), 5);
            for m in 1..=4 {
                assert!(
                    m == 1 || staff_clef_sign(measure_xml(xml, m), 2).is_none(),
                    "m{m}"
                );
            }
            assert_eq!(staff_clef_sign(measure_xml(xml, 1), 2), Some("F"));
            assert_eq!(staff_clef_sign(measure_xml(xml, 5), 2), Some("G"));
        };
        // freshly detected repeat
        let fresh = engrave_piece(
            &grid,
            &notes,
            &EngravingPipelineMetadata { clef_locks: lock.clone(), ..base.clone() },
            &opts,
        );
        assert!(fresh.updated_repeat_map.unwrap().folded);
        check(&String::from_utf8(fresh.xml_bytes).unwrap());
        // cached repeat map is reused (lock is identical across both passes: none) and mapped the same
        let cached = engrave_piece(
            &grid,
            &notes,
            &EngravingPipelineMetadata {
                clef_locks: lock,
                repeat_map: Some(plain_map),
                ..base
            },
            &opts,
        );
        assert!(cached.updated_repeat_map.is_none());
        check(&String::from_utf8(cached.xml_bytes).unwrap());
    }

    #[test]
    fn unbounded_clef_lock_covers_measures_that_exist_only_through_tied_notes() {
        // a final note tied across bars 8-10 (31 + 9 quarters) adds printed measures 9 and 10
        let (grid, mut notes) = repeated_piece_for_layout();
        let mut tied = notes.last().unwrap().clone();
        tied.note_id = "long".to_string();
        tied.staff = 1;
        tied.onset_quarter = 31.0;
        tied.onset_beat = 31.0;
        tied.onset_sec = 15.5;
        tied.offset_sec = 20.0;
        tied.duration_quarter = 9.0;
        tied.duration_beat = 9.0;
        tied.measure = 8;
        tied.beat_in_measure = 3.0;
        notes.push(tied);
        let opts = EngravingOptions { custom_repeat_config: Some(RepeatConfig { min_bars: 100, ..RepeatConfig::default() }), ..EngravingOptions::default() };
        let meta = EngravingPipelineMetadata {
            clef_locks: Some(clef_lock(2, "treble", 0, i32::MAX)),
            ..EngravingPipelineMetadata::default()
        };
        let out = engrave_piece(&grid, &notes, &meta, &opts);
        let xml = String::from_utf8(out.xml_bytes).unwrap();
        let n = xml.matches("<measure number=").count() as i32;
        assert!(n >= 10, "expected tied note to add measures, got {n}");
        assert_eq!(staff_clef_sign(measure_xml(&xml, 1), 2), Some("G"));
        for m in 2..=n {
            assert!(staff_clef_sign(measure_xml(&xml, m), 2).is_none(), "m{m} re-printed a clef");
        }
    }

    #[test]
    fn bounded_key_segment_end_hands_back_to_the_estimate_after_the_last_bar() {
        let (grid, notes) = repeated_piece_for_layout();
        let opts = EngravingOptions { custom_repeat_config: Some(RepeatConfig { min_bars: 100, ..RepeatConfig::default() }), ..EngravingOptions::default() };
        let meta = EngravingPipelineMetadata {
            key_segments: Some(vec![
                (0, 6, 0, "major".to_string()),
                (6, 7, -5, "major".to_string()),
                (7, i32::MAX, 0, "major".to_string()),
            ]),
            ..EngravingPipelineMetadata::default()
        };
        let xml = String::from_utf8(engrave_piece(&grid, &notes, &meta, &opts).xml_bytes).unwrap();
        assert!(measure_xml(&xml, 7).contains("<fifths>-5</fifths>"));
        assert!(measure_xml(&xml, 8).contains("<fifths>0</fifths>"));
    }

    #[test]
    fn mode_only_key_change_prints_only_when_mode_aware() {
        let (grid, notes) = repeated_piece_for_layout();
        let opts = EngravingOptions { custom_repeat_config: Some(RepeatConfig { min_bars: 100, ..RepeatConfig::default() }), ..EngravingOptions::default() };
        let segs = Some(vec![
            (0, 3, -2, "major".to_string()),
            (3, i32::MAX, -2, "minor".to_string()),
        ]);
        let off = EngravingPipelineMetadata { key_segments: segs.clone(), ..EngravingPipelineMetadata::default() };
        let on = EngravingPipelineMetadata { mode_aware_key_changes: true, ..off.clone() };
        let xml_off = String::from_utf8(engrave_piece(&grid, &notes, &off, &opts).xml_bytes).unwrap();
        let xml_on = String::from_utf8(engrave_piece(&grid, &notes, &on, &opts).xml_bytes).unwrap();
        // default behaviour (no key locks) is unchanged: only fifths changes print a key
        assert!(!measure_xml(&xml_off, 4).contains("<key>"));
        assert!(measure_xml(&xml_on, 4).contains("<mode>minor</mode>"));
        assert!(!measure_xml(&xml_on, 5).contains("<key>"));
    }

    #[test]
    fn with_key_locks_cached_and_fresh_folds_agree() {
        let (grid, notes) = repeated_piece_for_layout();
        let opts = EngravingOptions::default();
        let plain_map = engrave_piece(&grid, &notes, &EngravingPipelineMetadata::default(), &opts)
            .updated_repeat_map
            .unwrap();
        assert!(plain_map.folded);
        let run = |segs: Vec<(i32, i32, i32, String)>, cached: bool| {
            let meta = EngravingPipelineMetadata {
                key_segments: Some(segs),
                mode_aware_key_changes: true,
                repeat_map: cached.then(|| plain_map.clone()),
                ..EngravingPipelineMetadata::default()
            };
            let out = engrave_piece(&grid, &notes, &meta, &opts);
            (out.xml_bytes, out.updated_repeat_map.map(|m| m.folded))
        };
        let seg = |s, e, f, m: &str| (s, e, f, m.to_string());
        let cases = [
            // one key for the whole piece: folds, cached == fresh
            (vec![seg(0, i32::MAX, -2, "minor")], 4usize, true),
            // matching mid-pass key changes in both passes: a key change inside a repeat span
            // blocks folding in fresh detection, and the cached fold must not bypass that
            (vec![seg(0, 2, 0, "major"), seg(2, 4, -2, "major"), seg(4, 6, 0, "major"), seg(6, i32::MAX, -2, "major")], 8, false),
            // fifths differ between the passes: no fold
            (vec![seg(0, 4, 0, "major"), seg(4, i32::MAX, 2, "major")], 8, false),
            // mode-only difference between the passes: no fold
            (vec![seg(0, 4, -2, "major"), seg(4, i32::MAX, -2, "minor")], 8, false),
        ];
        for (segs, n_measures, folds) in cases {
            let (fresh_xml, fresh_folded) = run(segs.clone(), false);
            let (cached_xml, cached_folded) = run(segs, true);
            assert_eq!(fresh_xml, cached_xml);
            assert_eq!(fresh_folded, Some(folds));
            assert_eq!(cached_folded, Some(folds)); // cache never reused: map is recomputed
            assert_eq!(
                String::from_utf8(fresh_xml).unwrap().matches("<measure number=").count(),
                n_measures
            );
        }
    }

    #[test]
    fn engrave_with_layout_honors_clef_and_key_locks_across_modes() {
        let (grid, notes) = repeated_piece_for_layout();
        let plain_map = engrave_piece(
            &grid,
            &notes,
            &EngravingPipelineMetadata::default(),
            &EngravingOptions::default(),
        )
        .updated_repeat_map
        .unwrap();
        assert!(plain_map.folded);

        // 1. Clef lock on pass 2 only (bars 4..8, 0-based) must invalidate cached fold & show locked clef in layout.
        let mut locks_p2 = BTreeMap::new();
        locks_p2.insert(
            2,
            vec![ClefSegment {
                start_bar: 4,
                end_bar: 8,
                clef: "treble".to_string(),
            }],
        );
        let meta_p2 = EngravingPipelineMetadata {
            repeat_map: Some(plain_map.clone()),
            clef_locks: Some(locks_p2),
            ..EngravingPipelineMetadata::default()
        };
        let out_p2 = engrave_piece(
            &grid,
            &notes,
            &meta_p2,
            &EngravingOptions {
                describe_layout: true,
                layout_notes: true,
                ..EngravingOptions::default()
            },
        );
        let lay_p2 = out_p2.layout.unwrap();
        assert!(!lay_p2.folded, "second-pass-only clef lock must unfold");
        assert_eq!(lay_p2.printed_measures.len(), 8);
        assert_eq!(lay_p2.printed_measures[0].clefs[1], "bass");
        assert_eq!(lay_p2.printed_measures[4].clefs[1], "treble");

        // 2. Same-fifths mode-only difference between pass 1 & pass 2 must also unfold & print mode change.
        let mut locks_both = BTreeMap::new();
        locks_both.insert(
            2,
            vec![ClefSegment {
                start_bar: 0,
                end_bar: 8,
                clef: "treble".to_string(),
            }],
        );
        let meta_mode = EngravingPipelineMetadata {
            repeat_map: Some(plain_map),
            clef_locks: Some(locks_both),
            key_segments: Some(vec![
                (0, 4, -2, "major".to_string()),
                (4, 8, -2, "minor".to_string()),
            ]),
            mode_aware_key_changes: true,
            ..EngravingPipelineMetadata::default()
        };
        let out_mode = engrave_piece(
            &grid,
            &notes,
            &meta_mode,
            &EngravingOptions {
                describe_layout: true,
                ..EngravingOptions::default()
            },
        );
        let lay_mode = out_mode.layout.unwrap();
        assert!(!lay_mode.folded, "mode-only key change between passes must unfold");
        assert!(lay_mode.printed_measures.iter().all(|m| m.clefs[1] == "treble"));
        let xml_mode = String::from_utf8(out_mode.xml_bytes).unwrap();
        assert!(measure_xml(&xml_mode, 5).contains("<mode>minor</mode>"));

        // 3. Matching clef locks on both passes + uniform key fold cleanly in default and simplified modes.
        let meta_fold = EngravingPipelineMetadata {
            clef_locks: meta_mode.clef_locks.clone(),
            ..EngravingPipelineMetadata::default()
        };
        for simp in [None, Some("easy".to_string())] {
            let out_f = engrave_piece(
                &grid,
                &notes,
                &meta_fold,
                &EngravingOptions {
                    simplify: simp.clone(),
                    describe_layout: true,
                    ..EngravingOptions::default()
                },
            );
            let lay_f = out_f.layout.unwrap();
            assert!(lay_f.folded, "matching clef locks on both passes should fold (simp={simp:?})");
            assert!(lay_f.printed_measures.iter().all(|m| m.clefs[1] == "treble"));
            let xml_f = String::from_utf8(out_f.xml_bytes).unwrap();
            assert!(measure_xml(&xml_f, 1).contains("<sign>G</sign>"));
        }

        // 4. Forced unfold (`detect_repeats: false`) honors locked clefs too.
        let out_u = engrave_piece(
            &grid,
            &notes,
            &meta_fold,
            &EngravingOptions {
                detect_repeats: false,
                describe_layout: true,
                ..EngravingOptions::default()
            },
        );
        let lay_u = out_u.layout.unwrap();
        assert!(!lay_u.folded);
        assert_eq!(lay_u.printed_measures.len(), 8);
        assert!(lay_u.printed_measures.iter().all(|m| m.clefs[1] == "treble"));
    }
}

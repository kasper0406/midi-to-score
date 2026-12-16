//! User notation locks (key signature, per-staff clef): validation, resolution of recording-time
//! sections to bar ranges, and the key-segment overlay.
//!
//! # Bar indexing
//!
//! Resolved bar ranges are **0-based, half-open** `[start_bar, end_bar)` where bar `0` is
//! **measure 1** (`start_bar = measure - 1`). This is the indexing of `key_segments`
//! (`(start_bar, end_bar, fifths, mode)`) and of `ClefSegment { start_bar, end_bar, clef }`.
//! A pickup (measure 0) has no bar of its own in those structures: it shares bar `0` with
//! measure 1 (`bar = (measure - 1).max(0)`), so a lock that covers measure 1 always pins the pickup
//! as well, even when its `time_sec` lies after the pickup's first beat.
//!
//! Locks stay in recording seconds. Grids built by the pipeline are in trimmed ("work") time, so a
//! grid beat at `t` corresponds to recording time `t + trim_offset_sec`.

use std::collections::BTreeMap;

use score_decode::pitch::KeySegment;
use score_domain::grid::BeatGridV2;
use score_domain::locks::{ClefKind, KeyMode, NotationLock, NotationLockKind};
use score_domain::{ScoreError, ScoreResult};
use score_engraving::{ClefSegment, MeasureMapEntry};
use serde::{ser::SerializeStruct, Serialize, Serializer};

fn bad(msg: String) -> ScoreError {
    ScoreError::InvalidArgument(msg)
}

/// Validate user notation locks (`ScoreError::InvalidArgument` on failure).
///
/// Rules: finite times; `end_time_sec > time_sec` when given; key `fifths` in `-7..=7`; clef staff
/// `1` or `2`; two locks of the same category (all key locks together; clef locks of the same staff)
/// whose half-open time intervals overlap must carry the same value (identical overlaps are fine).
pub fn validate_notation_locks(locks: &[NotationLock]) -> ScoreResult<()> {
    for (i, lk) in locks.iter().enumerate() {
        if !lk.time_sec.is_finite() {
            return Err(bad(format!("notation lock #{i}: time_sec must be finite")));
        }
        if let Some(e) = lk.end_time_sec {
            if !e.is_finite() {
                return Err(bad(format!("notation lock #{i}: end_time_sec must be finite")));
            }
            if e <= lk.time_sec {
                return Err(bad(format!(
                    "notation lock #{i}: end_time_sec ({e}) must be greater than time_sec ({})",
                    lk.time_sec
                )));
            }
        }
        match lk.kind {
            NotationLockKind::Key { fifths, .. } => {
                if !(-7..=7).contains(&fifths) {
                    return Err(bad(format!(
                        "notation lock #{i}: key fifths must be in -7..=7, got {fifths}"
                    )));
                }
            }
            NotationLockKind::Clef { staff, .. } => {
                if staff != 1 && staff != 2 {
                    return Err(bad(format!(
                        "notation lock #{i}: clef staff must be 1 or 2, got {staff}"
                    )));
                }
            }
        }
    }
    for (i, a) in locks.iter().enumerate() {
        for (j, b) in locks.iter().enumerate().skip(i + 1) {
            let same_category = match (a.kind, b.kind) {
                (NotationLockKind::Key { .. }, NotationLockKind::Key { .. }) => true,
                (
                    NotationLockKind::Clef { staff: sa, .. },
                    NotationLockKind::Clef { staff: sb, .. },
                ) => sa == sb,
                _ => false,
            };
            if !same_category || a.kind == b.kind {
                continue;
            }
            let a_end = a.end_time_sec.unwrap_or(f64::INFINITY);
            let b_end = b.end_time_sec.unwrap_or(f64::INFINITY);
            if a.time_sec < b_end && b.time_sec < a_end {
                return Err(bad(format!(
                    "notation locks #{i} and #{j} overlap in time with conflicting values"
                )));
            }
        }
    }
    Ok(())
}

/// A [`NotationLock`] together with the bars it resolved to on the final grid.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedNotationLock {
    pub lock: NotationLock,
    /// 0-based half-open `[start_bar, end_bar)` (bar 0 = measure 1); `None` when the lock covers no bar.
    /// For an open-ended lock `end_bar` is the extent known at resolution time (reporting only).
    pub bars: Option<(i32, i32)>,
    /// The lock has no end time: when *applied* it is unbounded (`end_bar = i32::MAX`, clipped by
    /// the consumer), so it covers every printed measure, including bars that only exist because
    /// of notes sustained past the last onset.
    pub open_ended: bool,
}

impl ResolvedNotationLock {
    /// Bar range as applied to key segments / clef overlays (open end = unbounded).
    pub fn applied_bars(&self) -> Option<(i32, i32)> {
        self.bars
            .map(|(s, e)| (s, if self.open_ended { i32::MAX } else { e }))
    }
}

impl Serialize for ResolvedNotationLock {
    /// `{"kind", "fifths"|"staff", "time_sec", ["end_time_sec"], "start_bar", "end_bar"}` or
    /// `{..., "no_bars": true}` when the lock covers no bar.
    fn serialize<S: Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        let mut st = ser.serialize_struct("ResolvedNotationLock", 6)?;
        match self.lock.kind {
            NotationLockKind::Key { fifths, mode } => {
                st.serialize_field(
                    "kind",
                    match mode {
                        KeyMode::Major => "key_major",
                        KeyMode::Minor => "key_minor",
                    },
                )?;
                st.serialize_field("fifths", &fifths)?;
            }
            NotationLockKind::Clef { staff, clef } => {
                st.serialize_field(
                    "kind",
                    match clef {
                        ClefKind::Treble => "clef_treble",
                        ClefKind::Bass => "clef_bass",
                    },
                )?;
                st.serialize_field("staff", &staff)?;
            }
        }
        st.serialize_field("time_sec", &self.lock.time_sec)?;
        if let Some(e) = self.lock.end_time_sec {
            st.serialize_field("end_time_sec", &e)?;
        }
        match self.bars {
            Some((s, e)) => {
                st.serialize_field("start_bar", &s)?;
                st.serialize_field("end_bar", &e)?;
            }
            None => st.serialize_field("no_bars", &true)?,
        }
        st.end()
    }
}

/// Recording-time start of every measure `1..=n` (index `m - 1`) of the unfolded score.
///
/// Measures that have a downbeat on `grid` use the downbeat time (`beats_sec[downbeat] +
/// trim_offset_sec`, exact). Measures printed past the last detected downbeat (notes sustained
/// beyond it) take their start from the engraver's own measure map (`mmap`, built on `grid` in
/// *grid* time, which extrapolates the last beat interval), so locks can target them too.
pub fn measure_starts_rec_sec(
    grid: &BeatGridV2,
    trim_offset_sec: f64,
    mmap: &[MeasureMapEntry],
) -> Vec<f64> {
    let mut starts: Vec<f64> = grid
        .downbeat_indices
        .iter()
        .filter_map(|&i| grid.beats_sec.get(i))
        .map(|&t| t + trim_offset_sec)
        .collect();
    if starts.is_empty() {
        return starts;
    }
    let mut extra: Vec<&MeasureMapEntry> = mmap
        .iter()
        .filter(|e| e.measure as usize > starts.len())
        .collect();
    extra.sort_by_key(|e| e.measure);
    for e in extra {
        if e.measure as usize == starts.len() + 1 {
            starts.push(e.start_sec + trim_offset_sec);
        }
    }
    starts
}

/// Resolve locks to bar ranges once the grid is final.
///
/// `measure_starts_rec_sec` is [`measure_starts_rec_sec`]'s output. Measure `m >= 1` is covered
/// when its start lies in `[time_sec, end_time_sec)`; covered measures are contiguous because starts
/// are ordered. The reported `end_bar` of an open-ended lock is the number of measures.
pub fn resolve_notation_locks(
    measure_starts_rec_sec: &[f64],
    locks: &[NotationLock],
) -> Vec<ResolvedNotationLock> {
    let starts = measure_starts_rec_sec;
    let n_measures = starts.len() as i32;
    locks
        .iter()
        .map(|lk| {
            let end = lk.end_time_sec.unwrap_or(f64::INFINITY);
            let covered = |t: f64| t >= lk.time_sec && t < end;
            let first = starts.iter().position(|&t| covered(t));
            let bars = first.map(|f| {
                let last = starts.iter().rposition(|&t| covered(t)).unwrap_or(f);
                let end_bar = if lk.end_time_sec.is_none() {
                    n_measures
                } else {
                    last as i32 + 1
                };
                (f as i32, end_bar)
            });
            ResolvedNotationLock {
                lock: *lk,
                bars,
                open_ended: lk.end_time_sec.is_none(),
            }
        })
        .collect()
}

/// Clip key segments to the finite score extent (`extent_bars`) for public output; segments that
/// start at or after it are dropped (the first is always kept). Internally, unbounded ends
/// (`i32::MAX`) are used so engravings that print more bars than estimated stay correct.
pub fn clip_key_segments(
    segs: &[(i32, i32, i32, String)],
    extent_bars: i32,
) -> Vec<(i32, i32, i32, String)> {
    segs.iter()
        .enumerate()
        .filter(|(i, s)| *i == 0 || s.0 < extent_bars)
        .map(|(_, s)| (s.0, s.1.min(extent_bars.max(s.0 + 1)), s.2, s.3.clone()))
        .collect()
}

/// Clip clef-lock ranges to the finite score extent for public output (see [`clip_key_segments`]).
pub fn clip_clef_ranges(
    ranges: &BTreeMap<i32, Vec<ClefSegment>>,
    extent_bars: i32,
) -> BTreeMap<i32, Vec<ClefSegment>> {
    ranges
        .iter()
        .map(|(staff, v)| {
            let clipped: Vec<ClefSegment> = v
                .iter()
                .filter(|s| s.start_bar < extent_bars)
                .map(|s| ClefSegment {
                    start_bar: s.start_bar,
                    end_bar: s.end_bar.min(extent_bars),
                    clef: s.clef.clone(),
                })
                .collect();
            (*staff, clipped)
        })
        .filter(|(_, v)| !v.is_empty())
        .collect()
}

/// Per-staff clef ranges of the resolved clef locks (sorted, overlapping identical locks merged).
/// `None` when no clef lock covers any bar.
pub fn clef_lock_ranges(
    resolved: &[ResolvedNotationLock],
) -> Option<BTreeMap<i32, Vec<ClefSegment>>> {
    let mut by_staff: BTreeMap<i32, Vec<(i32, i32, &'static str)>> = BTreeMap::new();
    for r in resolved {
        if let (NotationLockKind::Clef { staff, clef }, Some((s, e))) =
            (r.lock.kind, r.applied_bars())
        {
            by_staff.entry(staff as i32).or_default().push((s, e, clef.as_str()));
        }
    }
    if by_staff.is_empty() {
        return None;
    }
    let mut out = BTreeMap::new();
    for (staff, mut v) in by_staff {
        v.sort();
        let mut segs: Vec<ClefSegment> = Vec::new();
        for (s, e, c) in v {
            if let Some(last) = segs.last_mut() {
                if last.clef == c && s <= last.end_bar {
                    last.end_bar = last.end_bar.max(e);
                    continue;
                }
            }
            segs.push(ClefSegment {
                start_bar: s,
                end_bar: e,
                clef: c.to_string(),
            });
        }
        out.insert(staff, segs);
    }
    Some(out)
}

/// Replace the estimated key segments by the locked bar ranges and merge adjacent equal segments.
///
/// Bars not covered by a lock keep the estimate; bars past the estimate's last segment that are not
/// covered by a lock take the last segment's key (as `key_fifths_for_measures` does).
pub fn overlay_key_locks(
    segs: Vec<KeySegment>,
    resolved: &[ResolvedNotationLock],
) -> Vec<KeySegment> {
    let locks: Vec<(i32, i32, i32, &'static str)> = resolved
        .iter()
        .filter_map(|r| match (r.lock.kind, r.applied_bars()) {
            (NotationLockKind::Key { fifths, mode }, Some((s, e))) => {
                Some((s, e, fifths, mode.as_str()))
            }
            _ => None,
        })
        .collect();
    if locks.is_empty() || segs.is_empty() {
        return segs;
    }
    // The estimate only spans the bars that have note onsets, but the score can print more bars
    // (sustained/tied notes). Let its last segment reach every printed bar so a bounded lock does
    // not leave itself as the "last segment" fallback after its end.
    let mut segs = segs;
    if let Some(last) = segs.last_mut() {
        last.end_bar = i32::MAX as usize;
    }
    let mut cuts: Vec<i32> = Vec::new();
    for s in &segs {
        cuts.push(s.start_bar as i32);
        cuts.push(s.end_bar as i32);
    }
    for &(s, e, _, _) in &locks {
        cuts.push(s);
        cuts.push(e);
    }
    cuts.sort_unstable();
    cuts.dedup();
    let fallback = segs.last().unwrap().clone();
    let mut out: Vec<KeySegment> = Vec::new();
    for w in cuts.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let (fifths, mode) = if let Some(&(_, _, f, m)) =
            locks.iter().find(|&&(s, e, _, _)| s <= lo && lo < e)
        {
            (f, m.to_string())
        } else if let Some(seg) = segs
            .iter()
            .find(|s| (s.start_bar as i32) <= lo && lo < (s.end_bar as i32))
        {
            (seg.fifths, seg.mode.clone())
        } else {
            (fallback.fifths, fallback.mode.clone())
        };
        if let Some(last) = out.last_mut() {
            if last.fifths == fifths && last.mode == mode {
                last.end_bar = hi as usize;
                continue;
            }
        }
        out.push(KeySegment {
            start_bar: lo as usize,
            end_bar: hi as usize,
            fifths,
            mode,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use score_domain::metre::MetreSegment;
    use std::collections::BTreeMap as Map;

    fn key(f: i32, m: KeyMode, s: f64, e: Option<f64>) -> NotationLock {
        NotationLock {
            kind: NotationLockKind::Key { fifths: f, mode: m },
            time_sec: s,
            end_time_sec: e,
        }
    }
    fn clef(staff: u8, c: ClefKind, s: f64, e: Option<f64>) -> NotationLock {
        NotationLock {
            kind: NotationLockKind::Clef { staff, clef: c },
            time_sec: s,
            end_time_sec: e,
        }
    }

    /// 4/4 at 120 BPM, `n_bars` bars, first downbeat at beat `pickup` (beats 0.5 s apart, +1.0 s start).
    fn grid(n_bars: usize, pickup: usize) -> BeatGridV2 {
        let n_beats = pickup + 4 * n_bars;
        BeatGridV2::new(
            (0..n_beats).map(|i| 1.0 + i as f64 * 0.5).collect(),
            (0..n_bars).map(|b| pickup + 4 * b).collect(),
            vec![MetreSegment {
                start_bar: 0,
                end_bar: n_bars as i32,
                pulse_grouping_id: 2,
                written_ts_id: score_domain::vocabulary::ts_to_written_id(4, 4),
                quarters_per_beat: 1.0,
                runner_up_ts_id: None,
                ts_margin: 10.0,
            }],
            pickup,
            120.0,
            vec![0.9; n_beats],
            Vec::new(),
            Map::new(),
        )
    }

    fn res(g: &BeatGridV2, trim: f64, locks: &[NotationLock]) -> Vec<ResolvedNotationLock> {
        resolve_notation_locks(&measure_starts_rec_sec(g, trim, &[]), locks)
    }

    #[test]
    fn validation_rules() {
        assert!(validate_notation_locks(&[]).is_ok());
        assert!(validate_notation_locks(&[key(2, KeyMode::Major, 0.0, Some(1.0))]).is_ok());
        // non-finite times
        assert!(validate_notation_locks(&[key(0, KeyMode::Major, f64::NAN, None)]).is_err());
        assert!(
            validate_notation_locks(&[key(0, KeyMode::Major, 0.0, Some(f64::INFINITY))]).is_err()
        );
        // end must be after start
        assert!(validate_notation_locks(&[key(0, KeyMode::Major, 2.0, Some(2.0))]).is_err());
        assert!(validate_notation_locks(&[clef(1, ClefKind::Bass, 2.0, Some(1.0))]).is_err());
        // fifths range
        assert!(validate_notation_locks(&[key(7, KeyMode::Minor, 0.0, None)]).is_ok());
        assert!(validate_notation_locks(&[key(-7, KeyMode::Minor, 0.0, None)]).is_ok());
        assert!(validate_notation_locks(&[key(8, KeyMode::Major, 0.0, None)]).is_err());
        assert!(validate_notation_locks(&[key(-8, KeyMode::Major, 0.0, None)]).is_err());
        // staff
        assert!(validate_notation_locks(&[clef(3, ClefKind::Bass, 0.0, None)]).is_err());
        assert!(validate_notation_locks(&[clef(0, ClefKind::Bass, 0.0, None)]).is_err());
        // overlap with different value (key; mode counts)
        assert!(validate_notation_locks(&[
            key(1, KeyMode::Major, 0.0, Some(4.0)),
            key(2, KeyMode::Major, 3.0, None),
        ])
        .is_err());
        assert!(validate_notation_locks(&[
            key(1, KeyMode::Major, 0.0, None),
            key(1, KeyMode::Minor, 3.0, None),
        ])
        .is_err());
        // identical overlapping values are fine; touching intervals are fine
        assert!(validate_notation_locks(&[
            key(1, KeyMode::Major, 0.0, Some(4.0)),
            key(1, KeyMode::Major, 3.0, None),
        ])
        .is_ok());
        assert!(validate_notation_locks(&[
            key(1, KeyMode::Major, 0.0, Some(4.0)),
            key(2, KeyMode::Major, 4.0, None),
        ])
        .is_ok());
        // clef: conflicts only within the same staff
        assert!(validate_notation_locks(&[
            clef(1, ClefKind::Treble, 0.0, None),
            clef(2, ClefKind::Bass, 0.0, None),
        ])
        .is_ok());
        assert!(validate_notation_locks(&[
            clef(2, ClefKind::Treble, 0.0, None),
            clef(2, ClefKind::Bass, 5.0, None),
        ])
        .is_err());
        // key and clef never conflict
        assert!(validate_notation_locks(&[
            key(1, KeyMode::Major, 0.0, None),
            clef(1, ClefKind::Bass, 0.0, None),
        ])
        .is_ok());
    }

    #[test]
    fn resolver_downbeat_rule_open_end_and_trim() {
        // downbeats of measures 1..=5 at 1.0, 3.0, 5.0, 7.0, 9.0 s (work time)
        let g = grid(5, 0);
        let r = |lk: NotationLock, trim: f64| res(&g, trim, &[lk])[0].bars;
        // [3.0, 7.0) covers downbeats 3.0 and 5.0 -> measures 2,3 -> bars [1, 3)
        assert_eq!(r(key(1, KeyMode::Major, 3.0, Some(7.0)), 0.0), Some((1, 3)));
        // start just after a downbeat excludes that measure, end exactly on a downbeat excludes it
        assert_eq!(r(key(1, KeyMode::Major, 3.1, Some(7.0)), 0.0), Some((2, 3)));
        // open end reaches the extent
        assert_eq!(r(key(1, KeyMode::Major, 5.0, None), 0.0), Some((2, 5)));
        // measures past the last downbeat come from the engraver's measure map (here 2 extra bars,
        // extrapolated at 2 s per bar) and can be targeted too
        let entry = |m: i32, start: f64| MeasureMapEntry {
            measure: m,
            is_pickup: false,
            display_time_signature: "4/4".into(),
            nominal_time_signature: "4/4".into(),
            start_beat: 0.0,
            end_beat: 0.0,
            start_quarter: 0.0,
            end_quarter: 0.0,
            start_sec: start,
            end_sec: start + 2.0,
        };
        let mm = vec![entry(5, 9.0), entry(6, 11.0), entry(7, 13.0)];
        let starts = measure_starts_rec_sec(&g, 0.0, &mm);
        assert_eq!(starts, vec![1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0]);
        assert_eq!(starts.len(), 7);
        let long = [
            key(1, KeyMode::Major, 5.0, None),
            key(2, KeyMode::Major, 100.0, None),
            clef(2, ClefKind::Bass, 10.0, Some(12.0)),
            clef(1, ClefKind::Bass, 12.0, Some(20.0)),
        ];
        let rs = resolve_notation_locks(&starts, &long);
        assert_eq!(rs[0].bars, Some((2, 7)));
        assert_eq!(rs[1].bars, None);
        assert_eq!(rs[2].bars, Some((5, 6)));
        assert_eq!(rs[3].bars, Some((6, 7)));
        // no downbeats: extra measures are ignored
        let empty = BeatGridV2::new(vec![], vec![], vec![], 0, 120.0, vec![], vec![], Map::new());
        assert!(measure_starts_rec_sec(&empty, 0.0, &mm).is_empty());
        // lock times are recording seconds: a 2 s trim offset shifts the grid beats later
        assert_eq!(r(key(1, KeyMode::Major, 5.0, Some(7.0)), 2.0), Some((1, 2)));
        // lock covering no downbeat
        assert_eq!(r(key(1, KeyMode::Major, 3.1, Some(4.9)), 0.0), None);
        assert_eq!(r(key(1, KeyMode::Major, 100.0, None), 0.0), None);
        assert_eq!(r(key(1, KeyMode::Major, 0.0, Some(0.5)), 0.0), None);
    }

    #[test]
    fn resolver_pickup_shares_bar_zero() {
        // 2-beat pickup (beats at 1.0, 1.5), measure 1 downbeat at 2.0, measure 2 at 4.0
        let g = grid(3, 2);
        let rs = res(
            &g,
            0.0,
            &[
                key(1, KeyMode::Major, 0.0, Some(3.0)),
                key(1, KeyMode::Major, 1.2, Some(3.0)),
                // starts after measure 1's downbeat: measure 1 not covered
                key(1, KeyMode::Major, 2.5, Some(5.0)),
                // covers only the pickup region: no downbeat inside -> no bars
                key(1, KeyMode::Major, 0.0, Some(1.9)),
            ],
        );
        assert_eq!(rs[0].bars, Some((0, 1)));
        // pickup beat is at 1.0, so 1.2 is after it, but measure 1 is covered: bar 0 (pickup shares it)
        assert_eq!(rs[1].bars, Some((0, 1)));
        assert_eq!(rs[2].bars, Some((1, 2)));
        assert_eq!(rs[3].bars, None);
    }

    #[test]
    fn resolved_locks_json_and_clef_ranges() {
        let g = grid(5, 0);
        let rs = res(
            &g,
            0.0,
            &[
                key(-3, KeyMode::Minor, 3.0, Some(7.0)),
                clef(2, ClefKind::Treble, 3.0, Some(5.5)),
                clef(2, ClefKind::Treble, 4.0, Some(7.0)),
                clef(1, ClefKind::Bass, 100.0, None),
            ],
        );
        let j = serde_json::to_value(&rs).unwrap();
        assert_eq!(
            j[0],
            serde_json::json!({"kind":"key_minor","fifths":-3,"time_sec":3.0,"end_time_sec":7.0,"start_bar":1,"end_bar":3})
        );
        assert_eq!(
            j[3],
            serde_json::json!({"kind":"clef_bass","staff":1,"time_sec":100.0,"no_bars":true})
        );
        let ranges = clef_lock_ranges(&rs).unwrap();
        assert_eq!(ranges.len(), 1);
        // [3.0,5.5) -> bars [1,3); [4.0,7.0) -> bars [2,3) ... merged identical overlap
        assert_eq!(
            ranges[&2],
            vec![ClefSegment { start_bar: 1, end_bar: 3, clef: "treble".into() }]
        );
        assert!(clef_lock_ranges(&rs[3..]).is_none());
    }

    #[test]
    fn key_overlay_replaces_and_merges() {
        let seg = |s, e, f, m: &str| KeySegment { start_bar: s, end_bar: e, fifths: f, mode: m.to_string() };
        let est = vec![seg(0, 4, 0, "major"), seg(4, 8, 2, "major")];
        let lock = |s, e, f, m| ResolvedNotationLock {
            lock: key(f, m, 0.0, Some(1.0)),
            bars: Some((s, e)),
            open_ended: false,
        };
        let max = i32::MAX as usize;
        // replace the middle, keep both sides (the estimate's last segment reaches every printed bar)
        let out = overlay_key_locks(est.clone(), &[lock(2, 6, -2, KeyMode::Major)]);
        assert_eq!(
            out,
            vec![seg(0, 2, 0, "major"), seg(2, 6, -2, "major"), seg(6, max, 2, "major")]
        );
        // a lock equal to its neighbour merges into it
        let out = overlay_key_locks(est.clone(), &[lock(2, 4, 2, KeyMode::Major)]);
        assert_eq!(out, vec![seg(0, 2, 0, "major"), seg(2, max, 2, "major")]);
        // a bounded lock reaching the last estimated bar must not persist past its end
        let out = overlay_key_locks(est.clone(), &[lock(4, 8, -5, KeyMode::Major)]);
        assert_eq!(
            out,
            vec![seg(0, 4, 0, "major"), seg(4, 8, -5, "major"), seg(8, max, 2, "major")]
        );
        // a lock reaching past the estimate; gap bars take the last estimated key
        let out = overlay_key_locks(est.clone(), &[lock(10, 12, 5, KeyMode::Minor)]);
        assert_eq!(
            out,
            vec![
                seg(0, 4, 0, "major"),
                seg(4, 10, 2, "major"),
                seg(10, 12, 5, "minor"),
                seg(12, max, 2, "major")
            ]
        );
        // an open-ended lock is unbounded
        let open = ResolvedNotationLock {
            lock: key(-1, KeyMode::Minor, 0.0, None),
            bars: Some((6, 8)),
            open_ended: true,
        };
        let out = overlay_key_locks(est.clone(), &[open]);
        assert_eq!(out, vec![seg(0, 4, 0, "major"), seg(4, 6, 2, "major"), seg(6, max, -1, "minor")]);
        // no resolved key lock: unchanged
        let none = ResolvedNotationLock { lock: key(1, KeyMode::Major, 0.0, None), bars: None, open_ended: true };
        assert_eq!(overlay_key_locks(est.clone(), &[none]), est);
    }

    #[test]
    fn public_clipping_removes_the_unbounded_sentinel() {
        let segs = vec![
            (0, 4, 0, "major".to_string()),
            (4, i32::MAX, -2, "minor".to_string()),
        ];
        assert_eq!(
            clip_key_segments(&segs, 9),
            vec![(0, 4, 0, "major".to_string()), (4, 9, -2, "minor".to_string())]
        );
        // segments beyond the extent are dropped, the first is always kept
        assert_eq!(clip_key_segments(&segs, 4), vec![(0, 4, 0, "major".to_string())]);
        let ranges = BTreeMap::from([(
            2,
            vec![ClefSegment { start_bar: 2, end_bar: i32::MAX, clef: "treble".into() }],
        )]);
        assert_eq!(clip_clef_ranges(&ranges, 6)[&2][0].end_bar, 6);
        assert!(clip_clef_ranges(&ranges, 2).is_empty());
    }
}

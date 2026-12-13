//! Measure-level metre, key-signature, and irregular-bar time-signature synchronization helpers.

use score_domain::events::TimeSignature;
use score_domain::numeric::round_ties_even;

use crate::interpretation::DIVISIONS_PER_QUARTER;

/// Resolve nominal [`TimeSignature`] for 0-based `bar_0based` from half-open metre segments.
pub fn time_sig_for_bar(
    bar_0based: i32,
    default_ts: TimeSignature,
    metre_segments: Option<&[(i32, i32, TimeSignature)]>,
) -> TimeSignature {
    let Some(segs) = metre_segments else {
        return default_ts;
    };
    if segs.is_empty() {
        return default_ts;
    }
    for &(s_bar, e_bar, seg_ts) in segs {
        if s_bar <= bar_0based && bar_0based < e_bar {
            return seg_ts;
        }
    }
    segs[segs.len() - 1].2
}

/// Return an explicit [`TimeSignature`] matching `m_len` whenever a non-pickup bar length differs.
pub fn sync_time_sig_for_measure_length(m_len: i32, nominal_ts: TimeSignature) -> TimeSignature {
    let nom_len =
        (round_ties_even(nominal_ts.quarters_per_bar() * (DIVISIONS_PER_QUARTER as f64)) as i32)
            .max(1);
    if m_len == nom_len || m_len <= 0 {
        return nominal_ts;
    }
    if nominal_ts.is_compound() || matches!(nominal_ts.denominator, 8 | 16) {
        if nominal_ts.denominator == 8 {
            if m_len % 36 == 0 && m_len >= 36 {
                return TimeSignature {
                    numerator: 3 * (m_len / 36),
                    denominator: 8,
                };
            }
            if m_len % 12 == 0 && m_len >= 12 {
                return TimeSignature {
                    numerator: m_len / 12,
                    denominator: 8,
                };
            }
        } else if nominal_ts.denominator == 16 && m_len % 6 == 0 && m_len >= 6 {
            return TimeSignature {
                numerator: m_len / 6,
                denominator: 16,
            };
        }
    }
    if nominal_ts.denominator == 2 && m_len % 48 == 0 && m_len >= 48 {
        return TimeSignature {
            numerator: m_len / 48,
            denominator: 2,
        };
    }
    if m_len % 24 == 0 && m_len >= 24 {
        return TimeSignature {
            numerator: m_len / 24,
            denominator: 4,
        };
    }
    if m_len % 12 == 0 && m_len >= 12 {
        return TimeSignature {
            numerator: m_len / 12,
            denominator: 8,
        };
    }
    if m_len % 6 == 0 && m_len >= 6 {
        return TimeSignature {
            numerator: m_len / 6,
            denominator: 16,
        };
    }
    if m_len % 3 == 0 && m_len >= 3 {
        return TimeSignature {
            numerator: m_len / 3,
            denominator: 32,
        };
    }
    nominal_ts
}

/// Resolve `(fifths, mode)` for 0-based `bar_0based` from half-open key segments.
pub fn key_for_bar(
    bar_0based: i32,
    default_fifths: i32,
    default_mode: &str,
    key_segments: Option<&[(i32, i32, i32, String)]>,
) -> (i32, String) {
    let norm_mode = |m: &str| -> String {
        if m == "minor" {
            "minor".to_string()
        } else {
            "major".to_string()
        }
    };
    let Some(segs) = key_segments else {
        let mode = if default_mode.is_empty() {
            "major".to_string()
        } else {
            default_mode.to_string()
        };
        return (default_fifths.clamp(-7, 7), mode);
    };
    if segs.is_empty() {
        let mode = if default_mode.is_empty() {
            "major".to_string()
        } else {
            default_mode.to_string()
        };
        return (default_fifths.clamp(-7, 7), mode);
    }
    for (s_b, e_b, seg_f, seg_m) in segs {
        if *s_b <= bar_0based && bar_0based < *e_b {
            return ((*seg_f).clamp(-7, 7), norm_mode(seg_m));
        }
    }
    let last = &segs[segs.len() - 1];
    (last.2.clamp(-7, 7), norm_mode(&last.3))
}

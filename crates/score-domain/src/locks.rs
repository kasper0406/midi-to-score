use serde::{Deserialize, Serialize};

use crate::error::{ScoreError, ScoreResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LockKind {
    Downbeat,
    Beat,
    Grouping,
    TempoScale,
    WrittenTs,
}

impl LockKind {
    pub fn from_str_kind(s: &str) -> ScoreResult<Self> {
        match s {
            "downbeat" => Ok(Self::Downbeat),
            "beat" => Ok(Self::Beat),
            "grouping" => Ok(Self::Grouping),
            "tempo_scale" => Ok(Self::TempoScale),
            "written_ts" => Ok(Self::WrittenTs),
            _ => Err(ScoreError::InvalidArgument(format!("Unknown UserOverrideLock kind: {s:?}"))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Downbeat => "downbeat",
            Self::Beat => "beat",
            Self::Grouping => "grouping",
            Self::TempoScale => "tempo_scale",
            Self::WrittenTs => "written_ts",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LockValue {
    None,
    Int(i32),
    Float(f64),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserOverrideLock {
    pub kind: LockKind,
    pub time_sec: f64,
    pub end_time_sec: Option<f64>,
    pub value: LockValue,
}

/// Shift `UserOverrideLock` timestamps by `delta_sec`, optionally dropping out-of-span locks.
pub fn shift_user_locks(
    locks: &[UserOverrideLock],
    delta_sec: f64,
    active_horizon_sec: Option<f64>,
) -> ScoreResult<Vec<UserOverrideLock>> {
    if !delta_sec.is_finite() {
        return Err(ScoreError::InvalidArgument(format!(
            "delta_sec must be finite, got {delta_sec}"
        )));
    }
    let mut out = Vec::with_capacity(locks.len());
    for lk in locks {
        if !lk.time_sec.is_finite() {
            continue;
        }
        if let Some(te) = lk.end_time_sec {
            if !te.is_finite() {
                continue;
            }
        }
        let t0 = if delta_sec != 0.0 {
            lk.time_sec + delta_sec
        } else {
            lk.time_sec
        };
        let t1 = lk
            .end_time_sec
            .map(|te| if delta_sec != 0.0 { te + delta_sec } else { te });
        if let Some(horizon) = active_horizon_sec {
            if matches!(lk.kind, LockKind::Downbeat | LockKind::Beat) {
                if t0 < 0.0 || t0 >= horizon {
                    continue;
                }
            } else {
                if let Some(te) = t1 {
                    if te <= 0.0 {
                        continue;
                    }
                }
                if t0 >= horizon {
                    continue;
                }
                if let Some(te) = t1 {
                    if te <= t0 {
                        continue;
                    }
                }
            }
        }
        out.push(UserOverrideLock {
            kind: lk.kind,
            time_sec: t0,
            end_time_sec: t1,
            value: lk.value,
        });
    }
    Ok(out)
}

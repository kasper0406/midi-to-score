"""Symbolic feature & target encoders for Milestone 2 Models 1 (50 Hz frames) and 2 (512 notes)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..types import AsapPiece, NoteEvent, PedalInterval, ScoreNoteRef, TimeSignature
from .vocab import (
    DURATION_QUARTERS_VOCAB,
    EVENT_DOWNBEAT,
    EVENT_NO_EVENT,
    EVENT_OTHER_BEAT,
    FRAME_HOP_SEC,
    FRAME_RATE_HZ,
    M1_GLOBAL_DIM,
    M1_GLOBAL_STRIDE,
    M1_GLOBAL_TOKENS,
    M1_INPUT_DIM,
    M1_STRIDE,
    M1_TOKENS,
    M1_WINDOW_FRAMES,
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    ibi_sec_to_bin,
    ibi_sec_to_soft_target,
    nearest_duration_class,
    nearest_onset_class,
    ts_to_pulse_grouping_id,
    ts_to_written_id,
)

M2_NOTE_FEATURE_DIM: int = 64


# ---------------------------------------------------------------------------
# Model 1: 50 Hz Symbolic Frame Encoder (`notes, pedals -> X[T, 192]`)
# ---------------------------------------------------------------------------
def encode_piece_frames(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    offset_semantics: float = 0.0,  # 0.0 = MIDI key-release, 1.0 = acoustic/sustain-extended v0.4.0
    has_pedal_channel: bool = True,
    total_duration_sec: Optional[float] = None,
) -> np.ndarray:
    """Encode a full piece of notes + pedals into a 50 Hz symbolic piano-roll tensor `[T, 192]`.

    Channels (192):
      - 0..87   : per-key onset velocity in [0, 1]
      - 88..175 : per-key observed active occupancy in [0, 1]
      - 176     : frame validity flag (1.0 for real frames; 0.0 for padding)
      - 177     : sustain pedal value in [0, 1]
      - 178     : pedal-channel availability flag
      - 179     : offset-semantics flag (0=MIDI key-held, 1=v0.4.0 sustain-extended)
      - 180..181: pedal onset impulse, pedal release impulse
      - 182..185: register-binned onset counts (bass <48, tenor 48..59, alto 60..71, soprano >=72), log1p/3
      - 186..188: lowest onset pitch norm, highest onset pitch norm, onset pitch span norm
      - 189..190: max onset velocity, mean onset velocity
      - 191     : mean sub-frame onset offset in [-0.5, +0.5]
    """
    valid_notes = [n for n in notes if math.isfinite(n.onset_sec)]
    max_t = 0.0
    for n in valid_notes:
        if n.onset_sec > max_t:
            max_t = float(n.onset_sec)
        if math.isfinite(n.offset_sec) and n.offset_sec > max_t:
            max_t = float(n.offset_sec)
    if pedals:
        for p in pedals:
            if math.isfinite(p.offset_sec) and p.offset_sec > max_t:
                max_t = float(p.offset_sec)
    if total_duration_sec is not None and math.isfinite(float(total_duration_sec)):
        max_t = max(max_t, float(total_duration_sec))

    num_frames = max(16, int(math.ceil((max_t + 0.5) * FRAME_RATE_HZ)))
    x = np.zeros((num_frames, M1_INPUT_DIM), dtype=np.float32)

    # Scalar flags
    x[:, 176] = 1.0  # valid frame
    x[:, 178] = 1.0 if has_pedal_channel else 0.0
    x[:, 179] = float(offset_semantics)

    # Accumulators for per-frame onset stats
    onset_count = np.zeros(num_frames, dtype=np.int32)
    reg_counts = np.zeros((num_frames, 4), dtype=np.float32)
    vel_sum = np.zeros(num_frames, dtype=np.float32)
    sub_sum = np.zeros(num_frames, dtype=np.float32)
    lo_pitch = np.full(num_frames, 128, dtype=np.int32)
    hi_pitch = np.full(num_frames, -1, dtype=np.int32)

    for n in valid_notes:
        key = int(n.pitch) - 21
        if not (0 <= key < 88):
            continue
        vel = max(1, min(127, int(n.velocity))) / 127.0

        f_on_exact = n.onset_sec * FRAME_RATE_HZ
        f_on = int(math.floor(f_on_exact))
        if 0 <= f_on < num_frames:
            if vel > x[f_on, key]:
                x[f_on, key] = vel
            onset_count[f_on] += 1
            vel_sum[f_on] += vel
            if vel > x[f_on, 189]:
                x[f_on, 189] = vel
            sub_sum[f_on] += (f_on_exact - f_on) - 0.5
            if n.pitch < lo_pitch[f_on]:
                lo_pitch[f_on] = n.pitch
            if n.pitch > hi_pitch[f_on]:
                hi_pitch[f_on] = n.pitch
            reg = 0 if n.pitch < 48 else (1 if n.pitch < 60 else (2 if n.pitch < 72 else 3))
            reg_counts[f_on, reg] += 1.0

        # Fractional active occupancy across [onset_sec, offset_sec]
        f_start = max(0, f_on)
        f_on_clamped = max(0.0, f_on_exact)
        off_t = n.offset_sec if math.isfinite(n.offset_sec) else (n.onset_sec + 0.1)
        f_end_exact = max(f_on_exact + 0.25, off_t * FRAME_RATE_HZ)
        f_end = min(num_frames - 1, int(math.floor(f_end_exact)))
        if f_start <= f_end and f_end_exact > 0.0:
            if f_start == f_end:
                occ = min(1.0, max(0.1, f_end_exact - f_on_clamped))
                if occ > x[f_start, 88 + key]:
                    x[f_start, 88 + key] = occ
            else:
                first_occ = min(1.0, max(0.0, (f_start + 1) - f_on_clamped))
                if first_occ > x[f_start, 88 + key]:
                    x[f_start, 88 + key] = first_occ
                if f_end > f_start + 1:
                    x[f_start + 1 : f_end, 88 + key] = 1.0
                last_occ = min(1.0, max(0.0, f_end_exact - f_end))
                if last_occ > x[f_end, 88 + key]:
                    x[f_end, 88 + key] = last_occ

    has_on = onset_count > 0
    x[:, 182:186] = np.log1p(reg_counts) / 3.0
    if np.any(has_on):
        x[has_on, 186] = (lo_pitch[has_on] - 21.0) / 87.0
        x[has_on, 187] = (hi_pitch[has_on] - 21.0) / 87.0
        x[has_on, 188] = (hi_pitch[has_on] - lo_pitch[has_on]) / 87.0
        x[has_on, 190] = vel_sum[has_on] / onset_count[has_on]
        x[has_on, 191] = sub_sum[has_on] / onset_count[has_on]

    # Sustain pedal channels (only emit pedal-down / release impulses inside [0, num_frames))
    if has_pedal_channel and pedals:
        for p in pedals:
            if not (math.isfinite(p.onset_sec) and math.isfinite(p.offset_sec)) or p.offset_sec <= p.onset_sec:
                continue
            val = float(max(0.0, min(1.0, p.value)))
            raw_s = int(math.floor(p.onset_sec * FRAME_RATE_HZ))
            raw_e = int(math.floor(p.offset_sec * FRAME_RATE_HZ))
            s_idx = max(0, raw_s)
            e_idx = min(num_frames - 1, raw_e)
            if s_idx <= e_idx:
                x[s_idx : e_idx + 1, 177] = np.maximum(x[s_idx : e_idx + 1, 177], val)
                if 0 <= raw_s < num_frames:
                    x[raw_s, 180] = 1.0
                if 0 <= raw_e < num_frames:
                    x[raw_e, 181] = 1.0

    # --- Pre-grid note/IOI/bass/chroma-flux/density features (channels 192..207) ---
    if valid_notes and M1_INPUT_DIM >= 208:
        max_in_sec = num_frames * FRAME_HOP_SEC
        onset_notes = [n for n in valid_notes if 0.0 <= n.onset_sec < max_in_sec]
        if onset_notes:
            # 1. Distinct-onset group IOIs (cluster simultaneous chord notes within 35 ms)
            on_arr = np.fromiter((n.onset_sec for n in onset_notes), dtype=np.float64, count=len(onset_notes))
            off_arr = np.fromiter((n.offset_sec for n in onset_notes), dtype=np.float64, count=len(onset_notes))
            pit_arr = np.fromiter((n.pitch for n in onset_notes), dtype=np.int32, count=len(onset_notes))
            vel_arr = np.fromiter((n.velocity for n in onset_notes), dtype=np.float32, count=len(onset_notes)) / 127.0
            order = np.argsort(on_arr, kind="mergesort")
            on_s = on_arr[order]
            raw_dur = np.nan_to_num(off_arr[order] - on_s, nan=0.1, posinf=4.0, neginf=0.03)
            dur_s = np.maximum(0.03, raw_dur)
            pit_s = pit_arr[order]
            vel_s = np.nan_to_num(vel_arr[order], nan=0.5, posinf=1.0, neginf=0.0)

            # Group onsets separated by > 0.035 s
            grp_starts = np.concatenate(([0], np.nonzero(np.diff(on_s) > 0.035)[0] + 1))
            g_t = on_s[grp_starts]
            n_g = len(g_t)
            g_f = np.clip(np.floor(g_t * FRAME_RATE_HZ).astype(np.int32), 0, num_frames - 1)
            g_max_dur = np.maximum.reduceat(dur_s, grp_starts)
            g_max_vel = np.maximum.reduceat(vel_s, grp_starts)
            x[g_f, 195] = np.clip(np.log2(np.maximum(0.03, g_max_dur) / 0.5) / 3.0, -1.0, 1.0)

            win_half = 75
            on_imp = np.zeros(num_frames, dtype=np.float32)
            on_imp[g_f] = 1.0
            cs_on = np.concatenate(([0.0], np.cumsum(on_imp)))
            idx_all = np.arange(num_frames)
            lo_w = np.maximum(0, idx_all - win_half)
            hi_w = np.minimum(num_frames, idx_all + win_half + 1)
            loc_rate = (cs_on[hi_w] - cs_on[lo_w]) / np.maximum(0.2, (hi_w - lo_w) * FRAME_HOP_SEC)
            x[:, 203] = np.clip(np.log1p(loc_rate) / 3.0, 0.0, 1.0)

            if n_g >= 2:
                g_ioi = np.diff(g_t)
                prev_ioi = np.concatenate(([g_ioi[0]], g_ioi))
                next_ioi = np.concatenate((g_ioi, [g_ioi[-1]]))

                x[g_f, 192] = np.clip(np.log2(np.maximum(0.03, prev_ioi) / 0.5) / 3.0, -1.0, 1.0)
                x[g_f, 193] = np.clip(np.log2(np.maximum(0.03, next_ioi) / 0.5) / 3.0, -1.0, 1.0)
                x[g_f, 194] = np.clip(np.log2(np.maximum(0.03, next_ioi) / np.maximum(0.03, prev_ioi)) / 2.0, -1.0, 1.0)

                # Local agogic/velocity peak in +/-10 frame (200 ms) neighborhood
                sal = g_max_vel + 0.5 * np.clip(np.log2(np.maximum(0.03, next_ioi) / 0.25), -1.0, 2.0)
                is_pk = np.ones(n_g, dtype=bool)
                if n_g >= 3:
                    is_pk[1:-1] = (sal[1:-1] >= sal[:-2]) & (sal[1:-1] >= sal[2:])
                x[g_f[is_pk], 205] = 1.0

                # Piece-level global tempo-density summary broadcast to all valid frames
                med_ioi = float(np.median(g_ioi))
                span_sec = max(1.0, float(g_t[-1] - g_t[0]))
                x[:, 206] = float(np.clip(math.log2(max(0.03, med_ioi) / 0.25) / 3.0, -1.0, 1.0))
                x[:, 207] = float(np.clip(math.log1p(n_g / span_sec) / 3.0, 0.0, 1.0))

                # Binary (2:1 / 4:1) vs ternary (3:1 / 3:2) local IOI cues + local mean log-IOI via prefix sums
                log_ioi_f = np.zeros(num_frames, dtype=np.float32)
                log_ioi_f[g_f] = np.clip(np.log2(np.maximum(0.03, next_ioi) / 0.25) / 3.0, -1.0, 1.0)
                cs_lioi = np.concatenate(([0.0], np.cumsum(log_ioi_f)))
                cnt_w = np.maximum(1.0, cs_on[hi_w] - cs_on[lo_w])
                x[:, 202] = (cs_lioi[hi_w] - cs_lioi[lo_w]) / cnt_w

                # Binary vs ternary ratio salience from consecutive onset-group IOIs
                if n_g >= 4:
                    ratios = np.log2(np.maximum(0.03, g_ioi[1:]) / np.maximum(0.03, g_ioi[:-1]))
                    is_bin = ((np.abs(np.abs(ratios) - 1.0) < 0.22) | (np.abs(np.abs(ratios) - 2.0) < 0.22)).astype(np.float32)
                    is_ter = ((np.abs(np.abs(ratios) - 1.585) < 0.22) | (np.abs(np.abs(ratios) - 0.585) < 0.18)).astype(np.float32)
                    bt_imp = np.zeros(num_frames, dtype=np.float32)
                    bt_imp[g_f[1:-1]] = is_bin - is_ter
                    cs_bt = np.concatenate(([0.0], np.cumsum(bt_imp)))
                    x[:, 204] = np.clip((cs_bt[hi_w] - cs_bt[lo_w]) / cnt_w, -1.0, 1.0)

            # 2. Bass-voice (pitch < 55) IOIs and bass-pitch root-change arrivals
            bass_mask = pit_s < 55
            if np.any(bass_mask):
                b_on = on_s[bass_mask]
                b_pit = pit_s[bass_mask]
                b_starts = np.concatenate(([0], np.nonzero(np.diff(b_on) > 0.045)[0] + 1))
                bg_t = b_on[b_starts]
                bg_lo_p = np.minimum.reduceat(b_pit, b_starts)
                bg_f = np.clip(np.floor(bg_t * FRAME_RATE_HZ).astype(np.int32), 0, num_frames - 1)
                if len(bg_t) >= 2:
                    b_ioi = np.diff(bg_t)
                    b_prev = np.concatenate(([b_ioi[0]], b_ioi))
                    b_next = np.concatenate((b_ioi, [b_ioi[-1]]))
                    x[bg_f, 196] = np.clip(np.log2(np.maximum(0.05, b_prev) / 0.5) / 3.0, -1.0, 1.0)
                    x[bg_f, 197] = np.clip(np.log2(np.maximum(0.05, b_next) / 0.5) / 3.0, -1.0, 1.0)
                    root_chg = np.concatenate(([True], (bg_lo_p[1:] % 12) != (bg_lo_p[:-1] % 12)))
                    x[bg_f[root_chg], 198] = 1.0
                else:
                    x[bg_f, 198] = 1.0

        # 3. Harmonic / 12-dim chroma cosine novelty at beat scale (0.4 s) and bar scale (1.2 s) + texture novelty
        # Fold 88 active keys into 12 pitch classes (key 0 = A0 = pc 9)
        pc_idx = (np.arange(88) + 9) % 12
        chroma = np.zeros((num_frames, 12), dtype=np.float32)
        for pc in range(12):
            chroma[:, pc] = np.sum(x[:, 88 + np.nonzero(pc_idx == pc)[0]], axis=1)
        cs_c = np.vstack([np.zeros((1, 12), dtype=np.float32), np.cumsum(chroma, axis=0)])
        idx_all = np.arange(num_frames)
        for ch_col, w_back, w_fwd in ((199, 30, 20), (200, 80, 60)):
            prev_c = cs_c[idx_all] - cs_c[np.maximum(0, idx_all - w_back)]
            next_c = cs_c[np.minimum(num_frames, idx_all + w_fwd)] - cs_c[idx_all]
            pn = np.linalg.norm(prev_c, axis=1)
            nn = np.linalg.norm(next_c, axis=1)
            valid_c = (pn > 1e-4) & (nn > 1e-4)
            cos_sim = np.ones(num_frames, dtype=np.float32)
            cos_sim[valid_c] = np.sum(prev_c[valid_c] * next_c[valid_c], axis=1) / (pn[valid_c] * nn[valid_c])
            x[:, ch_col] = np.clip(1.0 - cos_sim, 0.0, 1.0)

        # Register texture L1 novelty over 10 frames (0.2 s)
        reg_act = np.stack(
            [
                np.mean(x[:, 88:115], axis=1),
                np.mean(x[:, 115:127], axis=1),
                np.mean(x[:, 127:139], axis=1),
                np.mean(x[:, 139:176], axis=1),
            ],
            axis=1,
        )
        prev_r = np.vstack([reg_act[:1], reg_act[:-10] if num_frames > 10 else reg_act[:1]])
        if len(prev_r) < num_frames:
            prev_r = np.vstack([np.repeat(reg_act[:1], num_frames - len(prev_r), axis=0), prev_r])
        x[:, 201] = np.clip(np.sum(np.abs(reg_act - prev_r), axis=1) * 4.0, 0.0, 1.0)

    return x


def build_model1_targets(
    num_frames: int,
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    beat_types: Sequence[str],
    time_signatures: Sequence[Tuple[float, TimeSignature, int]],
    *,
    compute_ibi_soft: bool = True,
) -> Dict[str, np.ndarray]:
    """Build frame-level (50 Hz) and token-level (12.5 Hz) supervision targets for Model 1.

    When `compute_ibi_soft=False`, skips allocating the `[T, 49]` Gaussian tensor on CPU and
    instead writes compact `ibi_pos` (`[T]` float32) so JAX computes `ibi_soft` on GPU!
    """
    t_tok = (num_frames + M1_STRIDE - 1) // M1_STRIDE
    event = np.full(num_frames, EVENT_NO_EVENT, dtype=np.int32)
    event_mask = np.ones(num_frames, dtype=np.float32)
    subframe = np.zeros(num_frames, dtype=np.float32)
    subframe_mask = np.zeros(num_frames, dtype=np.float32)
    ibi_soft = np.zeros((num_frames, NUM_IBI_BINS), dtype=np.float32) if compute_ibi_soft else None
    ibi_pos = np.zeros(num_frames, dtype=np.float32)
    ibi_bin = np.zeros(num_frames, dtype=np.int32)
    ibi_mask = np.zeros(num_frames, dtype=np.float32)
    phase_sc = np.zeros((num_frames, 2), dtype=np.float32)
    phase_mask = np.zeros(num_frames, dtype=np.float32)

    grouping = np.zeros(t_tok, dtype=np.int32)
    written_ts = np.zeros(t_tok, dtype=np.int32)
    metre_mask = np.zeros(t_tok, dtype=np.float32)
    ts_change = np.zeros(t_tok, dtype=np.float32)

    if len(beats_sec) < 2:
        out = {
            "event": event,
            "event_mask": event_mask,
            "subframe": subframe,
            "subframe_mask": subframe_mask,
            "ibi_pos": ibi_pos,
            "ibi_bin": ibi_bin,
            "ibi_mask": ibi_mask,
            "phase_sc": phase_sc,
            "phase_mask": phase_mask,
            "grouping": grouping,
            "written_ts": written_ts,
            "metre_mask": metre_mask,
            "ts_change": ts_change,
        }
        if ibi_soft is not None:
            out["ibi_soft"] = ibi_soft
        return out

    db_times = np.sort(np.asarray(downbeats_sec, dtype=np.float64)) if downbeats_sec else np.zeros((0,), dtype=np.float64)
    beats_arr = np.asarray(beats_sec, dtype=np.float64)
    n_b = len(beats_arr)
    # Vectorized downbeat check
    if db_times.size > 0:
        ins = np.searchsorted(db_times, beats_arr)
        d_left = np.where(ins > 0, np.abs(beats_arr - db_times[np.maximum(0, ins - 1)]), 1e9)
        d_right = np.where(ins < db_times.size, np.abs(beats_arr - db_times[np.minimum(db_times.size - 1, ins)]), 1e9)
        near_db = np.minimum(d_left, d_right) <= 0.015
    else:
        near_db = np.zeros(n_b, dtype=bool)

    log2_base = math.log2(0.625)

    # 1. Event, subframe, incoming IBI, and continuous beat phase
    for i in range(n_b):
        b_sec = float(beats_arr[i])
        btype = beat_types[i] if i < len(beat_types) else "b"
        reliable = btype != "bR"
        f_exact = b_sec * FRAME_RATE_HZ
        f_idx = int(round(f_exact))
        if not (0 <= f_idx < num_frames):
            continue

        if not reliable:
            lo = max(0, f_idx - 2)
            hi = min(num_frames, f_idx + 3)
            event_mask[lo:hi] = 0.0
            continue

        event[f_idx] = EVENT_DOWNBEAT if (btype == "db" or near_db[i]) else EVENT_OTHER_BEAT
        subframe[f_idx] = float(max(-0.5, min(0.5, f_exact - f_idx)))
        subframe_mask[f_idx] = 1.0
        for nb in (f_idx - 1, f_idx + 1):
            if 0 <= nb < num_frames and event[nb] == EVENT_NO_EVENT:
                event_mask[nb] = 0.0

        # Incoming IBI from previous reliable beat
        if i > 0:
            prev_type = beat_types[i - 1] if (i - 1) < len(beat_types) else "b"
            dt = b_sec - float(beats_arr[i - 1])
            if prev_type != "bR" and 0.12 <= dt <= 3.5:
                pos = max(0.0, min(float(NUM_IBI_BINS - 1), 24.0 + 12.0 * (math.log2(dt) - log2_base)))
                bin_t = int(round(pos))
                ibi_pos[f_idx] = pos
                ibi_bin[f_idx] = bin_t
                ibi_mask[f_idx] = 1.0
                soft_t = ibi_sec_to_soft_target(dt, sigma_bins=0.6) if ibi_soft is not None else None
                if ibi_soft is not None:
                    ibi_soft[f_idx] = soft_t
                for nb in (f_idx - 1, f_idx + 1):
                    if 0 <= nb < num_frames and ibi_mask[nb] == 0.0:
                        ibi_pos[nb] = pos
                        ibi_bin[nb] = bin_t
                        ibi_mask[nb] = 0.5
                        if ibi_soft is not None:
                            ibi_soft[nb] = soft_t

                f_prev = max(0, int(math.floor(float(beats_arr[i - 1]) * FRAME_RATE_HZ)))
                f_cur = min(num_frames - 1, int(math.ceil(b_sec * FRAME_RATE_HZ)))
                if f_cur > f_prev:
                    ts = np.arange(f_prev, f_cur + 1, dtype=np.float64) * FRAME_HOP_SEC
                    phi = (ts - float(beats_arr[i - 1])) / dt
                    valid = (phi >= 0.0) & (phi <= 1.0)
                    idxs = np.arange(f_prev, f_cur + 1)[valid]
                    ang = (2.0 * math.pi) * phi[valid]
                    phase_sc[idxs, 0] = np.sin(ang).astype(np.float32)
                    phase_sc[idxs, 1] = np.cos(ang).astype(np.float32)
                    phase_mask[idxs] = 1.0

    # Mask frames outside [first_beat - 0.5s, last_beat + 0.5s] softly for metre/phase
    first_tok = max(0, int(math.floor(float(beats_arr[0]) * FRAME_RATE_HZ / M1_STRIDE)))
    last_tok = min(t_tok, int(math.ceil(float(beats_arr[-1]) * FRAME_RATE_HZ / M1_STRIDE)) + 1)

    # 2. Metre & TS-change boundary targets at 12.5 Hz (80 ms/token)
    if time_signatures:
        sorted_ts = sorted(time_signatures, key=lambda x: x[0])
        tok_times = (np.arange(t_tok, dtype=np.float64) + 0.5) * (FRAME_HOP_SEC * M1_STRIDE)
        for seg_idx, (t_start, ts_obj, ann_bpb) in enumerate(sorted_ts):
            t_end = sorted_ts[seg_idx + 1][0] if seg_idx + 1 < len(sorted_ts) else 1e9
            g_id = ts_to_pulse_grouping_id(ts_obj, annotated_bpb=ann_bpb)
            w_id = ts_to_written_id(ts_obj)
            lo_t = -1e9 if seg_idx == 0 else t_start
            sel = (tok_times >= lo_t) & (tok_times < t_end)
            grouping[sel] = g_id
            written_ts[sel] = w_id
            metre_mask[sel] = 1.0

            if seg_idx > 0:
                dist_sec = tok_times - t_start
                gauss = np.exp(-0.5 * (dist_sec / 0.16) ** 2).astype(np.float32)
                ts_change = np.maximum(ts_change, gauss)
        metre_mask[:first_tok] = 0.0
        metre_mask[last_tok:] = 0.0

    out = {
        "event": event,
        "event_mask": event_mask,
        "subframe": subframe,
        "subframe_mask": subframe_mask,
        "ibi_pos": ibi_pos,
        "ibi_bin": ibi_bin,
        "ibi_mask": ibi_mask,
        "phase_sc": phase_sc,
        "phase_mask": phase_mask,
        "grouping": grouping,
        "written_ts": written_ts,
        "metre_mask": metre_mask,
        "ts_change": ts_change,
    }
    if ibi_soft is not None:
        out["ibi_soft"] = ibi_soft
    return out


def slice_model1_window(
    x_full: np.ndarray,
    targets_full: Optional[Dict[str, np.ndarray]],
    start_frame: int,
    *,
    window_frames: int = M1_WINDOW_FRAMES,
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Slice a fixed-shape `[window_frames, 192]` window + `valid_mask[window_frames]` + aligned targets.

    `start_frame` is snapped to a multiple of `M1_STRIDE` (4) so 50 Hz frames and 12.5 Hz tokens
    remain strictly phase-aligned.
    """
    start_frame = int(start_frame) - (int(start_frame) % M1_STRIDE)
    total_f = x_full.shape[0]
    end_frame = start_frame + window_frames
    tok_win = window_frames // M1_STRIDE

    x_win = np.zeros((window_frames, x_full.shape[1]), dtype=np.float32)
    valid_mask = np.zeros((window_frames,), dtype=np.float32)

    src_lo = max(0, start_frame)
    src_hi = min(total_f, end_frame)
    dst_lo = src_lo - start_frame
    dst_hi = dst_lo + max(0, src_hi - src_lo)

    if src_hi > src_lo:
        x_win[dst_lo:dst_hi] = x_full[src_lo:src_hi]
        valid_mask[dst_lo:dst_hi] = 1.0

    if targets_full is None:
        return x_win, valid_mask, None

    t_out: Dict[str, np.ndarray] = {
        "event": np.zeros((window_frames,), dtype=np.int32),
        "event_mask": np.zeros((window_frames,), dtype=np.float32),
        "subframe": np.zeros((window_frames,), dtype=np.float32),
        "subframe_mask": np.zeros((window_frames,), dtype=np.float32),
        "ibi_pos": np.zeros((window_frames,), dtype=np.float32),
        "ibi_bin": np.zeros((window_frames,), dtype=np.int32),
        "ibi_mask": np.zeros((window_frames,), dtype=np.float32),
        "phase_sc": np.zeros((window_frames, 2), dtype=np.float32),
        "phase_mask": np.zeros((window_frames,), dtype=np.float32),
        "grouping": np.zeros((tok_win,), dtype=np.int32),
        "written_ts": np.zeros((tok_win,), dtype=np.int32),
        "metre_mask": np.zeros((tok_win,), dtype=np.float32),
        "ts_change": np.zeros((tok_win,), dtype=np.float32),
    }
    has_ibi_soft = "ibi_soft" in targets_full
    if has_ibi_soft:
        t_out["ibi_soft"] = np.zeros((window_frames, NUM_IBI_BINS), dtype=np.float32)

    if src_hi > src_lo:
        frame_keys = ("event", "event_mask", "subframe", "subframe_mask", "ibi_pos", "ibi_bin", "ibi_mask", "phase_sc", "phase_mask")
        if has_ibi_soft:
            frame_keys = frame_keys + ("ibi_soft",)
        for k in frame_keys:
            if k in targets_full:
                t_out[k][dst_lo:dst_hi] = targets_full[k][src_lo:src_hi]

        tok_src_lo = src_lo // M1_STRIDE
        tok_dst_lo = dst_lo // M1_STRIDE
        tok_total = targets_full["grouping"].shape[0]
        tok_src_hi = min(tok_total, (src_hi + M1_STRIDE - 1) // M1_STRIDE)
        tok_len = min(tok_win - tok_dst_lo, max(0, tok_src_hi - tok_src_lo))
        if tok_len > 0:
            for k in ("grouping", "written_ts", "metre_mask", "ts_change"):
                t_out[k][tok_dst_lo : tok_dst_lo + tok_len] = targets_full[k][tok_src_lo : tok_src_lo + tok_len]

    return x_win, valid_mask, t_out


_PC_KEY_INDICES: Tuple[np.ndarray, ...] = tuple(
    np.array([k for k in range(88) if (k + 21) % 12 == pc], dtype=np.int32) for pc in range(12)
)


def extract_global_context_frames(
    x_full: np.ndarray,
    *,
    stride: int = M1_GLOBAL_STRIDE,
) -> np.ndarray:
    """Pool full-piece 50 Hz Model 1 frames `[T, 208]` into coarse `0.64 s` (`1.56 Hz`) tokens `[T_g, 48]`.

    Channels (`48` total):
      - `0..11` : 12-dim pitch-class onset energy (max across octaves, mean over valid frames)
      - `12..23`: 12-dim pitch-class active chroma (max across octaves, mean over valid frames)
      - `24..27`: 4-register onset densities (`x[:, 182:186]`)
      - `28..31`: sustain pedal val, pedal onset impulse, max vel, pitch span (`x[:, [177, 180, 189, 188]]`)
      - `32..47`: 16 pre-grid musical-rhythm features (`x[:, 192:208]`)
    """
    n_f, d_in = x_full.shape
    if n_f == 0:
        return np.zeros((0, M1_GLOBAL_DIM), dtype=np.float32)

    n_g = (n_f + stride - 1) // stride
    pad_f = n_g * stride - n_f
    if pad_f > 0:
        xp = np.pad(x_full, ((0, pad_f), (0, 0)), mode="constant")
    else:
        xp = x_full
    xb = xp.reshape(n_g, stride, d_in)  # [T_g, 32, D]
    # Valid frame mask inside each 32-frame bin (avoid diluting tail bin by zero padding)
    v_mask = np.zeros((n_g * stride,), dtype=np.float32)
    v_mask[:n_f] = 1.0
    vm = v_mask.reshape(n_g, stride)
    v_cnt = np.maximum(1.0, np.sum(vm, axis=1, keepdims=True))  # [T_g, 1]

    g = np.zeros((n_g, M1_GLOBAL_DIM), dtype=np.float32)
    on_88 = xb[:, :, :88]
    ac_88 = xb[:, :, 88:176]
    for pc, ks in enumerate(_PC_KEY_INDICES):
        g[:, pc] = np.sum(np.max(on_88[:, :, ks], axis=-1) * vm, axis=1) / v_cnt[:, 0]
        g[:, 12 + pc] = np.sum(np.max(ac_88[:, :, ks], axis=-1) * vm, axis=1) / v_cnt[:, 0]

    g[:, 24:28] = np.sum(xb[:, :, 182:186] * vm[:, :, None], axis=1) / v_cnt
    g[:, 28] = np.sum(xb[:, :, 177] * vm, axis=1) / v_cnt[:, 0]
    g[:, 29] = np.sum(xb[:, :, 180] * vm, axis=1) / v_cnt[:, 0]
    g[:, 30] = np.sum(xb[:, :, 189] * vm, axis=1) / v_cnt[:, 0]
    g[:, 31] = np.sum(xb[:, :, 188] * vm, axis=1) / v_cnt[:, 0]

    extra_c = min(16, max(0, d_in - 192))
    if extra_c > 0:
        g[:, 32 : 32 + extra_c] = np.sum(xb[:, :, 192 : 192 + extra_c] * vm[:, :, None], axis=1) / v_cnt
    return g


def slice_model1_global_window(
    g_full: np.ndarray,
    local_start_frame: int,
    *,
    window_frames: int = M1_WINDOW_FRAMES,
    global_tokens: int = M1_GLOBAL_TOKENS,
    global_stride: int = M1_GLOBAL_STRIDE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice a fixed-shape `[global_tokens, 48]` global context window centered on `local_start_frame`."""
    local_start_frame = int(local_start_frame) - (int(local_start_frame) % M1_STRIDE)
    center_g = (local_start_frame + window_frames // 2) // global_stride
    g_start = center_g - (global_tokens // 2)
    g_end = g_start + global_tokens
    total_g = g_full.shape[0]
    d_g = g_full.shape[1] if g_full.ndim == 2 and total_g > 0 else M1_GLOBAL_DIM

    xg = np.zeros((global_tokens, d_g), dtype=np.float32)
    gm = np.zeros((global_tokens,), dtype=np.float32)
    src_lo = max(0, g_start)
    src_hi = min(total_g, g_end)
    if src_hi > src_lo:
        dst_lo = src_lo - g_start
        dst_hi = dst_lo + (src_hi - src_lo)
        xg[dst_lo:dst_hi] = g_full[src_lo:src_hi]
        gm[dst_lo:dst_hi] = 1.0
    return xg, gm


# ---------------------------------------------------------------------------
# Model 2: Beat-Conditioned 512-Note Feature Encoder
# ---------------------------------------------------------------------------
def encode_note_window_features(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    beat_positions: Sequence[float],
    beat_in_bar: Sequence[float],
    local_ibis: Sequence[float],
    pulse_grouping_ids: Sequence[int],
    quarters_per_beat: Sequence[float],
    grid_confidence: Sequence[float],
    *,
    offset_semantics: float = 0.0,
    window_size: int = M2_WINDOW_NOTES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode up to `window_size` sorted notes into static `[window_size, 64]` FP16-safe features (vectorized)."""
    n = min(len(notes), window_size)
    feats = np.zeros((window_size, M2_NOTE_FEATURE_DIM), dtype=np.float32)
    mask = np.zeros((window_size,), dtype=np.float32)
    if n == 0:
        return feats, mask

    mask[:n] = 1.0
    pitches = np.array([notes[i].pitch for i in range(n)], dtype=np.float32)
    pitches_i = pitches.astype(np.int32)
    onsets = np.array([notes[i].onset_sec for i in range(n)], dtype=np.float32)
    offsets = np.array([notes[i].offset_sec for i in range(n)], dtype=np.float32)
    durs = np.maximum(0.01, offsets - onsets)
    vels = np.clip(np.array([notes[i].velocity for i in range(n)], dtype=np.float32), 1.0, 127.0) / 127.0
    vel_mean = float(np.mean(vels))
    vel_std = float(np.std(vels)) + 0.05

    # Cluster simultaneous notes (<=35 ms) for chord size & rank
    chord_size = np.ones(n, dtype=np.float32)
    chord_rank = np.full(n, 0.5, dtype=np.float32)
    i = 0
    while i < n:
        j = i + 1
        on_i = float(onsets[i])
        while j < n and (float(onsets[j]) - on_i) <= 0.035:
            j += 1
        cnt = j - i
        if cnt > 1:
            sub_order = np.argsort(pitches[i:j])
            chord_size[i:j] = float(cnt)
            chord_rank[i + sub_order] = np.arange(cnt, dtype=np.float32) / float(cnt - 1)
        i = j

    # Next same-pitch gap
    next_same_pitch = np.full(n, 4.0, dtype=np.float32)
    last_seen: Dict[int, int] = {}
    for idx in range(n - 1, -1, -1):
        p_int = int(pitches_i[idx])
        nxt = last_seen.get(p_int)
        if nxt is not None:
            gap = float(onsets[nxt] - onsets[idx])
            next_same_pitch[idx] = gap if gap > 0.0 else 0.0
        last_seen[p_int] = idx

    # Vectorized local pedal interaction (slice pedals overlapping [min_on - 5s, max_off + 5s]!)
    on_ped = np.zeros(n, dtype=np.float32)
    off_ped = np.zeros(n, dtype=np.float32)
    ped_ov = np.zeros(n, dtype=np.float32)
    dist_ped_rel = np.full(n, 2.0, dtype=np.float32)
    if pedals:
        t_min = float(onsets[0]) - 5.0
        t_max = float(np.max(offsets)) + 5.0
        loc_p = [p for p in pedals if p.offset_sec >= t_min and p.onset_sec <= t_max]
        if loc_p:
            p_on = np.array([p.onset_sec for p in loc_p], dtype=np.float32)[None, :]  # [1, P]
            p_off = np.array([p.offset_sec for p in loc_p], dtype=np.float32)[None, :]
            on_c = onsets[:, None]
            off_c = offsets[:, None]
            ov = np.maximum(0.0, np.minimum(off_c, p_off) - np.maximum(on_c, p_on))
            ped_ov = np.minimum(1.0, np.sum(ov, axis=1) / np.maximum(0.02, durs)).astype(np.float32)
            on_ped = np.any((p_on - 0.04 <= on_c) & (on_c <= p_off + 0.04), axis=1).astype(np.float32)
            off_ped = np.any((p_on - 0.05 <= off_c) & (off_c <= p_off + 0.06), axis=1).astype(np.float32)
            dist_ped_rel = np.min(np.abs(off_c - p_off), axis=1).astype(np.float32)
        else:
            dist_ped_rel.fill(4.0)

    # Vectorized IOIs & pitch deltas
    ioi_prev = np.empty(n, dtype=np.float32)
    ioi_prev[0] = 0.5
    if n > 1:
        ioi_prev[1:] = np.maximum(0.0, onsets[1:] - onsets[:-1])
    ioi_next = np.empty(n, dtype=np.float32)
    ioi_next[-1] = 0.5
    if n > 1:
        ioi_next[:-1] = np.maximum(0.0, onsets[1:] - onsets[:-1])
    dp_prev = np.zeros(n, dtype=np.float32)
    dp_next = np.zeros(n, dtype=np.float32)
    if n > 1:
        dp_prev[1:] = np.clip((pitches[1:] - pitches[:-1]) / 24.0, -2.0, 2.0)
        dp_next[:-1] = np.clip((pitches[1:] - pitches[:-1]) / 24.0, -2.0, 2.0)

    b_pos = np.asarray(beat_positions[:n], dtype=np.float64)
    b_frac = b_pos - np.floor(b_pos)
    b_near = b_pos - np.rint(b_pos)
    d_half = np.minimum(np.minimum(np.abs(b_frac), np.abs(b_frac - 0.5)), np.abs(b_frac - 1.0))
    d_third = np.minimum(
        np.minimum(np.abs(b_frac), np.abs(b_frac - 1.0 / 3.0)),
        np.minimum(np.abs(b_frac - 2.0 / 3.0), np.abs(b_frac - 1.0)),
    )
    bib = np.asarray(beat_in_bar[:n], dtype=np.float32)
    ibi = np.maximum(0.12, np.asarray(local_ibis[:n], dtype=np.float32))
    qpb = np.maximum(0.25, np.asarray(quarters_per_beat[:n], dtype=np.float32))
    g_ids = np.asarray(pulse_grouping_ids[:n], dtype=np.int32)
    conf = np.asarray(grid_confidence[:n], dtype=np.float32)

    rows = np.arange(n, dtype=np.int32)
    f = feats[:n]
    # 0..15: pitch & velocity
    f[:, 0] = (pitches - 21.0) / 87.0
    f[rows, 1 + (pitches_i % 12)] = 1.0
    f[:, 13] = ((pitches_i // 12) - 1) / 8.0
    f[:, 14] = vels
    f[:, 15] = np.clip((vels - vel_mean) / vel_std, -3.0, 3.0) / 3.0

    # 16..26: local rhythmic & chord context
    f[:, 16] = np.log1p(ioi_prev)
    f[:, 17] = np.log1p(ioi_next)
    f[:, 18] = np.log1p(durs)
    f[:, 19] = np.log1p(next_same_pitch)
    f[:, 20] = np.log1p(chord_size) / 2.5
    f[:, 21] = chord_rank
    f[:, 22] = dp_prev
    f[:, 23] = dp_next
    f[:, 24] = float(offset_semantics)
    f[:, 25] = np.log1p(durs / ibi)
    f[:, 26] = np.log1p(ioi_next / ibi)

    # 27..30: pedal context
    f[:, 27] = on_ped
    f[:, 28] = off_ped
    f[:, 29] = ped_ov
    f[:, 30] = np.log1p(np.minimum(4.0, dist_ped_rel))

    # 31..46: BeatGrid v2 conditioning
    ang = (2.0 * math.pi) * b_frac
    f[:, 31] = np.sin(ang).astype(np.float32)
    f[:, 32] = np.cos(ang).astype(np.float32)
    f[:, 33] = b_near.astype(np.float32)
    f[:, 34] = d_half.astype(np.float32)
    f[:, 35] = d_third.astype(np.float32)
    f[:, 36] = np.minimum(1.0, bib / 8.0)
    bib_int = np.clip(np.floor(bib + 1e-4).astype(np.int32), 0, 7)
    f[rows, 37 + bib_int] = 1.0
    f[:, 45] = np.log2(ibi / 0.625)
    f[:, 46] = np.log2(qpb)

    # 47..56: pulse grouping one-hot (10)
    valid_g = (g_ids >= 0) & (g_ids < NUM_PULSE_GROUPINGS)
    f[rows[valid_g], 47 + g_ids[valid_g]] = 1.0

    # 57..63: grid confidence & bar-relative cues
    f[:, 57] = conf
    f[:, 58] = (bib < 0.25).astype(np.float32)
    f[:, 59] = rows.astype(np.float32) / float(window_size)
    f[:, 60] = np.log1p(ioi_prev / ibi)
    f[:, 61] = (pitches < 55.0).astype(np.float32)
    f[:, 62] = (pitches >= 64.0).astype(np.float32)
    f[:, 63] = ((on_ped > 0.5) & (off_ped > 0.5)).astype(np.float32)

    return feats, mask

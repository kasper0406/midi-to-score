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
    IBI_BIN_CENTERS_SEC,
    M1_CLUSTER_PERIODICITY_LAGS,
    M1_GLOBAL_DIM,
    M1_GLOBAL_STRIDE,
    M1_GLOBAL_TOKENS,
    M1_INPUT_DIM,
    M1_INPUT_DIM_V7,
    M1_STRIDE,
    M1_TOKENS,
    M1_WINDOW_FRAMES,
    M2_VOICE_LOOKBACK,
    M2_WINDOW_NOTES,
    NUM_IBI_BINS,
    NUM_PULSE_GROUPINGS,
    PULSE_GROUPING_IS_COMPOUND,
    ibi_sec_to_bin,
    ibi_sec_to_soft_target,
    nearest_duration_class,
    nearest_onset_class,
    ts_to_pulse_grouping_id,
    ts_to_written_id,
)

M2_NOTE_FEATURE_DIM: int = 64

_PC_KEY_INDICES: Tuple[np.ndarray, ...] = tuple(
    np.array([k for k in range(88) if (k + 21) % 12 == pc], dtype=np.int32) for pc in range(12)
)
_PC_FOLD_MAT: np.ndarray = np.zeros((88, 12), dtype=np.float32)
for _pc_i, _ks_i in enumerate(_PC_KEY_INDICES):
    _PC_FOLD_MAT[_ks_i, _pc_i] = 1.0
_IBI_LAGS_50HZ: Tuple[int, ...] = tuple(
    max(1, int(round(float(v) * FRAME_RATE_HZ))) for v in IBI_BIN_CENTERS_SEC
)


def _compute_stream_ioi_and_bt(
    on_s: np.ndarray,
    vel_s: np.ndarray,
    num_frames: int,
    lo_w: np.ndarray,
    hi_w: np.ndarray,
    *,
    cluster_gap_sec: float = 0.038,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window local mean log-IOI and binary-vs-ternary salience for one note stream."""
    loc_ioi = np.zeros(num_frames, dtype=np.float32)
    loc_bt = np.zeros(num_frames, dtype=np.float32)
    if on_s.size < 2:
        return loc_ioi, loc_bt

    grp_starts = np.concatenate(([0], np.nonzero(np.diff(on_s) > cluster_gap_sec)[0] + 1))
    g_t = on_s[grp_starts]
    n_g = len(g_t)
    if n_g < 2:
        return loc_ioi, loc_bt

    g_f = np.clip(np.floor(g_t * FRAME_RATE_HZ).astype(np.int32), 0, num_frames - 1)
    g_vel = np.maximum.reduceat(vel_s, grp_starts)
    g_cnt = np.diff(np.append(grp_starts, len(on_s))).astype(np.float32)
    g_ioi = np.diff(g_t)
    next_ioi = np.concatenate((g_ioi, [g_ioi[-1]]))

    on_imp = np.zeros(num_frames, dtype=np.float64)
    np.add.at(on_imp, g_f, 1.0)
    cs_on = np.empty(num_frames + 1, dtype=np.float64)
    cs_on[0] = 0.0
    np.cumsum(on_imp, out=cs_on[1:])
    cnt_w = np.maximum(1.0, cs_on[hi_w] - cs_on[lo_w])

    log_ioi_vals = np.clip(np.log2(np.maximum(0.03, next_ioi) / 0.35) / 3.0, -1.0, 1.0).astype(np.float64)
    lioi_imp = np.zeros(num_frames, dtype=np.float64)
    np.add.at(lioi_imp, g_f, log_ioi_vals)
    cs_l = np.empty(num_frames + 1, dtype=np.float64)
    cs_l[0] = 0.0
    np.cumsum(lioi_imp, out=cs_l[1:])
    loc_ioi = np.clip((cs_l[hi_w] - cs_l[lo_w]) / cnt_w, -1.0, 1.0).astype(np.float32)

    # Combine consecutive IOI ratios (2:1 / 4:1 vs 3:1 / 3:2) with isochronous 2-step vs 3-step accent periodicity
    bt_group = np.zeros(n_g, dtype=np.float64)
    if n_g >= 3:
        ratios = np.log2(np.maximum(0.03, g_ioi[1:]) / np.maximum(0.03, g_ioi[:-1]))
        is_bin = ((np.abs(np.abs(ratios) - 1.0) < 0.22) | (np.abs(np.abs(ratios) - 2.0) < 0.22)).astype(np.float64)
        is_ter = ((np.abs(np.abs(ratios) - 1.585) < 0.22) | (np.abs(np.abs(ratios) - 0.585) < 0.18)).astype(np.float64)
        bt_group[1:-1] += 0.65 * (is_bin - is_ter)

    if n_g >= 7:
        acc = g_vel.astype(np.float64) + 0.25 * np.log1p(g_cnt) + 0.35 * np.clip(
            np.log2(np.maximum(0.03, next_ioi) / 0.25), -1.0, 1.5
        )
        # Local 5-group centered accent
        cs_a = np.empty(n_g + 1, dtype=np.float64)
        cs_a[0] = 0.0
        np.cumsum(acc, out=cs_a[1:])
        gi = np.arange(n_g)
        alo = np.maximum(0, gi - 2)
        ahi = np.minimum(n_g, gi + 3)
        acc_c = acc - (cs_a[ahi] - cs_a[alo]) / (ahi - alo)
        rms = float(np.sqrt(np.mean(acc_c * acc_c)))
        if rms > 1e-4:
            an = acc_c / rms
            sim2 = np.zeros(n_g, dtype=np.float64)
            sim2[2:-2] = 0.5 * (an[2:-2] * an[:-4] + an[2:-2] * an[4:])
            sim3 = np.zeros(n_g, dtype=np.float64)
            sim3[3:-3] = 0.5 * (an[3:-3] * an[:-6] + an[3:-3] * an[6:])
            bt_group += 0.35 * np.clip(sim2 - sim3, -1.0, 1.0)

    bt_imp = np.zeros(num_frames, dtype=np.float64)
    np.add.at(bt_imp, g_f, bt_group)
    cs_bt = np.empty(num_frames + 1, dtype=np.float64)
    cs_bt[0] = 0.0
    np.cumsum(bt_imp, out=cs_bt[1:])
    loc_bt = np.clip((cs_bt[hi_w] - cs_bt[lo_w]) / cnt_w, -1.0, 1.0).astype(np.float32)
    return loc_ioi, loc_bt


def _compute_cluster_index_periodicity(
    g_t: np.ndarray,
    g_max_vel: np.ndarray,
    g_lo_pit: np.ndarray,
    next_ioi: np.ndarray,
    med_g_ioi: np.ndarray,
    frame_times: np.ndarray,
    num_lags: int = M1_CLUSTER_PERIODICITY_LAGS,
) -> np.ndarray:
    """Compute rubato-invariant onset-cluster-index periodicity (lags 1..num_lags) projected to 50 Hz frames.

    Operates strictly in distinct-onset-cluster index space over `[velocity, bass pitch delta,
    locally-normalized log-next-IOI]` so rhythmic/metrical periodicity (e.g. 2, 3, 4, 6, 8, 12
    subdivisions per beat/bar) remains invariant even under extreme 2-3x Chopin/Scriabin rubato!
    """
    num_frames = len(frame_times)
    out = np.zeros((num_frames, num_lags), dtype=np.float32)
    n_g = len(g_t)
    if n_g < 4 or num_frames == 0:
        return out

    # 3-dim rubato-invariant cluster descriptor: [velocity, bass pitch delta, relative log-next-IOI]
    c_vel = g_max_vel.astype(np.float64)
    c_dp = np.zeros(n_g, dtype=np.float64)
    raw_dp = np.clip((g_lo_pit[1:] - g_lo_pit[:-1]) / 12.0, -2.0, 2.0)
    bass_w = np.where(g_lo_pit[1:] < 55.0, 1.4, 0.7)
    c_dp[1:] = raw_dp * bass_w
    c_lioi = np.clip(
        np.log2(np.maximum(0.03, next_ioi) / np.maximum(0.03, med_g_ioi)),
        -2.0,
        2.0,
    ).astype(np.float64)

    sig = np.stack([c_vel, c_dp, c_lioi], axis=1)  # [n_g, 3]
    idx_g = np.arange(n_g)

    # Local +/-12 cluster centering & RMS normalization via cumsum (O(n_g))
    w_norm = 12
    lo_n = np.maximum(0, idx_g - w_norm)
    hi_n = np.minimum(n_g, idx_g + w_norm + 1)
    cnt_n = np.maximum(1.0, (hi_n - lo_n).astype(np.float64))[:, None]

    cs_s = np.zeros((n_g + 1, 3), dtype=np.float64)
    np.cumsum(sig, axis=0, out=cs_s[1:])
    sig_c = sig - (cs_s[hi_n] - cs_s[lo_n]) / cnt_n

    cs_s2 = np.zeros((n_g + 1, 3), dtype=np.float64)
    np.cumsum(sig_c * sig_c, axis=0, out=cs_s2[1:])
    rms = np.sqrt(np.maximum(1e-6, (cs_s2[hi_n] - cs_s2[lo_n]) / cnt_n))
    sig_n = np.where(rms > 1e-3, sig_c / np.maximum(1e-3, rms), 0.0) / math.sqrt(3.0)

    # Local +/-6 cluster smoothing window for each cluster lag L in 1..num_lags
    w_sm = 6
    lo_s = np.maximum(0, idx_g - w_sm)
    hi_s = np.minimum(n_g, idx_g + w_sm + 1)
    cnt_s = np.maximum(1.0, (hi_s - lo_s).astype(np.float64))

    cs_prod = np.zeros(n_g + 1, dtype=np.float64)
    # Mask out leading/trailing silence AND long internal rests (> 2.0 s between consecutive clusters)
    # so periodicity evidence never smears across silent breaks between contrasting phrases.
    ins_f = np.searchsorted(g_t, frame_times)
    d_left = np.where(ins_f > 0, np.abs(frame_times - g_t[np.maximum(0, ins_f - 1)]), 1e9)
    d_right = np.where(ins_f < n_g, np.abs(g_t[np.minimum(n_g - 1, ins_f)] - frame_times), 1e9)
    in_active = (
        (frame_times >= float(g_t[0]) - 0.5)
        & (frame_times <= float(g_t[-1]) + 0.5)
        & (np.minimum(d_left, d_right) <= 1.0)
    )

    for lag in range(1, num_lags + 1):
        if lag >= n_g:
            continue
        dot = np.sum(sig_n[lag:] * sig_n[:-lag], axis=1)
        sim_sum = np.zeros(n_g, dtype=np.float64)
        sim_cnt = np.zeros(n_g, dtype=np.float64)
        sim_sum[lag:] += dot
        sim_cnt[lag:] += 1.0
        sim_sum[:-lag] += dot
        sim_cnt[:-lag] += 1.0
        raw_lag = np.where(sim_cnt > 0.0, sim_sum / np.maximum(1.0, sim_cnt), 0.0)
        np.cumsum(raw_lag, out=cs_prod[1:])
        sm_lag = np.clip((cs_prod[hi_s] - cs_prod[lo_s]) / cnt_s, -1.0, 1.0)
        proj = np.interp(frame_times, g_t, sm_lag)
        out[:, lag - 1] = np.where(in_active, proj, 0.0).astype(np.float32)

    return out


# ---------------------------------------------------------------------------
# Model 1: 50 Hz Symbolic Frame Encoder (`notes, pedals -> X[T, 272 or 284]`)
# ---------------------------------------------------------------------------
def encode_piece_frames(
    notes: Sequence[NoteEvent],
    pedals: Sequence[PedalInterval],
    *,
    offset_semantics: float = 0.0,  # 0.0 = MIDI key-release, 1.0 = acoustic/sustain-extended v0.4.0
    has_pedal_channel: bool = True,
    total_duration_sec: Optional[float] = None,
    include_cluster_periodicity: bool = False,
) -> np.ndarray:
    """Encode a full piece of notes + pedals into a 50 Hz symbolic piano-roll tensor `[T, 272]` (or `[T, 284]`).

    Channels (272 base, +12 optional when `include_cluster_periodicity=True`):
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
      - 192..207: pre-grid IOI, bass arrival, onset+active chroma novelty, register novelty, B/T salience, density
      - 208..256: 49-bin multi-lag onset-strength comb-filter periodicity profile at `IBI_BIN_CENTERS_SEC`
      - 257..262: 6 sub-harmonic/metrical ratio periodicity summaries (2x, 3x, 4x, 1/2x, 1/3x, 2/3x over 1x peak)
      - 263..268: 6 register-separated (bass <55, mid 55..72, treble >=72) local IOI & binary-vs-ternary salience
      - 269..271: 3 tempo-adaptive chroma self-similarity lags (1x, 2x, 4x local median distinct-onset IOI)
      - 272..283 (optional): 12 rubato-invariant onset-cluster-index periodicity lags (1..12 clusters)
    """
    n_notes_raw = len(notes)
    if n_notes_raw > 0:
        raw_on = np.fromiter((n.onset_sec for n in notes), dtype=np.float64, count=n_notes_raw)
        raw_off = np.fromiter((n.offset_sec for n in notes), dtype=np.float64, count=n_notes_raw)
        raw_pit = np.fromiter((n.pitch for n in notes), dtype=np.int32, count=n_notes_raw)
        raw_vel = np.fromiter((n.velocity for n in notes), dtype=np.float32, count=n_notes_raw)
        fin_on = np.isfinite(raw_on)
        if not np.all(fin_on):
            raw_on = raw_on[fin_on]
            raw_off = raw_off[fin_on]
            raw_pit = raw_pit[fin_on]
            raw_vel = raw_vel[fin_on]
    else:
        raw_on = np.empty((0,), dtype=np.float64)
        raw_off = np.empty((0,), dtype=np.float64)
        raw_pit = np.empty((0,), dtype=np.int32)
        raw_vel = np.empty((0,), dtype=np.float32)

    fin_off = np.isfinite(raw_off)
    safe_off = np.where(fin_off, raw_off, raw_on + 0.1)

    max_t = 0.0
    if raw_on.size > 0:
        max_t = max(max_t, float(np.max(raw_on)))
        if np.any(fin_off):
            max_t = max(max_t, float(np.max(raw_off[fin_off])))
    if pedals:
        for p in pedals:
            if math.isfinite(p.offset_sec) and p.offset_sec > max_t:
                max_t = float(p.offset_sec)
    if total_duration_sec is not None and math.isfinite(float(total_duration_sec)):
        max_t = max(max_t, float(total_duration_sec))

    num_frames = max(16, int(math.ceil((max_t + 0.5) * FRAME_RATE_HZ)))
    out_dim = M1_INPUT_DIM_V7 if include_cluster_periodicity else M1_INPUT_DIM
    x = np.zeros((num_frames, out_dim), dtype=np.float32)

    # Scalar flags
    x[:, 176] = 1.0  # valid frame
    x[:, 178] = 1.0 if has_pedal_channel else 0.0
    x[:, 179] = float(offset_semantics)

    # Vectorized piano-roll onset + fractional active occupancy + per-frame scalar stats
    if raw_on.size > 0:
        keys_all = raw_pit - 21
        in_keys = (keys_all >= 0) & (keys_all < 88)
        if np.any(in_keys):
            on_k = raw_on[in_keys]
            off_k = safe_off[in_keys]
            pit_k = raw_pit[in_keys]
            keys = keys_all[in_keys]
            vels = np.clip(raw_vel[in_keys], 1.0, 127.0) / 127.0

            f_on_exact = on_k * FRAME_RATE_HZ
            f_on = np.floor(f_on_exact).astype(np.int32)
            in_f = (f_on >= 0) & (f_on < num_frames)
            if np.any(in_f):
                fo = f_on[in_f]
                fk = keys[in_f]
                fv = vels[in_f]
                fp = pit_k[in_f]
                fsub = (f_on_exact[in_f] - fo).astype(np.float32) - 0.5

                np.maximum.at(x[:, :88], (fo, fk), fv)

                onset_count = np.bincount(fo, minlength=num_frames).astype(np.int32)
                vel_sum = np.bincount(fo, weights=fv, minlength=num_frames).astype(np.float32)
                sub_sum = np.bincount(fo, weights=fsub, minlength=num_frames).astype(np.float32)
                np.maximum.at(x[:, 189], fo, fv)

                lo_pitch = np.full(num_frames, 128, dtype=np.int32)
                hi_pitch = np.full(num_frames, -1, dtype=np.int32)
                np.minimum.at(lo_pitch, fo, fp)
                np.maximum.at(hi_pitch, fo, fp)

                reg_idx = np.where(fp < 48, 0, np.where(fp < 60, 1, np.where(fp < 72, 2, 3)))
                reg_counts = np.zeros((num_frames, 4), dtype=np.float32)
                np.add.at(reg_counts, (fo, reg_idx), 1.0)
                x[:, 182:186] = np.log1p(reg_counts) / 3.0

                has_on = onset_count > 0
                if np.any(has_on):
                    x[has_on, 186] = (lo_pitch[has_on] - 21.0) / 87.0
                    x[has_on, 187] = (hi_pitch[has_on] - 21.0) / 87.0
                    x[has_on, 188] = (hi_pitch[has_on] - lo_pitch[has_on]) / 87.0
                    x[has_on, 190] = vel_sum[has_on] / onset_count[has_on]
                    x[has_on, 191] = sub_sum[has_on] / onset_count[has_on]

            # Vectorized fractional active occupancy across [onset_sec, offset_sec] directly into x[:, 88:176]
            f_start = np.maximum(0, f_on)
            f_on_clamped = np.maximum(0.0, f_on_exact)
            f_end_exact = np.maximum(f_on_exact + 0.25, off_k * FRAME_RATE_HZ)
            f_end = np.minimum(num_frames - 1, np.floor(f_end_exact).astype(np.int32))
            vis = (f_start <= f_end) & (f_end_exact > 0.0)
            if np.any(vis):
                fs = f_start[vis]
                fe = f_end[vis]
                fk = keys[vis]
                fon_c = f_on_clamped[vis]
                fend_e = f_end_exact[vis]

                act_view = x[:, 88:176]
                same = fs == fe
                if np.any(same):
                    occ_s = np.clip(fend_e[same] - fon_c[same], 0.1, 1.0).astype(np.float32)
                    np.maximum.at(act_view, (fs[same], fk[same]), occ_s)
                multi = ~same
                if np.any(multi):
                    fs_m = fs[multi]
                    fe_m = fe[multi]
                    fk_m = fk[multi]
                    first_occ = np.clip((fs_m + 1) - fon_c[multi], 0.0, 1.0).astype(np.float32)
                    last_occ = np.clip(fend_e[multi] - fe_m, 0.0, 1.0).astype(np.float32)
                    np.maximum.at(act_view, (fs_m, fk_m), first_occ)
                    np.maximum.at(act_view, (fe_m, fk_m), last_occ)
                    has_mid = fe_m > (fs_m + 1)
                    if np.any(has_mid):
                        for s_i, e_i, k_i in zip(fs_m[has_mid].tolist(), fe_m[has_mid].tolist(), fk_m[has_mid].tolist()):
                            act_view[s_i + 1 : e_i, k_i] = 1.0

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

    # --- Pre-grid note/IOI/bass/chroma-flux/periodicity/register features (channels 192..271) ---
    if raw_on.size > 0 and M1_INPUT_DIM >= 208:
        idx_all = np.arange(num_frames)
        win_half = 75
        lo_w = np.maximum(0, idx_all - win_half)
        hi_w = np.minimum(num_frames, idx_all + win_half + 1)

        max_in_sec = num_frames * FRAME_HOP_SEC
        in_span = (raw_on >= 0.0) & (raw_on < max_in_sec)
        loc_ioi_sec = np.full(num_frames, 0.40, dtype=np.float32)

        if np.any(in_span):
            # 1. Distinct-onset group IOIs (cluster simultaneous chord notes within 35 ms)
            on_arr = raw_on[in_span]
            off_arr = safe_off[in_span]
            pit_arr = raw_pit[in_span]
            vel_arr = np.clip(raw_vel[in_span], 0.0, 127.0) / 127.0
            order = np.argsort(on_arr, kind="stable")
            on_s = on_arr[order]
            dur_s = np.maximum(0.03, off_arr[order] - on_s)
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

            on_imp = np.zeros(num_frames, dtype=np.float64)
            np.add.at(on_imp, g_f, 1.0)
            cs_on = np.empty(num_frames + 1, dtype=np.float64)
            cs_on[0] = 0.0
            np.cumsum(on_imp, out=cs_on[1:])
            loc_rate = (cs_on[hi_w] - cs_on[lo_w]) / np.maximum(0.2, (hi_w - lo_w) * FRAME_HOP_SEC)
            x[:, 203] = np.clip(np.log1p(loc_rate) / 3.0, 0.0, 1.0).astype(np.float32)

            if n_g >= 2:
                g_ioi = np.diff(g_t)
                prev_ioi = np.concatenate(([g_ioi[0]], g_ioi))
                next_ioi = np.concatenate((g_ioi, [g_ioi[-1]]))

                x[g_f, 192] = np.clip(np.log2(np.maximum(0.03, prev_ioi) / 0.5) / 3.0, -1.0, 1.0)
                x[g_f, 193] = np.clip(np.log2(np.maximum(0.03, next_ioi) / 0.5) / 3.0, -1.0, 1.0)
                x[g_f, 194] = np.clip(np.log2(np.maximum(0.03, next_ioi) / np.maximum(0.03, prev_ioi)) / 2.0, -1.0, 1.0)

                # Local agogic/velocity peak in onset neighborhood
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

                # Full-stream local mean log-IOI & fixed binary-vs-ternary salience (channels 202 & 204)
                all_loc_ioi, all_loc_bt = _compute_stream_ioi_and_bt(
                    on_s, vel_s, num_frames, lo_w, hi_w, cluster_gap_sec=0.035
                )
                x[:, 202] = all_loc_ioi
                x[:, 204] = all_loc_bt

                # Smooth local median distinct-onset IOI for tempo-adaptive chroma self-similarity
                from scipy.ndimage import median_filter

                med_g_ioi = median_filter(next_ioi, size=min(9, max(1, n_g)), mode="nearest")
                frame_times = idx_all.astype(np.float64) * FRAME_HOP_SEC
                loc_ioi_sec = np.clip(np.interp(frame_times, g_t, med_g_ioi), 0.12, 1.5).astype(np.float32)

                # Optional rubato-invariant onset-cluster-index periodicity (channels 272..283)
                if include_cluster_periodicity:
                    g_lo_pit = np.minimum.reduceat(pit_s, grp_starts).astype(np.float64)
                    x[:, M1_INPUT_DIM : M1_INPUT_DIM_V7] = _compute_cluster_index_periodicity(
                        g_t,
                        g_max_vel,
                        g_lo_pit,
                        next_ioi,
                        med_g_ioi,
                        frame_times,
                        num_lags=M1_CLUSTER_PERIODICITY_LAGS,
                    )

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

            # 3. Register-separated (bass <55, mid 55..72, treble >=72) IOI & B/T salience (channels 263..268)
            if M1_INPUT_DIM >= 269:
                mid_mask = (pit_s >= 55) & (pit_s < 72)
                treb_mask = pit_s >= 72
                for ch_base, rmask in ((263, bass_mask), (265, mid_mask), (267, treb_mask)):
                    if np.count_nonzero(rmask) >= 2:
                        r_ioi, r_bt = _compute_stream_ioi_and_bt(
                            on_s[rmask], vel_s[rmask], num_frames, lo_w, hi_w, cluster_gap_sec=0.040
                        )
                        x[:, ch_base] = r_ioi
                        x[:, ch_base + 1] = r_bt

        # 4. Harmonic / 12-dim onset+active chroma cosine novelty (channels 199..200) + register novelty (201)
        # Fold 88 keys (A0=pc9..C8=pc0) into 12 pitch classes without strided fancy-index copies
        chroma_raw = np.zeros((num_frames, 12), dtype=np.float32)
        for oct_start in range(0, 84, 12):
            chroma_raw += x[:, 88 + oct_start : 88 + oct_start + 12]
            chroma_raw += 2.0 * x[:, oct_start : oct_start + 12]
        chroma_raw[:, :4] += x[:, 88 + 84 : 88 + 88] + 2.0 * x[:, 84:88]
        chroma = np.roll(chroma_raw, 9, axis=1)
        cs_c = np.zeros((num_frames + 1, 12), dtype=np.float32)
        np.cumsum(chroma, axis=0, out=cs_c[1:])
        for ch_col, w_back, w_fwd in ((199, 25, 25), (200, 75, 75)):
            prev_c = cs_c[idx_all] - cs_c[np.maximum(0, idx_all - w_back)]
            next_c = cs_c[np.minimum(num_frames, idx_all + w_fwd)] - cs_c[idx_all]
            pn = np.sqrt(np.sum(prev_c * prev_c, axis=1))
            nn = np.sqrt(np.sum(next_c * next_c, axis=1))
            valid_c = (pn > 1e-4) & (nn > 1e-4)
            cos_sim = np.ones(num_frames, dtype=np.float32)
            cos_sim[valid_c] = np.sum(prev_c[valid_c] * next_c[valid_c], axis=1) / (pn[valid_c] * nn[valid_c])
            x[:, ch_col] = np.clip(1.0 - cos_sim, 0.0, 1.0)

        # Register texture L1 novelty over 10 frames (0.2 s) via cumsum
        reg_act = np.stack(
            [
                np.mean(x[:, 88:115], axis=1),
                np.mean(x[:, 115:127], axis=1),
                np.mean(x[:, 127:139], axis=1),
                np.mean(x[:, 139:176], axis=1),
            ],
            axis=1,
        )
        cs_r = np.zeros((num_frames + 1, 4), dtype=np.float32)
        np.cumsum(reg_act, axis=0, out=cs_r[1:])
        r_prev = (cs_r[idx_all] - cs_r[np.maximum(0, idx_all - 10)]) / np.maximum(
            1, idx_all - np.maximum(0, idx_all - 10)
        ).astype(np.float32)[:, None]
        r_next = (cs_r[np.minimum(num_frames, idx_all + 10)] - cs_r[idx_all]) / np.maximum(
            1, np.minimum(num_frames, idx_all + 10) - idx_all
        ).astype(np.float32)[:, None]
        x[:, 201] = np.clip(np.sum(np.abs(r_next - r_prev), axis=1) * 4.0, 0.0, 1.0)

        # 5. Multi-lag onset-strength comb-filter periodicity profile (channels 208..256)
        if M1_INPUT_DIM >= 263:
            on_88 = x[:, :88]
            raw_env = np.log1p(
                np.sum(on_88, axis=1) + 0.8 * np.sum(on_88[:, :34], axis=1)
            ).astype(np.float32)
            env = raw_env.copy()
            if num_frames >= 3:
                env[1:-1] = 0.25 * raw_env[:-2] + 0.50 * raw_env[1:-1] + 0.25 * raw_env[2:]

            w_comb = 100  # +/- 2.0 s (~4.02 s sliding window)
            lo_c = np.maximum(0, idx_all - w_comb)
            hi_c = np.minimum(num_frames, idx_all + w_comb + 1)
            win_len = (hi_c - lo_c).astype(np.float32)

            cs_e = np.empty(num_frames + 1, dtype=np.float32)
            cs_e[0] = 0.0
            np.cumsum(env, out=cs_e[1:])
            env_c = env - (cs_e[hi_c] - cs_e[lo_c]) / win_len

            cs_e2 = np.empty(num_frames + 1, dtype=np.float32)
            cs_e2[0] = 0.0
            np.cumsum(env_c * env_c, out=cs_e2[1:])
            e2_sum = np.maximum(0.0, cs_e2[hi_c] - cs_e2[lo_c])
            has_e = e2_sum > 1e-4
            # Normalized by exact periodic comb energy 1.5 * e2_sum (single cumsum per lag -> ~3 ms for 5-min piece!)
            inv_norm = np.where(has_e, 1.0 / np.maximum(1e-4, 1.5 * e2_sum), 0.0).astype(np.float32)

            cs_tmp = np.empty(num_frames + 1, dtype=np.float32)
            cs_tmp[0] = 0.0
            comb = np.empty(num_frames, dtype=np.float32)
            corr_buf = np.empty((NUM_IBI_BINS, num_frames), dtype=np.float32)

            for k, lag in enumerate(_IBI_LAGS_50HZ):
                lag2 = 2 * lag
                comb.fill(0.0)
                if lag < num_frames:
                    comb[lag:] += 0.5 * env_c[:-lag]
                    comb[:-lag] += 0.5 * env_c[lag:]
                if lag2 < num_frames:
                    comb[lag2:] += 0.25 * env_c[:-lag2]
                    comb[:-lag2] += 0.25 * env_c[lag2:]
                np.cumsum(env_c * comb, out=cs_tmp[1:])
                corr_buf[k] = np.clip((cs_tmp[hi_c] - cs_tmp[lo_c]) * inv_norm, -1.0, 1.0)
            x[:, 208 : 208 + NUM_IBI_BINS] = corr_buf.T

            # 6. Sub-harmonic / metrical ratio periodicity summary (channels 257..262)
            # 12 bins/octave: 2x=+12, 3x=+19, 4x=+24, 1/2x=-12, 1/3x=-19, 2/3x=-7
            pos_corr = np.maximum(0.0, x[:, 208 : 208 + NUM_IBI_BINS])
            k_peak = np.argmax(pos_corr, axis=1)
            c_1x = pos_corr[idx_all, k_peak]
            has_pk = c_1x > 0.05
            denom_1x = np.maximum(0.05, c_1x)
            for ch_off, delta in enumerate((12, 19, 24, -12, -19, -7)):
                best_v = np.zeros(num_frames, dtype=np.float32)
                for jit in (-1, 0, 1):
                    kt = k_peak + (delta + jit)
                    in_b = (kt >= 0) & (kt < NUM_IBI_BINS)
                    if np.any(in_b):
                        vals = np.zeros(num_frames, dtype=np.float32)
                        vals[in_b] = pos_corr[idx_all[in_b], kt[in_b]]
                        best_v = np.maximum(best_v, vals)
                x[:, 257 + ch_off] = np.where(has_pk, np.clip(best_v / denom_1x, 0.0, 1.0), 0.0)

        # 7. Tempo-adaptive chroma self-similarity at 1x, 2x, 4x local median distinct-onset IOI (channels 269..271)
        if M1_INPUT_DIM >= 272:
            lo_ch = np.maximum(0, idx_all - 5)
            hi_ch = np.minimum(num_frames, idx_all + 6)
            chroma_sm = cs_c[hi_ch] - cs_c[lo_ch]
            c_norm_val = np.linalg.norm(chroma_sm, axis=1, keepdims=True)
            chroma_unit = np.where(c_norm_val > 1e-4, chroma_sm / np.maximum(1e-4, c_norm_val), 0.0)
            lag_1x = np.clip(np.rint(loc_ioi_sec * FRAME_RATE_HZ).astype(np.int32), 6, 75)
            for ch_off, mult in enumerate((1, 2, 4)):
                lag = lag_1x * mult
                p_idx = np.clip(idx_all - lag, 0, num_frames - 1)
                n_idx = np.clip(idx_all + lag, 0, num_frames - 1)
                has_p = (idx_all - lag) >= 0
                has_n = (idx_all + lag) < num_frames
                sim_p = np.sum(chroma_unit * chroma_unit[p_idx], axis=1) * has_p
                sim_n = np.sum(chroma_unit * chroma_unit[n_idx], axis=1) * has_n
                cnt_pn = has_p.astype(np.float64) + has_n.astype(np.float64)
                x[:, 269 + ch_off] = np.where(
                    cnt_pn > 0.0, np.clip((sim_p + sim_n) / np.maximum(1.0, cnt_pn), 0.0, 1.0), 0.0
                ).astype(np.float32)

    if np.any(x == 0.0):
        x[x == 0.0] = 0.0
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
    """Build frame-level (50 Hz) and token-level (25 Hz) supervision targets for Model 1.

    When `compute_ibi_soft=False`, skips allocating the `[T, 49]` Gaussian tensor on CPU and
    instead writes compact `ibi_pos` (`[T]` float32) so JAX computes `ibi_soft` on GPU!
    """
    t_tok = (num_frames + M1_STRIDE - 1) // M1_STRIDE
    event = np.full(num_frames, EVENT_NO_EVENT, dtype=np.int32)
    event_mask = np.ones(num_frames, dtype=np.float32)
    subbeat = np.zeros(num_frames, dtype=np.float32)
    subbeat_mask = np.zeros(num_frames, dtype=np.float32)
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
            "subbeat": subbeat,
            "subbeat_mask": subbeat_mask,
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

    # Pre-resolve compound-metre flag per time segment so sub-beat pulses target 1/3,2/3 (compound) vs 1/2 (simple)
    sorted_ts = sorted(time_signatures, key=lambda x: x[0]) if time_signatures else []
    ts_starts = [t_s for t_s, _, _ in sorted_ts]
    ts_is_cmp = [
        bool(PULSE_GROUPING_IS_COMPOUND[ts_to_pulse_grouping_id(ts_obj, annotated_bpb=ann_bpb)])
        for _, ts_obj, ann_bpb in sorted_ts
    ]

    def _is_compound_at(t_sec: float) -> bool:
        if not ts_starts:
            return False
        seg = 0
        for si, st in enumerate(ts_starts):
            if st <= t_sec + 1e-3:
                seg = si
            else:
                break
        return ts_is_cmp[seg]

    log2_base = math.log2(0.625)

    # 1. Event, subframe, incoming IBI, continuous beat phase, and sub-beat pulse targets
    med_ibi_f = float(np.median(np.diff(beats_arr))) if n_b >= 2 else 0.5
    med_ibi_f = max(0.15, min(2.0, med_ibi_f))
    # Mask unannotated leading/trailing performance tails outside [first_beat - 0.75*IBI, last_beat + 0.75*IBI]
    tail_lo_f = max(0, int(math.floor((float(beats_arr[0]) - 0.75 * med_ibi_f) * FRAME_RATE_HZ)))
    tail_hi_f = min(num_frames, int(math.ceil((float(beats_arr[-1]) + 0.75 * med_ibi_f) * FRAME_RATE_HZ)) + 1)
    if tail_lo_f > 0:
        event_mask[:tail_lo_f] = 0.0
    if tail_hi_f < num_frames:
        event_mask[tail_hi_f:] = 0.0

    br_intervals: List[Tuple[float, float]] = []
    for i in range(n_b):
        b_sec = float(beats_arr[i])
        btype = beat_types[i] if i < len(beat_types) else "b"
        reliable = btype != "bR"
        f_exact = b_sec * FRAME_RATE_HZ
        f_idx = int(round(f_exact))

        if not reliable:
            # Mask the entire interval touching an unreliable bR beat (prev_beat -> next_beat),
            # keeping reliable endpoint beat frames intact while zeroing inter-beat negative evidence.
            t_lo = float(beats_arr[i - 1]) if i > 0 else max(0.0, b_sec - med_ibi_f)
            t_hi = float(beats_arr[i + 1]) if (i + 1) < n_b else (b_sec + med_ibi_f)
            br_intervals.append((t_lo, t_hi))
            prev_rel = (i > 0) and ((beat_types[i - 1] if (i - 1) < len(beat_types) else "b") != "bR")
            next_rel = ((i + 1) < n_b) and ((beat_types[i + 1] if (i + 1) < len(beat_types) else "b") != "bR")
            f_lo = int(round(t_lo * FRAME_RATE_HZ)) + (3 if prev_rel else 0)
            f_hi = int(round(t_hi * FRAME_RATE_HZ)) - (2 if next_rel else 0)
            f_lo = max(0, min(num_frames, f_lo))
            f_hi = max(f_lo, min(num_frames, f_hi))
            event_mask[f_lo:f_hi] = 0.0
            if 0 <= f_idx < num_frames:
                event_mask[max(0, f_idx - 2) : min(num_frames, f_idx + 3)] = 0.0
            continue

        if not (0 <= f_idx < num_frames):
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
            b_prev = float(beats_arr[i - 1])
            dt = b_sec - b_prev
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

                f_prev = max(0, int(math.floor(b_prev * FRAME_RATE_HZ)))
                f_cur = min(num_frames - 1, int(math.ceil(b_sec * FRAME_RATE_HZ)))
                if f_cur > f_prev:
                    ts = np.arange(f_prev, f_cur + 1, dtype=np.float64) * FRAME_HOP_SEC
                    phi = (ts - b_prev) / dt
                    valid = (phi >= 0.0) & (phi <= 1.0)
                    idxs = np.arange(f_prev, f_cur + 1)[valid]
                    ang = (2.0 * math.pi) * phi[valid]
                    phase_sc[idxs, 0] = np.sin(ang).astype(np.float32)
                    phase_sc[idxs, 1] = np.cos(ang).astype(np.float32)
                    phase_mask[idxs] = 1.0
                    subbeat_mask[idxs] = 1.0

                # Sub-beat pulse targets: 1/3 and 2/3 for compound metres, 1/2 for simple metres
                sub_fracs = (1.0 / 3.0, 2.0 / 3.0) if _is_compound_at(b_prev) else (0.5,)
                for sf in sub_fracs:
                    f_sub = int(round((b_prev + sf * dt) * FRAME_RATE_HZ))
                    if 0 <= f_sub < num_frames:
                        subbeat[f_sub] = 1.0

    # Mask frames outside [first_beat - 0.5s, last_beat + 0.5s] softly for metre/phase
    first_tok = max(0, int(math.floor(float(beats_arr[0]) * FRAME_RATE_HZ / M1_STRIDE)))
    last_tok = min(t_tok, int(math.ceil(float(beats_arr[-1]) * FRAME_RATE_HZ / M1_STRIDE)) + 1)

    # 2. Metre & TS-change boundary targets at 25 Hz (40 ms/token)
    if sorted_ts:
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
        for t_lo, t_hi in br_intervals:
            metre_mask[(tok_times >= t_lo) & (tok_times <= t_hi)] = 0.0

    out = {
        "event": event,
        "event_mask": event_mask,
        "subbeat": subbeat,
        "subbeat_mask": subbeat_mask,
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
    """Slice a fixed-shape `[window_frames, 272]` window + `valid_mask[window_frames]` + aligned targets.

    `start_frame` is snapped to a multiple of `M1_STRIDE` (2) so 50 Hz frames and 25 Hz tokens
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
        "subbeat": np.zeros((window_frames,), dtype=np.float32),
        "subbeat_mask": np.zeros((window_frames,), dtype=np.float32),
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
        frame_keys = (
            "event",
            "event_mask",
            "subbeat",
            "subbeat_mask",
            "subframe",
            "subframe_mask",
            "ibi_pos",
            "ibi_bin",
            "ibi_mask",
            "phase_sc",
            "phase_mask",
        )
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


def extract_global_context_frames(
    x_full: np.ndarray,
    *,
    stride: int = M1_GLOBAL_STRIDE,
) -> np.ndarray:
    """Pool full-piece 50 Hz Model 1 frames `[T, 272]` into coarse `0.64 s` (`1.56 Hz`) tokens `[T_g, 64]`.

    Uses BOTH max-pooling (for 1-frame impulse events: note onsets, bass arrivals, pedal edges,
    agogic peaks, chroma/register novelty) and mean-pooling (for sustained harmony, density,
    and smooth periodicity ratios) so sharp events are NOT diluted by `1/32`!

    Channels (`64` total):
      - `0..11` : 12-dim pitch-class onset energy (MAX over octaves & MAX over 32 frames)
      - `12..23`: 12-dim pitch-class active chroma (MAX over octaves, MEAN over valid frames)
      - `24..27`: 4-register onset densities (`x[:, 182:186]`, MEAN)
      - `28..31`: 4-register onset impulse peaks (`x[:, 182:186]`, MAX)
      - `32..37`: pedal val MEAN, pedal on MAX, pedal rel MAX, max vel MAX, pitch span MAX, bass root-chg MAX
      - `38..45`: chroma beat-nov MAX, chroma bar-nov MAX, reg-nov MAX, agogic pk MAX, max-dur MAX,
                  ioi-ratio MAX, bass prev-IOI MEAN, local onset rate MEAN
      - `46..51`: 6 sub-harmonic / metrical ratio periodicity summaries (`x[:, 257:263]`, MEAN)
      - `52..57`: 6 register-separated IOI & binary-vs-ternary salience (`x[:, 263:269]`, MEAN)
      - `58..60`: 3 tempo-adaptive chroma self-similarity lags (`x[:, 269:272]`, MEAN)
      - `61..63`: periodicity peak strength MEAN, peak lag bin norm MEAN, global B/T salience MEAN (`x[:, 204]`)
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

    v_mask = np.zeros((n_g * stride,), dtype=np.float32)
    v_mask[:n_f] = 1.0
    vm = v_mask.reshape(n_g, stride)  # [T_g, 32]
    vm_bool = vm > 0.5
    v_cnt = np.maximum(1.0, np.sum(vm, axis=1, keepdims=True))  # [T_g, 1]

    def _masked_mean_1d(arr: np.ndarray) -> np.ndarray:
        return np.sum(arr * vm, axis=1) / v_cnt[:, 0]

    def _masked_mean_2d(arr: np.ndarray) -> np.ndarray:
        return np.sum(arr * vm[:, :, None], axis=1) / v_cnt

    def _masked_max_1d(arr: np.ndarray) -> np.ndarray:
        return np.max(np.where(vm_bool, arr, -1e9), axis=1).astype(np.float32)

    def _masked_max_2d(arr: np.ndarray) -> np.ndarray:
        return np.max(np.where(vm_bool[:, :, None], arr, -1e9), axis=1).astype(np.float32)

    g = np.zeros((n_g, M1_GLOBAL_DIM), dtype=np.float32)
    on_88 = xb[:, :, :88]
    ac_88 = xb[:, :, 88:176]
    for pc, ks in enumerate(_PC_KEY_INDICES):
        g[:, pc] = _masked_max_1d(np.max(on_88[:, :, ks], axis=-1))
        g[:, 12 + pc] = _masked_mean_1d(np.max(ac_88[:, :, ks], axis=-1))

    g[:, 24:28] = _masked_mean_2d(xb[:, :, 182:186])
    g[:, 28:32] = _masked_max_2d(xb[:, :, 182:186])

    g[:, 32] = _masked_mean_1d(xb[:, :, 177])
    g[:, 33] = _masked_max_1d(xb[:, :, 180])
    g[:, 34] = _masked_max_1d(xb[:, :, 181])
    g[:, 35] = _masked_max_1d(xb[:, :, 189])
    g[:, 36] = _masked_max_1d(xb[:, :, 188])

    if d_in >= 208:
        g[:, 37] = _masked_max_1d(xb[:, :, 198])
        g[:, 38] = _masked_max_1d(xb[:, :, 199])
        g[:, 39] = _masked_max_1d(xb[:, :, 200])
        g[:, 40] = _masked_max_1d(xb[:, :, 201])
        g[:, 41] = _masked_max_1d(xb[:, :, 205])
        g[:, 42] = _masked_max_1d(xb[:, :, 195])
        g[:, 43] = _masked_max_1d(xb[:, :, 194])
        g[:, 44] = _masked_mean_1d(xb[:, :, 196])
        g[:, 45] = _masked_mean_1d(xb[:, :, 203])
        g[:, 63] = _masked_mean_1d(xb[:, :, 204])

    if d_in >= 263:
        g[:, 46:52] = _masked_mean_2d(xb[:, :, 257:263])
        pos_c = np.maximum(0.0, xb[:, :, 208 : 208 + NUM_IBI_BINS])
        pk_val = np.max(pos_c, axis=-1)
        pk_bin = np.argmax(pos_c, axis=-1).astype(np.float32) / float(NUM_IBI_BINS - 1)
        g[:, 61] = _masked_mean_1d(pk_val)
        g[:, 62] = _masked_mean_1d(pk_bin)

    if d_in >= 269:
        g[:, 52:58] = _masked_mean_2d(xb[:, :, 263:269])

    if d_in >= 272:
        g[:, 58:61] = _masked_mean_2d(xb[:, :, 269:272])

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
            sub_order = np.argsort(pitches[i:j], kind="stable")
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
    if np.any(f == 0.0):
        f[f == 0.0] = 0.0

    return feats, mask

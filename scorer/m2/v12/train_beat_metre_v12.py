"""Clean L2-SP anchored FP32 BeatMetre v1.2 trainer + WiSE-FT ensemble merger.

Preserves the exact 3-member `BeatMetreEnsembleV9b` contract (`bm_v9b_conv`, `bm_v7c_conv`,
`bm_v7_rich`, 138-dim rich features, 10 groupings, 18 written TS, 3 octaves, strict float32)
and restores the 32-beat chunk circular phase cross-entropy auxiliary loss (`--phase-struct-weight`).

Defaults:
- `--pos-weight 1.0` (unbiased downbeat BCE; eliminates over-prediction bias)
- `--phase-struct-weight 0.8` (32-beat chunk circular phase CE modulo beats-per-bar)
- `--drop-jtd-shared-tunes` defaults to `True` (pianist/tune-disjoint JTD hygiene)
- `--split-policy` required unless `--allow-no-split-policy` is explicitly passed.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..vocab import (
    BM_FEATURE_DIM_RICH_138,
    BM_MAX_BEATS,
    NUM_PULSE_GROUPINGS,
    NUM_WRITTEN_TS,
    PULSE_GROUPING_BEATS_PER_BAR,
)

MEMBER_NAMES: Tuple[str, ...] = ("bm_v9b_conv", "bm_v7c_conv", "bm_v7_rich")
_BPB_TABLE_NP = np.asarray(PULSE_GROUPING_BEATS_PER_BAR, dtype=np.int32)
_MAX_BPB = int(np.max(_BPB_TABLE_NP))


# ---------------------------------------------------------------------------
# Parameter Path & Loss Helpers (lazy JAX imports keep module fork-safe)
# ---------------------------------------------------------------------------
def _param_path_parts(path: Sequence[Any]) -> Tuple[str, ...]:
    out: List[str] = []
    for elem in path:
        if hasattr(elem, "name") and elem.name is not None:
            out.append(str(elem.name))
        elif hasattr(elem, "key") and elem.key is not None:
            out.append(str(elem.key))
        elif hasattr(elem, "idx") and elem.idx is not None:
            out.append(str(elem.idx))
        else:
            out.append(str(elem))
    return tuple(out)


def _is_head_param(parts: Sequence[str]) -> bool:
    return bool(parts) and parts[0].endswith("_head")


def compute_chunk_phase_struct_loss(
    db_logits: Any,
    db_tgt: Any,
    grouping: Any,
    m_mask: Any,
    *,
    chunk_len: int = 32,
) -> Any:
    """32-beat chunk circular downbeat phase CE modulo `beats_per_bar`.

    Splits `[B, T]` into non-overlapping `chunk_len`-beat chunks. On each chunk with
    uniform valid pulse grouping (`bpb >= 2`) and at least one true downbeat, pools
    `db_logits` by beat position `pos % bpb` across valid beats and applies `bpb`-way
    softmax cross-entropy toward the true circular downbeat phase.
    """
    import jax
    import jax.numpy as jnp
    import optax

    b, t = db_logits.shape
    c_len = max(2, int(chunk_len))
    n_chunks = int(t) // c_len
    if n_chunks == 0:
        return jnp.float32(0.0)
    t_use = n_chunks * c_len

    lg_c = db_logits[:, :t_use].astype(jnp.float32).reshape((b * n_chunks, c_len))
    tg_c = db_tgt[:, :t_use].astype(jnp.float32).reshape((b * n_chunks, c_len))
    gr_c = jnp.clip(grouping[:, :t_use].astype(jnp.int32), 0, NUM_PULSE_GROUPINGS - 1).reshape(
        (b * n_chunks, c_len)
    )
    mk_c = (m_mask[:, :t_use].astype(jnp.float32) > 0.5).astype(jnp.float32).reshape((b * n_chunks, c_len))

    bpb_table = jnp.asarray(_BPB_TABLE_NP, dtype=jnp.int32)
    bpb_c = bpb_table[gr_c]  # [N, C]
    bpb_first = jnp.max(bpb_c * mk_c.astype(jnp.int32), axis=1)  # [N]
    bpb_min = jnp.min(jnp.where(mk_c > 0.5, bpb_c, jnp.int32(99)), axis=1)  # [N]
    uniform_bpb = (bpb_first == bpb_min) & (bpb_first >= 2)
    bpb_safe = jnp.where(uniform_bpb, bpb_first, jnp.int32(2))

    has_db = jnp.sum(tg_c * mk_c, axis=1) > 0.5
    n_valid = jnp.sum(mk_c, axis=1)
    chunk_ok = (uniform_bpb & has_db & (n_valid >= bpb_safe.astype(jnp.float32))).astype(jnp.float32)

    pos = jnp.arange(c_len, dtype=jnp.int32)[None, :]  # [1, C]
    phase_of_pos = pos % bpb_safe[:, None]  # [N, C]
    phases = jnp.arange(_MAX_BPB, dtype=jnp.int32)[None, :, None]  # [1, P, 1]
    in_r = (phase_of_pos[:, None, :] == phases).astype(jnp.float32) * mk_c[:, None, :]  # [N, P, C]

    cnt_r = jnp.sum(in_r, axis=-1)  # [N, P]
    sum_lg_r = jnp.sum(in_r * lg_c[:, None, :], axis=-1)
    mean_lg_r = sum_lg_r / jnp.maximum(jnp.float32(1.0), cnt_r)

    phase_valid = (jnp.arange(_MAX_BPB, dtype=jnp.int32)[None, :] < bpb_safe[:, None]) & (cnt_r > 0.5)
    masked_lg = jnp.where(phase_valid, mean_lg_r, jnp.float32(-1e9))

    db_hits_r = jnp.sum(in_r * tg_c[:, None, :], axis=-1)  # [N, P]
    r_true = jnp.argmax(jnp.where(phase_valid, db_hits_r, jnp.float32(-1.0)), axis=-1)

    ce = optax.softmax_cross_entropy_with_integer_labels(masked_lg, r_true)
    # Guard zero-valid chunks against inf/nan gradients via jnp.where before summing.
    ce_safe = jnp.where(chunk_ok > 0.5, ce, jnp.float32(0.0))
    return jnp.sum(ce_safe) / jnp.maximum(jnp.float32(1.0), jnp.sum(chunk_ok))


def compute_bm_v12_loss(
    model: Any,
    params_state: Any,
    anchor_params_state: Any,
    batch: Mapping[str, Any],
    *,
    deterministic: bool = False,
    rngs: Optional[Any] = None,
    pos_weight: float = 1.0,
    phase_struct_weight: float = 0.8,
    phase_chunk_len: int = 32,
    w_downbeat: float = 1.00,
    w_grouping: float = 0.80,
    w_written_ts: float = 0.55,
    w_octave: float = 0.80,
    l2sp_trunk: float = 2e-2,
    l2sp_head: float = 4e-3,
    anchor_head_biases: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Per-head masked FP32 loss with circular chunk phase CE and L2-SP anchoring."""
    import jax
    import jax.numpy as jnp
    import optax

    x = batch["x_beats"].astype(jnp.float32)
    v_mask = batch["valid_mask"].astype(jnp.float32)
    db_m = batch["downbeat_mask"].astype(jnp.float32) * v_mask
    grp_m = batch["grouping_mask"].astype(jnp.float32) * v_mask
    wts_m = batch["written_ts_mask"].astype(jnp.float32) * v_mask
    oct_m = batch["octave_mask"].astype(jnp.float32) * v_mask

    out = model(x, v_mask, deterministic=deterministic, rngs=rngs)

    # 1. Downbeat BCE (default pos_weight=1.0 for calibrated unbiased downbeats)
    db_lg = out["downbeat_logits"].astype(jnp.float32)
    db_tgt = batch["downbeat"].astype(jnp.float32)
    db_bce = optax.sigmoid_binary_cross_entropy(db_lg, db_tgt)
    db_w = jnp.where(db_tgt > 0.5, jnp.float32(pos_weight), jnp.float32(1.0)) * db_m
    loss_db = jnp.sum(db_bce * db_w) / jnp.maximum(jnp.float32(1.0), jnp.sum(db_w))

    # 2. 32-beat chunk circular phase CE (#30)
    loss_phase_struct = (
        compute_chunk_phase_struct_loss(
            db_lg,
            db_tgt,
            batch["grouping"],
            db_m * grp_m,
            chunk_len=int(phase_chunk_len),
        )
        if float(phase_struct_weight) > 0.0
        else jnp.float32(0.0)
    )

    # 3. Grouping 10-way CE (0.05 label smoothing)
    grp_lg = out["grouping_logits"].astype(jnp.float32)
    grp_oh = jax.nn.one_hot(batch["grouping"].astype(jnp.int32), NUM_PULSE_GROUPINGS)
    grp_sm = grp_oh * 0.95 + (0.05 / float(NUM_PULSE_GROUPINGS))
    grp_ce = optax.softmax_cross_entropy(grp_lg, grp_sm)
    loss_grp = jnp.sum(grp_ce * grp_m) / jnp.maximum(jnp.float32(1.0), jnp.sum(grp_m))

    # 4. Written TS 18-way CE (0.05 label smoothing)
    wts_lg = out["written_ts_logits"].astype(jnp.float32)
    wts_oh = jax.nn.one_hot(batch["written_ts"].astype(jnp.int32), NUM_WRITTEN_TS)
    wts_sm = wts_oh * 0.95 + (0.05 / float(NUM_WRITTEN_TS))
    wts_ce = optax.softmax_cross_entropy(wts_lg, wts_sm)
    loss_wts = jnp.sum(wts_ce * wts_m) / jnp.maximum(jnp.float32(1.0), jnp.sum(wts_m))

    # 5. Octave 3-way CE (0.04 label smoothing)
    oct_lg = out["octave_logits"].astype(jnp.float32)
    oct_oh = jax.nn.one_hot(batch["octave"].astype(jnp.int32), 3)
    oct_sm = oct_oh * 0.96 + (0.04 / 3.0)
    oct_ce = optax.softmax_cross_entropy(oct_lg, oct_sm)
    loss_oct = jnp.sum(oct_ce * oct_m) / jnp.maximum(jnp.float32(1.0), jnp.sum(oct_m))

    # 6. L2-SP anchor penalty on 2D+ weight kernels (+ optional 1D head biases)
    loss_l2sp = jnp.float32(0.0)
    if (l2sp_trunk > 0.0 or l2sp_head > 0.0) and anchor_params_state is not None:
        def _leaf_pen(path: Sequence[Any], p: Any, a: Any) -> Any:
            parts = _param_path_parts(path)
            is_head = _is_head_param(parts)
            if p.ndim < 2 and not (anchor_head_biases and is_head and p.ndim >= 1):
                return jnp.float32(0.0)
            lam = float(l2sp_head) if is_head else float(l2sp_trunk)
            if lam <= 0.0:
                return jnp.float32(0.0)
            diff = p.astype(jnp.float32) - a.astype(jnp.float32)
            return jnp.float32(0.5 * lam) * jnp.sum(diff * diff)

        pens = jax.tree_util.tree_map_with_path(_leaf_pen, params_state, anchor_params_state)
        for v in jax.tree_util.tree_leaves(pens):
            loss_l2sp = loss_l2sp + v

    task_loss = (
        float(w_downbeat) * loss_db
        + float(phase_struct_weight) * loss_phase_struct
        + float(w_grouping) * loss_grp
        + float(w_written_ts) * loss_wts
        + float(w_octave) * loss_oct
    )
    total = task_loss + loss_l2sp
    metrics = {
        "total": total,
        "task": task_loss,
        "db": loss_db,
        "phase_struct": loss_phase_struct,
        "grp": loss_grp,
        "wts": loss_wts,
        "oct": loss_oct,
        "l2sp": loss_l2sp,
    }
    return total, metrics


def save_single_member_ckpt(path: Path, model: Any, cfg: Any, extra: Mapping[str, Any]) -> None:
    import jax
    from flax import nnx

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    params_np = jax.tree.map(lambda a: np.asarray(a, dtype=np.float32), nnx.to_pure_dict(params))
    cfg_dict = dataclasses.asdict(cfg)
    cfg_dict["compute_dtype"] = "float32"
    payload = {"config": cfg_dict, "params": params_np, "extra": dict(extra)}
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(p)


def _is_jtd_example(ex: Mapping[str, Any]) -> bool:
    for key in ("source", "corpus_source", "dataset"):
        if "jtd" in str(ex.get(key) or "").lower():
            return True
    for key in ("entry_id", "work_id", "canonical_work_id"):
        if str(ex.get(key) or "").lower().startswith("jtd::"):
            return True
    return False


def _enforce_split_policy(
    raw_examples: Sequence[Any],
    split_policy_path: Optional[Path],
    *,
    allow_no_split_policy: bool,
) -> str:
    if split_policy_path is None:
        if not allow_no_split_policy:
            raise ValueError(
                "train_beat_metre_v12 requires --split-policy for fail-closed leakage protection "
                "(pass --allow-no-split-policy to explicitly opt out)."
            )
        return ""
    pp = Path(split_policy_path)
    if not pp.is_file():
        raise FileNotFoundError(f"Split policy file not found: {pp}")

    from ..split_policy import build_exclusion_filter

    excl = build_exclusion_filter(split_policy_path=pp, asap_train_mode=True)
    for idx, ex in enumerate(raw_examples):
        if not isinstance(ex, Mapping):
            raise ValueError(f"Training example at index {idx} must be a mapping carrying work_id or entry_id")
        wid = str(ex.get("work_id") or "").strip()
        cwid = str(ex.get("canonical_work_id") or "").strip()
        eid = str(ex.get("entry_id") or "").strip()
        if not (wid or cwid or eid):
            raise ValueError(
                f"Training example at index {idx} missing required 'work_id' or 'entry_id' under --split-policy"
            )
        ids_to_check = [v for v in (wid, cwid) if v] or [eid]
        for cand_id in ids_to_check:
            if excl.is_excluded(cand_id, asap_train_mode=True):
                raise ValueError(
                    f"Excluded work detected in training dataset at index {idx}: {cand_id!r}"
                )
        comp = str(ex.get("composer") or "").strip()
        title = str(ex.get("title") or "").strip()
        if (comp or title) and excl.is_excluded(comp, title, asap_train_mode=True):
            raise ValueError(
                f"Excluded work metadata detected in training dataset at index {idx}: {comp!r} :: {title!r}"
            )
    return excl.split_policy_sha256


def train_one_member(
    member_name: str,
    member_payload: Mapping[str, Any],
    batch_fn: Callable[[int, np.random.Generator], Dict[str, np.ndarray]],
    out_path: Path,
    *,
    num_steps: int,
    lr: float,
    l2sp_trunk: float,
    l2sp_head: float,
    anchor_head_biases: bool,
    pos_weight: float = 1.0,
    phase_struct_weight: float = 0.8,
    phase_chunk_len: int = 32,
    w_downbeat: float = 1.00,
    w_grouping: float = 0.80,
    w_written_ts: float = 0.55,
    w_octave: float = 0.80,
    ema_decay: float = 0.995,
    seed: int = 2028,
    log_every: int = 100,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """L2-SP anchored FP32 fine-tuning loop for one `BeatMetreEnsembleV9b` member."""
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    from ..beat_metre_nnx import _instantiate_bm_member

    jax.config.update("jax_default_matmul_precision", "highest")
    is_v8 = member_payload.get("arch") == "BeatMetreTransformerV8NNX"
    cfg_raw = dict(member_payload["config"])
    cfg_raw["compute_dtype"] = "float32"

    model = _instantiate_bm_member(cfg_raw, member_payload["params"], force_v8=is_v8)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    anchor_state = jax.tree.map(lambda a: a.astype(jnp.float32).copy(), params_state)
    ema_state = jax.tree.map(lambda a: a.astype(jnp.float32).copy(), params_state)

    warmup = min(150, max(1, num_steps // 10))
    sched = optax.warmup_cosine_decay_schedule(
        init_value=max(1e-6, lr * 0.05),
        peak_value=float(lr),
        warmup_steps=warmup,
        decay_steps=max(warmup + 1, num_steps),
        end_value=float(lr) * 0.05,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=sched, weight_decay=0.0),
    )
    opt_state = tx.init(params_state)
    ema_d = jnp.float32(ema_decay)

    @jax.jit(donate_argnums=(0, 1, 2))
    def train_step(p_st, o_st, e_st, batch, step_key):
        def loss_fn(p):
            m = nnx.merge(graphdef, p, rest_state)
            return compute_bm_v12_loss(
                m,
                p,
                anchor_state,
                batch,
                deterministic=False,
                rngs=nnx.Rngs(step_key),
                pos_weight=pos_weight,
                phase_struct_weight=phase_struct_weight,
                phase_chunk_len=phase_chunk_len,
                w_downbeat=w_downbeat,
                w_grouping=w_grouping,
                w_written_ts=w_written_ts,
                w_octave=w_octave,
                l2sp_trunk=l2sp_trunk,
                l2sp_head=l2sp_head,
                anchor_head_biases=anchor_head_biases,
            )

        (_l, met), grads = jax.value_and_grad(loss_fn, has_aux=True)(p_st)
        upd, new_o = tx.update(grads, o_st, p_st)
        new_p = optax.apply_updates(p_st, upd)
        new_e = jax.tree.map(lambda e, p: ema_d * e + (jnp.float32(1.0) - ema_d) * p, e_st, new_p)
        return new_p, new_o, new_e, met

    base_key = jax.random.PRNGKey(int(seed))
    rng = np.random.default_rng(int(seed))
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for step in range(1, int(num_steps) + 1):
        batch_np = dict(batch_fn(step, rng))
        batch_np.pop("is_swung_aug", None)
        step_key = jax.random.fold_in(base_key, step)
        params_state, opt_state, ema_state, met = train_step(
            params_state, opt_state, ema_state, jax.device_put(batch_np), step_key
        )
        if step == 1 or step % int(log_every) == 0 or step == int(num_steps):
            rec = {"step": step, **{k: round(float(v), 5) for k, v in met.items()}}
            history.append(rec)
            dt = time.perf_counter() - t0
            print(
                f"[{member_name}] step {step:4d}/{num_steps} ({dt:5.1f}s) | "
                f"tot={rec['total']:.4f} db={rec['db']:.4f} phs={rec['phase_struct']:.4f} "
                f"grp={rec['grp']:.4f} wts={rec['wts']:.4f} oct={rec['oct']:.4f} "
                f"l2sp={rec['l2sp']:.5f}",
                flush=True,
            )

    ema_model = nnx.merge(graphdef, ema_state, rest_state)
    extra = {
        **dict(member_payload.get("extra", {}) or {}),
        **dict(extra_meta or {}),
        "v12_trained_steps": int(num_steps),
        "v12_seed": int(seed),
        "v12_lr": float(lr),
        "v12_pos_weight": float(pos_weight),
        "v12_phase_struct_weight": float(phase_struct_weight),
        "v12_phase_chunk_len": int(phase_chunk_len),
        "v12_l2sp_trunk": float(l2sp_trunk),
        "v12_l2sp_head": float(l2sp_head),
        "v12_anchor_head_biases": bool(anchor_head_biases),
        "v12_w_downbeat": float(w_downbeat),
        "v12_ema_decay": float(ema_decay),
    }
    save_single_member_ckpt(out_path, ema_model, ema_model.config, extra)
    return {"member": member_name, "out_path": str(out_path), "history": history}


# ---------------------------------------------------------------------------
# WiSE-FT Zero-Training Linear Weight Interpolation
# ---------------------------------------------------------------------------
def _blend_tree(a: Any, b: Any, alpha: float) -> Any:
    if isinstance(a, dict):
        if not (isinstance(b, dict) and set(a.keys()) == set(b.keys())):
            raise ValueError("WiSE-FT dict key mismatch")
        return {k: _blend_tree(a[k], b[k], alpha) for k in a}
    if isinstance(a, (list, tuple)):
        if not (type(a) is type(b) and len(a) == len(b)):
            raise ValueError("WiSE-FT sequence mismatch")
        blended = [_blend_tree(x, y, alpha) for x, y in zip(a, b)]
        return tuple(blended) if isinstance(a, tuple) else blended
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"WiSE-FT shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    out = ((1.0 - float(alpha)) * arr_a + float(alpha) * arr_b).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite value in WiSE-FT blend")
    return out


def make_wiseft_ensemble(base_ckpt: Path, ft_ckpt: Path, alpha: float, out_ckpt: Path) -> Path:
    """Linearly interpolate weights `(1 - alpha) * base + alpha * ft` for `BeatMetreEnsembleV9b`."""
    base = pickle.loads(Path(base_ckpt).read_bytes())
    ft = pickle.loads(Path(ft_ckpt).read_bytes())
    if base.get("arch") != "BeatMetreEnsembleV9b" or ft.get("arch") != "BeatMetreEnsembleV9b":
        raise ValueError("WiSE-FT expects BeatMetreEnsembleV9b checkpoints")
    if len(base["members"]) != len(ft["members"]) or base["config"] != ft["config"]:
        raise ValueError("WiSE-FT ensemble config or member count mismatch")

    blended_members = []
    for mb, mf in zip(base["members"], ft["members"]):
        if mb["name"] != mf["name"] or mb["arch"] != mf["arch"] or mb["config"] != mf["config"]:
            raise ValueError(f"WiSE-FT member mismatch for {mb.get('name')!r}")
        blended_members.append({
            "name": mb["name"],
            "arch": mb["arch"],
            "config": dict(mb["config"]),
            "params": _blend_tree(mb["params"], mf["params"], float(alpha)),
            "extra": {
                "wiseft_alpha": float(alpha),
                "base_extra": dict(mb.get("extra", {}) or {}),
                "ft_extra": dict(mf.get("extra", {}) or {}),
            },
        })

    payload = {
        "arch": "BeatMetreEnsembleV9b",
        "config": dict(base["config"]),
        "members": blended_members,
        "extra": {
            "source": f"ENS_v12_wiseft_a{int(round(float(alpha) * 100)):03d}",
            "member_names": list(base["config"]["member_names"]),
            "wiseft_alpha": float(alpha),
            "base_ckpt": str(Path(base_ckpt).resolve()),
            "ft_ckpt": str(Path(ft_ckpt).resolve()),
        },
    }
    out_p = Path(out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(out_p)
    return out_p


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="BeatMetre v1.2 clean L2-SP trainer + WiSE-FT merger")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Fine-tune BeatMetreEnsembleV9b members from a prepared batch dataset pickle")
    tr.add_argument("--init-ckpt", type=Path, required=True)
    tr.add_argument("--dataset-pkl", type=Path, required=True, help="Pickle containing list of prebuilt BeatMetre training examples")
    tr.add_argument("--output-dir", type=Path, required=True)
    tr.add_argument("--member", choices=("all",) + MEMBER_NAMES, default="all")
    tr.add_argument("--steps", type=int, default=1500)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=1.5e-4)
    tr.add_argument("--pos-weight", type=float, default=1.0)
    tr.add_argument("--phase-struct-weight", type=float, default=0.8)
    tr.add_argument("--phase-chunk-len", type=int, default=32)
    tr.add_argument("--l2sp-trunk", type=float, default=2e-2)
    tr.add_argument("--l2sp-head", type=float, default=4e-3)
    tr.add_argument("--anchor-head-biases", action="store_true")
    tr.add_argument("--w-downbeat", type=float, default=1.00)
    tr.add_argument("--w-grouping", type=float, default=0.80)
    tr.add_argument("--w-written-ts", type=float, default=0.55)
    tr.add_argument("--w-octave", type=float, default=0.80)
    tr.add_argument("--ema-decay", type=float, default=0.995)
    tr.add_argument("--seed", type=int, default=2028)
    tr.add_argument(
        "--drop-jtd-shared-tunes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop JTD recordings flagged as sharing a standard title with the held-out pianist-disjoint split (default: True).",
    )
    tr.add_argument("--split-policy", type=Path, default=None, help="Fail-closed split_policy.json path (required unless --allow-no-split-policy).")
    tr.add_argument("--allow-no-split-policy", action="store_true")
    tr.add_argument("--allow-cpu", action="store_true")

    wf = sub.add_parser("wiseft", help="Linearly blend two BeatMetreEnsembleV9b checkpoints")
    wf.add_argument("--base", type=Path, required=True)
    wf.add_argument("--ft", type=Path, required=True)
    wf.add_argument("--alpha", type=float, required=True)
    wf.add_argument("--out", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "wiseft":
        out_p = make_wiseft_ensemble(args.base, args.ft, float(args.alpha), args.out)
        print(f"Saved WiSE-FT alpha={float(args.alpha):.2f} -> {out_p}", flush=True)
        return

    if args.split_policy is None and not args.allow_no_split_policy:
        raise ValueError(
            "train_beat_metre_v12 requires --split-policy for fail-closed leakage protection "
            "(pass --allow-no-split-policy to explicitly opt out)."
        )

    ds_bytes = Path(args.dataset_pkl).read_bytes()
    dataset_sha256 = hashlib.sha256(ds_bytes).hexdigest()
    ds_blob = pickle.loads(ds_bytes)
    raw_examples = ds_blob["examples"] if isinstance(ds_blob, Mapping) and "examples" in ds_blob else ds_blob
    split_policy_sha256 = _enforce_split_policy(
        raw_examples,
        args.split_policy,
        allow_no_split_policy=bool(args.allow_no_split_policy),
    )

    if args.drop_jtd_shared_tunes:
        examples = []
        for idx, ex in enumerate(raw_examples):
            if isinstance(ex, Mapping) and _is_jtd_example(ex):
                if "is_jtd_shared_tune" not in ex or not isinstance(ex["is_jtd_shared_tune"], (bool, np.bool_)):
                    raise ValueError(
                        f"JTD example at index {idx} ({ex.get('entry_id') or ex.get('work_id')!r}) "
                        "missing boolean 'is_jtd_shared_tune' key while --drop-jtd-shared-tunes is enabled"
                    )
            if isinstance(ex, Mapping) and bool(ex.get("is_jtd_shared_tune", False)):
                continue
            examples.append(ex)
    else:
        examples = list(raw_examples)
    if not examples:
        raise ValueError("No training examples remain after filtering")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    common_extra_meta = {
        "split_policy_sha256": split_policy_sha256,
        "dataset_sha256": dataset_sha256,
    }

    def _sample_batch(_step: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        idxs = rng.integers(0, len(examples), size=int(args.batch_size))
        keys = (
            "x_beats", "valid_mask", "downbeat", "downbeat_mask",
            "grouping", "grouping_mask", "written_ts", "written_ts_mask",
            "octave", "octave_mask",
        )
        return {k: np.stack([np.asarray(examples[int(i)][k]) for i in idxs], axis=0) for k in keys}

    init_blob = pickle.loads(Path(args.init_ckpt).read_bytes())
    if init_blob.get("arch") != "BeatMetreEnsembleV9b":
        raise ValueError(f"Expected BeatMetreEnsembleV9b checkpoint, got {init_blob.get('arch')!r}")
    src_members = {str(m["name"]): m for m in init_blob["members"]}
    target_names = MEMBER_NAMES if args.member == "all" else (str(args.member),)

    import jax
    if not args.allow_cpu and not any(d.platform == "gpu" for d in jax.devices()):
        raise RuntimeError("Expected GPU device (pass --allow-cpu to override)")

    trained_paths: List[Tuple[str, Path]] = []
    reports: List[Dict[str, Any]] = []
    for idx_m, mname in enumerate(target_names):
        m_out = out_dir / f"{mname}_v12.pkl"
        rep = train_one_member(
            mname,
            src_members[mname],
            _sample_batch,
            m_out,
            num_steps=int(args.steps),
            lr=float(args.lr),
            l2sp_trunk=float(args.l2sp_trunk),
            l2sp_head=float(args.l2sp_head),
            anchor_head_biases=bool(args.anchor_head_biases),
            pos_weight=float(args.pos_weight),
            phase_struct_weight=float(args.phase_struct_weight),
            phase_chunk_len=int(args.phase_chunk_len),
            w_downbeat=float(args.w_downbeat),
            w_grouping=float(args.w_grouping),
            w_written_ts=float(args.w_written_ts),
            w_octave=float(args.w_octave),
            ema_decay=float(args.ema_decay),
            seed=int(args.seed) + 1009 * idx_m,
            extra_meta=common_extra_meta,
        )
        reports.append({**rep, **common_extra_meta})
        trained_paths.append((mname, m_out))

    (out_dir / "train_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    if len(trained_paths) == len(MEMBER_NAMES):
        from ..beat_metre_nnx import save_beat_metre_ensemble_checkpoint

        ens_out = out_dir / "beat_metre_transformer.pkl"
        save_beat_metre_ensemble_checkpoint(
            ens_out,
            trained_paths,
            extra={
                "source": "ENS_v12_l2sp",
                "init_ckpt": str(Path(args.init_ckpt).resolve()),
                "split_policy_sha256": split_policy_sha256,
                "dataset_sha256": dataset_sha256,
                "steps_per_member": int(args.steps),
                "lr": float(args.lr),
                "pos_weight": float(args.pos_weight),
                "phase_struct_weight": float(args.phase_struct_weight),
                "phase_chunk_len": int(args.phase_chunk_len),
                "drop_jtd_shared_tunes": bool(args.drop_jtd_shared_tunes),
                "l2sp_trunk": float(args.l2sp_trunk),
                "l2sp_head": float(args.l2sp_head),
                "anchor_head_biases": bool(args.anchor_head_biases),
                "w_downbeat": float(args.w_downbeat),
                "ema_decay": float(args.ema_decay),
                "feature_dim": BM_FEATURE_DIM_RICH_138,
                "max_beats": BM_MAX_BEATS,
            },
        )
        print(f"Saved fused BeatMetreEnsembleV9b checkpoint: {ens_out}", flush=True)


if __name__ == "__main__":
    main()

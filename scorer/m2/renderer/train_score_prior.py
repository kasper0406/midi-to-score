"""Train the Symbolic Sheet-Music Prior LM (`ScorePriorNNX`) on `pdmx_clean` (BF16 + Muon + EMA).

Strictly excludes any protected held-out / dev works (verified via `pdmx_shards_manifest.json`
and optional `asap_splits_manifest.json`) and evaluates unseen-work validation NLL on a
deterministic 5% work-disjoint validation split of `pdmx_clean`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from ..model1_nnx import build_muon_optimizer, count_parameters
from ..pdmx_filter import resolve_pdmx_shards
from ..synth import ScoreBar, ScoreNote
from .score_prior_nnx import (
    SCORE_PRIOR_WINDOW_NOTES,
    ScorePriorConfig,
    ScorePriorNNX,
    compute_score_prior_loss,
    extract_score_tokens_from_bars_notes,
    save_score_prior_checkpoint,
    slice_score_prior_window,
)


def load_pdmx_for_score_prior(
    pdmx_clean_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    val_fraction: float = 0.05,
    max_scores: Optional[int] = None,
    seed: int = 20261209,
) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]]]:
    """Load work-disjoint `(train_tokens, val_tokens)` from manifest-verified `pdmx_clean` shards."""
    pdmx_clean_dir = Path(pdmx_clean_dir)
    shard_paths = resolve_pdmx_shards(pdmx_clean_dir, manifest_path=manifest_path)

    protected_works: set = set()
    if manifest_path is not None:
        mp = Path(manifest_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Split manifest not found (fail-closed anti-leakage check): {mp}")
        m = json.loads(mp.read_text(encoding="utf-8"))
        for row in m.get("rows", []):
            if row.get("split") in ("heldout_eval", "excluded_overlap", "internal_dev"):
                wid = str(row.get("canonical_work_id", "")).strip().lower()
                if wid:
                    protected_works.add(wid)

    train_pool: List[Dict[str, np.ndarray]] = []
    val_pool: List[Dict[str, np.ndarray]] = []
    n_loaded = 0

    for sp in shard_paths:
        with gzip.open(sp, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                wid = str(rec.get("canonical_work_id", rec.get("score_id", ""))).strip().lower()
                if wid and wid in protected_works:
                    continue
                bars = [ScoreBar(float(b[0]), float(b[1]), int(b[2]), int(b[3])) for b in rec["bars"]]
                notes = [ScoreNote(float(n[0]), float(n[1]), int(n[2]), int(n[3]), int(n[4])) for n in rec["notes"]]
                if len(notes) < 16:
                    continue
                toks = extract_score_tokens_from_bars_notes(bars, notes)
                if len(toks["ts_id"]) < 16:
                    continue

                # Deterministic work-disjoint train/val split
                h = int(hashlib.sha1(f"{seed}|{wid}".encode("utf-8")).hexdigest()[:8], 16)
                is_val = (h / float(0xFFFFFFFF)) < val_fraction
                if is_val:
                    val_pool.append(toks)
                else:
                    train_pool.append(toks)
                n_loaded += 1
                if max_scores is not None and n_loaded >= max_scores:
                    return train_pool, val_pool

    return train_pool, val_pool


def sample_score_prior_batch(
    pool: Sequence[Dict[str, np.ndarray]],
    batch_size: int,
    window_notes: int,
    rng: np.random.Generator,
    *,
    augment_transpose: bool = True,
) -> Dict[str, np.ndarray]:
    """Sample a `[B, W]` batch of quantized score windows with optional pitch transposition."""
    wins: List[Dict[str, np.ndarray]] = []
    n_pool = len(pool)
    for _ in range(batch_size):
        toks = pool[int(rng.integers(0, n_pool))]
        n = len(toks["ts_id"])
        if n > window_notes:
            start = int(rng.integers(0, n - window_notes + 1))
        else:
            start = 0
        win = slice_score_prior_window(toks, start, window_notes=window_notes)
        if augment_transpose and rng.random() < 0.70:
            valid = win["valid_mask"] > 0.5
            if np.any(valid):
                p_min = int(np.min(win["pitch_idx"][valid]))
                p_max = int(np.max(win["pitch_idx"][valid]))
                lo_shift = max(-6, -p_min)
                hi_shift = min(6, 87 - p_max)
                if hi_shift > lo_shift:
                    shift = int(rng.integers(lo_shift, hi_shift + 1))
                    if shift != 0:
                        win["pitch_idx"] = np.where(valid, win["pitch_idx"] + shift, 0).astype(np.int32)
        wins.append(win)

    return {
        k: np.stack([w[k] for w in wins], axis=0)
        for k in wins[0].keys()
    }


def make_score_prior_train_step(
    graphdef,
    rest_state,
    tx: optax.GradientTransformation,
    *,
    ema_decay: float = 0.999,
):
    """Build a JIT-compiled pure functional train step with Muon + EMA."""

    @jax.jit
    def train_step(params_state, opt_state, ema_state, batch, rng_key):
        def loss_fn(p_state):
            model = nnx.merge(graphdef, p_state, rest_state)
            outs = model(batch, deterministic=False, rngs=nnx.Rngs(dropout=rng_key))
            return compute_score_prior_loss(outs, batch)

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params_state)
        updates, new_opt_state = tx.update(grads, opt_state, params_state)
        new_params = optax.apply_updates(params_state, updates)
        new_ema = jax.tree.map(
            lambda e, p: ema_decay * e + (1.0 - ema_decay) * p,
            ema_state,
            new_params,
        )
        return new_params, new_opt_state, new_ema, metrics

    return train_step


def evaluate_score_prior_pool(
    model: ScorePriorNNX,
    val_pool: Sequence[Dict[str, np.ndarray]],
    *,
    batch_size: int = 32,
    max_windows: int = 256,
) -> Dict[str, float]:
    """Evaluate exact validation NLL on unseen-work score windows."""
    if not val_pool:
        return {"val_total": 0.0}
    w = int(model.config.window_notes)
    windows: List[Dict[str, np.ndarray]] = []
    for toks in val_pool:
        windows.append(slice_score_prior_window(toks, 0, window_notes=w))
        if len(windows) >= max_windows:
            break

    sums: Dict[str, float] = {}
    total_weight = 0.0
    for b0 in range(0, len(windows), batch_size):
        chunk = windows[b0 : b0 + batch_size]
        batch_jax = {
            k: jnp.asarray(np.stack([wd[k] for wd in chunk], axis=0))
            for k in chunk[0].keys()
        }
        outs = model(batch_jax, deterministic=True)
        _, metrics = compute_score_prior_loss(outs, batch_jax)
        wt = float(np.sum(np.stack([wd["valid_mask"] for wd in chunk], axis=0)))
        if wt <= 0.0:
            continue
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + float(v) * wt
        total_weight += wt

    if total_weight <= 0.0:
        return {"val_total": 0.0}
    return {f"val_{k}": v / total_weight for k, v in sums.items()}


def train_score_prior(
    *,
    pdmx_clean_dir: Path,
    manifest_path: Optional[Path],
    output_dir: Path,
    num_steps: int = 12000,
    warmup_steps: int = 600,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    eval_every: int = 1000,
    d_model: int = 256,
    num_heads: int = 8,
    num_layers: int = 5,
    ffn_mult: int = 4,
    window_notes: int = SCORE_PRIOR_WINDOW_NOTES,
    dropout_rate: float = 0.10,
    compute_dtype: str = "bfloat16",
    ema_decay: float = 0.999,
    max_scores: Optional[int] = None,
    seed: int = 42,
) -> Path:
    """Train `ScorePriorNNX` on `pdmx_clean` and save the best EMA checkpoint."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if compute_dtype == "bfloat16":
        jax.config.update("jax_default_matmul_precision", "bfloat16")

    train_pool, val_pool = load_pdmx_for_score_prior(
        pdmx_clean_dir,
        manifest_path=manifest_path,
        val_fraction=0.05,
        max_scores=max_scores,
        seed=seed,
    )
    if not train_pool:
        raise RuntimeError(f"No PDMX scores loaded from {pdmx_clean_dir}")
    if not val_pool:
        raise RuntimeError(
            f"Validation pool is empty (loaded {len(train_pool)} train scores); refusing to select checkpoints on training data."
        )
    print(
        f"Loaded PDMX score prior pools: train={len(train_pool)} scores, val={len(val_pool)} scores",
        flush=True,
    )

    train_cfg = ScorePriorConfig(
        window_notes=window_notes,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        ffn_mult=ffn_mult,
        dropout_rate=dropout_rate,
        compute_dtype=compute_dtype,
    )
    eval_cfg = ScorePriorConfig(
        window_notes=window_notes,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        ffn_mult=ffn_mult,
        dropout_rate=0.0,
        compute_dtype="float32",
    )

    model = ScorePriorNNX(train_cfg, rngs=nnx.Rngs(seed))
    n_params = count_parameters(model)
    print(f"ScorePriorNNX initialized: {n_params:,} params ({n_params / 1e6:.2f}M), dtype={compute_dtype}", flush=True)

    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    ema_state = jax.tree.map(lambda x: x.copy(), params_state)

    eval_tmpl = ScorePriorNNX(eval_cfg, rngs=nnx.Rngs(0))
    eval_gd, _, eval_rest = nnx.split(eval_tmpl, nnx.Param, ...)

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=lr * 0.05,
        peak_value=lr,
        warmup_steps=min(warmup_steps, max(1, num_steps // 10)),
        decay_steps=max(2, num_steps),
        end_value=lr * 0.02,
    )
    tx = build_muon_optimizer(schedule, weight_decay=weight_decay, grad_clip_norm=1.0)
    opt_state = tx.init(params_state)
    train_step = make_score_prior_train_step(graphdef, rest_state, tx, ema_decay=ema_decay)

    rng = np.random.default_rng(seed)
    base_key = jax.random.PRNGKey(seed)
    best_val = float("inf")
    best_path = output_dir / "score_prior_best.pkl"
    history: List[dict] = []
    t0 = time.perf_counter()

    for step in range(1, num_steps + 1):
        batch_np = sample_score_prior_batch(train_pool, batch_size, window_notes, rng, augment_transpose=True)
        batch_jax = jax.device_put(batch_np)
        step_key = jax.random.fold_in(base_key, step)
        params_state, opt_state, ema_state, metrics = train_step(
            params_state, opt_state, ema_state, batch_jax, step_key
        )

        if step == 1 or step % 200 == 0 or step == num_steps:
            dt = time.perf_counter() - t0
            m_py = {k: float(v) for k, v in metrics.items()}
            print(
                f"step {step:5d}/{num_steps} ({dt:6.1f}s, {dt / step * 1000.0:5.1f}ms/st) | "
                f"tot={m_py['total']:.4f} dq={m_py['delta_onset']:.3f} sub={m_py['onset_subdiv']:.3f} "
                f"dur={m_py['duration']:.3f} bib={m_py['beat_in_bar']:.3f} flg={m_py['flags']:.3f}",
                flush=True,
            )

        if step % eval_every == 0 or step == num_steps:
            ema_model = nnx.merge(eval_gd, ema_state, eval_rest)
            val_m = evaluate_score_prior_pool(ema_model, val_pool, batch_size=min(32, batch_size))
            val_tot = float(val_m.get("val_total", float("inf")))
            rec = {"step": step, **val_m}
            history.append(rec)
            print(f"  [VAL step {step}] val_total={val_tot:.4f}", flush=True)
            if val_tot < best_val:
                best_val = val_tot
                save_score_prior_checkpoint(
                    best_path,
                    ema_model,
                    eval_cfg,
                    {"step": step, "n_params": n_params, "val_metrics": val_m, "train_cfg": asdict(train_cfg)},
                )
            (output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    return best_path


def main() -> None:
    p = argparse.ArgumentParser(description="Train Symbolic Sheet-Music Prior LM (`ScorePriorNNX`) on `pdmx_clean`.")
    p.add_argument("--pdmx-dir", type=Path, default=Path("scorer/results/m2/pdmx_clean"))
    p.add_argument("--manifest", type=Path, default=Path("scorer/results/m2/asap_splits_manifest.json"))
    p.add_argument("--output-dir", type=Path, default=Path("scorer/results/m2/score_prior_v1_run"))
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--warmup-steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=5)
    p.add_argument("--ffn-mult", type=int, default=4)
    p.add_argument("--window-notes", type=int, default=SCORE_PRIOR_WINDOW_NOTES)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--compute-dtype", type=str, default="bfloat16", choices=("float32", "bfloat16"))
    p.add_argument("--max-scores", type=int, default=None)
    p.add_argument("--allow-unverified-manifest", action="store_true", help="Explicitly allow skipping split-manifest verification.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    manifest_arg: Optional[Path] = None if args.allow_unverified_manifest else args.manifest
    if manifest_arg is not None and not manifest_arg.is_file():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_arg}. Pass --manifest <path> or --allow-unverified-manifest."
        )

    train_score_prior(
        pdmx_clean_dir=args.pdmx_dir,
        manifest_path=manifest_arg,
        output_dir=args.output_dir,
        num_steps=args.steps,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_every=args.eval_every,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        ffn_mult=args.ffn_mult,
        window_notes=args.window_notes,
        dropout_rate=args.dropout,
        compute_dtype=args.compute_dtype,
        max_scores=args.max_scores,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

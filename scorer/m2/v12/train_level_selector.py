"""Pure NumPy compact MLP trainer, 5-fold group CV tuner, JSON & Rust-array exporter for v1.2 Level Selector.

Hard invariants:
- ZERO `jax`, `jaxlib`, `flax`, or `optax` imports (pure NumPy + stdlib; instant Rust parity).
- Zero hardcoded user or sealed-split paths.
- All hyperparameters (`l2`, `target_temp`) and abstention margin (`tau`) are tuned strictly via
  5-fold group CV on the provided training split.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import math
import pathlib
import pickle
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .selector_features import (
    build_candidate_feature_matrix,
    get_schema_feature_names,
)


# ---------------------------------------------------------------------------
# Cluster Bootstrap Helpers (self-contained, zero external scratch imports)
# ---------------------------------------------------------------------------
def cluster_means(
    rows: Sequence[Mapping[str, Any]],
    value_key: str,
    cluster_key: str,
) -> Dict[str, float]:
    buckets: Dict[str, List[float]] = collections.defaultdict(list)
    for r in rows:
        ck = str(r.get(cluster_key, ""))
        buckets[ck].append(float(r[value_key]))
    return {k: float(np.mean(vs)) for k, vs in sorted(buckets.items()) if vs}


def paired_cluster_bootstrap(
    sel_means: Mapping[str, float],
    prim_means: Mapping[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    keys = sorted(set(sel_means.keys()) & set(prim_means.keys()))
    if not keys:
        return {"delta_mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "n_clusters": 0}
    diffs = np.asarray([float(sel_means[k]) - float(prim_means[k]) for k in keys], dtype=np.float64)
    n_c = int(diffs.size)
    point = float(np.mean(diffs))
    if n_c == 1 or n_boot <= 0:
        return {"delta_mean": point, "ci95_lo": point, "ci95_hi": point, "n_clusters": n_c}
    rng = np.random.default_rng(int(seed))
    boot = np.empty((int(n_boot),), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n_c, size=n_c)
        boot[b] = float(np.mean(diffs[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "delta_mean": round(point, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "n_clusters": n_c,
    }


# ---------------------------------------------------------------------------
# Pure NumPy 2-Layer Compact MLP (`F -> H -> 1`)
# ---------------------------------------------------------------------------
def _act_forward(x: np.ndarray, act: str) -> np.ndarray:
    if act == "silu":
        xc = np.clip(x, -40.0, 40.0)
        return x / (1.0 + np.exp(-xc))
    if act == "tanh":
        return np.tanh(x)
    if act == "gelu":
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + np.tanh(np.clip(c * (x + 0.044715 * x * x * x), -40.0, 40.0)))
    raise ValueError(f"Unknown activation={act!r}")


def _act_backward(x: np.ndarray, grad_out: np.ndarray, act: str) -> np.ndarray:
    if act == "silu":
        xc = np.clip(x, -40.0, 40.0)
        sig = 1.0 / (1.0 + np.exp(-xc))
        return grad_out * (sig * (1.0 + x * (1.0 - sig)))
    if act == "tanh":
        t = np.tanh(x)
        return grad_out * (1.0 - t * t)
    if act == "gelu":
        c = math.sqrt(2.0 / math.pi)
        u = np.clip(c * (x + 0.044715 * x * x * x), -40.0, 40.0)
        th = np.tanh(u)
        du = c * (1.0 + 3.0 * 0.044715 * x * x)
        return grad_out * (0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * du)
    raise ValueError(f"Unknown activation={act!r}")


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    ex = np.exp(np.clip(x - m, -60.0, 60.0))
    return ex / max(1e-30, float(np.sum(ex)))


class CompactSelectorMLP:
    """Compact `F -> H -> 1` MLP with standardization, clipping, and listwise soft CE loss."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 32,
        *,
        activation: str = "silu",
        z_clip: float = 8.0,
        feature_names: Optional[Sequence[str]] = None,
        seed: int = 42,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.activation = str(activation)
        self.z_clip = float(z_clip)
        self.feature_names = (
            list(feature_names) if feature_names is not None else [f"f{i}" for i in range(self.in_dim)]
        )

        rng = np.random.default_rng(int(seed))
        self.mean = np.zeros((self.in_dim,), dtype=np.float64)
        self.std = np.ones((self.in_dim,), dtype=np.float64)
        s1 = math.sqrt(1.0 / max(1, self.in_dim))
        s2 = math.sqrt(1.0 / max(1, self.hidden_dim))
        self.W1 = rng.normal(0.0, s1, size=(self.in_dim, self.hidden_dim)).astype(np.float64)
        self.b1 = np.zeros((self.hidden_dim,), dtype=np.float64)
        self.W2 = rng.normal(0.0, s2, size=(self.hidden_dim,)).astype(np.float64)
        self.b2 = np.float64(0.0)

    def fit_normalizer(self, xs_list: Sequence[np.ndarray]) -> None:
        stacked = np.concatenate([np.asarray(x, dtype=np.float64) for x in xs_list if len(x) > 0], axis=0)
        self.mean = np.mean(stacked, axis=0)
        raw_std = np.std(stacked, axis=0)
        self.std = np.where(raw_std > 1e-6, raw_std, 1.0)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean[None, :]) / self.std[None, :]
        return np.clip(z, -self.z_clip, self.z_clip)

    def forward_normalized(self, z: np.ndarray) -> np.ndarray:
        pre = z @ self.W1 + self.b1[None, :]
        h = _act_forward(pre, self.activation)
        return h @ self.W2 + float(self.b2)

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.forward_normalized(self.normalize(x))

    def listwise_loss_and_grads(
        self,
        zs: Sequence[np.ndarray],
        targets: Sequence[np.ndarray],
        weights: Sequence[float],
        *,
        l2_reg: float = 1e-2,
    ) -> Tuple[float, Dict[str, Any]]:
        lengths = [int(z.shape[0]) for z in zs]
        z_all = np.concatenate(zs, axis=0)
        pre = z_all @ self.W1 + self.b1[None, :]
        h = _act_forward(pre, self.activation)
        scores = h @ self.W2 + float(self.b2)

        d_scores = np.empty_like(scores)
        ce_loss = 0.0
        off = 0
        for ln, tgt, wi in zip(lengths, targets, weights):
            s_i = scores[off : off + ln]
            p_i = _softmax_1d(s_i)
            log_p_i = np.log(np.clip(p_i, 1e-30, 1.0))
            ce_loss -= float(wi) * float(np.sum(tgt * log_p_i))
            d_scores[off : off + ln] = float(wi) * (p_i - tgt)
            off += ln

        g_W2 = h.T @ d_scores + float(l2_reg) * self.W2
        g_b2 = np.float64(np.sum(d_scores))
        g_h = d_scores[:, None] * self.W2[None, :]
        g_pre = _act_backward(pre, g_h, self.activation)
        g_W1 = z_all.T @ g_pre + float(l2_reg) * self.W1
        g_b1 = np.sum(g_pre, axis=0)

        reg_loss = 0.5 * float(l2_reg) * float(np.sum(self.W1 * self.W1) + np.sum(self.W2 * self.W2))
        return ce_loss + reg_loss, {"W1": g_W1, "b1": g_b1, "W2": g_W2, "b2": g_b2}

    def fit(
        self,
        xs_list: Sequence[np.ndarray],
        metrics_list: Sequence[np.ndarray],
        *,
        sample_weights: Optional[Sequence[float]] = None,
        l2_reg: float = 1e-2,
        target_temp: float = 5.0,
        lr: float = 0.02,
        epochs: int = 250,
    ) -> List[float]:
        n = len(xs_list)
        if n == 0:
            raise ValueError("Empty training set")
        self.fit_normalizer(xs_list)
        zs = [self.normalize(x) for x in xs_list]
        temp = max(0.1, float(target_temp))
        targets = [_softmax_1d(np.asarray(m, dtype=np.float64) / temp) for m in metrics_list]
        if sample_weights is None:
            ws = [1.0 / float(n)] * n
        else:
            w_arr = np.asarray(sample_weights, dtype=np.float64)
            ws = (w_arr / max(1e-12, float(np.sum(w_arr)))).tolist()

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_W1, v_W1 = np.zeros_like(self.W1), np.zeros_like(self.W1)
        m_b1, v_b1 = np.zeros_like(self.b1), np.zeros_like(self.b1)
        m_W2, v_W2 = np.zeros_like(self.W2), np.zeros_like(self.W2)
        m_b2, v_b2 = np.float64(0.0), np.float64(0.0)

        losses: List[float] = []
        for ep in range(1, int(epochs) + 1):
            loss, g = self.listwise_loss_and_grads(zs, targets, ws, l2_reg=l2_reg)
            losses.append(float(loss))
            lr_t = float(lr) * (
                0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(max(1, epochs))))
            )
            bc1 = 1.0 - (beta1 ** ep)
            bc2 = 1.0 - (beta2 ** ep)

            m_W1 = beta1 * m_W1 + (1.0 - beta1) * g["W1"]
            v_W1 = beta2 * v_W1 + (1.0 - beta2) * (g["W1"] * g["W1"])
            self.W1 -= lr_t * (m_W1 / bc1) / (np.sqrt(v_W1 / bc2) + eps)

            m_b1 = beta1 * m_b1 + (1.0 - beta1) * g["b1"]
            v_b1 = beta2 * v_b1 + (1.0 - beta2) * (g["b1"] * g["b1"])
            self.b1 -= lr_t * (m_b1 / bc1) / (np.sqrt(v_b1 / bc2) + eps)

            m_W2 = beta1 * m_W2 + (1.0 - beta1) * g["W2"]
            v_W2 = beta2 * v_W2 + (1.0 - beta2) * (g["W2"] * g["W2"])
            self.W2 -= lr_t * (m_W2 / bc1) / (np.sqrt(v_W2 / bc2) + eps)

            m_b2 = beta1 * m_b2 + (1.0 - beta1) * g["b2"]
            v_b2 = beta2 * v_b2 + (1.0 - beta2) * (g["b2"] * g["b2"])
            self.b2 -= lr_t * (m_b2 / bc1) / (np.sqrt(v_b2 / bc2) + eps)

        return losses

    def to_json_dict(
        self,
        *,
        tau: float = 0.0,
        ablation: str = "dp_sym_bm_m2",
        feature_mode: str = "raw_plus_delta",
        encoding: str = "f32_b64",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        def _enc_arr(a: np.ndarray) -> Any:
            arr32 = np.ascontiguousarray(a, dtype=np.float32)
            if encoding == "f32_b64":
                return base64.b64encode(arr32.tobytes()).decode("ascii")
            if encoding == "floats":
                return [float(f"{float(v):.7g}") for v in arr32.reshape(-1)]
            raise ValueError(f"Unknown encoding={encoding!r}; expected 'f32_b64' or 'floats'")

        return {
            "schema_version": 1,
            "arch": "compact_mlp_2layer",
            "ablation": str(ablation),
            "feature_mode": str(feature_mode),
            "feature_names": list(self.feature_names),
            "in_dim": int(self.in_dim),
            "hidden_dim": int(self.hidden_dim),
            "activation": self.activation,
            "z_clip": float(self.z_clip),
            "abstention_tau": float(tau),
            "encoding": str(encoding),
            "shapes": {
                "mean": [int(self.in_dim)],
                "std": [int(self.in_dim)],
                "W1": [int(self.in_dim), int(self.hidden_dim)],
                "b1": [int(self.hidden_dim)],
                "W2": [int(self.hidden_dim)],
                "b2": [1],
            },
            "weights": {
                "mean": _enc_arr(self.mean),
                "std": _enc_arr(self.std),
                "W1": _enc_arr(self.W1),
                "b1": _enc_arr(self.b1),
                "W2": _enc_arr(self.W2),
                "b2": _enc_arr(np.asarray([float(self.b2)], dtype=np.float32)),
            },
            "rust_spec": {
                "formula": "z = clamp((x - mean) / std, -z_clip, z_clip); h = act(z * W1 + b1); s = dot(h, W2) + b2",
                "layout": "row-major contiguous little-endian float32 (W1[i * H + j])",
                "decision_rule": "pick argmax_{c != primary} s[c] iff (s[alt] - s[primary]) >= abstention_tau else primary",
            },
            "metadata": dict(metadata or {}),
        }

    def to_rust_snippet(
        self,
        *,
        tau: float = 0.0,
        prefix: str = "SELECTOR",
    ) -> str:
        """Render compile-ready Rust `const` arrays matching `score-rhythm` selector layout."""
        def _fmt_vec(arr: np.ndarray, per_line: int = 8) -> str:
            vals = [f"{float(np.float32(v)):.7e}_f32" for v in arr.reshape(-1)]
            lines = [
                "    " + ", ".join(vals[i : i + per_line]) + ","
                for i in range(0, len(vals), per_line)
            ]
            return "\n".join(lines)

        return "\n".join([
            f"// Generated by scorer.m2.v12.train_level_selector (activation={self.activation})",
            f"pub const {prefix}_IN_DIM: usize = {self.in_dim};",
            f"pub const {prefix}_HIDDEN_DIM: usize = {self.hidden_dim};",
            f"pub const {prefix}_Z_CLIP: f32 = {float(np.float32(self.z_clip)):.7e}_f32;",
            f"pub const {prefix}_ABSTENTION_TAU: f32 = {float(np.float32(tau)):.7e}_f32;",
            f"pub const {prefix}_MEAN: [f32; {self.in_dim}] = [",
            _fmt_vec(self.mean),
            "];",
            f"pub const {prefix}_STD: [f32; {self.in_dim}] = [",
            _fmt_vec(self.std),
            "];",
            f"pub const {prefix}_W1: [f32; {self.in_dim * self.hidden_dim}] = [",
            _fmt_vec(self.W1),
            "];",
            f"pub const {prefix}_B1: [f32; {self.hidden_dim}] = [",
            _fmt_vec(self.b1),
            "];",
            f"pub const {prefix}_W2: [f32; {self.hidden_dim}] = [",
            _fmt_vec(self.W2),
            "];",
            f"pub const {prefix}_B2: f32 = {float(np.float32(self.b2)):.7e}_f32;",
            "",
        ])

    @classmethod
    def from_json_dict(cls, doc: Mapping[str, Any]) -> Tuple["CompactSelectorMLP", float]:
        encoding = str(doc["encoding"])
        shapes = doc["shapes"]
        w = doc["weights"]

        def _dec(key: str) -> np.ndarray:
            sh = tuple(int(s) for s in shapes[key])
            raw = w[key]
            if encoding == "f32_b64":
                arr = np.frombuffer(base64.b64decode(raw.encode("ascii")), dtype="<f4").copy()
            elif encoding == "floats":
                arr = np.asarray(raw, dtype=np.float32)
            else:
                raise ValueError(f"Unsupported encoding={encoding!r}")
            return arr.reshape(sh).astype(np.float64)

        m = cls(
            in_dim=int(doc["in_dim"]),
            hidden_dim=int(doc["hidden_dim"]),
            activation=str(doc["activation"]),
            z_clip=float(doc["z_clip"]),
            feature_names=doc.get("feature_names"),
        )
        m.mean = _dec("mean")
        m.std = _dec("std")
        m.W1 = _dec("W1")
        m.b1 = _dec("b1")
        m.W2 = _dec("W2")
        m.b2 = np.float64(float(_dec("b2")[0]))
        return m, float(doc.get("abstention_tau", 0.0))


def export_mlp_json(
    model: CompactSelectorMLP,
    out_path: pathlib.Path,
    *,
    tau: float,
    ablation: str,
    feature_mode: str,
    encoding: str = "floats",
    metadata: Optional[Mapping[str, Any]] = None,
) -> int:
    doc = model.to_json_dict(
        tau=tau,
        ablation=ablation,
        feature_mode=feature_mode,
        encoding=encoding,
        metadata=metadata,
    )
    txt = json.dumps(doc, separators=(",", ":"), ensure_ascii=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt, encoding="utf-8")
    return len(txt.encode("utf-8"))


def export_mlp_rust(
    model: CompactSelectorMLP,
    out_path: pathlib.Path,
    *,
    tau: float,
    prefix: str = "SELECTOR",
) -> int:
    txt = model.to_rust_snippet(tau=tau, prefix=prefix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt, encoding="utf-8")
    return len(txt.encode("utf-8"))


# ---------------------------------------------------------------------------
# Group CV Splitting & Abstention Selection (strictly on training set)
# ---------------------------------------------------------------------------
def _extract_raw_work_key(item: Mapping[str, Any]) -> str:
    cl = item.get("clusters") or {}
    for container in (cl, item):
        for key in ("work_clean", "canonical_work_id", "work_id"):
            val = container.get(key)
            if val is not None and str(val).strip():
                raw = str(val).strip()
                if raw == "::" or ("::" in raw and not raw.split("::", 1)[1].strip()):
                    raise ValueError(f"Degenerate canonical work key {raw!r} on item {item.get('id')!r}")
                return raw
    cvg = cl.get("cv_group")
    if cvg is not None and str(cvg).strip():
        raw = str(cvg).strip()
        if raw == "::" or ("::" in raw and not raw.split("::", 1)[1].strip()):
            raise ValueError(f"Degenerate canonical work key {raw!r} on item {item.get('id')!r}")
        return raw
    raise ValueError(
        "Item missing required dataset-independent canonical work key "
        "(expected work_clean, canonical_work_id, work_id, or cv_group)"
    )


def _item_work_equiv_keys(raw_key: str) -> frozenset[str]:
    from ..split_policy import canonical_work_equiv_keys

    eqs = canonical_work_equiv_keys(raw_key)
    if eqs:
        return eqs
    norm = raw_key.strip().lower()
    if not norm or norm == "::":
        raise ValueError(f"Empty/degenerate canonical work key: {raw_key!r}")
    return frozenset({norm})


def _resolve_dataset_independent_work_groups(items: Sequence[Mapping[str, Any]]) -> Tuple[List[str], set[str]]:
    """Collapse alias-equivalent work keys across all datasets via union-find."""
    per_item_eqs: List[frozenset[str]] = []
    all_keys: set[str] = set()
    parent: Dict[str, str] = {}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    for it in items:
        eqs = _item_work_equiv_keys(_extract_raw_work_key(it))
        per_item_eqs.append(eqs)
        sorted_eqs = sorted(eqs)
        for k in sorted_eqs:
            parent.setdefault(k, k)
            all_keys.add(k)
        first = sorted_eqs[0]
        for k in sorted_eqs[1:]:
            _union(first, k)

    canon_groups = [_find(sorted(eqs)[0]) for eqs in per_item_eqs]
    return canon_groups, all_keys


def assert_disjoint_work_keys(
    train_items: Sequence[Mapping[str, Any]],
    eval_items: Sequence[Mapping[str, Any]],
) -> None:
    """Fail closed if any canonical work key or alias overlaps between train and eval."""
    _tr_groups, tr_keys = _resolve_dataset_independent_work_groups(train_items)
    _ev_groups, ev_keys = _resolve_dataset_independent_work_groups(eval_items)
    overlap = sorted(tr_keys & ev_keys)
    if overlap:
        raise ValueError(
            f"Train/eval canonical work-key overlap detected ({len(overlap)} key(s)): {overlap[:5]}"
        )


def build_stratified_group_folds(
    items: Sequence[Mapping[str, Any]],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> List[int]:
    k_folds = int(n_folds)
    if k_folds < 2:
        raise ValueError(f"n_folds must be >= 2 for group CV, got {k_folds}")
    if not items:
        raise ValueError("Cannot build group CV folds for empty dataset")

    work_keys, _ = _resolve_dataset_independent_work_groups(items)
    group_idxs: Dict[str, List[int]] = collections.defaultdict(list)
    for i, wk in enumerate(work_keys):
        group_idxs[wk].append(i)

    n_groups = len(group_idxs)
    if n_groups < 2:
        raise ValueError(f"Group CV requires >= 2 distinct canonical work groups, got {n_groups}")
    if n_groups < k_folds:
        raise ValueError(f"Group CV requires n_groups ({n_groups}) >= n_folds ({k_folds})")

    # Stratify groups by their dominant dataset while keeping all items of each work key in one fold.
    by_ds_group: Dict[str, List[Tuple[str, List[int]]]] = collections.defaultdict(list)
    for wk, idxs in sorted(group_idxs.items()):
        ds_counts = collections.Counter(str(items[i]["dataset"]) for i in idxs)
        dom_ds = sorted(ds_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        by_ds_group[dom_ds].append((wk, idxs))

    rng = np.random.default_rng(int(seed))
    folds = [-1] * len(items)
    load = [0] * k_folds
    for ds in sorted(by_ds_group.keys()):
        g_list = list(by_ds_group[ds])
        order = np.arange(len(g_list))
        rng.shuffle(order)
        g_list = [g_list[int(o)] for o in order]
        for _gk, idxs in g_list:
            f_best = int(np.argmin(load))
            for idx in idxs:
                folds[idx] = f_best
            load[f_best] += len(idxs)
    if any(f < 0 for f in folds) or any(c == 0 for c in load):
        raise RuntimeError(f"Invalid fold assignment: loads={load}")
    return folds


def select_with_abstention(scores: np.ndarray, primary_idx: int, tau: float) -> int:
    s = np.asarray(scores, dtype=np.float64)
    p = int(primary_idx)
    if s.size <= 1:
        return p
    p_sc = float(s[p])
    best_alt = -1
    best_alt_sc = -1e30
    for i in range(int(s.size)):
        if i == p:
            continue
        if float(s[i]) > best_alt_sc:
            best_alt_sc = float(s[i])
            best_alt = i
    if best_alt >= 0 and (best_alt_sc - p_sc) >= float(tau):
        return best_alt
    return p


def _compute_work_balanced_weights(items: Sequence[Mapping[str, Any]]) -> np.ndarray:
    work_keys, _ = _resolve_dataset_independent_work_groups(items)
    groups: Dict[str, List[int]] = collections.defaultdict(list)
    for i, wk in enumerate(work_keys):
        groups[wk].append(i)
    n_g = float(max(1, len(groups)))
    w = np.zeros((len(items),), dtype=np.float64)
    for _gk, idxs in groups.items():
        wi = 1.0 / (n_g * float(len(idxs)))
        for idx in idxs:
            w[idx] = wi
    w /= max(1e-12, float(np.sum(w)))
    return w


def _eval_oof_tau(
    items: Sequence[Mapping[str, Any]],
    oof_scores: Sequence[np.ndarray],
    tau: float,
    *,
    metric_key: str = "CMLt_pct",
    objective: str = "group_macro",
) -> Dict[str, Any]:
    work_keys, _ = _resolve_dataset_independent_work_groups(items) if items else ([], set())
    by_ds_sel: Dict[str, List[float]] = collections.defaultdict(list)
    by_ds_prim: Dict[str, List[float]] = collections.defaultdict(list)
    by_ds_grp_sel: Dict[str, Dict[str, List[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    by_ds_grp_prim: Dict[str, Dict[str, List[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    n_flip = n_gain5 = n_loss5 = n_loss10 = 0
    for it, sc, wk in zip(items, oof_scores, work_keys):
        p_idx = int(it["primary_idx"])
        chosen = select_with_abstention(sc, p_idx, tau)
        c_val = float(it["candidates"][chosen][metric_key])
        p_val = float(it["candidates"][p_idx][metric_key])
        ds = str(it["dataset"])
        by_ds_sel[ds].append(c_val)
        by_ds_prim[ds].append(p_val)
        by_ds_grp_sel[ds][wk].append(c_val)
        by_ds_grp_prim[ds][wk].append(p_val)
        if chosen != p_idx:
            n_flip += 1
            d = c_val - p_val
            if d >= 5.0:
                n_gain5 += 1
            elif d <= -10.0:
                n_loss10 += 1
                n_loss5 += 1
            elif d <= -5.0:
                n_loss5 += 1
    if objective == "group_macro":
        per_ds_delta = {
            ds: float(
                np.mean([float(np.mean(vs)) for vs in by_ds_grp_sel[ds].values()])
                - np.mean([float(np.mean(vs)) for vs in by_ds_grp_prim[ds].values()])
            )
            for ds in sorted(by_ds_grp_sel.keys())
        }
        score = float(np.mean(list(per_ds_delta.values()))) if per_ds_delta else 0.0
    elif objective == "domain_macro":
        per_ds_delta = {
            ds: float(np.mean(by_ds_sel[ds]) - np.mean(by_ds_prim[ds]))
            for ds in sorted(by_ds_sel.keys())
        }
        score = float(np.mean(list(per_ds_delta.values()))) if per_ds_delta else 0.0
    else:
        per_ds_delta = {
            ds: float(np.mean(by_ds_sel[ds]) - np.mean(by_ds_prim[ds]))
            for ds in sorted(by_ds_sel.keys())
        }
        score = float(np.mean([
            float(it["candidates"][select_with_abstention(sc, int(it["primary_idx"]), tau)][metric_key])
            - float(it["candidates"][int(it["primary_idx"])][metric_key])
            for it, sc in zip(items, oof_scores)
        ]))
    return {
        "tau": float(tau),
        "score_delta_pp": round(score, 4),
        "per_ds_delta_pp": {k: round(v, 4) for k, v in per_ds_delta.items()},
        "flip_rate_pct": round(100.0 * float(n_flip) / float(max(1, len(items))), 2),
        "n_flip": n_flip,
        "n_gain_ge5": n_gain5,
        "n_loss_le5": n_loss5,
        "n_loss_le10": n_loss10,
    }


def tune_via_group_cv(
    train_items: Sequence[Mapping[str, Any]],
    *,
    ablation: str,
    feature_mode: str,
    hidden_dim: int,
    activation: str,
    metric_key: str = "CMLt_pct",
    n_folds: int = 5,
    l2_grid: Sequence[float] = (1e-4, 1e-3, 1e-2, 5e-2, 2e-1),
    temp_grid: Sequence[float] = (3.0, 5.0, 10.0),
    tau_grid: Sequence[float] = (0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
    epochs: int = 250,
    lr: float = 0.02,
    work_balanced: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run stratified group CV strictly on `train_items` to choose `(l2, temp, tau)`."""
    xs_all: List[np.ndarray] = []
    ms_all: List[np.ndarray] = []
    for it in train_items:
        x_i, _ = build_candidate_feature_matrix(
            it["base_feats"],
            int(it["primary_idx"]),
            ablation=ablation,
            feature_mode=feature_mode,
        )
        m_i = np.asarray([float(c[metric_key]) for c in it["candidates"]], dtype=np.float64)
        xs_all.append(x_i)
        ms_all.append(m_i)
    fnames = get_schema_feature_names(ablation, feature_mode)
    in_dim = len(fnames)
    folds = build_stratified_group_folds(train_items, n_folds=n_folds, seed=seed)
    ws_all = (
        _compute_work_balanced_weights(train_items)
        if work_balanced
        else np.full((len(train_items),), 1.0 / float(len(train_items)))
    )

    best_cfg: Optional[Dict[str, Any]] = None
    cv_table: List[Dict[str, Any]] = []
    for l2 in l2_grid:
        for temp in temp_grid:
            oof_scores: List[Optional[np.ndarray]] = [None] * len(train_items)
            for fi in range(int(n_folds)):
                tr_idx = [i for i, f in enumerate(folds) if f != fi]
                va_idx = [i for i, f in enumerate(folds) if f == fi]
                if not tr_idx or not va_idx:
                    raise RuntimeError(f"Empty fold split encountered at fold {fi}/{n_folds}")
                mlp = CompactSelectorMLP(
                    in_dim=in_dim,
                    hidden_dim=hidden_dim,
                    activation=activation,
                    feature_names=fnames,
                    seed=seed + fi,
                )
                mlp.fit(
                    [xs_all[i] for i in tr_idx],
                    [ms_all[i] for i in tr_idx],
                    sample_weights=[float(ws_all[i]) for i in tr_idx],
                    l2_reg=float(l2),
                    target_temp=float(temp),
                    lr=lr,
                    epochs=epochs,
                )
                for i in va_idx:
                    oof_scores[i] = mlp.score(xs_all[i])

            missing_oof = [i for i, sc in enumerate(oof_scores) if sc is None]
            if missing_oof:
                raise RuntimeError(
                    f"Incomplete OOF coverage for l2={l2}, temp={temp}: {len(missing_oof)} item(s) missing predictions"
                )
            oof_resolved: List[np.ndarray] = [sc for sc in oof_scores if sc is not None]
            tau_res = [_eval_oof_tau(train_items, oof_resolved, t, metric_key=metric_key) for t in tau_grid]
            best_t = max(tau_res, key=lambda d: (d["score_delta_pp"], d["tau"]))
            row = {
                "l2": float(l2),
                "target_temp": float(temp),
                "best_tau": float(best_t["tau"]),
                "oof_delta_pp": float(best_t["score_delta_pp"]),
                "oof_per_ds_delta_pp": best_t["per_ds_delta_pp"],
                "oof_flip_rate_pct": best_t["flip_rate_pct"],
                "oof_tau0_delta_pp": tau_res[0]["score_delta_pp"],
                "tau_sweep": tau_res,
            }
            cv_table.append(row)
            if best_cfg is None or (row["oof_delta_pp"], row["best_tau"]) > (
                best_cfg["oof_delta_pp"],
                best_cfg["best_tau"],
            ):
                best_cfg = row

    assert best_cfg is not None
    final_mlp = CompactSelectorMLP(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        activation=activation,
        feature_names=fnames,
        seed=seed,
    )
    losses = final_mlp.fit(
        xs_all,
        ms_all,
        sample_weights=ws_all.tolist(),
        l2_reg=float(best_cfg["l2"]),
        target_temp=float(best_cfg["target_temp"]),
        lr=lr,
        epochs=epochs,
    )
    return {
        "model": final_mlp,
        "best_l2": float(best_cfg["l2"]),
        "best_temp": float(best_cfg["target_temp"]),
        "best_tau": float(best_cfg["best_tau"]),
        "oof_best": best_cfg,
        "cv_table": cv_table,
        "final_train_loss_start": float(losses[0]),
        "final_train_loss_end": float(losses[-1]),
    }


def evaluate_selector_on_items(
    items: Sequence[Mapping[str, Any]],
    model: CompactSelectorMLP,
    *,
    tau: float,
    ablation: str,
    feature_mode: str,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    work_keys, _ = _resolve_dataset_independent_work_groups(items) if items else ([], set())
    by_ds: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for it, wk in zip(items, work_keys):
        x_i, _ = build_candidate_feature_matrix(
            it["base_feats"],
            int(it["primary_idx"]),
            ablation=ablation,
            feature_mode=feature_mode,
        )
        scores = model.score(x_i)
        p_idx = int(it["primary_idx"])
        chosen = select_with_abstention(scores, p_idx, tau)
        c_prim = it["candidates"][p_idx]
        c_sel = it["candidates"][chosen]
        c_or9 = max(it["candidates"], key=lambda c: float(c["CMLt_pct"]))
        by_ds[str(it["dataset"])].append({
            "canon_work_key": wk,
            "prim_CMLt": float(c_prim["CMLt_pct"]),
            "sel_CMLt": float(c_sel["CMLt_pct"]),
            "or9_CMLt": float(c_or9["CMLt_pct"]),
            "flipped": chosen != p_idx,
            "delta_CMLt": float(c_sel["CMLt_pct"]) - float(c_prim["CMLt_pct"]),
        })

    out: Dict[str, Any] = {}
    for ds, rows in sorted(by_ds.items()):
        out[ds] = {
            "n_items": len(rows),
            "prim_CMLt": round(float(np.mean([r["prim_CMLt"] for r in rows])), 3),
            "sel_CMLt": round(float(np.mean([r["sel_CMLt"] for r in rows])), 3),
            "or9_CMLt": round(float(np.mean([r["or9_CMLt"] for r in rows])), 3),
            "n_flipped": sum(1 for r in rows if r["flipped"]),
            "bootstrap_ci": paired_cluster_bootstrap(
                cluster_means(rows, "sel_CMLt", "canon_work_key"),
                cluster_means(rows, "prim_CMLt", "canon_work_key"),
                n_boot=n_boot,
                seed=seed,
            ),
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Train & export pure-NumPy v1.2 Level Selector")
    ap.add_argument("--table", type=pathlib.Path, required=True, help="Path to selector feature table pickle")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True, help="Directory for exported weights and reports")
    ap.add_argument("--feature-mode", choices=("raw_plus_delta", "delta_plus_ctx", "raw"), default="delta_plus_ctx")
    ap.add_argument("--hidden-dim", type=int, default=32)
    ap.add_argument("--activation", choices=("silu", "tanh", "gelu"), default="silu")
    ap.add_argument("--metric-key", choices=("CMLt_pct", "AccL_CMLt_pct"), default="CMLt_pct")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json-encoding", choices=("f32_b64", "floats"), default="f32_b64")
    ap.add_argument("--emit-rust", action="store_true", help="Also emit Rust const-array `.rs` weight snippet")
    ap.add_argument("--run-dp-sym", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    with pathlib.Path(args.table).open("rb") as fh:
        tbl = pickle.load(fh)
    train_items = tbl["train"]["items"]
    eval_items = tbl.get("eval", tbl.get("val", {})).get("items", [])
    if eval_items:
        assert_disjoint_work_keys(train_items, eval_items)

    ablations = ["dp_sym_bm", "dp_sym_bm_m2"]
    if args.run_dp_sym:
        ablations = ["dp_sym"] + ablations

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "schema_version": 1,
        "table_path": str(args.table),
        "feature_mode": args.feature_mode,
        "hidden_dim": int(args.hidden_dim),
        "activation": args.activation,
        "metric_key": args.metric_key,
        "n_folds": int(args.n_folds),
        "n_boot": int(args.n_boot),
        "seed": int(args.seed),
        "ablations": {},
    }

    for abl in ablations:
        if abl in ("dp_sym_bm", "dp_sym_bm_m2") and not any(it.get("has_bm") for it in train_items):
            continue
        if abl == "dp_sym_bm_m2" and not any(it.get("has_m2") for it in train_items):
            continue
        res = tune_via_group_cv(
            train_items,
            ablation=abl,
            feature_mode=args.feature_mode,
            hidden_dim=int(args.hidden_dim),
            activation=args.activation,
            metric_key=args.metric_key,
            n_folds=int(args.n_folds),
            epochs=int(args.epochs),
            lr=float(args.lr),
            seed=int(args.seed),
        )
        w_path = out_dir / f"selector_weights_{abl}.json"
        w_bytes = export_mlp_json(
            res["model"],
            w_path,
            tau=res["best_tau"],
            ablation=abl,
            feature_mode=args.feature_mode,
            encoding=args.json_encoding,
            metadata={
                "best_l2": res["best_l2"],
                "best_temp": res["best_temp"],
                "cv_oof_delta_pp": res["oof_best"]["oof_delta_pp"],
            },
        )
        rust_path: Optional[pathlib.Path] = None
        if args.emit_rust:
            rust_path = out_dir / f"selector_weights_{abl}.rs"
            export_mlp_rust(res["model"], rust_path, tau=res["best_tau"], prefix=f"SELECTOR_{abl.upper()}")
        ev_res = (
            evaluate_selector_on_items(
                eval_items,
                res["model"],
                tau=res["best_tau"],
                ablation=abl,
                feature_mode=args.feature_mode,
                n_boot=int(args.n_boot),
                seed=int(args.seed),
            )
            if eval_items
            else {}
        )
        report["ablations"][abl] = {
            "in_dim": int(res["model"].in_dim),
            "feature_names": list(res["model"].feature_names),
            "best_l2": res["best_l2"],
            "best_temp": res["best_temp"],
            "best_tau": res["best_tau"],
            "cv_oof_delta_pp": res["oof_best"]["oof_delta_pp"],
            "cv_oof_per_ds_delta_pp": res["oof_best"]["oof_per_ds_delta_pp"],
            "cv_oof_flip_rate_pct": res["oof_best"]["oof_flip_rate_pct"],
            "weights_json_path": str(w_path),
            "weights_json_bytes": w_bytes,
            "weights_rust_path": str(rust_path) if rust_path is not None else None,
            "final_train_loss_start": round(res["final_train_loss_start"], 5),
            "final_train_loss_end": round(res["final_train_loss_end"], 5),
            "eval": ev_res,
        }

    report["elapsed_sec"] = round(time.monotonic() - t0, 2)
    (out_dir / "selector_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

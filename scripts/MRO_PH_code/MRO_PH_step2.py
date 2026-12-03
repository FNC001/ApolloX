#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os, re, json, argparse, csv
from typing import Dict, List, Tuple, Optional
import numpy as np

# np.trapz was renamed np.trapezoid in NumPy 2.0 and later removed; same function.
_trapz = getattr(np, "trapezoid", None) or np.trapz

def ensure_dir(d: str) -> None:
    if d:
        os.makedirs(d, exist_ok=True)

def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def write_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def safe_name(s: str) -> str:
    s = s.replace("|", "_").replace("-", "_")
    s = re.sub(r"[^A-Za-z0-9_\-\.]+", "_", s)
    return s

def list_structure_tags(root_dir: str) -> List[str]:
    tags = []
    for fn in os.listdir(root_dir):
        p = os.path.join(root_dir, fn)
        if os.path.isdir(p) and os.path.isfile(os.path.join(p, "summary_stats.json")):
            tags.append(fn)
    return sorted(tags)

def load_pd(pd_path: str) -> np.ndarray:
    """
    Load PD as float64 (N,2) in original filtration units (Å^2 for weighted alpha).
    Only filters NaN/Inf and d>=b (basic). Further cleaning happens later.
    """
    if not os.path.isfile(pd_path):
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.load(pd_path)
    arr = np.array(arr, dtype=np.float64).reshape(-1, 2)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    arr = arr[np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])]
    arr = arr[arr[:, 1] >= arr[:, 0]]
    return arr

def prod_int_list(x) -> int:
    try:
        if isinstance(x, (list, tuple)) and len(x) > 0:
            p = 1
            for v in x:
                p *= int(v)
            return int(p)
    except Exception:
        pass
    return 1

# -----------------------
# PD scaling / cleaning (THE protocol)
# -----------------------
def get_scale_value(ch_rec: dict, scale_mode: str) -> float:
    """
    scale_mode:
      - none: 1.0
      - by_alpha_max_A2: use alpha_max_A2 if present
      - by_Rmax_A2: use (Rmax_A^2) if present
    """
    if scale_mode == "none":
        return 1.0
    if scale_mode == "by_alpha_max_A2":
        v = ch_rec.get("alpha_max_A2", None)
        if v is None:
            return 1.0
        v = float(v)
        return v if v > 0 else 1.0
    if scale_mode == "by_Rmax_A2":
        v = ch_rec.get("Rmax_A", None)
        if v is None:
            return 1.0
        v = float(v)
        return (v * v) if v > 0 else 1.0
    return 1.0

def scale_pairs(pairs_bd: np.ndarray, scale: float) -> np.ndarray:
    if pairs_bd.size == 0:
        return pairs_bd
    s = float(max(scale, 1e-12))
    out = pairs_bd.astype(np.float64, copy=True)
    out[:, 0] /= s
    out[:, 1] /= s
    return out

def clean_pairs_protocol(pairs_bd_scaled: np.ndarray, t_max: float) -> np.ndarray:
    """
    Hard, written protocol (MVP-safe):
      1) keep only finite
      2) discard negative birth/death (b<0 or d<0)  [MVP safest]
      3) keep only d > b
      4) discard b >= t_max  (born outside our defined scale)
      5) clip death: d = min(d, t_max)
      6) keep only d > b again (after clipping)

    Note:
      - This is applied AFTER scaling (if any).
      - For scale_mode!=none, t_max should be 1.0.
    """
    if pairs_bd_scaled.size == 0:
        return np.zeros((0, 2), dtype=np.float64)

    bd = np.array(pairs_bd_scaled, dtype=np.float64).reshape(-1, 2)
    bd = bd[np.isfinite(bd[:, 0]) & np.isfinite(bd[:, 1])]

    # (MVP) drop negative filtration values to avoid dragging PI/curves
    bd = bd[(bd[:, 0] >= 0.0) & (bd[:, 1] >= 0.0)]

    # keep strict d > b
    bd = bd[bd[:, 1] > bd[:, 0]]

    # born outside scale -> drop
    t_max = float(t_max)
    bd = bd[bd[:, 0] < t_max]

    # clip death
    bd[:, 1] = np.minimum(bd[:, 1], t_max)

    # after clip, ensure d > b
    bd = bd[bd[:, 1] > bd[:, 0]]

    return bd.astype(np.float64)

# -----------------------
# normalization helpers
# -----------------------
def get_norm_factor(norm_mode: str, rep_factor: int, n_center: int, n_super: int) -> float:
    if norm_mode == "none":
        return 1.0
    if norm_mode == "per_rep":
        return float(max(rep_factor, 1))
    if norm_mode == "per_point_center":
        return float(max(n_center, 1))
    if norm_mode == "per_point_supercell":
        return float(max(n_super, 1))
    return 1.0

# -----------------------
# PH core
# -----------------------
def lifetimes(pairs_bd: np.ndarray) -> np.ndarray:
    if pairs_bd.size == 0:
        return np.zeros((0,), dtype=np.float64)
    return (pairs_bd[:, 1] - pairs_bd[:, 0]).astype(np.float64)

def persistence_entropy(life: np.ndarray, eps: float = 1e-12) -> float:
    life = np.asarray(life, dtype=np.float64)
    s = float(np.sum(life))
    if s <= eps:
        return 0.0
    p = life / s
    p = p[p > eps]
    return float(-np.sum(p * np.log(p)))

def moments_1d(x: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"mean": 0.0, "std": 0.0, "skew": 0.0, "kurt": 0.0}
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd <= eps:
        return {"mean": mu, "std": sd, "skew": 0.0, "kurt": 0.0}
    z = (x - mu) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4) - 3.0)
    return {"mean": mu, "std": sd, "skew": skew, "kurt": kurt}

def betti_curve(pairs_bd: np.ndarray, t: np.ndarray) -> np.ndarray:
    if pairs_bd.size == 0:
        return np.zeros_like(t, dtype=np.float64)
    b = pairs_bd[:, 0][:, None]
    d = pairs_bd[:, 1][:, None]
    tt = t[None, :]
    alive = (b <= tt) & (tt < d)
    return np.sum(alive, axis=0).astype(np.float64)

def apf_total_curve(pairs_bd: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Total APF:
      A(t) = sum_i max(0, min(t, d_i) - b_i)
    Monotone non-decreasing, piecewise-linear.
    """
    if pairs_bd.size == 0:
        return np.zeros_like(t, dtype=np.float64)
    b = pairs_bd[:, 0][:, None]
    d = pairs_bd[:, 1][:, None]
    tt = t[None, :]
    contrib = np.minimum(tt, d) - b
    contrib = np.maximum(contrib, 0.0)
    return np.sum(contrib, axis=0).astype(np.float64)

def apf_mean_age_curve(A_total: np.ndarray, B: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    denom = np.maximum(B, eps)
    y = A_total / denom
    y = np.where(B > 0, y, 0.0)
    return y.astype(np.float64)

def apf_mean_age_stable_curve(A_total: np.ndarray, B: np.ndarray, eps: float = 1.0) -> np.ndarray:
    y = A_total / (B + float(eps))
    y = np.where(np.isfinite(y), y, 0.0)
    return y.astype(np.float64)

def persistence_landscape(pairs_bd: np.ndarray, t: np.ndarray, k: int = 5) -> np.ndarray:
    if pairs_bd.size == 0:
        return np.zeros((k, len(t)), dtype=np.float64)
    b = pairs_bd[:, 0][:, None]
    d = pairs_bd[:, 1][:, None]
    tt = t[None, :]
    fi = np.minimum(tt - b, d - tt)
    fi = np.maximum(fi, 0.0)
    fi_sorted = np.sort(fi, axis=0)[::-1, :]
    out = np.zeros((k, len(t)), dtype=np.float64)
    kk = min(k, fi_sorted.shape[0])
    out[:kk, :] = fi_sorted[:kk, :]
    return out

def persistence_image(pairs_bd: np.ndarray,
                      x_grid: np.ndarray,
                      y_grid: np.ndarray,
                      sigma: float = 0.10,
                      weight_power: float = 1.0) -> np.ndarray:
    nx = len(x_grid)
    ny = len(y_grid)
    if pairs_bd.size == 0:
        return np.zeros((ny, nx), dtype=np.float64)

    b = pairs_bd[:, 0].astype(np.float64)
    life = (pairs_bd[:, 1] - pairs_bd[:, 0]).astype(np.float64)
    life = np.maximum(life, 0.0)
    w = (life ** float(weight_power))

    X = x_grid[None, None, :]
    Y = y_grid[None, :, None]

    bi = b[:, None, None]
    li = life[:, None, None]
    wi = w[:, None, None]

    sigma = float(max(sigma, 1e-6))
    coef = 1.0 / (2.0 * sigma * sigma)
    K = np.exp(-coef * ((X - bi) ** 2 + (Y - li) ** 2))
    img = np.sum(wi * K, axis=0)
    return img.astype(np.float64)

# -----------------------
# hierarchy stats
# -----------------------
DEFAULT_HIER_FIELDS = [
    "n_features",
    "total_persistence",
    "mean_persistence",
    "max_persistence",
    "max_depth",
    "mean_depth",
    "leaf_fraction",
    "root_fraction",
    "scale_ratio_mean",
    "mean_children",
    "var_children",
]

HIER_ADDITIVE_FIELDS = {"n_features", "total_persistence"}

def load_hierarchy_stats(hjson_path: str) -> Dict[str, float]:
    """
    Step1 (your fixed) writes hierarchy JSON as:
      { "stats": { ... }, "top_k_used":..., "nodes":[...], ... }
    Older variants may embed in other ways; we handle common cases robustly.
    """
    if not os.path.isfile(hjson_path):
        return {}
    obj = read_json(hjson_path)
    if not isinstance(obj, dict):
        return {}
    stats = obj.get("stats", {})
    if isinstance(stats, dict):
        out = {}
        for k, v in stats.items():
            try:
                out[k] = float(v)
            except Exception:
                pass
        return out
    return {}

def normalize_hierarchy_stats(stats: Dict[str, float], norm_factor: float) -> Dict[str, float]:
    """
    Field-level normalization:
      - additive fields: / norm_factor
      - others: unchanged
    """
    if not stats:
        return {}
    nf = float(max(norm_factor, 1.0))
    out = dict(stats)
    for k in list(out.keys()):
        if k in HIER_ADDITIVE_FIELDS:
            try:
                out[k] = float(out[k]) / nf
            except Exception:
                out[k] = 0.0
    return out

# -----------------------
# curves saving / plotting
# -----------------------
def save_curve_csv(path: str, t: np.ndarray, y: np.ndarray, header_y: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", header_y])
        for ti, yi in zip(t.tolist(), y.tolist()):
            w.writerow([ti, yi])

def save_landscape_csv(path: str, t: np.ndarray, L: np.ndarray):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["t"] + [f"k{i+1}" for i in range(L.shape[0])]
        w.writerow(header)
        for j in range(len(t)):
            row = [t[j]] + [L[i, j] for i in range(L.shape[0])]
            w.writerow(row)

def maybe_plot_debug(out_dir: str,
                     tag: str,
                     ch_name: str,
                     dim: int,
                     rep_factor: int,
                     norm_mode: str,
                     apf_mode: str,
                     pairs_bd: np.ndarray,
                     t: np.ndarray,
                     B: np.ndarray,
                     APF: np.ndarray,
                     L: np.ndarray,
                     PI: np.ndarray,
                     x_grid: np.ndarray,
                     y_grid: np.ndarray):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    plots_dir = os.path.join(out_dir, "plots")
    ensure_dir(plots_dir)
    ch_safe = safe_name(ch_name)

    # PD
    if pairs_bd.size > 0:
        b = pairs_bd[:, 0]; d = pairs_bd[:, 1]
        m = float(max(np.max(d), np.max(b), 1.0))
        plt.figure(figsize=(5.2, 5.0))
        plt.scatter(b, d, s=6)
        plt.plot([0, m], [0, m], linestyle="--")
        plt.xlabel("Birth")
        plt.ylabel("Death")
        plt.title(f"{tag} | {ch_name} | H{dim} | rep={rep_factor} | PD(clean)")
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"{ch_safe}_H{dim}_pd.png"), dpi=200)
        plt.close()

    # Curves (dual y-axis)
    fig, ax1 = plt.subplots(figsize=(6.2, 3.9))
    ax1.plot(t, B, label="Betti(norm)")
    if L.size > 0:
        ax1.plot(t, L[0], label="PL k=1 (raw)")
    ax1.set_xlabel("t")
    ax1.set_ylabel("Betti / PL")

    ax2 = ax1.twinx()
    ax2.plot(t, APF, label=f"APF({apf_mode})")
    ax2.set_ylabel("APF")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    plt.title(f"{tag} | {ch_name} | H{dim} | rep={rep_factor} | norm={norm_mode} | apf={apf_mode}")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, f"{ch_safe}_H{dim}_curves.png"), dpi=200)
    plt.close(fig)

    # PI heatmap
    plt.figure(figsize=(5.8, 4.6))
    extent = [float(x_grid[0]), float(x_grid[-1]), float(y_grid[0]), float(y_grid[-1])]
    plt.imshow(PI, origin="lower", aspect="auto", extent=extent)
    plt.xlabel("birth")
    plt.ylabel("lifetime")
    plt.title(f"{tag} | {ch_name} | H{dim} | rep={rep_factor} | PI(norm)")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, f"{ch_safe}_H{dim}_pi.png"), dpi=200)
    plt.close()

# -----------------------
# descriptor block
# -----------------------
def build_descriptor_block(pairs_bd_clean: np.ndarray,
                           t: np.ndarray,
                           pi_nx: int,
                           pi_ny: int,
                           pi_sigma: float,
                           pi_weight_power: float,
                           pl_k: int,
                           norm_factor_additive: float,
                           apf_mode: str,
                           apf_eps: float,
                           include_pl: bool) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Additive normalization applies to:
      - PI (sum of kernels) -> /nf
      - Betti -> /nf
      - APF_total -> /nf
      - PD count / total_persistence / betti_area / apf_final_total -> /nf

    Mean-age APF is NOT additive; computed from normalized (A,B) so rep cancels.

    PL is NOT rep-additive (order statistics). Default include_pl=False in main vector.
    If include_pl=True, PL is computed but kept raw (NOT /nf).
    """

    bd = np.asarray(pairs_bd_clean, dtype=np.float64).reshape(-1, 2)

    t_max = float(t[-1]) if t.size else 1.0
    x_grid = np.linspace(0.0, t_max, int(pi_nx))
    y_grid = np.linspace(0.0, t_max, int(pi_ny))

    B_raw = betti_curve(bd, t)
    A_total_raw = apf_total_curve(bd, t)
    PL_raw = persistence_landscape(bd, t, k=int(pl_k)) if include_pl else np.zeros((0, len(t)), dtype=np.float64)
    PI_raw = persistence_image(bd, x_grid, y_grid, sigma=float(pi_sigma), weight_power=float(pi_weight_power))

    nf = float(max(norm_factor_additive, 1.0))

    # normalize additive pieces
    B = B_raw / nf
    A_total = A_total_raw / nf
    PI = PI_raw / nf

    # APF selection
    if apf_mode == "total":
        APF = A_total
    elif apf_mode == "mean_age":
        APF = apf_mean_age_curve(A_total, B, eps=1e-12)
    else:
        APF = apf_mean_age_stable_curve(A_total, B, eps=float(apf_eps))

    # entropy + moments (rep-invariant)
    life = lifetimes(bd)
    ent = persistence_entropy(life)
    m_life = moments_1d(life)
    m_birth = moments_1d(bd[:, 0]) if bd.size else {"mean": 0.0, "std": 0.0, "skew": 0.0, "kurt": 0.0}
    m_death = moments_1d(bd[:, 1]) if bd.size else {"mean": 0.0, "std": 0.0, "skew": 0.0, "kurt": 0.0}

    # additive scalars (normalized)
    total_persistence_norm = float(np.sum(life)) / nf if life.size else 0.0
    betti_area_norm = float(_trapz(B, t)) if t.size else 0.0
    apf_final_total_norm = float(A_total[-1]) if A_total.size else 0.0

    # PL scalars (NOT additive)
    pl_k1_area = float(_trapz(PL_raw[0], t)) if (include_pl and PL_raw.shape[0] >= 1 and t.size) else 0.0

    scalars = {
        "n_features_pd_raw": int(bd.shape[0]),
        "n_features_pd_norm": float(bd.shape[0]) / nf,

        "entropy": float(ent),
        "life_mean": float(m_life["mean"]),
        "life_std": float(m_life["std"]),
        "life_skew": float(m_life["skew"]),
        "life_kurt": float(m_life["kurt"]),
        "birth_mean": float(m_birth["mean"]),
        "death_mean": float(m_death["mean"]),

        "total_persistence_pd_norm": float(total_persistence_norm),
        "betti_area_norm": float(betti_area_norm),
        "apf_final_total_norm": float(apf_final_total_norm),

        "apf_final_mean_age": float(apf_mean_age_curve(A_total, B, eps=1e-12)[-1]) if t.size else 0.0,
        "apf_final_mean_age_stable": float(apf_mean_age_stable_curve(A_total, B, eps=float(apf_eps))[-1]) if t.size else 0.0,

        "pl_k1_area": float(pl_k1_area),
    }

    scalars_vec = np.array([
        scalars["n_features_pd_norm"],
        scalars["entropy"],
        scalars["life_mean"],
        scalars["life_std"],
        scalars["life_skew"],
        scalars["life_kurt"],
        scalars["birth_mean"],
        scalars["death_mean"],
        scalars["total_persistence_pd_norm"],
        scalars["betti_area_norm"],
        scalars["apf_final_total_norm"],
        scalars["apf_final_mean_age_stable"],
        scalars["pl_k1_area"],
    ], dtype=np.float64)

    arrays = {
        "PI": PI,
        "PL": PL_raw,  # raw if included, else empty
        "Betti": B,
        "APF": APF,
        "Scalars": scalars_vec,
        "PI_xgrid": x_grid,
        "PI_ygrid": y_grid,
        "APF_total": A_total,
        "Betti_raw": B_raw,
        "APF_total_raw": A_total_raw,
    }
    return arrays, scalars

# -----------------------
# summary table writer
# -----------------------
def write_summary_table(path: str, rows: List[Dict]) -> None:
    ensure_dir(os.path.dirname(path))
    if not rows:
        return
    keys = set()
    for r in rows:
        keys |= set(r.keys())

    first = [
        "tag","channel","dim",
        "rep_factor","n_points_center","n_points_supercell",
        "scale_mode","norm_mode","apf_mode",
        "n_features_pd_raw","n_features_pd_norm",
        "entropy","life_mean","life_std",
        "total_persistence_pd_norm","betti_area_norm",
        "apf_final_total_norm","apf_final_mean_age_stable",
        "pl_k1_area",
    ]
    rest = sorted([k for k in keys if k not in first])
    header = [k for k in first if k in keys] + rest

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)

# -----------------------
# per-structure processing
# -----------------------
def process_one_structure(step1_root: str,
                          out_root: str,
                          tag: str,
                          dims: List[int],
                          t_max_global: float,
                          n_t: int,
                          pi_nx: int,
                          pi_ny: int,
                          pi_sigma: float,
                          pi_weight_power: float,
                          pl_k: int,
                          include_pl: bool,
                          include_hierarchy: bool,
                          hier_fields: List[str],
                          save_debug_plots: bool,
                          scale_mode: str,
                          norm_mode: str,
                          apf_mode: str,
                          apf_eps: float) -> Tuple[np.ndarray, Dict, List[Dict]]:

    struct_dir = os.path.join(step1_root, tag)
    summ_path = os.path.join(struct_dir, "summary_stats.json")
    if not os.path.isfile(summ_path):
        raise FileNotFoundError(f"Missing summary_stats.json for {tag}")
    summ = read_json(summ_path)
    channels = summ.get("channels", {})

    out_dir = os.path.join(out_root, tag)
    ensure_dir(out_dir)
    ensure_dir(os.path.join(out_dir, "matrices"))
    ensure_dir(os.path.join(out_dir, "curves"))

    blocks = []
    meta_blocks = []
    table_rows = []

    pd_dir = os.path.join(struct_dir, "pd")
    hg_dir = os.path.join(struct_dir, "hierarchy")

    for ch_name, ch_rec in channels.items():
        ch_safe = safe_name(ch_name)

        super_reps = ch_rec.get("supercell_reps", summ.get("supercell_reps", [1,1,1]))
        rep_factor = prod_int_list(super_reps)

        n_center = int(ch_rec.get("n_points_center", ch_rec.get("n_points", 0)) or 0)
        n_super  = int(ch_rec.get("n_points_supercell", 0) or 0)
        if n_super <= 0 and n_center > 0:
            n_super = n_center * rep_factor

        # scaling
        scale_val = get_scale_value(ch_rec, scale_mode)
        if scale_mode == "none":
            t_max = float(t_max_global)
        else:
            t_max = 1.0
        t = np.linspace(0.0, float(t_max), int(n_t)).astype(np.float64)

        # normalization factor (additive)
        norm_factor = get_norm_factor(norm_mode, rep_factor, n_center, n_super)

        for dim in dims:
            pd_fn = ch_rec.get("pd_files", {}).get(f"H{dim}", None)
            hg_fn = ch_rec.get("hierarchy_files", {}).get(f"H{dim}", None)

            pairs_bd = load_pd(os.path.join(pd_dir, pd_fn)) if pd_fn else np.zeros((0,2), dtype=np.float64)

            # 1) scale
            pairs_bd_s = scale_pairs(pairs_bd, scale_val)

            # 2) clean (THE protocol)
            pairs_bd_c = clean_pairs_protocol(pairs_bd_s, t_max=float(t_max))

            # 3) build descriptors on CLEANED PD
            arrays, scalars = build_descriptor_block(
                pairs_bd_clean=pairs_bd_c,
                t=t,
                pi_nx=pi_nx,
                pi_ny=pi_ny,
                pi_sigma=pi_sigma,
                pi_weight_power=pi_weight_power,
                pl_k=pl_k,
                norm_factor_additive=norm_factor,
                apf_mode=apf_mode,
                apf_eps=apf_eps,
                include_pl=include_pl,
            )

            # hierarchy stats (field-level normalization)
            hier_stats = {}
            hier_stats_norm = {}
            if include_hierarchy and hg_fn:
                hier_stats = load_hierarchy_stats(os.path.join(hg_dir, hg_fn))
                hier_stats_norm = normalize_hierarchy_stats(hier_stats, norm_factor=norm_factor)

            hier_vec = []
            if include_hierarchy:
                for k in hier_fields:
                    hier_vec.append(float(hier_stats_norm.get(k, 0.0)))
            hier_vec = np.array(hier_vec, dtype=np.float64)

            # save matrices / curves
            np.save(os.path.join(out_dir, "matrices", f"PI_{ch_safe}_H{dim}.npy"), arrays["PI"].astype(np.float32))
            save_curve_csv(os.path.join(out_dir, "curves", f"Betti_{ch_safe}_H{dim}.csv"), t, arrays["Betti"], "betti_norm")
            save_curve_csv(os.path.join(out_dir, "curves", f"APF_{ch_safe}_H{dim}.csv"), t, arrays["APF"], f"apf_{apf_mode}")

            if include_pl:
                save_landscape_csv(os.path.join(out_dir, "curves", f"PL_{ch_safe}_H{dim}.csv"), t, arrays["PL"])

            if save_debug_plots:
                maybe_plot_debug(
                    out_dir=out_dir,
                    tag=tag,
                    ch_name=ch_name,
                    dim=dim,
                    rep_factor=rep_factor,
                    norm_mode=norm_mode,
                    apf_mode=apf_mode,
                    pairs_bd=pairs_bd_c,
                    t=t,
                    B=arrays["Betti"],
                    APF=arrays["APF"],
                    L=arrays["PL"] if include_pl else np.zeros((0, len(t)), dtype=np.float64),
                    PI=arrays["PI"],
                    x_grid=arrays["PI_xgrid"],
                    y_grid=arrays["PI_ygrid"],
                )

            # vector concatenation (stable)
            vec_PI = arrays["PI"].reshape(-1)
            vec_B  = arrays["Betti"].reshape(-1)
            vec_A  = arrays["APF"].reshape(-1)
            vec_S  = arrays["Scalars"].reshape(-1)

            # PL is optional and NOT normalized (raw)
            if include_pl:
                vec_PL = arrays["PL"].reshape(-1)
            else:
                vec_PL = np.zeros((0,), dtype=np.float64)

            vec = np.concatenate([vec_PI, vec_PL, vec_B, vec_A, vec_S, hier_vec], axis=0)

            meta_blocks.append({
                "channel": ch_name,
                "dim": dim,
                "rep_factor": rep_factor,
                "scale_mode": scale_mode,
                "scale_value": float(scale_val),
                "norm_mode": norm_mode,
                "norm_factor_additive": float(norm_factor),
                "apf_mode": apf_mode,
                "include_pl": bool(include_pl),
                "include_hierarchy": bool(include_hierarchy),
                "pd_clean_protocol": {
                    "drop_negative": True,
                    "drop_b_ge_tmax": True,
                    "clip_death_to_tmax": True,
                    "require_d_gt_b": True
                },
                "lengths": {
                    "PI": int(vec_PI.size),
                    "PL": int(vec_PL.size),
                    "Betti": int(vec_B.size),
                    "APF": int(vec_A.size),
                    "Scalars": int(vec_S.size),
                    "Hierarchy": int(hier_vec.size),
                }
            })
            blocks.append(vec)

            row = {
                "tag": tag,
                "channel": ch_name,
                "dim": dim,
                "rep_factor": rep_factor,
                "n_points_center": n_center,
                "n_points_supercell": n_super,
                "scale_mode": scale_mode,
                "norm_mode": norm_mode,
                "apf_mode": apf_mode,
                **scalars,
            }
            if include_hierarchy:
                for k in hier_fields:
                    row[f"hier_{k}"] = float(hier_stats_norm.get(k, 0.0))
            table_rows.append(row)

    feature_vec = np.concatenate(blocks, axis=0).astype(np.float64) if blocks else np.zeros((0,), dtype=np.float64)

    meta = {
        "tag": tag,
        "dims": dims,
        "n_t": int(n_t),
        "t_max_global": float(t_max_global),
        "pi_nx": int(pi_nx),
        "pi_ny": int(pi_ny),
        "pi_sigma": float(pi_sigma),
        "pi_weight_power": float(pi_weight_power),
        "pl_k": int(pl_k),
        "include_pl": bool(include_pl),
        "scale_mode": scale_mode,
        "norm_mode": norm_mode,
        "apf_mode": apf_mode,
        "apf_eps": float(apf_eps),
        "include_hierarchy": bool(include_hierarchy),
        "hier_fields": list(hier_fields),
        "blocks": [],
        "total_dim": int(feature_vec.size),
        "pd_clean_protocol": {
            "after_scaling": True,
            "rules": [
                "keep finite only",
                "drop b<0 or d<0",
                "keep d>b",
                "drop b>=t_max",
                "clip d=min(d,t_max)",
                "keep d>b again"
            ]
        }
    }

    offset = 0
    for binfo, vec in zip(meta_blocks, blocks):
        L = int(vec.size)
        meta["blocks"].append({**binfo, "slice": [int(offset), int(offset+L)]})
        offset += L

    # save per-structure outputs
    np.save(os.path.join(out_dir, "features.npy"), feature_vec.astype(np.float32))
    write_json(os.path.join(out_dir, "features_meta.json"), meta)
    write_summary_table(os.path.join(out_dir, "summary_table.csv"), table_rows)

    return feature_vec, meta, table_rows

# -----------------------
# main
# -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step1_root", required=True)
    ap.add_argument("--out_root", required=True)

    ap.add_argument("--dims", type=str, default="1,2")
    ap.add_argument("--t_max", type=float, default=None)
    ap.add_argument("--t_max_mode", type=str, default="quantile99", choices=["max","quantile95","quantile99"])

    ap.add_argument("--n_t", type=int, default=128)
    ap.add_argument("--pi_nx", type=int, default=32)
    ap.add_argument("--pi_ny", type=int, default=32)
    ap.add_argument("--pi_sigma", type=float, default=0.10)
    ap.add_argument("--pi_weight_power", type=float, default=1.0)

    # PL is optional (NOT rep-additive)
    ap.add_argument("--include_pl", action="store_true",
                    help="Include persistence landscape in vector (NOT rep-additive). Default: off.")
    ap.add_argument("--pl_k", type=int, default=5)

    ap.add_argument("--include_hierarchy", action="store_true")
    ap.add_argument("--hier_fields", type=str, default=",".join(DEFAULT_HIER_FIELDS))

    ap.add_argument("--save_debug_plots", action="store_true")

    ap.add_argument("--scale_mode", type=str, default="by_alpha_max_A2",
                    choices=["none","by_alpha_max_A2","by_Rmax_A2"],
                    help="Scale filtration axis. Recommended: by_alpha_max_A2 -> t in [0,1].")

    ap.add_argument("--norm_mode", type=str, default="per_rep",
                    choices=["none","per_rep","per_point_center","per_point_supercell"],
                    help="Normalize additive descriptors. Recommended: per_rep.")

    ap.add_argument("--apf_mode", type=str, default="total",
                    choices=["total","mean_age","mean_age_stable"],
                    help="APF mode. Prefer 'total' (stable, additive).")

    ap.add_argument("--apf_eps", type=float, default=1.0,
                    help="Stabilizer eps for mean_age_stable: A/(B+eps).")

    args = ap.parse_args()

    ensure_dir(args.out_root)

    dims = [int(x.strip()) for x in args.dims.split(",") if x.strip()]
    hier_fields = [x.strip() for x in args.hier_fields.split(",") if x.strip()]

    tags = list_structure_tags(args.step1_root)
    if not tags:
        raise RuntimeError(f"No structure folders found in {args.step1_root}")

    # choose global t_max only if scale_mode == none
    if args.scale_mode != "none":
        t_max_global = 1.0
    else:
        t_max_global = args.t_max
        if t_max_global is None:
            deaths = []
            for tag in tags:
                summ = read_json(os.path.join(args.step1_root, tag, "summary_stats.json"))
                chs = summ.get("channels", {})
                for _, ch_rec in chs.items():
                    for dim in dims:
                        pd_fn = ch_rec.get("pd_files", {}).get(f"H{dim}", None)
                        if not pd_fn:
                            continue
                        bd = load_pd(os.path.join(args.step1_root, tag, "pd", pd_fn))
                        if bd.size > 0:
                            deaths.append(np.max(bd[:, 1]))
            if not deaths:
                t_max_global = 6.0
            else:
                deaths = np.array(deaths, dtype=np.float64)
                if args.t_max_mode == "max":
                    t_max_global = float(np.max(deaths))
                elif args.t_max_mode == "quantile95":
                    t_max_global = float(np.quantile(deaths, 0.95))
                else:
                    t_max_global = float(np.quantile(deaths, 0.99))
            t_max_global *= 1.02

    features_all = []
    tags_out = []
    table_all = []

    for i, tag in enumerate(tags, 1):
        feat, meta, rows = process_one_structure(
            step1_root=args.step1_root,
            out_root=args.out_root,
            tag=tag,
            dims=dims,
            t_max_global=float(t_max_global),
            n_t=args.n_t,
            pi_nx=args.pi_nx,
            pi_ny=args.pi_ny,
            pi_sigma=args.pi_sigma,
            pi_weight_power=args.pi_weight_power,
            pl_k=args.pl_k,
            include_pl=bool(args.include_pl),
            include_hierarchy=bool(args.include_hierarchy),
            hier_fields=hier_fields,
            save_debug_plots=bool(args.save_debug_plots),
            scale_mode=args.scale_mode,
            norm_mode=args.norm_mode,
            apf_mode=args.apf_mode,
            apf_eps=args.apf_eps,
        )
        features_all.append(feat)
        tags_out.append(tag)
        table_all.extend(rows)
        print(f"[{i}/{len(tags)}] OK  {tag}  feat_dim={feat.size}")

    # pad to max length for batch matrix
    max_dim = max((f.size for f in features_all), default=0)
    X = np.zeros((len(features_all), max_dim), dtype=np.float32)
    for i, f in enumerate(features_all):
        X[i, :f.size] = f.astype(np.float32)

    np.save(os.path.join(args.out_root, "features_all.npy"), X)
    with open(os.path.join(args.out_root, "features_all_tags.txt"), "w", encoding="utf-8") as f:
        for tag in tags_out:
            f.write(tag + "\n")

    write_summary_table(os.path.join(args.out_root, "summary_table_all.csv"), table_all)

    write_json(os.path.join(args.out_root, "batch_meta.json"), {
        "n_structures": len(tags_out),
        "feature_dim_max": int(max_dim),
        "dims": dims,
        "n_t": int(args.n_t),
        "pi_nx": int(args.pi_nx),
        "pi_ny": int(args.pi_ny),
        "pi_sigma": float(args.pi_sigma),
        "pi_weight_power": float(args.pi_weight_power),
        "pl_k": int(args.pl_k),
        "include_pl": bool(args.include_pl),
        "scale_mode": args.scale_mode,
        "norm_mode": args.norm_mode,
        "apf_mode": args.apf_mode,
        "apf_eps": float(args.apf_eps),
        "t_max_global": float(t_max_global),
        "include_hierarchy": bool(args.include_hierarchy),
        "hier_fields": hier_fields,
        "save_debug_plots": bool(args.save_debug_plots),
        "hierarchy_field_normalization": {
            "additive_fields_divided_by_norm_factor": sorted(list(HIER_ADDITIVE_FIELDS)),
            "others_unchanged": True
        },
        "pd_clean_protocol": [
            "finite only",
            "drop negative b/d",
            "keep d>b",
            "drop b>=t_max",
            "clip d<=t_max",
            "keep d>b again"
        ],
    })

    print("\nDone.")
    print(f"- features_all.npy saved in: {args.out_root}")
    print(f"- summary_table_all.csv saved in: {args.out_root}")
    print(f"- per-structure outputs: {args.out_root}/<tag>/")

if __name__ == "__main__":
    main()

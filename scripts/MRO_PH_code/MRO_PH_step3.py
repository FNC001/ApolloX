#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import re
import glob
import json
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd


# ---------------------------
# I/O utils
# ---------------------------
def ensure_dir(d: str) -> None:
    if d:
        os.makedirs(d, exist_ok=True)

def read_json(p: str):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def write_json(p: str, obj) -> None:
    ensure_dir(os.path.dirname(p))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def nan_guard(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

def try_import_sklearn():
    try:
        from sklearn.feature_selection import mutual_info_regression
        from sklearn.preprocessing import StandardScaler
        return mutual_info_regression, StandardScaler
    except Exception:
        return None, None


# ---------------------------
# Canonical ID (critical)
# ---------------------------
def canonical_id(s: str) -> str:
    """
    Unifies IDs so these match:
      step2: structures1_1_41.optdone
      csv : 1_41.optdone.vasp  OR POSCAR_00001  OR POSCAR_00001.vasp
    Rules:
      - basename only
      - strip prefix: structures{digits}_
      - strip suffix: .vasp / .cif / .vasp.cif
    """
    s = str(s).strip()
    s = os.path.basename(s)

    s = re.sub(r"^structures\d+_", "", s)

    # common suffixes
    s = s.replace(".vasp.cif", "")
    s = re.sub(r"\.vasp$", "", s)
    s = re.sub(r"\.cif$", "", s)
    s = re.sub(r"\.vasp\.cif$", "", s)

    return s.strip()


# ---------------------------
# Step2 discovery
# ---------------------------
def iter_structure_dirs(step2_dir: str):
    """Find leaf dirs that contain features.npy + features_meta.json"""
    for root, dirs, files in os.walk(step2_dir):
        if ("features.npy" in files) and ("features_meta.json" in files):
            yield root

def signature_from_meta(meta: dict) -> str:
    """Detect meta-layout; we must not mix different layouts"""
    key = {
        "dims": meta.get("dims", None),
        "n_t": meta.get("n_t", None),
        "pi_nx": meta.get("pi_nx", None),
        "pi_ny": meta.get("pi_ny", None),
        "include_pl": meta.get("include_pl", None),
        "include_hierarchy": meta.get("include_hierarchy", None),
        "hier_fields": meta.get("hier_fields", None),
        "total_dim": meta.get("total_dim", None),
        "blocks": [
            {
                "channel": b.get("channel"),
                "dim": b.get("dim"),
                "lengths": b.get("lengths"),
                "slice": b.get("slice"),
            }
            for b in meta.get("blocks", [])
        ],
    }
    return json.dumps(key, sort_keys=True)

def feature_type_slices_from_block(block_info: dict):
    lengths = block_info.get("lengths", {})
    L_PI = int(lengths.get("PI", 0))
    L_PL = int(lengths.get("PL", 0))
    L_B  = int(lengths.get("Betti", 0))
    L_A  = int(lengths.get("APF", 0))
    L_S  = int(lengths.get("Scalars", 0))
    L_H  = int(lengths.get("Hierarchy", 0))

    s0, s1 = block_info.get("slice", [None, None])
    if s0 is None or s1 is None:
        raise ValueError("Block meta missing slice")

    cur = int(s0)
    out = {}
    out["PI"] = (cur, cur + L_PI); cur += L_PI
    if L_PL > 0:
        out["PL"] = (cur, cur + L_PL); cur += L_PL
    out["Betti"] = (cur, cur + L_B); cur += L_B
    out["APF"] = (cur, cur + L_A); cur += L_A
    out["Scalars"] = (cur, cur + L_S); cur += L_S
    out["Hierarchy"] = (cur, cur + L_H); cur += L_H

    if cur != int(s1):
        raise RuntimeError(
            f"Block slice mismatch: computed_end={cur}, meta_end={s1}. "
            f"Your Step2 concatenation/layout may differ."
        )
    return out

def build_type_indices(meta: dict):
    type_indices = defaultdict(list)
    for b in meta.get("blocks", []):
        slices = feature_type_slices_from_block(b)
        for kind, (a, z) in slices.items():
            if z > a:
                type_indices[kind].extend(list(range(a, z)))
    return {k: np.array(v, dtype=int) for k, v in type_indices.items()}

def build_feature_names(meta: dict):
    """Human-readable names per dim; must match Step2 concatenation."""
    D = int(meta["total_dim"])
    names = [""] * D

    pi_nx = int(meta.get("pi_nx", 0) or 0)
    n_t = int(meta.get("n_t", 0) or 0)
    hier_fields = meta.get("hier_fields", []) or []

    # Keep consistent with your Step2 scalar order (adjust if needed).
    scalar_fields = [
        "n_features_pd_norm",
        "entropy",
        "life_mean",
        "life_std",
        "life_skew",
        "life_kurt",
        "birth_mean",
        "death_mean",
        "total_persistence_pd_norm",
        "betti_area_norm",
        "apf_final_total_or_total_age_norm",
        "apf_final_sciadv_or_mean_age_stable",
        "pl_k1_area",
    ]

    for b in meta.get("blocks", []):
        ch = b.get("channel", "unknown")
        dim = b.get("dim", "?")
        slices = feature_type_slices_from_block(b)

        # PI
        a, z = slices["PI"]
        for k in range(z - a):
            iy = k // max(pi_nx, 1)
            ix = k % max(pi_nx, 1)
            names[a + k] = f"{ch}|H{dim}|PI|iy{iy}_ix{ix}"

        # PL
        if "PL" in slices:
            a, z = slices["PL"]
            for k in range(z - a):
                kk = k // max(n_t, 1)
                tt = k % max(n_t, 1)
                names[a + k] = f"{ch}|H{dim}|PL|k{kk+1}|t{tt}"

        # Betti
        a, z = slices["Betti"]
        for tt in range(z - a):
            names[a + tt] = f"{ch}|H{dim}|Betti|t{tt}"

        # APF
        a, z = slices["APF"]
        for tt in range(z - a):
            names[a + tt] = f"{ch}|H{dim}|APF|t{tt}"

        # Scalars
        a, z = slices["Scalars"]
        Ls = z - a
        for i in range(Ls):
            key = scalar_fields[i] if i < len(scalar_fields) else f"scalar{i}"
            names[a + i] = f"{ch}|H{dim}|Scalars|{key}"

        # Hierarchy
        a, z = slices["Hierarchy"]
        Lh = z - a
        for i in range(Lh):
            key = hier_fields[i] if i < len(hier_fields) else f"hier{i}"
            names[a + i] = f"{ch}|H{dim}|Hierarchy|{key}"

    for i in range(D):
        if not names[i]:
            names[i] = f"feat_{i}"
    return names


# ---------------------------
# Energy loading (ONLY CHANGED PART)
# ---------------------------
def load_sorted_energy_topk(csv_path: str, name_col: str, energy_col: str, topk: int):
    """
    Read ONE file sorted_energies_ALL.csv.
    Expect columns like: name, energy (case-insensitive).
    Return:
      energies: dict canonical_id -> energy
      df_top : dataframe of topk (canonical + raw)
    """
    df = pd.read_csv(csv_path)

    # case-insensitive col match
    cols_map = {c.lower(): c for c in df.columns}
    if name_col not in df.columns:
        if name_col.lower() in cols_map:
            name_col = cols_map[name_col.lower()]
    if energy_col not in df.columns:
        if energy_col.lower() in cols_map:
            energy_col = cols_map[energy_col.lower()]

    if name_col not in df.columns or energy_col not in df.columns:
        raise RuntimeError(f"[ERROR] sorted energy csv columns not found. Have {list(df.columns)}")

    df[name_col] = df[name_col].astype(str).str.strip()
    df[energy_col] = pd.to_numeric(df[energy_col], errors="coerce")
    df = df.dropna(subset=[energy_col]).copy()

    df["canonical"] = df[name_col].apply(canonical_id)
    df = df.sort_values(energy_col, ascending=True)

    topk = min(int(topk), len(df))
    df_top = df.iloc[:topk].copy()

    energies = {}
    dup = defaultdict(list)
    for _, r in df_top.iterrows():
        can = str(r["canonical"]).strip()
        e = float(r[energy_col])
        if can in energies:
            dup[can].append(e)
            energies[can] = min(energies[can], e)
        else:
            energies[can] = e

    return energies, df_top, dup


# ---------------------------
# Stats / gates (lowE set)
# ---------------------------
def compute_nz_ratio_generic(X: np.ndarray, nz_eps: float) -> np.ndarray:
    X = nan_guard(X)
    return (np.abs(X) > float(nz_eps)).mean(axis=0)

def compute_nz_ratio_pi_rowwise(Xpi: np.ndarray, pi_abs_eps: float, pi_rel_eps: float) -> np.ndarray:
    Xpi = nan_guard(Xpi)
    row_max = np.max(np.abs(Xpi), axis=1, keepdims=True)
    thr = np.maximum(float(pi_abs_eps), float(pi_rel_eps) * row_max)
    nz = (np.abs(Xpi) > thr)
    return nz.mean(axis=0)

def robust_mu_std_score(X: np.ndarray, score_eps: float, std_floor_abs: float, std_floor_rel: float):
    X = nan_guard(X)
    mu = X.mean(axis=0)
    std = X.std(axis=0)
    med_std = float(np.median(std)) if std.size else 0.0
    std_floor = max(float(std_floor_abs), float(std_floor_rel) * med_std, float(score_eps))
    denom = np.maximum(std, std_floor)
    score = np.abs(mu) / denom
    return mu, std, (std * std), score, std_floor

def detect_invariants(mu: np.ndarray, var: np.ndarray, nzr: np.ndarray,
                      q_const: float, inv_nz_min: float,
                      inv_mu_abs_min: float, inv_mu_abs_quantile: float):
    if var.size == 0:
        return np.zeros((0,), dtype=bool), 0.0, 0.0
    var_thr = float(np.quantile(var, float(q_const))) if var.size >= 10 else float(np.min(var))
    abs_mu = np.abs(mu)
    mu_floor = float(max(inv_mu_abs_min, np.quantile(abs_mu, float(inv_mu_abs_quantile)))) if abs_mu.size else float(inv_mu_abs_min)
    is_inv = (var <= var_thr) & (nzr >= float(inv_nz_min)) & (abs_mu >= mu_floor)
    return is_inv, var_thr, mu_floor

def spearman_corr_fast(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3:
        return 0.0
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    rx = rx - rx.mean()  # not in-place: pandas>=3 returns read-only arrays
    ry = ry - ry.mean()  # not in-place: pandas>=3 returns read-only arrays
    denom = (np.sqrt(np.sum(rx * rx)) * np.sqrt(np.sum(ry * ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(rx * ry) / denom)

def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    denom = (np.sqrt(np.sum(x * x)) * np.sqrt(np.sum(y * y)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(x * y) / denom)

def corr_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    da = np.sum(a * a)
    db = np.sum(b * b)
    if da <= 1e-12 or db <= 1e-12:
        return 0.0
    return float(np.abs(np.sum(a * b) / np.sqrt(da * db)))


# ---------------------------
# Quota parsing
# ---------------------------
def parse_kv_int_list(s: str) -> dict:
    out = {}
    parts = [p.strip() for p in s.split(",") if p.strip()]
    for p in parts:
        k, v = p.split(":")
        out[k.strip()] = int(v.strip())
    return out

def validate_sum_quota(total: int, q: dict, name: str):
    s = sum(int(v) for v in q.values())
    if s != int(total):
        raise ValueError(f"{name} sums to {s}, but target_dim={total}. Please adjust: {q}")

def split_with_drift(total: int, base: dict, order_keys: list):
    """Make sure integer rounded parts sum to total."""
    parts = {k: int(base.get(k, 0)) for k in base}
    drift = int(total) - sum(parts.values())
    if drift != 0:
        for k in order_keys:
            if k in parts:
                parts[k] += drift
                break
    return parts

def allocate_bucket_per_kind(kind_quota: dict, bucket_quota: dict, target_dim: int):
    """
    Allocate constraints/energy/coverage per kind proportionally to kind_quota.
    Returns dict: kind -> {constraints:int, energy:int, coverage:int}
    """
    out = {}
    # proportional split
    for kind, qk in kind_quota.items():
        if qk <= 0:
            out[kind] = {"constraints": 0, "energy": 0, "coverage": 0}
            continue
        ck = int(round(bucket_quota["constraints"] * qk / target_dim))
        ek = int(round(bucket_quota["energy"] * qk / target_dim))
        vk = int(round(bucket_quota["coverage"] * qk / target_dim))
        # fix within-kind drift
        drift = qk - (ck + ek + vk)
        if drift != 0:
            # prioritize energy first, then constraints, then coverage
            if drift > 0:
                ek += drift
            else:
                # remove from coverage then constraints then energy
                rem = -drift
                take = min(rem, vk); vk -= take; rem -= take
                take = min(rem, ck); ck -= take; rem -= take
                take = min(rem, ek); ek -= take; rem -= take
        out[kind] = {"constraints": ck, "energy": ek, "coverage": vk}
    # fix global drift across kinds (rare)
    sumC = sum(v["constraints"] for v in out.values())
    sumE = sum(v["energy"] for v in out.values())
    sumV = sum(v["coverage"] for v in out.values())
    driftC = bucket_quota["constraints"] - sumC
    driftE = bucket_quota["energy"] - sumE
    driftV = bucket_quota["coverage"] - sumV
    if driftC or driftE or driftV:
        for k in ["Hierarchy", "PI", "Scalars", "Betti", "APF", "PL"]:
            if k in out and kind_quota.get(k, 0) > 0:
                out[k]["constraints"] += driftC
                out[k]["energy"] += driftE
                out[k]["coverage"] += driftV
                break
    return out


# ---------------------------
# Selection core (global)
# ---------------------------
def compute_mi_if_enabled(Xk: np.ndarray, y: np.ndarray):
    mutual_info_regression, StandardScaler = try_import_sklearn()
    if mutual_info_regression is None:
        return None
    Xs = StandardScaler().fit_transform(Xk.astype(np.float64))
    mi = mutual_info_regression(Xs, y.astype(np.float64), random_state=0)
    return np.asarray(mi, dtype=np.float64)

def greedy_pick(cols: np.ndarray, scores: np.ndarray, X: np.ndarray, k: int,
                corr_thr: float, picked_cols_global: list, global_corr_prune: bool):
    """
    Greedy pick columns by descending score, prune by corr_thr:
    - always prune within currently picked (implicit)
    - optionally also prune vs globally selected cols
    """
    if k <= 0 or cols.size == 0:
        return []

    order = np.argsort(-scores)
    cols_sorted = cols[order]

    picked = []
    picked_series = []

    global_series = []
    if global_corr_prune and picked_cols_global:
        for c in picked_cols_global:
            global_series.append(X[:, int(c)].astype(np.float64))

    for c in cols_sorted:
        c = int(c)
        v = X[:, c].astype(np.float64)

        redundant = False
        for v2 in picked_series:
            if corr_abs(v, v2) >= float(corr_thr):
                redundant = True
                break
        if redundant:
            continue

        if global_corr_prune and global_series:
            for vg in global_series:
                if corr_abs(v, vg) >= float(corr_thr):
                    redundant = True
                    break
            if redundant:
                continue

        picked.append(c)
        picked_series.append(v)
        if len(picked) >= k:
            break
    return picked


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--root", type=str, default=".")
    ap.add_argument("--outdir", type=str, default="step3_global_out_150")

    # step2
    ap.add_argument("--step2_parent", type=str, default="step2")      # ✅ 你现在是 step2/step2_output*
    ap.add_argument("--step2_glob", type=str, default="step2_output*")

    # ✅ ONLY change: energy from ONE sorted csv
    ap.add_argument("--sorted_energy_csv", type=str, default="sorted_energies_ALL.csv")
    ap.add_argument("--sorted_name_col", type=str, default="name")
    ap.add_argument("--sorted_energy_col", type=str, default="energy")
    ap.add_argument("--sorted_topk", type=int, default=500)           # ✅ 你要前500

    # lowE subset (kept for compatibility; but we will treat matched set as already-lowE)
    ap.add_argument("--lowE_topk", type=int, default=500)
    ap.add_argument("--lowE_quantile", type=float, default=0.20)  # fallback if topk not used

    # selection target + quotas
    ap.add_argument("--target_dim", type=int, default=150)
    ap.add_argument("--kind_quota", type=str, default="PI:45,Betti:20,APF:20,Scalars:25,Hierarchy:40,PL:0")
    ap.add_argument("--bucket_quota", type=str, default="constraints:20,energy:130,coverage:0")

    # gates / eps
    ap.add_argument("--sparsity_thr", type=float, default=0.05)
    ap.add_argument("--pi_abs_eps", type=float, default=0.0)
    ap.add_argument("--pi_rel_eps", type=float, default=1e-2)
    ap.add_argument("--nz_eps_curve", type=float, default=1e-10)
    ap.add_argument("--nz_eps_scalar", type=float, default=1e-12)

    ap.add_argument("--score_eps", type=float, default=1e-12)
    ap.add_argument("--std_floor_abs", type=float, default=1e-6)
    ap.add_argument("--std_floor_rel", type=float, default=1e-2)

    ap.add_argument("--q_const", type=float, default=0.01)
    ap.add_argument("--inv_nz_min", type=float, default=0.95)
    ap.add_argument("--inv_mu_abs_min", type=float, default=0.0)
    ap.add_argument("--inv_mu_abs_quantile", type=float, default=0.50)

    # redundancy
    ap.add_argument("--corr_thr_kind", type=float, default=0.95)
    ap.add_argument("--global_corr_prune", action="store_true")

    # metrics
    ap.add_argument("--compute_pearson", action="store_true")
    ap.add_argument("--compute_mi", action="store_true")
    ap.add_argument("--mi_weight", type=float, default=0.25)

    # output
    ap.add_argument("--make_excel", action="store_true")

    args = ap.parse_args()

    ROOT = args.root
    OUTDIR = os.path.join(ROOT, args.outdir)
    ensure_dir(OUTDIR)

    # Parse quotas
    kind_quota = parse_kv_int_list(args.kind_quota)
    bucket_quota = parse_kv_int_list(args.bucket_quota)

    validate_sum_quota(args.target_dim, kind_quota, "kind_quota")
    validate_sum_quota(args.target_dim, bucket_quota, "bucket_quota")

    # ✅ ONLY CHANGED: Load energy map from ONE sorted csv (topK lowest)
    sorted_csv_path = os.path.join(ROOT, args.sorted_energy_csv)
    energies, df_top, dup = load_sorted_energy_topk(
        csv_path=sorted_csv_path,
        name_col=args.sorted_name_col,
        energy_col=args.sorted_energy_col,
        topk=args.sorted_topk
    )
    df_top.to_csv(os.path.join(OUTDIR, f"sorted_lowE_top{args.sorted_topk}.csv"), index=False)
    print(f"[Energy] Loaded {sorted_csv_path}; selected top{args.sorted_topk} lowest energies; unique canonical={len(energies)}")

    # Discover step2 dirs (NOTE: step2_parent/step2_output*)
    step2_parent = os.path.join(ROOT, args.step2_parent)
    step2_dirs = sorted([d for d in glob.glob(os.path.join(step2_parent, args.step2_glob)) if os.path.isdir(d)])
    if not step2_dirs:
        raise RuntimeError(f"No step2 folders matched: {os.path.join(step2_parent, args.step2_glob)}")

    # Pool all structures by meta-layout signature (must not mix)
    groups = defaultdict(list)  # sig -> list of (sd, fp, mp, raw_tag)
    for step2 in step2_dirs:
        for sd in iter_structure_dirs(step2):
            fp = os.path.join(sd, "features.npy")
            mp = os.path.join(sd, "features_meta.json")
            try:
                meta = read_json(mp)
            except Exception:
                continue
            sig = signature_from_meta(meta)
            tag = meta.get("tag", None)
            if tag is None:
                tag = os.path.basename(sd)
            tag = str(tag).strip()
            groups[sig].append((sd, fp, mp, tag))

    if not groups:
        raise RuntimeError("No structures found with features.npy + features_meta.json")

    # Choose the largest meta-layout group by default (most common layout)
    sig_sorted = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)
    sig0, items = sig_sorted[0]
    if len(sig_sorted) > 1:
        print("[WARN] Multiple meta-layout groups found. Using the largest one.")
        for i, (s, it) in enumerate(sig_sorted[:5], 1):
            print(f"  group#{i}: N={len(it)} signature_hash={hash(s)}")

    meta0 = read_json(items[0][2])
    D = int(meta0["total_dim"])
    feat_names = build_feature_names(meta0)
    type_indices = build_type_indices(meta0)

    print(f"[Step2] Using dominant meta-layout group: N_structures={len(items)}, D={D}")

    # Load X and match energies (NOW energies only contains topK lowest from sorted csv)
    X_all = []
    E_all = []
    tags_raw = []
    tags_can = []
    missing = []

    for (sd, fp, mp, tag) in items:
        x = np.load(fp).astype(np.float64).reshape(-1)
        if x.size != D:
            raise RuntimeError(f"Dim mismatch in {sd}: got {x.size}, expected {D}")
        raw = str(tag).strip()
        can = canonical_id(raw)

        e = energies.get(can, None)
        if e is None:
            missing.append((raw, can))
            continue

        X_all.append(x)
        E_all.append(float(e))
        tags_raw.append(raw)
        tags_can.append(can)

    if len(X_all) < 20:
        diag_path = os.path.join(OUTDIR, "ENERGY_MATCH_DIAG_global.txt")
        with open(diag_path, "w", encoding="utf-8") as f:
            f.write(f"[DIAG] matched={len(X_all)} / total={len(items)}\n\n")
            f.write(f"sorted_csv={sorted_csv_path}, sorted_topk={args.sorted_topk}, unique_energy_keys={len(energies)}\n\n")
            f.write("Example missing (raw -> canonical):\n")
            for rr, cc in missing[:200]:
                f.write(f"  {rr} -> {cc}\n")
            f.write("\nExample energy keys (canonical):\n")
            for k in list(energies.keys())[:200]:
                f.write(f"  {k}\n")
            f.write("\nConclusion: energy match too low. Compare canonical formats above.\n")
        raise RuntimeError(f"Too few matched energies: {len(X_all)}. See {diag_path}")

    X_all = nan_guard(np.vstack(X_all))
    E_all = np.asarray(E_all, dtype=np.float64)

    print(f"[Match] Matched structures within sorted_top{args.sorted_topk}: {X_all.shape[0]} / {len(energies)} energy keys (missing {len(missing)})")

    # Global low-energy subset (UNCHANGED LOGIC)
    order = np.argsort(E_all)
    if args.lowE_topk and args.lowE_topk > 0:
        k = min(int(args.lowE_topk), len(order))
        low_idx = order[:k]
    else:
        thr = float(np.quantile(E_all, float(args.lowE_quantile)))
        low_idx = np.where(E_all <= thr)[0]
        if low_idx.size < 10:
            low_idx = order[:min(100, len(order))]

    X_low = X_all[low_idx]
    E_low = E_all[low_idx]
    tags_low_raw = [tags_raw[i] for i in low_idx.tolist()]
    tags_low_can = [tags_can[i] for i in low_idx.tolist()]

    print(f"[LowE] N_low={X_low.shape[0]} | Energy min/median/max = "
          f"{np.min(E_low):.6f} / {np.median(E_low):.6f} / {np.max(E_low):.6f}")

    # Save lowE energies for sanity
    dfE = pd.DataFrame({"tag_raw": tags_low_raw, "tag_canonical": tags_low_can, "Energy": E_low})
    dfE.to_csv(os.path.join(OUTDIR, "energies_lowE_global.csv"), index=False)

    with open(os.path.join(OUTDIR, "tags_lowE_raw_global.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(tags_low_raw))
    with open(os.path.join(OUTDIR, "tags_lowE_canonical_global.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(tags_low_can))

    # Bucket allocation per kind
    bucket_per_kind = allocate_bucket_per_kind(kind_quota, bucket_quota, args.target_dim)

    # Precompute per-kind stats on lowE
    probe_lines = []
    kind_cache = {}

    for kind, idx in type_indices.items():
        if kind not in kind_quota:
            continue
        idx = np.array(idx, dtype=int)
        if idx.size == 0 or kind_quota.get(kind, 0) <= 0:
            continue

        Xk = X_low[:, idx]
        if kind == "PI":
            nzr = compute_nz_ratio_pi_rowwise(Xk, args.pi_abs_eps, args.pi_rel_eps)
            nz_desc = f"PI row-wise (abs={args.pi_abs_eps:g}, rel={args.pi_rel_eps:g})"
        else:
            nz_eps = args.nz_eps_curve if kind in ("Betti", "APF", "PL") else args.nz_eps_scalar
            nzr = compute_nz_ratio_generic(Xk, nz_eps)
            nz_desc = f"nz_eps={nz_eps:.1e}"

        mu, std, var, score, std_floor = robust_mu_std_score(
            Xk, args.score_eps, args.std_floor_abs, args.std_floor_rel
        )

        is_inv, var_thr, mu_floor = detect_invariants(
            mu=mu, var=var, nzr=nzr,
            q_const=args.q_const,
            inv_nz_min=args.inv_nz_min,
            inv_mu_abs_min=args.inv_mu_abs_min,
            inv_mu_abs_quantile=args.inv_mu_abs_quantile
        )

        keep_sparsity = (nzr >= float(args.sparsity_thr))
        idx_after = idx[keep_sparsity]
        Xk_after = X_low[:, idx_after] if idx_after.size else np.zeros((X_low.shape[0], 0), dtype=np.float64)

        # Spearman + optional Pearson/MI only on sparsity-kept set
        sp = np.zeros((idx_after.size,), dtype=np.float64)
        pr = np.zeros((idx_after.size,), dtype=np.float64) if args.compute_pearson else None
        for j in range(idx_after.size):
            c = int(idx_after[j])
            sp[j] = spearman_corr_fast(X_low[:, c], E_low)
            if args.compute_pearson:
                pr[j] = pearson_corr(X_low[:, c], E_low)

        mi = None
        if args.compute_mi and idx_after.size > 0:
            mi = compute_mi_if_enabled(Xk_after, E_low)

        kind_cache[kind] = {
            "idx_all": idx,
            "nzr_all": nzr,
            "mu_all": mu,
            "std_all": std,
            "var_all": var,
            "score_all": score,
            "std_floor": std_floor,
            "is_inv_all": is_inv,
            "var_thr": var_thr,
            "mu_floor": mu_floor,
            "keep_sparsity": keep_sparsity,
            "idx_after": idx_after,
            "sp_after": sp,
            "pr_after": pr,
            "mi_after": mi,
            "nz_desc": nz_desc,
        }

        probe_lines.append(
            f"{kind}: cols={idx.size}, {nz_desc}, std_floor={std_floor:.3e}, "
            f"nz_ratio min/med/max={float(np.min(nzr)):.4f}/{float(np.median(nzr)):.4f}/{float(np.max(nzr)):.4f}, "
            f"keep@thr({args.sparsity_thr})={int(keep_sparsity.sum())}/{idx.size}, "
            f"invariants={int(is_inv.sum())}"
        )

    with open(os.path.join(OUTDIR, "probe_stats_global.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(probe_lines) + "\n")

    # Global selection (hard kind-quota)
    selected_cols_global = []
    selected_set_global = set()

    selected_rows = []
    quota_rows = []

    for kind in ["PI", "Betti", "APF", "Scalars", "Hierarchy", "PL"]:
        qk = int(kind_quota.get(kind, 0))
        if qk <= 0:
            continue
        if kind not in kind_cache:
            raise RuntimeError(f"Kind '{kind}' quota={qk} but no features found for this kind in meta.")
        kc = kind_cache[kind]

        bk = bucket_per_kind.get(kind, {"constraints": 0, "energy": qk, "coverage": 0})
        needC = int(bk["constraints"])
        needE = int(bk["energy"])
        needV = int(bk["coverage"])
        # enforce sum equals qk
        drift = qk - (needC + needE + needV)
        if drift != 0:
            needE += drift

        idx_all = kc["idx_all"]
        nzr_all = kc["nzr_all"]
        mu_all = kc["mu_all"]
        std_all = kc["std_all"]
        var_all = kc["var_all"]
        score_all = kc["score_all"]
        is_inv_all = kc["is_inv_all"]

        # --- constraints stage (invariants)
        inv_cols = idx_all[is_inv_all & (nzr_all >= float(args.inv_nz_min))]
        constraints_picked = []
        if inv_cols.size > 0 and needC > 0:
            pos_all = {int(c): j for j, c in enumerate(idx_all.tolist())}
            abs_mu = np.array([abs(mu_all[pos_all[int(c)]]) for c in inv_cols], dtype=np.float64)
            var_inv = np.array([var_all[pos_all[int(c)]] for c in inv_cols], dtype=np.float64)
            rank = abs_mu / (var_inv + 1e-12)
            order = np.argsort(-rank)
            for c in inv_cols[order].tolist():
                c = int(c)
                if c in selected_set_global:
                    continue
                # global corr prune (optional) even for constraints
                if args.global_corr_prune and selected_cols_global:
                    v = X_low[:, c]
                    too_corr = False
                    for cg in selected_cols_global:
                        if corr_abs(v, X_low[:, int(cg)]) >= float(args.corr_thr_kind):
                            too_corr = True
                            break
                    if too_corr:
                        continue
                constraints_picked.append(c)
                if len(constraints_picked) >= needC:
                    break

        # Add constraints to global
        for c in constraints_picked:
            selected_cols_global.append(int(c))
            selected_set_global.add(int(c))

        # --- energy stage (Spearman + optional MI)
        energy_picked = []
        idx_after = kc["idx_after"]
        if idx_after.size > 0 and needE > 0:
            # exclude invariants + already selected
            inv_set = set(idx_all[is_inv_all].tolist())
            cand = np.array([int(c) for c in idx_after.tolist()
                             if int(c) not in inv_set and int(c) not in selected_set_global], dtype=int)
            if cand.size > 0:
                # map positions in idx_after
                pos_after = {int(c): j for j, c in enumerate(idx_after.tolist())}
                sp_after = kc["sp_after"]
                base = np.array([abs(sp_after[pos_after[int(c)]]) for c in cand], dtype=np.float64)

                # optional MI
                if args.compute_mi and kc["mi_after"] is not None:
                    mi_after = kc["mi_after"]
                    mi_vals = np.array([mi_after[pos_after[int(c)]] for c in cand], dtype=np.float64)
                    if mi_vals.size and float(np.max(mi_vals)) > 1e-12:
                        mi_norm = mi_vals / float(np.max(mi_vals))
                        base = base + float(args.mi_weight) * mi_norm

                energy_picked = greedy_pick(
                    cols=cand,
                    scores=base,
                    X=X_low,
                    k=needE,
                    corr_thr=float(args.corr_thr_kind),
                    picked_cols_global=selected_cols_global,
                    global_corr_prune=bool(args.global_corr_prune)
                )

        for c in energy_picked:
            selected_cols_global.append(int(c))
            selected_set_global.add(int(c))

        # --- coverage stage
        coverage_picked = []
        remain = qk - (len(constraints_picked) + len(energy_picked))
        needV = max(needV, remain)
        if needV > 0:
            idx_after = kc["idx_after"]
            cand = np.array([int(c) for c in idx_after.tolist()
                             if int(c) not in selected_set_global], dtype=int)
            if cand.size > 0:
                pos_all = {int(c): j for j, c in enumerate(idx_all.tolist())}
                var_c = np.array([var_all[pos_all[int(c)]] for c in cand], dtype=np.float64)
                nzr_c = np.array([nzr_all[pos_all[int(c)]] for c in cand], dtype=np.float64)
                nzr_clip = np.clip(nzr_c, float(args.sparsity_thr), 1.0)
                score_cov = var_c * nzr_clip
                coverage_picked = greedy_pick(
                    cols=cand,
                    scores=score_cov,
                    X=X_low,
                    k=needV,
                    corr_thr=float(args.corr_thr_kind),
                    picked_cols_global=selected_cols_global,
                    global_corr_prune=bool(args.global_corr_prune)
                )

        for c in coverage_picked:
            selected_cols_global.append(int(c))
            selected_set_global.add(int(c))

        # Trim within-kind to exactly qk if overshoot
        kind_set = set(idx_all.tolist())
        kind_cols = [c for c in selected_cols_global if int(c) in kind_set]
        if len(kind_cols) > qk:
            to_remove = set(kind_cols[qk:])
            selected_cols_global = [c for c in selected_cols_global if int(c) not in to_remove]
            selected_set_global = set(selected_cols_global)

        quota_rows.append({
            "kind": kind,
            "quota_kind": qk,
            "bucket_constraints": int(bk["constraints"]),
            "bucket_energy": int(bk["energy"]),
            "bucket_coverage": int(bk["coverage"]),
            "picked_constraints": len(constraints_picked),
            "picked_energy": len(energy_picked),
            "picked_coverage": len(coverage_picked),
            "total_picked_kind": len([c for c in selected_cols_global if int(c) in kind_set]),
            "n_total_cols_kind": int(idx_all.size),
            "n_after_sparsity": int(kc["idx_after"].size),
            "n_invariants": int(kc["is_inv_all"].sum()),
            "mu_floor": float(kc["mu_floor"]),
            "var_thr": float(kc["var_thr"]),
        })

        print(f"[Select] {kind}: quota={qk} picked={quota_rows[-1]['total_picked_kind']} "
              f"(C/E/V={len(constraints_picked)}/{len(energy_picked)}/{len(coverage_picked)})")

    # Final sanity: exactly target_dim
    if len(selected_cols_global) != int(args.target_dim):
        if len(selected_cols_global) < int(args.target_dim):
            need = int(args.target_dim) - len(selected_cols_global)
            cand = []
            score = []
            for kind, qk in kind_quota.items():
                if qk <= 0 or kind not in kind_cache:
                    continue
                kc = kind_cache[kind]
                for c in kc["idx_after"].tolist():
                    c = int(c)
                    if c in selected_set_global:
                        continue
                    pos_after = {int(cc): j for j, cc in enumerate(kc["idx_after"].tolist())}
                    sp = kc["sp_after"]
                    sc = abs(sp[pos_after[c]]) if c in pos_after else 0.0
                    cand.append(c)
                    score.append(sc)
            if cand:
                cand = np.array(cand, dtype=int)
                score = np.array(score, dtype=np.float64)
                fill = greedy_pick(
                    cols=cand,
                    scores=score,
                    X=X_low,
                    k=need,
                    corr_thr=float(args.corr_thr_kind),
                    picked_cols_global=selected_cols_global,
                    global_corr_prune=bool(args.global_corr_prune)
                )
                for c in fill:
                    selected_cols_global.append(int(c))
                    selected_set_global.add(int(c))

        selected_cols_global = selected_cols_global[:int(args.target_dim)]
        selected_set_global = set(selected_cols_global)

    if len(selected_cols_global) != int(args.target_dim):
        raise RuntimeError(f"Final selected dims = {len(selected_cols_global)} != target_dim={args.target_dim}")

    indices = np.array(selected_cols_global, dtype=np.int32)

    # Save global indices + names
    np.save(os.path.join(OUTDIR, "indices_selected_global.npy"), indices)
    with open(os.path.join(OUTDIR, "indices_selected_global.txt"), "w", encoding="utf-8") as f:
        for c in indices.tolist():
            f.write(str(int(c)) + "\n")

    with open(os.path.join(OUTDIR, "feature_names_selected_global.txt"), "w", encoding="utf-8") as f:
        for c in indices.tolist():
            f.write(feat_names[int(c)] + "\n")

    # Build selected_features_global.csv
    rows = []
    for c in indices.tolist():
        c = int(c)
        kind = "Unknown"
        for k, idx in type_indices.items():
            if c in set(idx.tolist()):
                kind = k
                break

        v = X_low[:, c]
        nzr = float(np.mean(np.abs(v) > 1e-15))
        mu = float(np.mean(v))
        std = float(np.std(v))
        sp = float(spearman_corr_fast(v, E_low))
        pr = float(pearson_corr(v, E_low)) if args.compute_pearson else 0.0

        row = {
            "kind": kind,
            "global_col": c,
            "feature_name": feat_names[c],
            "nonzero_ratio_lowE": nzr,
            "mean_lowE": mu,
            "std_lowE": std,
            "spearman_r_energy_lowE": sp,
        }
        if args.compute_pearson:
            row["pearson_r_energy_lowE"] = pr
        rows.append(row)

    df_sel = pd.DataFrame(rows)
    df_sel["_abs_sp"] = df_sel["spearman_r_energy_lowE"].abs()
    df_sel = df_sel.sort_values(["kind", "_abs_sp"], ascending=[True, False]).drop(columns=["_abs_sp"])
    df_sel.to_csv(os.path.join(OUTDIR, "selected_features_global.csv"), index=False)

    # Save quota report
    df_q = pd.DataFrame(quota_rows)
    df_q.to_csv(os.path.join(OUTDIR, "quota_report_global.csv"), index=False)

    # Save X_selected_lowE_global.npy for sanity
    X_selected = X_low[:, indices].astype(np.float32)
    np.save(os.path.join(OUTDIR, "X_selected_lowE_global.npy"), X_selected)

    # Optional Excel outputs
    if args.make_excel:
        x1 = os.path.join(OUTDIR, "selected_features_global.xlsx")
        x2 = os.path.join(OUTDIR, "quota_report_global.xlsx")
        with pd.ExcelWriter(x1, engine="openpyxl") as w:
            df_sel.to_excel(w, sheet_name="selected_features", index=False)
        with pd.ExcelWriter(x2, engine="openpyxl") as w:
            df_q.to_excel(w, sheet_name="quota_report", index=False)

    # Save a global report JSON
    report = {
        "matched_structures_total": int(X_all.shape[0]),
        "meta_layout_group_used_size": int(len(items)),
        "feature_dim_D": int(D),
        "sorted_energy_csv": str(sorted_csv_path),
        "sorted_topk": int(args.sorted_topk),
        "lowE_topk": int(args.lowE_topk),
        "N_low": int(X_low.shape[0]),
        "Energy_low_min": float(np.min(E_low)),
        "Energy_low_median": float(np.median(E_low)),
        "Energy_low_max": float(np.max(E_low)),
        "target_dim": int(args.target_dim),
        "kind_quota": kind_quota,
        "bucket_quota": bucket_quota,
        "bucket_per_kind": bucket_per_kind,
        "sparsity_thr": float(args.sparsity_thr),
        "pi_abs_eps": float(args.pi_abs_eps),
        "pi_rel_eps": float(args.pi_rel_eps),
        "nz_eps_curve": float(args.nz_eps_curve),
        "nz_eps_scalar": float(args.nz_eps_scalar),
        "q_const": float(args.q_const),
        "inv_nz_min": float(args.inv_nz_min),
        "inv_mu_abs_quantile": float(args.inv_mu_abs_quantile),
        "corr_thr_kind": float(args.corr_thr_kind),
        "global_corr_prune": bool(args.global_corr_prune),
        "compute_mi": bool(args.compute_mi),
        "compute_pearson": bool(args.compute_pearson),
        "mi_weight": float(args.mi_weight),
    }
    write_json(os.path.join(OUTDIR, "global_step3_report.json"), report)

    print("\n✅ DONE (GLOBAL ONE-SHOT 150-D, energy from sorted_energies_ALL.csv)")
    print(f"Outdir: {OUTDIR}")
    print("Key files:")
    print("  - indices_selected_global.npy / .txt")
    print("  - selected_features_global.csv")
    print("  - feature_names_selected_global.txt")
    print("  - quota_report_global.csv")
    print("  - X_selected_lowE_global.npy (sanity)")
    print("  - energies_lowE_global.csv (sanity)")
    print("  - sorted_lowE_topK.csv (sanity)")

if __name__ == "__main__":
    main()

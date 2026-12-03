# -*- coding: utf-8 -*-

from __future__ import annotations  # MUST be first import

import os
import re
import json
import math
import csv
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np

# ---- deps check ----
try:
    import gudhi as gd
except Exception as e:
    raise ImportError("Need gudhi. Install: pip install gudhi") from e

try:
    from ase.io import read as ase_read
    from ase.data import covalent_radii, atomic_numbers
except Exception as e:
    raise ImportError("Need ASE. Install: pip install ase") from e


# =========================
# Utilities
# =========================

def ensure_dir(d: str) -> None:
    os.makedirs(d, exist_ok=True)

def safe_tag(name: str) -> str:
    name = os.path.basename(name)
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^A-Za-z0-9_\-\.]+", "_", name)
    return name

def write_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def read_structure(path: str):
    """
    ASE supports POSCAR/CONTCAR, CIF, XYZ, etc.
    """
    atoms = ase_read(path)
    return atoms

def symbols_from_atoms(atoms) -> List[str]:
    return list(atoms.get_chemical_symbols())

def positions_from_atoms(atoms) -> np.ndarray:
    return np.array(atoms.get_positions(), dtype=float)

def cell_from_atoms(atoms) -> np.ndarray:
    # (3,3), rows are lattice vectors in ASE
    return np.array(atoms.get_cell().array, dtype=float)

def pbc_from_atoms(atoms) -> np.ndarray:
    return np.array(atoms.get_pbc(), dtype=bool)

def cell_lengths(cell: np.ndarray) -> Tuple[float, float, float]:
    a = float(np.linalg.norm(cell[0]))
    b = float(np.linalg.norm(cell[1]))
    c = float(np.linalg.norm(cell[2]))
    return a, b, c

def covalent_radius_for_symbol(sym: str) -> float:
    Z = atomic_numbers.get(sym, None)
    if Z is None:
        raise ValueError(f"Unknown element symbol for covalent radius: {sym}")
    r = float(covalent_radii[Z])
    if not np.isfinite(r) or r <= 1e-8:
        raise ValueError(f"Covalent radius not available / invalid for {sym}: {r}")
    return r


# =========================
# triclinic-safe shortest translation (FIXED: return argmin too)
# =========================

def shortest_lattice_translation_info(cell: np.ndarray, search_range: int = 2) -> Tuple[float, Tuple[int, int, int]]:
    """
    Brute search integer combinations of lattice vectors:
        v = i*a + j*b + k*c
    with i,j,k in [-search_range, ..., +search_range], excluding (0,0,0).

    Returns:
      best_L: shortest non-zero translation length (Å)
      (i_best, j_best, k_best): integer coefficients achieving best_L

    This fixes the critical bug:
      radar (Lmin) and construction (supercell layers) must be consistent.
    """
    a_vec, b_vec, c_vec = cell[0], cell[1], cell[2]

    best_L = np.inf
    best_ijk = (1, 0, 0)  # fallback (means at least 1 layer in a)

    for i in range(-search_range, search_range + 1):
        for j in range(-search_range, search_range + 1):
            for k in range(-search_range, search_range + 1):
                if i == 0 and j == 0 and k == 0:
                    continue
                v = i * a_vec + j * b_vec + k * c_vec
                L = float(np.linalg.norm(v))
                if L > 1e-12 and L < best_L:
                    best_L = L
                    best_ijk = (int(i), int(j), int(k))

    if not np.isfinite(best_L) or best_L == np.inf:
        a, b, c = cell_lengths(cell)
        best_L = float(min(a, b, c))
        best_ijk = (1, 0, 0)

    return best_L, best_ijk


# =========================
# Channelization
# =========================

def build_pair_channels(symbols: List[str],
                        restrict_pairs: Optional[List[Tuple[str, str]]] = None,
                        min_points: int = 6) -> Dict[str, np.ndarray]:
    """
    Pair channels: A-A, A|B ...
    Each channel is the union of atoms belonging to the involved elements.
    """
    uniq = sorted(set(symbols))
    elem2idx = {el: np.array([i for i, s in enumerate(symbols) if s == el], dtype=int) for el in uniq}

    pairs = []
    if restrict_pairs is None:
        for i, a in enumerate(uniq):
            for b in uniq[i:]:
                pairs.append((a, b))
    else:
        norm = []
        for a, b in restrict_pairs:
            norm.append((a, b) if a <= b else (b, a))
        pairs = sorted(set(norm))

    channels: Dict[str, np.ndarray] = {}
    for a, b in pairs:
        if a not in elem2idx or b not in elem2idx:
            continue
        if a == b:
            idx = elem2idx[a]
            name = f"{a}-{a}"
        else:
            idx = np.unique(np.concatenate([elem2idx[a], elem2idx[b]]))
            name = f"{a}|{b}"
        if idx.size >= min_points:
            channels[name] = idx

    return channels

def parse_pairs(s: str) -> Optional[List[Tuple[str, str]]]:
    """
    "O-O,O-Ti,Ti-Ti" -> [("O","O"), ("O","Ti"), ("Ti","Ti")]
    """
    s = (s or "").strip()
    if not s:
        return None
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = [x.strip() for x in tok.split("-", 1)]
        elif "|" in tok:
            a, b = [x.strip() for x in tok.split("|", 1)]
        else:
            raise ValueError(f"Cannot parse pair token: {tok}")
        out.append((a, b))
    return out


# =========================
# Weighted Alpha: geometry + supercell  (FIXED: adaptive layers)
# =========================

def compute_alpha_max_and_supercell(cell: np.ndarray,
                                    symbols_channel: List[str],
                                    R_target: float,
                                    delta: float,
                                    lattice_search_range: int = 2) -> Dict[str, object]:
    """
    Decide alpha_max (Å^2) and supercell replication for weighted alpha + PBC via expansion.

    Definitions:
      - R_target is the MAX PHYSICAL ball radius (Å).
      - For weighted alpha filtration, physical radius for element i:
            R_i(alpha) = sqrt(alpha + r_i^2)
        hence upper bound using r_max:
            Rmax(alpha) = sqrt(alpha + r_max^2)
      - Therefore target alpha:
            alpha_target = max(R_target^2 - r_max^2, eps)

    Hard constraint to suppress boundary artifacts:
      Rmax(alpha_max) <= Lmin_eff/2 - delta
    where Lmin_eff is the shortest lattice translation length (triclinic-safe).

    ✅ Critical fix:
      We also return argmin (i_best,j_best,k_best) achieving Lmin_eff,
      and choose layers so that this nearest image is actually constructed:
        na >= |i_best|, nb >= |j_best|, nc >= |k_best|
      (combined with geometric layer need).

    Return dict includes:
      alpha_max, Rmax, r_max, Lmin_eff, reps (nx,ny,nz), layers (na,nb,nc),
      plus debug info for the triclinic argmin.
    """
    a, b, c = cell_lengths(cell)

    # (1) triclinic-safe Lmin + where it occurs
    Lmin_eff, (i_best, j_best, k_best) = shortest_lattice_translation_info(
        cell, search_range=lattice_search_range
    )

    radii = np.array([covalent_radius_for_symbol(s) for s in symbols_channel], dtype=float)
    r_max = float(np.max(radii))

    cap = (Lmin_eff / 2.0 - delta)
    if cap <= 0:
        raise ValueError(
            f"Invalid delta={delta:.3f}: Lmin_eff/2 - delta <= 0 "
            f"(Lmin_eff={Lmin_eff:.3f}, |a|={a:.3f},|b|={b:.3f},|c|={c:.3f})"
        )

    alpha_cap = cap * cap - r_max * r_max  # Å^2
    if alpha_cap <= 0:
        raise ValueError(
            f"Box too small for weighted-alpha hard constraint: "
            f"(Lmin_eff/2 - delta)^2 - r_max^2 <= 0. "
            f"Lmin_eff={Lmin_eff:.3f}, delta={delta:.3f}, r_max={r_max:.3f}."
        )

    eps = 1e-12
    alpha_target = float(max(R_target * R_target - r_max * r_max, eps))
    alpha_max = float(min(alpha_target, alpha_cap))
    Rmax = float(math.sqrt(alpha_max + r_max * r_max))

    # (2) geometric layer need (conservative lower bound for coverage)
    na_geom = int(math.ceil(Rmax / a)) if a > 1e-12 else 1
    nb_geom = int(math.ceil(Rmax / b)) if b > 1e-12 else 1
    nc_geom = int(math.ceil(Rmax / c)) if c > 1e-12 else 1

    # (3) radar layer need: ensure the nearest-image translation is buildable
    na_radar = abs(int(i_best))
    nb_radar = abs(int(j_best))
    nc_radar = abs(int(k_best))

    # (4) final adaptive layers
    na = max(1, na_geom, na_radar)
    nb = max(1, nb_geom, nb_radar)
    nc = max(1, nc_geom, nc_radar)

    reps = (2 * na + 1, 2 * nb + 1, 2 * nc + 1)

    return {
        "alpha_max": alpha_max,
        "Rmax": Rmax,
        "r_max": r_max,
        "Lmin_eff": Lmin_eff,
        "cell_lengths": (a, b, c),
        "layers": (na, nb, nc),
        "reps": reps,
        "lattice_search_range": lattice_search_range,
        "alpha_target": alpha_target,
        "alpha_cap": float(alpha_cap),

        # debug / audit
        "Lmin_argmin_ijk": [int(i_best), int(j_best), int(k_best)],
        "geom_layers": [int(na_geom), int(nb_geom), int(nc_geom)],
        "radar_layers": [int(na_radar), int(nb_radar), int(nc_radar)],
    }

def build_supercell_points_and_weights(pos: np.ndarray,
                                       symbols: List[str],
                                       cell: np.ndarray,
                                       layers: Tuple[int, int, int],
                                       use_covalent_radii: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Expand points into a (2na+1)x(2nb+1)x(2nc+1) supercell.
    weights are w_i = r_i^2 for each replicated point.
    """
    na, nb, nc = layers
    a_vec, b_vec, c_vec = cell[0], cell[1], cell[2]

    if use_covalent_radii:
        r = np.array([covalent_radius_for_symbol(s) for s in symbols], dtype=float)
    else:
        raise ValueError("Only covalent radii mode is implemented in this script.")
    w = r * r

    pts_list = []
    w_list = []

    for ia in range(-na, na + 1):
        shift_a = ia * a_vec
        for ib in range(-nb, nb + 1):
            shift_b = ib * b_vec
            for ic in range(-nc, nc + 1):
                shift = shift_a + shift_b + ic * c_vec
                pts_list.append(pos + shift)
                w_list.append(w)

    P = np.vstack(pts_list).astype(np.float64)
    W = np.concatenate(w_list).astype(np.float64)
    return P, W


# =========================
# PD computation: Weighted AlphaComplex
# =========================

def compute_pd_weighted_alpha(points: np.ndarray,
                              weights: np.ndarray,
                              max_dim: int,
                              alpha_max: float) -> Dict[int, np.ndarray]:
    """
    Gudhi AlphaComplex with weights (power distance / weighted alpha).
    Filtration values are in Å^2 (length squared).
    Return dict: dim -> (M,2) birth/death, with inf removed.
    """
    ac = gd.AlphaComplex(points=points, weights=weights)
    st = ac.create_simplex_tree(max_alpha_square=alpha_max)

    st.persistence()

    diag: Dict[int, np.ndarray] = {}
    for dim in range(max_dim + 1):
        pts = st.persistence_intervals_in_dimension(dim)
        pts = np.array(pts, dtype=float) if pts is not None else np.zeros((0, 2), dtype=float)
        if pts.size > 0:
            pts = pts[np.isfinite(pts[:, 1])]
        diag[dim] = pts
    return diag


# =========================
# Hierarchy: interval nesting tree
# =========================

@dataclass
class HierNode:
    idx: int
    birth: float
    death: float
    persistence: float
    parent: int  # -1 if root
    children: List[int]
    depth: int

def build_interval_nesting_tree(pairs: np.ndarray,
                               eps: float = 1e-9,
                               top_k: Optional[int] = None) -> List[HierNode]:
    if pairs is None or pairs.size == 0:
        return []

    b = pairs[:, 0].astype(float)
    d = pairs[:, 1].astype(float)
    pers = d - b
    n0 = pairs.shape[0]

    keep = np.arange(n0, dtype=int)
    if top_k is not None and n0 > top_k:
        keep = np.argsort(-pers)[:top_k]
        keep = np.sort(keep)
        b = b[keep]
        d = d[keep]
        pers = pers[keep]

    n = b.shape[0]
    order = np.lexsort((-d, b))
    b_s = b[order]
    d_s = d[order]

    parent_s = np.full(n, -1, dtype=int)
    children_s: List[List[int]] = [[] for _ in range(n)]

    for j in range(n):
        bj, dj = b_s[j], d_s[j]
        best = -1
        best_span = np.inf
        for i in range(j):
            if (b_s[i] <= bj + eps) and (d_s[i] >= dj - eps):
                span = d_s[i] - b_s[i]
                if span < best_span:
                    best_span = span
                    best = i
        parent_s[j] = best

    for j in range(n):
        p = parent_s[j]
        if p != -1:
            children_s[p].append(j)

    depth_s = np.ones(n, dtype=int)
    for j in range(n):
        dep = 1
        cur = j
        while parent_s[cur] != -1:
            dep += 1
            cur = parent_s[cur]
        depth_s[j] = dep

    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n)

    nodes: List[HierNode] = []
    for local_i in range(n):
        i_s = inv_order[local_i]
        p_s = parent_s[i_s]
        parent_local = -1 if p_s == -1 else order[p_s]
        child_local = [order[c] for c in children_s[i_s]]
        nodes.append(HierNode(
            idx=int(local_i),
            birth=float(b[local_i]),
            death=float(d[local_i]),
            persistence=float(pers[local_i]),
            parent=int(parent_local) if parent_local != -1 else -1,
            children=[int(x) for x in child_local],
            depth=int(depth_s[i_s]),
        ))
    return nodes

def compute_hierarchy_stats(nodes: List[HierNode]) -> Dict[str, float]:
    if not nodes:
        return {
            "n_features": 0,
            "total_persistence": 0.0,
            "mean_persistence": 0.0,
            "max_persistence": 0.0,
            "mean_children": 0.0,
            "var_children": 0.0,
            "max_depth": 0.0,
            "mean_depth": 0.0,
            "leaf_fraction": 0.0,
            "root_fraction": 0.0,
            "scale_ratio_mean": 0.0,
        }

    pers = np.array([n.persistence for n in nodes], dtype=float)
    child_counts = np.array([len(n.children) for n in nodes], dtype=float)
    depths = np.array([n.depth for n in nodes], dtype=float)

    n_total = len(nodes)
    n_roots = sum(1 for n in nodes if n.parent == -1)
    n_leaves = sum(1 for n in nodes if len(n.children) == 0)

    ratios = []
    for n in nodes:
        if not n.children:
            continue
        dp = n.death
        for cidx in n.children:
            bc = nodes[cidx].birth
            if bc > 1e-12:
                ratios.append(dp / bc)
    scale_ratio_mean = float(np.mean(ratios)) if len(ratios) else 0.0

    return {
        "n_features": int(n_total),
        "total_persistence": float(np.sum(pers)),
        "mean_persistence": float(np.mean(pers)),
        "max_persistence": float(np.max(pers)),
        "mean_children": float(np.mean(child_counts)),
        "var_children": float(np.var(child_counts)),
        "max_depth": float(np.max(depths)),
        "mean_depth": float(np.mean(depths)),
        "leaf_fraction": float(n_leaves / n_total),
        "root_fraction": float(n_roots / n_total),
        "scale_ratio_mean": float(scale_ratio_mean),
    }


# =========================
# IO: save PDs + hierarchy
# =========================

def save_pd_npy(out_dir: str, channel: str, dim: int, pairs: np.ndarray) -> str:
    ensure_dir(out_dir)
    ch = channel.replace("|", "_").replace("-", "_")
    fn = f"PD_{ch}_H{dim}.npy"
    path = os.path.join(out_dir, fn)
    np.save(path, pairs.astype(np.float32))
    return fn

def save_hierarchy_json(out_dir: str, channel: str, dim: int,
                        nodes: List[HierNode], stats: Dict[str, float],
                        top_k_used: Optional[int]) -> str:
    ensure_dir(out_dir)
    ch = channel.replace("|", "_").replace("-", "_")
    fn = f"hierarchy_{ch}_H{dim}.json"
    path = os.path.join(out_dir, fn)

    obj = {
        "channel": channel,
        "dim": dim,
        "top_k_used": top_k_used,
        "stats": stats,
        "nodes": [
            {
                "idx": n.idx,
                "birth": n.birth,
                "death": n.death,
                "persistence": n.persistence,
                "parent": n.parent,
                "children": n.children,
                "depth": n.depth,
            } for n in nodes
        ],
    }
    write_json(path, obj)
    return fn


# =========================
# Optional plotting
# =========================

def plot_pd_and_hierarchy(pairs: np.ndarray, nodes: List[HierNode], out_png: str, title: str):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    if pairs is None or pairs.size == 0:
        return

    b = pairs[:, 0]
    d = pairs[:, 1]
    m = float(max(np.max(d), np.max(b), 1.0))

    plt.figure(figsize=(5.2, 5.0))
    plt.scatter(b, d, s=6)
    plt.plot([0, m], [0, m], linestyle="--")
    plt.xlabel("Birth (Å$^2$)")
    plt.ylabel("Death (Å$^2$)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

    if nodes:
        depths = [n.depth for n in nodes]
        plt.figure(figsize=(5.2, 3.6))
        plt.hist(depths, bins=min(20, max(depths)), edgecolor="k")
        plt.xlabel("Hierarchy depth")
        plt.ylabel("Count")
        plt.title(title + " | Depth distribution")
        plt.tight_layout()
        plt.savefig(out_png.replace(".png", "_depth.png"), dpi=200)
        plt.close()


# =========================
# Main processing (single structure)
# =========================

def process_structure(path: str,
                      out_dir: str,
                      pairs: Optional[List[Tuple[str, str]]],
                      min_points: int,
                      max_dim: int,
                      R_target: float,
                      delta: float,
                      force_pbc: bool,
                      max_points_per_channel: Optional[int],
                      hierarchy_top_k: Optional[int],
                      do_plots: bool,
                      seed: Optional[int],
                      lattice_search_range: int) -> Dict:

    atoms = read_structure(path)
    symbols = symbols_from_atoms(atoms)
    pos_all = positions_from_atoms(atoms)
    cell = cell_from_atoms(atoms)
    pbc_in = pbc_from_atoms(atoms)

    pbc = pbc_in.copy()
    if force_pbc:
        pbc = np.array([True, True, True], dtype=bool)

    # Non-3D PBC guard
    if not pbc.all():
        raise ValueError(
            f"[ERROR] Input is not 3D periodic (pbc={pbc.tolist()}). "
            f"This Step1 assumes 3D PBC via supercell approximation. "
            f"Either provide a 3D periodic amorphous supercell, or use --force_pbc "
            f"(ONLY if you intentionally treat it as periodic in all directions)."
        )

    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    tag = safe_tag(os.path.splitext(os.path.basename(path))[0])
    out_struct = os.path.join(out_dir, tag)
    ensure_dir(out_struct)
    pd_dir = os.path.join(out_struct, "pd")
    hg_dir = os.path.join(out_struct, "hierarchy")
    plot_dir = os.path.join(out_struct, "plots")
    ensure_dir(pd_dir)
    ensure_dir(hg_dir)
    if do_plots:
        ensure_dir(plot_dir)

    channels = build_pair_channels(symbols, restrict_pairs=pairs, min_points=min_points)

    summary = {
        "structure_file": os.path.abspath(path),
        "tag": tag,
        "n_atoms": int(len(symbols)),
        "pbc_in_file": [bool(x) for x in pbc_in],
        "pbc_used": [bool(x) for x in pbc],
        "weighted_alpha": True,
        "radii_source": "ASE covalent_radii",
        "R_target_A": float(R_target),
        "R_target_definition": "MAX physical ball radius (Å): Rmax = sqrt(alpha_max + r_max^2) <= R_target",
        "delta_A": float(delta),
        "seed": int(seed) if seed is not None else None,
        "lattice_search_range": int(lattice_search_range),
        "channels": {},
    }

    # channel loop
    for ch_name, idx in channels.items():
        sym_ch_full = [symbols[i] for i in idx]
        pts_full = pos_all[idx].copy()

        subsampled = False
        subsample_n0 = int(pts_full.shape[0])
        subsample_n = subsample_n0

        # subsample BEFORE expansion
        if max_points_per_channel is not None and pts_full.shape[0] > max_points_per_channel:
            sel = rng.choice(pts_full.shape[0], max_points_per_channel, replace=False)
            pts = pts_full[sel]
            sym_ch = [sym_ch_full[int(i)] for i in sel]
            subsampled = True
            subsample_n = int(pts.shape[0])
        else:
            pts = pts_full
            sym_ch = sym_ch_full

        # geometry decision
        geom = compute_alpha_max_and_supercell(
            cell=cell,
            symbols_channel=sym_ch,
            R_target=R_target,
            delta=delta,
            lattice_search_range=lattice_search_range
        )

        alpha_max = float(geom["alpha_max"])
        Rmax = float(geom["Rmax"])
        layers = tuple(int(x) for x in geom["layers"])
        reps = tuple(int(x) for x in geom["reps"])
        Lmin_eff = float(geom["Lmin_eff"])
        a_len, b_len, c_len = geom["cell_lengths"]
        r_max = float(geom["r_max"])
        alpha_target = float(geom["alpha_target"])
        alpha_cap = float(geom["alpha_cap"])
        ijk = geom.get("Lmin_argmin_ijk", None)

        # PRINT
        print(f"\n[{tag}] Channel {ch_name}:")
        print(f"  cell lengths (Å): |a|={a_len:.3f}, |b|={b_len:.3f}, |c|={c_len:.3f}")
        print(f"  Lmin_eff(shortest translation)={Lmin_eff:.3f} Å  (search_range={lattice_search_range})")
        if ijk is not None:
            print(f"  Lmin argmin ijk={ijk}  (triclinic radar)")
        print(f"  R_target(MAX physical radius)={R_target:.3f} Å, delta={delta:.3f} Å")
        print(f"  r_max(channel)={r_max:.3f} Å")
        print(f"  alpha_target=R_target^2-r_max^2={alpha_target:.6f} Å^2")
        print(f"  alpha_cap(from box/delta)={alpha_cap:.6f} Å^2")
        print(f"  alpha_max=min(alpha_target,alpha_cap)={alpha_max:.6f} Å^2")
        print(f"  Rmax=sqrt(alpha_max+r_max^2)={Rmax:.3f} Å")
        print(f"  supercell layers (na,nb,nc)={layers}  => reps={reps[0]}x{reps[1]}x{reps[2]}")
        if subsampled:
            print(f"  [subsample] {subsample_n0} -> {subsample_n} points (seed={seed})")

        # build expanded points + weights
        P, W = build_supercell_points_and_weights(pos=pts, symbols=sym_ch, cell=cell, layers=layers)

        # compute PDs in Å^2
        diag = compute_pd_weighted_alpha(points=P, weights=W, max_dim=max_dim, alpha_max=alpha_max)

        ch_record = {
            "n_points_center": int(pts.shape[0]),
            "n_points_center_raw": int(pts_full.shape[0]),
            "subsampled": bool(subsampled),
            "subsample_seed": int(seed) if seed is not None else None,
            "n_points_supercell": int(P.shape[0]),
            "alpha_max_A2": float(alpha_max),
            "alpha_target_A2": float(alpha_target),
            "alpha_cap_A2": float(alpha_cap),
            "Rmax_A": float(Rmax),
            "Lmin_eff_A": float(Lmin_eff),
            "supercell_reps": [int(x) for x in reps],
            "supercell_layers": [int(x) for x in layers],
            "triclinic_Lmin_argmin_ijk": geom.get("Lmin_argmin_ijk", None),
            "geom_layers": geom.get("geom_layers", None),
            "radar_layers": geom.get("radar_layers", None),
            "pd_files": {},
            "hierarchy_files": {},
            "stats": {},
        }

        for dim in range(1, max_dim + 1):  # H1/H2
            pairs_bd = diag.get(dim, np.zeros((0, 2), dtype=float))
            pd_fn = save_pd_npy(pd_dir, ch_name, dim, pairs_bd)
            ch_record["pd_files"][f"H{dim}"] = pd_fn

            nodes = build_interval_nesting_tree(pairs_bd, eps=1e-9, top_k=hierarchy_top_k)
            stats = compute_hierarchy_stats(nodes)
            hg_fn = save_hierarchy_json(hg_dir, ch_name, dim, nodes, stats, hierarchy_top_k)
            ch_record["hierarchy_files"][f"H{dim}"] = hg_fn
            ch_record["stats"][f"H{dim}"] = stats

            if do_plots and pairs_bd.size > 0:
                ch_safe = ch_name.replace("|", "_").replace("-", "_")
                plot_path = os.path.join(plot_dir, f"{ch_safe}_H{dim}.png")
                plot_pd_and_hierarchy(pairs_bd, nodes, plot_path, title=f"{tag} | {ch_name} | H{dim}")

        summary["channels"][ch_name] = ch_record

    write_json(os.path.join(out_struct, "summary_stats.json"), summary)
    return summary


# =========================
# Batch driver
# =========================

def list_struct_files(in_dir: str, exts=(".cif", ".vasp", ".poscar", ".contcar", ".xyz"), recursive: bool = False) -> List[str]:
    """List structure files.

    recursive=False keeps the original behavior: only files directly under in_dir.
    recursive=True scans all subfolders, useful when structures are nested.
    """
    files = []
    if recursive:
        for root, _, fns in os.walk(in_dir):
            for fn in fns:
                p = os.path.join(root, fn)
                if os.path.isfile(p) and fn.lower().endswith(exts):
                    files.append(p)
    else:
        for fn in os.listdir(in_dir):
            p = os.path.join(in_dir, fn)
            if os.path.isfile(p) and fn.lower().endswith(exts):
                files.append(p)
    return sorted(files)


def tag_from_structure_path(path: str) -> str:
    """The same tag rule used by process_structure().

    Example: /x/Ta2O5_9955.vasp -> Ta2O5_9955, matching out_dir/Ta2O5_9955/.
    """
    return safe_tag(os.path.splitext(os.path.basename(path))[0])


def is_structure_done(path: str, out_dir: str, done_policy: str = "summary") -> bool:
    """Return True if this structure appears already computed in out_dir.

    done_policy:
      folder  : out_dir/<tag>/ exists. Fastest, but may treat failed partial outputs as done.
      summary : out_dir/<tag>/summary_stats.json exists. Recommended.
      pd      : summary exists and pd/ contains at least one PD_*.npy. Stricter.
    """
    tag = tag_from_structure_path(path)
    out_struct = os.path.join(out_dir, tag)
    if not os.path.isdir(out_struct):
        return False
    if done_policy == "folder":
        return True
    summary_path = os.path.join(out_struct, "summary_stats.json")
    if done_policy == "summary":
        return os.path.isfile(summary_path)
    if done_policy == "pd":
        pd_dir = os.path.join(out_struct, "pd")
        if not os.path.isfile(summary_path) or not os.path.isdir(pd_dir):
            return False
        return any(fn.startswith("PD_") and fn.endswith(".npy") for fn in os.listdir(pd_dir))
    raise ValueError(f"Unknown done_policy={done_policy}")


def split_pending_done(paths: List[str], out_dir: str, done_policy: str = "summary") -> Tuple[List[str], List[str]]:
    pending, done = [], []
    for p in paths:
        if is_structure_done(p, out_dir, done_policy=done_policy):
            done.append(p)
        else:
            pending.append(p)
    return pending, done


def write_path_list(path: str, paths: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for p in paths:
            f.write(os.path.abspath(p) + "\n")

def write_batch_index(out_dir: str, rows: List[Dict]):
    ensure_dir(out_dir)
    path = os.path.join(out_dir, "batch_index.csv")

    header = ["tag", "structure_file", "n_atoms", "pbc_used", "R_target_A", "delta_A", "n_channels", "seed"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for s in rows:
            w.writerow([
                s.get("tag", ""),
                s.get("structure_file", ""),
                s.get("n_atoms", ""),
                json.dumps(s.get("pbc_used", [])),
                s.get("R_target_A", ""),
                s.get("delta_A", ""),
                len(s.get("channels", {})),
                s.get("seed", None),
            ])
    return path


# =========================
# CLI
# =========================

def main():
    ap = argparse.ArgumentParser(description="Step-1: Weighted Alpha PD -> hierarchy_tree -> hierarchy_stats")
    ap.add_argument("--in_path", type=str, default=None, help="Single structure file (CIF/POSCAR/XYZ...)")
    ap.add_argument("--in_dir", type=str, default=None, help="Batch directory of structures")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory")

    # Resume / skip-completed support
    ap.add_argument("--resume", action="store_true",
                    help="Skip structures that already have outputs under out_dir/<tag>/. Use with --done_policy.")
    ap.add_argument("--done_policy", choices=["folder", "summary", "pd"], default="summary",
                    help="How to decide a structure is already done when --resume is used. Recommended: summary or pd.")
    ap.add_argument("--recursive", action="store_true",
                    help="Recursively scan in_dir for structure files instead of only direct children.")
    ap.add_argument("--pending_list", type=str, default=None,
                    help="Optional path to write the absolute paths that remain to be computed.")
    ap.add_argument("--done_list", type=str, default=None,
                    help="Optional path to write the absolute paths that are skipped as done.")

    ap.add_argument("--pairs", type=str, default="", help='Restrict chemical pairs: "O-O,O-Ti,Ti-Ti" (optional)')
    ap.add_argument("--min_points", type=int, default=6, help="Min points per channel to compute PD")
    ap.add_argument("--max_dim", type=int, default=2, help="Max homology dimension (recommend 2 for MRO)")

    ap.add_argument("--R_target", type=float, default=6.0,
                    help="MAX physical ball radius (Å). Enforce Rmax=sqrt(alpha_max+r_max^2) <= R_target. "
                         "Hence alpha_target = max(R_target^2 - r_max^2, eps).")
    ap.add_argument("--delta", type=float, default=1.0,
                    help="Safety margin delta (Å) in hard constraint: Rmax <= Lmin_eff/2 - delta.")

    ap.add_argument("--force_pbc", action="store_true",
                    help="Force PBC True in all directions (treat as amorphous 3D supercell).")

    ap.add_argument("--max_points_per_channel", type=int, default=None,
                    help="Subsample points per channel BEFORE supercell expansion for tractability.")

    ap.add_argument("--seed", type=int, default=None,
                    help="Random seed for reproducible subsampling (recommended).")

    ap.add_argument("--lattice_search_range", type=int, default=2,
                    help="Search range for shortest lattice translation (triclinic-safe). "
                         "2 usually enough; increase if cell is extremely skewed.")

    ap.add_argument("--hierarchy_top_k", type=int, default=2000,
                    help="Build hierarchy on top-K most persistent features (caps O(n^2) cost). "
                         "Set <=0 to disable cap.")

    ap.add_argument("--plots", action="store_true", help="Save quick PD + depth plots.")
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    pairs = parse_pairs(args.pairs) if args.pairs.strip() else None
    top_k = args.hierarchy_top_k
    if top_k is not None and top_k <= 0:
        top_k = None

    summaries = []

    if args.in_path:
        if args.resume and is_structure_done(args.in_path, args.out_dir, done_policy=args.done_policy):
            tag = tag_from_structure_path(args.in_path)
            print(f"[RESUME] SKIP single structure already done: {tag}")
        else:
            s = process_structure(
                path=args.in_path,
                out_dir=args.out_dir,
                pairs=pairs,
                min_points=args.min_points,
                max_dim=args.max_dim,
                R_target=args.R_target,
                delta=args.delta,
                force_pbc=args.force_pbc,
                max_points_per_channel=args.max_points_per_channel,
                hierarchy_top_k=top_k,
                do_plots=args.plots,
                seed=args.seed,
                lattice_search_range=args.lattice_search_range,
            )
            summaries.append(s)

    if args.in_dir:
        files = list_struct_files(args.in_dir, recursive=args.recursive)
        if len(files) == 0:
            raise RuntimeError(f"No structure files found in {args.in_dir}")
        if args.resume:
            pending, done = split_pending_done(files, args.out_dir, done_policy=args.done_policy)
            print(f"[RESUME] total input structures : {len(files)}")
            print(f"[RESUME] already done          : {len(done)}  (policy={args.done_policy})")
            print(f"[RESUME] remaining to compute  : {len(pending)}")
            if args.pending_list:
                write_path_list(args.pending_list, pending)
                print(f"[RESUME] wrote pending list: {args.pending_list}")
            if args.done_list:
                write_path_list(args.done_list, done)
                print(f"[RESUME] wrote done list: {args.done_list}")
            files = pending
            if len(files) == 0:
                print("[RESUME] Nothing left to compute.")
                idx_path = write_batch_index(args.out_dir, summaries)
                print(f"\nDone. Batch index: {idx_path}")
                return
        for i, p in enumerate(files, 1):
            try:
                s = process_structure(
                    path=p,
                    out_dir=args.out_dir,
                    pairs=pairs,
                    min_points=args.min_points,
                    max_dim=args.max_dim,
                    R_target=args.R_target,
                    delta=args.delta,
                    force_pbc=args.force_pbc,
                    max_points_per_channel=args.max_points_per_channel,
                    hierarchy_top_k=top_k,
                    do_plots=args.plots,
                    seed=args.seed,
                    lattice_search_range=args.lattice_search_range,
                )
                summaries.append(s)
                print(f"[{i}/{len(files)}] OK  {os.path.basename(p)}")
            except Exception as e:
                print(f"[{i}/{len(files)}] FAIL {os.path.basename(p)} : {e}")

    idx_path = write_batch_index(args.out_dir, summaries)
    print(f"\nDone. Batch index: {idx_path}")
    print("Per-structure outputs are in out_dir/<tag>/{pd,hierarchy,plots,summary_stats.json}")
    print("NOTE: PD birth/death units are Å^2 for weighted-alpha filtration.")

if __name__ == "__main__":
    main()

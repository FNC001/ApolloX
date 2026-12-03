#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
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

def nan_guard(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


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


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--root", type=str, default=".")
    ap.add_argument("--step2_parent", type=str, default="step2")
    ap.add_argument("--step2_glob", type=str, default="step2_output*")

    # from Step3
    ap.add_argument("--indices_npy", type=str, default="step3_global_sortedE500/indices_selected_global.npy")
    ap.add_argument("--feature_names_txt", type=str, default="step3_global_sortedE500/feature_names_selected_global.txt")

    # output
    ap.add_argument("--outdir", type=str, default="step4_extract_150")
    ap.add_argument("--out_prefix", type=str, default="global150_all_structures")

    ap.add_argument("--make_excel", action="store_true")
    ap.add_argument("--include_source_dir", action="store_true")

    # layout handling
    ap.add_argument("--layout_toggle", type=str, default="largest",
                    choices=["largest", "by_rank"],
                    help="Use the largest meta-layout group (largest) or pick by rank (by_rank).")
    ap.add_argument("--layout_group_rank", type=int, default=1,
                    help="Used only if --layout_toggle by_rank. 1=largest, 2=2nd largest, ...")

    # tag source preference
    ap.add_argument("--tag_source", type=str, default="dirname",
                    choices=["meta", "dirname"],
                    help="Use meta['tag'] (meta) or leaf directory name (dirname) as structure tag.")

    args = ap.parse_args()

    ROOT = args.root
    OUTDIR = os.path.join(ROOT, args.outdir)
    ensure_dir(OUTDIR)

    # -------- load indices
    idx_path = os.path.join(ROOT, args.indices_npy)
    if not os.path.isfile(idx_path):
        raise RuntimeError(f"indices_npy not found: {idx_path}")
    indices = np.load(idx_path).astype(int).reshape(-1)
    if indices.size <= 0:
        raise RuntimeError("indices_npy is empty.")
    target_dim = int(indices.size)

    # -------- load feature names (optional)
    feat_names = None
    names_path = os.path.join(ROOT, args.feature_names_txt)
    if os.path.isfile(names_path):
        with open(names_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]
        if len(lines) == target_dim:
            feat_names = lines
        else:
            print(f"[WARN] feature_names_txt length mismatch: {len(lines)} != {target_dim}. Fallback to feat_0..")
    if feat_names is None:
        feat_names = [f"feat_{i:03d}" for i in range(target_dim)]

    # -------- discover step2 dirs (under step2_parent)
    step2_base = os.path.join(ROOT, args.step2_parent)
    step2_dirs = sorted([d for d in glob.glob(os.path.join(step2_base, args.step2_glob)) if os.path.isdir(d)])
    if not step2_dirs:
        raise RuntimeError(f"No step2 folders matched: {os.path.join(step2_base, args.step2_glob)}")

    # -------- group leaf dirs by meta-layout signature
    groups = defaultdict(list)  # sig -> list of (step2_dir, leaf_dir, features.npy, meta.json, tag_raw)
    for step2 in step2_dirs:
        for leaf in iter_structure_dirs(step2):
            fp = os.path.join(leaf, "features.npy")
            mp = os.path.join(leaf, "features_meta.json")
            try:
                meta = read_json(mp)
            except Exception:
                continue

            sig = signature_from_meta(meta)

            if args.tag_source == "meta":
                tag = meta.get("tag", None)
                if tag is None:
                    tag = os.path.basename(leaf)
            else:
                tag = os.path.basename(leaf)

            tag = str(tag).strip()
            groups[sig].append((step2, leaf, fp, mp, tag))

    if not groups:
        raise RuntimeError("No structures found with features.npy + features_meta.json")

    sig_sorted = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)

    if args.layout_toggle == "largest":
        sig0, items = sig_sorted[0]
        used_rank = 1
    else:
        rank = max(1, int(args.layout_group_rank))
        if rank > len(sig_sorted):
            raise RuntimeError(f"layout_group_rank={rank} but only {len(sig_sorted)} groups exist.")
        sig0, items = sig_sorted[rank - 1]
        used_rank = rank

    if len(sig_sorted) > 1:
        print("[INFO] Multiple meta-layout groups found (top 10):")
        for i, (s, it) in enumerate(sig_sorted[:10], 1):
            print(f"  group#{i}: N={len(it)} signature_hash={hash(s)}")
        print(f"[INFO] Using group#{used_rank}: N={len(items)} signature_hash={hash(sig0)}")

    meta0 = read_json(items[0][3])
    D = int(meta0.get("total_dim", 0) or 0)
    if D <= 0:
        raise RuntimeError("meta total_dim missing/invalid.")
    if int(np.max(indices)) >= D:
        raise RuntimeError(
            f"indices require max={int(np.max(indices))} but feature dim D={D}. "
            f"Likely extracting from a different meta-layout group than Step3 used."
        )

    print(f"[Step4] Extracting {target_dim} dims from D={D} | N_structures={len(items)}")

    # -------- extract
    rows = []
    bad_dim = 0

    for (step2, leaf, fp, mp, tag_raw) in items:
        x = np.load(fp).astype(np.float64).reshape(-1)
        if x.size != D:
            bad_dim += 1
            continue

        # ✅ 关键：你要的前两列命名方式
        col1 = f"{tag_raw}.vasp"
        col2 = f"{tag_raw}.vasp.cif"

        x_sel = nan_guard(x[indices])

        r = {
            "material_id": col1,
            "cif_file": col2,
        }
        if args.include_source_dir:
            r["source_dir"] = leaf
            r["source_step2"] = os.path.basename(os.path.normpath(step2))

        for j, name in enumerate(feat_names):
            r[name] = float(x_sel[j])

        rows.append(r)

    if bad_dim > 0:
        print(f"[WARN] Skipped {bad_dim} structures due to dim mismatch.")

    df = pd.DataFrame(rows)
    df = df.sort_values(["material_id"], kind="stable").reset_index(drop=True)

    # -------- write outputs
    csv_path = os.path.join(OUTDIR, f"{args.out_prefix}.csv")
    df.to_csv(csv_path, index=False)
    print(f"[OK] Wrote CSV: {csv_path} | shape={df.shape}")

    if args.make_excel:
        xlsx_path = os.path.join(OUTDIR, f"{args.out_prefix}.xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
            df.to_excel(w, sheet_name="global150", index=False)
        print(f"[OK] Wrote Excel: {xlsx_path}")

    rep = {
        "used_layout_group_rank": int(used_rank),
        "N_total_in_group": int(len(items)),
        "N_written": int(df.shape[0]),
        "D_total": int(D),
        "target_dim": int(target_dim),
        "indices_npy": os.path.abspath(idx_path),
        "feature_names_txt": os.path.abspath(names_path),
        "tag_source": args.tag_source,
        "step2_parent": args.step2_parent,
        "step2_glob": args.step2_glob,
        "col1_rule": "<folder_name>.vasp",
        "col2_rule": "<folder_name>.vasp.cif",
    }
    rep_path = os.path.join(OUTDIR, "step4_extract_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"[OK] Wrote report: {rep_path}")


if __name__ == "__main__":
    main()

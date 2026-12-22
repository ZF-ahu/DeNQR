"""Step 4: Unsupervised PD Stratification in Iowa & Locked-Centroid Transfer to Tel Aviv (Section III-E; Fig. 7).

Residualizes 24D latent PD deviations within each training fold against age, sex, and log 90th-percentile
peak amplitude (when available in the input bundle), runs repeated 10-seed x 5-fold K=2 clustering, and
evaluates clinical associations via Freedman-Lane permutation ANCOVA (2,000 permutations).

Usage:
    python scripts/04_pd_subtyping.py --config configs/default_paths.yaml
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from denqr.config import load_config, resolve_path
from denqr.stats import freedman_lane_ancova, hedges_g
from denqr.subtyping import assign_locked_centroids, run_oof_consensus_subtyping


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Iowa OOF PD subtyping and Tel Aviv locked-centroid validation.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    iw = np.load(resolve_path(cfg["paths"]["iowa_denqr_inputs_npz"]), allow_pickle=False)
    tv = np.load(resolve_path(cfg["paths"]["telaviv_denqr_inputs_npz"]), allow_pickle=False)
    iw_clin = pd.read_csv(resolve_path(cfg["paths"]["iowa_participants_tsv"]), sep="\t").set_index("participant_id")
    tv_clin = pd.read_csv(resolve_path(cfg["paths"]["telaviv_participants_tsv"]), sep="\t").set_index("participant_id")
    out_dir = resolve_path(cfg["paths"]["subtyping_output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    def _build_subtyping_cov(bundle, mask):
        cov = bundle["demo"][mask].astype(np.float64)
        if "qc_log" in bundle.files:
            return np.column_stack([cov, bundle["qc_log"][mask].astype(np.float64)])
        if "max_uv" in bundle.files:
            p90 = np.quantile(bundle["max_uv"][mask].astype(np.float64), 0.9, axis=1)
            return np.column_stack([cov, np.log1p(p90 / 100.0)])
        return cov

    # Discovery cohort (Iowa PD, N = 93)
    iw_pd_mask = iw["labels"].astype(int) == 1
    iw_pd_ids = iw["ids"].astype(str)[iw_pd_mask]
    iw_z24 = iw["z24_parts"][iw_pd_mask, 0, :].astype(np.float64)
    iw_cov = _build_subtyping_cov(iw, iw_pd_mask)
    iw_demo = iw["demo"][iw_pd_mask].astype(np.float64)
    iw_sub = run_oof_consensus_subtyping(iw_z24, iw_cov, n_seeds=10, n_folds=5)
    print(f"Iowa PD OOF K=2 stability: mean cross-seed ARI = {iw_sub['oof_ari']:.3f}")

    iw_df = pd.DataFrame(
        {
            "id": iw_pd_ids,
            "subtype_oof_consensus": iw_sub["consensus_labels"],
            "prob_s1": iw_sub["prob_s1"],
        }
    )
    if "MOCA" in iw_clin.columns:
        moca = iw_clin.reindex(iw_pd_ids)["MOCA"].to_numpy(dtype=np.float64)
        iw_df["MOCA"] = moca
        stats_moca = freedman_lane_ancova(moca, iw_sub["consensus_labels"], iw_demo, n_perm=2000)
        print(f"Iowa MoCA (S1 vs S0): adj d = {stats_moca['adj_d']:.2f}, perm P = {stats_moca['perm_p']:.4f}")
    iw_df.to_csv(out_dir / "iowa_pd_subtypes.csv", index=False)

    # External validation (Tel Aviv PD, N = 100, using locked Iowa centroids)
    tv_pd_mask = tv["labels"].astype(int) == 1
    tv_pd_ids = tv["ids"].astype(str)[tv_pd_mask]
    tv_z24 = tv["z24_parts"][tv_pd_mask, 0, :].astype(np.float64)
    tv_cov = _build_subtyping_cov(tv, tv_pd_mask)
    tv_demo = tv["demo"][tv_pd_mask].astype(np.float64)
    tv_ext = assign_locked_centroids(tv_z24, tv_cov, iw_sub["centroid_s0"], iw_sub["centroid_s1"])

    tv_df = pd.DataFrame(
        {
            "id": tv_pd_ids,
            "subtype_locked_iowa": tv_ext["labels"],
            "locked_s1_margin": tv_ext["s1_margin"],
        }
    )
    for col in ("ctt", "updrs_part_iii"):
        if col in tv_clin.columns:
            vals = tv_clin.reindex(tv_pd_ids)[col].to_numpy(dtype=np.float64)
            tv_df[col] = vals
            g = hedges_g(vals[tv_ext["labels"] == 0], vals[tv_ext["labels"] == 1])
            anc = freedman_lane_ancova(vals, tv_ext["labels"], tv_demo, n_perm=2000)
            print(f"Tel Aviv {col}: Hedges' g = {g:+.2f}, perm P = {anc['perm_p']:.4f}")
    tv_df.to_csv(out_dir / "telaviv_pd_subtypes_locked.csv", index=False)
    print(f"Saved subtyping tables to {out_dir}")


if __name__ == "__main__":
    main()

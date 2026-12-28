"""Command-line interface for HB-MSC (Hierarchical Bayesian Multi-Scale Calibration)."""
import argparse
import json
from pathlib import Path
import pandas as pd

from .core import fit_layer1_partial_pooling, fit_layer2_survival_meta, run_layer2_loco_ppc, fit_layer3_jzs_attribution


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="hbmsc",
        description="HB-MSC: Three-Layer Hierarchical Bayesian Multi-Scale Calibration Protocol CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("layer1", help="Run Layer 1 single-cell partial pooling on a paired-specimen CSV")
    p1.add_argument("--csv", required=True, help="CSV with columns: delta, n1, n2")
    p1.add_argument("--prior", default="hn_0.5", choices=["hn_0.5", "hn_0.25", "hc_0.25"])

    p2 = sub.add_parser("layer2", help="Run Layer 2 multi-cohort survival meta-analysis + LOCO predictive check")
    p2.add_argument("--csv", required=True, help="CSV with columns: cohort, beta, se")
    p2.add_argument("--mcid-hr", type=float, default=1.25)
    p2.add_argument("--prior", default="hn_0.5", choices=["hn_0.5", "hn_0.25", "hc_0.25"])

    p3 = sub.add_parser("layer3", help="Run Layer 3 exact JZS Bayes-factor confounding attribution")
    p3.add_argument("--csv", required=True, help="CSV with columns: signature, intrinsic, confounder")
    p3.add_argument("--raw-scale", action="store_true", help="Disable Rank-INT robust transformation")

    p_demo = sub.add_parser("demo", help="Reproduce headline PDAC benchmark metrics from bundled summary_results/")
    p_demo.add_argument("--data-dir", default=str(Path(__file__).resolve().parent.parent / "summary_results"))

    args = parser.parse_args(argv)
    if args.cmd == "layer1":
        df = pd.read_csv(args.csv)
        res = fit_layer1_partial_pooling(df["delta"], df["n1"], df["n2"], prior_tau=args.prior)
        print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=2))
    elif args.cmd == "layer2":
        df = pd.read_csv(args.csv)
        res = fit_layer2_survival_meta(df["beta"], df["se"], prior_tau=args.prior, mcid_hr=args.mcid_hr)
        loco = run_layer2_loco_ppc(df["cohort"], df["beta"], df["se"], prior_tau=args.prior)
        out = {k: v for k, v in res.items() if k != "theta_new_draws"}
        out["loco_coverage"] = f"{int(loco['covered_by_95_PrI'].sum())}/{len(loco)}"
        print(json.dumps(out, indent=2))
    elif args.cmd == "layer3":
        df = pd.read_csv(args.csv)
        res = fit_layer3_jzs_attribution(df["signature"], df["intrinsic"], df["confounder"], use_rank_int=not args.raw_scale)
        print(json.dumps(res, indent=2))
    elif args.cmd == "demo":
        ddir = Path(args.data_dir)
        sh = pd.read_csv(ddir / "bayes_layer1_tumor_shrinkage.csv")
        l1 = fit_layer1_partial_pooling(sh["raw_delta"], sh["n_EMT"], sh["n_Mal"])
        c2 = pd.read_csv(ddir / "bayes_layer2_cohort_inputs.csv")
        l2_p = fit_layer2_survival_meta(c2["beta_PDAC8"], c2["se_PDAC8"])
        l2_m = fit_layer2_survival_meta(c2["beta_Moffitt"], c2["se_Moffitt"])
        l2_d = fit_layer2_survival_meta(c2["beta_Moffitt_minus_PDAC8"], c2["se_Moffitt_minus_PDAC8"])
        summary = {
            "Layer1_Basal_EMT_vs_Mal": {
                "mu_median": round(l1["mu_median"], 4),
                "P_mu_lt_0": round(l1["P_mu_lt_0"], 4),
                "ICC": round(l1["icc_median"], 4),
                "log10_BF_hier_vs_pool": round(l1["log10_BF_hier_vs_pool"], 2),
            },
            "Layer2_Survival_5Cohorts": {
                "PDAC8_HR": round(l2_p["HR_median"], 3),
                "PDAC8_P_MCID_1.25": round(l2_p["P_HR_gt_MCID"], 4),
                "Moffitt_HR": round(l2_m["HR_median"], 3),
                "Moffitt_P_MCID_1.25": round(l2_m["P_HR_gt_MCID"], 4),
                "Paired_P_Moffitt_gt_PDAC8": round(l2_d["P_HR_gt_1_00"], 4),
            },
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

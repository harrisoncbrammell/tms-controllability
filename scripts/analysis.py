"""Pre vs post tests on average controllability."""
import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TMS_DATA", ROOT / "data"))
FORMULA = "y ~ time + fd + age + male + group + time:group"
TERMS = ["time", "group", "time:group"]


def load(run):
    ac = pd.read_csv(run / "ave_control.csv", dtype={"subject": str, "scan_id": str})
    scans = pd.read_csv(DATA / "analysis_scans.csv", dtype={"subject": str})
    ac = ac.merge(scans[["subject", "timepoint", "fd_mean"]], on=["subject", "timepoint"], validate="one_to_one")
    return ac, [c for c in ac if c.startswith("parcel_") and ac[c].notna().all()]


def to_networks(ac, cols):
    labels = pd.read_csv(ROOT / "atlas" / "schaefer400_7n_to_17n.csv").set_index("id_7n").label_7n
    net = pd.Series([labels[int(c[7:])].split("_")[2] for c in cols], index=cols)
    means = ac[cols].T.groupby(net).mean().T
    return pd.concat([ac.drop(columns=cols), means], axis=1), list(means.columns)


def paired(pre, post):
    d = post - pre
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    out = pd.DataFrame({
        "mean_pre": pre.mean(), "mean_post": post.mean(), "mean_change": d.mean(),
        "change_ci_low": d.mean() - half, "change_ci_high": d.mean() + half,
        "n_up": (d > 0).sum(), "d_z": d.mean() / d.std(ddof=1),
        "retest_r": [np.corrcoef(pre[c], post[c])[0, 1] for c in pre],
    })
    out["t"], out["p"] = stats.ttest_rel(post, pre)
    out["wilcoxon_p"] = [stats.wilcoxon(post[c], pre[c]).pvalue for c in pre]
    out["p_fdr"] = stats.false_discovery_control(out.p, method="bh")
    return out


def fit(d):
    sd = d.y.std(ddof=1)
    d = d.assign(y=(d.y - d.y.mean()) / sd)
    for method in (["lbfgs"], ["powell", "lbfgs"], ["nm", "lbfgs"]):
        try:
            return smf.mixedlm(FORMULA, d, groups=d.subject).fit(reml=True, method=method), sd
        except (np.linalg.LinAlgError, ValueError):
            pass
    return None, sd


def mixed_models(ac, units):
    subjects = sorted(ac.subject.unique())
    demo = pd.read_csv(DATA / "demographics.csv", dtype={"subject": str}).set_index("subject").loc[subjects]
    base = pd.DataFrame({
        "subject": ac.subject,
        "time": (ac.timepoint == "post").astype(int),
        "fd": ac.fd_mean - ac.fd_mean.mean(),
        "age": ac.subject.map(demo.age - demo.age.mean()),
        "male": ac.subject.map(demo.sex == "M").astype(int),
        "group": ac.subject.map(demo.group == "SZ").astype(int),
    })
    rows = []
    for u in units:
        m, sd = fit(base.assign(y=ac[u]))
        row = {"converged": m is not None and bool(m.converged)}
        for t in TERMS:
            if m is None:
                row |= {f"{t}_{k}": np.nan for k in ("coef", "ci_low", "ci_high", "p")}
                continue
            ci = m.conf_int().loc[t]
            row |= {f"{t}_coef": m.params[t] * sd, f"{t}_ci_low": ci[0] * sd,
                    f"{t}_ci_high": ci[1] * sd, f"{t}_p": m.pvalues[t]}
        rows.append(row)
    out = pd.DataFrame(rows, index=units)
    for t in TERMS:
        ok = out[f"{t}_p"].notna()
        out.loc[ok, f"{t}_p_fdr"] = stats.false_discovery_control(out.loc[ok, f"{t}_p"], method="bh")
    return out


def strength_vs_controllability(run, ac, cols):
    fcs = np.load(run / "fc_matrices.npz")
    idx = [int(c[7:]) - 1 for c in cols]
    r = [stats.spearmanr(np.abs(fcs[f"{s}_{t}"]).sum(axis=1)[idx], row[cols].astype(float))[0]
         for s, t, (_, row) in zip(ac.subject, ac.timepoint, ac.iterrows())]
    return np.median(r)


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="controllability run folder, e.g. output/main")
    ap.add_argument("--level", choices=["parcel", "network"], default="parcel")
    ap.add_argument("--parcels", type=int, nargs="*", default=[162, 366, 337], help="parcels to print")
    args = ap.parse_args()

    ac, cols = load(args.run)
    units = cols
    if args.level == "network":
        ac, units = to_networks(ac, cols)
    pre = ac[ac.timepoint == "pre"].set_index("subject")[units]
    post = ac[ac.timepoint == "post"].set_index("subject")[units].loc[pre.index]

    res = paired(pre, post)
    res.to_csv(args.run / f"paired_{args.level}.csv", index_label="unit")
    lme = mixed_models(ac, units)
    lme.to_csv(args.run / f"lme_{args.level}.csv", index_label="unit")

    print(f"{len(pre)} subjects, {len(units)} {args.level}s")
    print(f"p < .05: {(res.p < .05).sum()}, after FDR: {(res.p_fdr < .05).sum()}")
    print(f"group x time p < .05: {(lme['time:group_p'] < .05).sum()}, after FDR: {(lme['time:group_p_fdr'] < .05).sum()}")
    print(f"group p < .05: {(lme.group_p < .05).sum()}, after FDR: {(lme.group_p_fdr < .05).sum()}")
    if args.level == "parcel":
        print(f"median test-retest r: {res.retest_r.median():.2f}")
        print(f"median rank correlation of controllability with node strength: "
              f"{strength_vs_controllability(args.run, ac, cols):.4f}")
        for p in args.parcels:
            u = f"parcel_{p:03d}"
            r = res.loc[u]
            print(f"parcel {p}: change {r.mean_change:+.3f}, p = {r.p:.3f}, d_z = {r.d_z:+.2f}, "
                  f"retest r = {r.retest_r:.2f}, group x time p = {lme.loc[u, 'time:group_p']:.3f}")


if __name__ == "__main__":
    main()

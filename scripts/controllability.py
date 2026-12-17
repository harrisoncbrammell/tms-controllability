"""Average controllability for each scan in analysis_scans.csv."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TMS_DATA", ROOT / "data"))
OUTPUT = ROOT / "output"


def system_matrix(ts, alpha):
    fc = np.corrcoef(ts, rowvar=False)
    df = len(ts) - 2
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 2 * stats.t.sf(np.abs(fc * np.sqrt(df / (1 - fc**2))), df)
    np.fill_diagonal(p, 1.0)
    fc[p > alpha] = 0.0
    lap = -fc
    lap[np.diag_indices_from(lap)] += np.abs(lap).sum(axis=1)
    return fc, -lap / np.abs(np.linalg.eigvalsh(lap)).max()


def average_controllability(a, continuous=False):
    v, u = np.linalg.eigh(a if continuous else a + np.eye(len(a)))
    if continuous:
        return (u**2) @ (1 / (2 * -v))
    return (u**2) @ (1 / (1 - v**2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="output folder name inside output/")
    ap.add_argument("--signal", choices=["removegm", "keepgm"], default="removegm")
    ap.add_argument("--alpha", type=float, default=0.05, help="correlations with p above this are set to 0")
    ap.add_argument("--continuous", action="store_true", help="continuous-time formula (Deng et al. Eqs. 10-12)")
    ap.add_argument("--skip-volumes", type=int, default=0, help="volumes to drop from the start of each scan")
    ap.add_argument("--drop-parcels", type=int, nargs="*", default=[68, 85, 267, 270],
                    help="parcels (1-400) with no signal in some scans, removed from every scan")
    args = ap.parse_args()

    out = OUTPUT / args.name
    out.mkdir(parents=True)
    scans = pd.read_csv(DATA / "analysis_scans.csv", dtype=str)
    rows, fcs = [], {}
    for s in scans.itertuples():
        ts = pd.read_csv(DATA / getattr(s, f"file_{args.signal}")).to_numpy(float)[args.skip_volumes:]
        keep = np.setdiff1d(np.arange(ts.shape[1]), np.array(args.drop_parcels) - 1)
        fc, a = system_matrix(ts[:, keep], args.alpha)
        ac = np.full(ts.shape[1], np.nan)
        ac[keep] = average_controllability(a, args.continuous)
        full = np.zeros((ts.shape[1],) * 2, dtype=np.float32)
        full[np.ix_(keep, keep)] = fc
        fcs[f"{s.subject}_{s.timepoint}"] = full
        rows.append([s.subject, s.timepoint, s.session, s.scan_id, *ac])
        print(s.subject, s.timepoint)

    cols = ["subject", "timepoint", "session", "scan_id"] + [f"parcel_{i:03d}" for i in range(1, ts.shape[1] + 1)]
    pd.DataFrame(rows, columns=cols).to_csv(out / "ave_control.csv", index=False)
    np.savez_compressed(out / "fc_matrices.npz", **fcs)
    (out / "settings.txt").write_text("\n".join(f"{k}: {v}" for k, v in vars(args).items()) + "\n")


if __name__ == "__main__":
    main()

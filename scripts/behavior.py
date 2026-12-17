"""Pre vs post change in the behavioral measures."""
import os
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TMS_DATA", ROOT / "data"))
MEASURES = ["mri_craving_pre", "tqsu_total", "wisconsin_total", "procspeed_tscore"]
VISITS = {"visit_1_arm_1": "pre", "mri_visit_2_arm_1": "post"}

run = Path(sys.argv[1])
subjects = pd.read_csv(run / "ave_control.csv", dtype={"subject": str}).subject.unique()
group = pd.read_csv(DATA / "demographics.csv", dtype={"subject": str}).set_index("subject").group

df = pd.read_csv(DATA / "clinical" / "AcceleratedTMS_3.9.26.csv", low_memory=False, dtype={"record_id": str})
df = df[df.redcap_event_name.isin(VISITS) & df.record_id.isin(subjects)]
df = df.assign(timepoint=df.redcap_event_name.map(VISITS))

rows = []
for m in MEASURES:
    w = df.pivot(index="record_id", columns="timepoint", values=m).apply(pd.to_numeric, errors="coerce").dropna()
    change = w.post - w.pre
    g = group[w.index]
    rows.append({"measure": m, "n": len(w), "mean_pre": w.pre.mean(), "mean_post": w.post.mean(),
                 "mean_change": change.mean(), "p": stats.ttest_rel(w.post, w.pre).pvalue,
                 "wilcoxon_p": stats.wilcoxon(w.post, w.pre).pvalue,
                 "d_z": change.mean() / change.std(ddof=1),
                 "change_HC": change[g == "HC"].mean(), "change_SZ": change[g == "SZ"].mean(),
                 "group_diff_p": stats.ttest_ind(change[g == "SZ"], change[g == "HC"], equal_var=False).pvalue})
res = pd.DataFrame(rows)
res.to_csv(run / "behavior_prepost.csv", index=False)
print(res.round(3).to_string(index=False))

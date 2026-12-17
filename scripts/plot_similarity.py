"""Render the selected comparison means and observed pairwise ranges."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
source = root / "results/reproduced/block_ablation/block_ablation_selected_comparisons.csv"
with source.open() as stream:
    rows = {r["comparison"]: r for r in csv.DictReader(stream) if r["variant"] == "Full"}
labels = {
    "Matched WT run1-run2": "Same WT retina",
    "WT run2-WT run2": "Different WT retinas",
    "WT run2-RD": "WT vs. rd1",
    "Paired baseline-AP4": "Baseline vs. L-AP4",
    "Paired baseline-WO": "Baseline vs. washout",
}
fig, ax = plt.subplots(figsize=(10, 4.6))
fig.subplots_adjust(left=.35, right=.89, top=.78, bottom=.18)
ink = "#162e46"
fig.text(.04,.89,"Retinal population similarity",fontsize=19,weight="bold",color=ink)
fig.text(.04,.82,"Dots show group means. Lines span the lowest to highest observed pair score.",fontsize=11,color="#455d70")
for i,(key,label) in enumerate(labels.items()):
    r = rows[key]
    y = 4-i
    color = "#00786f" if i < 3 else "#955124"
    mean = float(r["mean_pct"])
    ax.plot([float(r["min_pct"]),float(r["max_pct"])],[y,y],lw=3,color=color,alpha=.52)
    ax.scatter(mean,y,s=108,color=color,edgecolor="white",zorder=3)
    for x,s in [(.04,label),(.27,r["n_pairs"]+" pairs"),(.91,f"{mean:.1f}%")]:
        ax.text(x,y,s,transform=matplotlib.transforms.blended_transform_factory(fig.transFigure,ax.transData),
                va="center",color=ink,fontsize=10 if x==.27 else 12,weight="bold" if x>.9 else "normal")
ax.set(xlim=(30,90),ylim=(-.5,4.5),yticks=[])
ax.set_xlabel("Posterior-weighted similarity (%)",color=ink)
ax.tick_params(colors=ink,length=0)
ax.set_axisbelow(True)
ax.grid(axis="x",color="#dfe8ed")
ax.axhline(1.5,color="#dfe8ed")
for spine in ax.spines.values():
    spine.set_visible(False)
fig.savefig(root/"figures/similarity.png",dpi=160)

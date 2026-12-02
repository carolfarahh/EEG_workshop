import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

out = Path(__file__).resolve().parent.parent / "output"
df = pd.read_csv(f"{out}/group_ERP_summary.csv")
df = df[(df.Status == "ok") & (df.Included_in_group == True)]
w = df.pivot(index="Participant", columns="Method", values="SNR").dropna()
cpz, lcmv = w["Conventional CPz"].values, w["Spatial LCMV"].values
n = len(w)

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1a1a1a", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})

fig, axes = plt.subplots(2, 3, figsize=(15, 9), gridspec_kw={"width_ratios": [1, 1.3, 1]})
rows = [("Raw SNR", cpz, lcmv, "SNR (|N400 effect| / baseline RMS)", "ΔSNR (LCMV − CPz)"),
        ("Log SNR", np.log(cpz), np.log(lcmv), "ln(SNR)", "Δ ln(SNR) = ln(LCMV / CPz)")]

for r, (name, a, b, ylab, dlab) in enumerate(rows):
    d = b - a
    sw = stats.shapiro(d); tt = stats.ttest_rel(b, a); wx = stats.wilcoxon(b, a)
    skew = stats.skew(d)

    # A: paired values per method
    ax = axes[r, 0]
    for ai, bi in zip(a, b):
        ax.plot([0, 1], [ai, bi], color="#c4c4c4", lw=1, zorder=1)
    rng = np.random.default_rng(0)
    for x, v, c in [(0, a, BLUE), (1, b, ORANGE)]:
        ax.scatter(x + rng.uniform(-0.04, 0.04, n), v, s=36, color=c,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.plot([x - 0.18, x + 0.18], [np.median(v)] * 2, color=INK, lw=2, zorder=4)
    ax.set_xticks([0, 1], ["Conventional CPz", "Spatial LCMV"])
    ax.set_xlim(-0.4, 1.4); ax.set_ylabel(ylab)
    ax.set_title(f"{name}: per participant (n = {n})\nblack bar = median", loc="left", fontsize=11)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)

    # B: distribution of the delta
    ax = axes[r, 1]
    ax.hist(d, bins=15, color=ORANGE if False else "#7a7a7a", alpha=0.55,
            edgecolor="white", linewidth=2, density=True)
    xs = np.linspace(d.min() - d.std() * 0.5, d.max() + d.std() * 0.5, 300)
    ax.plot(xs, stats.gaussian_kde(d)(xs), color=INK, lw=2, label="KDE")
    ax.plot(xs, stats.norm.pdf(xs, d.mean(), d.std(ddof=1)), color=BLUE, lw=2, ls="--",
            label="Normal fit")
    ax.axvline(0, color=MUTED, lw=1, ls=":")
    ax.axvline(d.mean(), color=ORANGE, lw=2, label=f"Mean = {d.mean():.2f}")
    ax.axvline(np.median(d), color=INK, lw=1.5, ls="-.", label=f"Median = {np.median(d):.2f}")
    ax.rug = ax.plot(d, np.zeros_like(d) - 0.02 * ax.get_ylim()[1], "|", color=INK, ms=10)
    ax.set_xlabel(dlab); ax.set_ylabel("Density")
    extra = f"   geometric-mean ratio = {np.exp(d.mean()):.2f}×" if r == 1 else ""
    ax.set_title(f"Distribution of the delta{extra}\nskew = {skew:.2f}   Shapiro–Wilk p = {sw.pvalue:.3g}"
                 f"\npaired t p = {tt.pvalue:.3g}   Wilcoxon p = {wx.pvalue:.3g}",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)

    # C: Q-Q plot of the delta
    ax = axes[r, 2]
    (osm, osr), (slope, inter, _) = stats.probplot(d, dist="norm")
    ax.plot(osm, slope * np.array(osm) + inter, color=BLUE, lw=2, ls="--")
    ax.scatter(osm, osr, s=36, color=INK, edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_xlabel("Theoretical normal quantiles"); ax.set_ylabel(f"Observed {dlab}")
    ax.set_title("Normal Q–Q plot of the delta\non the line = normal", loc="left", fontsize=11)
    ax.grid(True, color=GRID); ax.set_axisbelow(True)

    print(f"{name}: n={n} mean={d.mean():.3f} median={np.median(d):.3f} skew={skew:.2f} "
          f"shapiro p={sw.pvalue:.3g} t={tt.statistic:.2f} p={tt.pvalue:.3g} wilcoxon p={wx.pvalue:.3g}")

fig.suptitle("SNR change from conventional CPz to spatial LCMV, across participants",
             x=0.01, ha="left", fontsize=14, color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(f"{out}/group_SNR_delta_distribution.png", dpi=150)
print("saved")

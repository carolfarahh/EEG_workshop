"""Traditional CPz vs LCMV: group topographies side by side + per-participant method differences."""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline"))
import numpy as np, pandas as pd, mne, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import n400_lcmv_pipeline as P

out = REPO / "output"; data = P.DEFAULT_DATA
pids = sorted([d.name for d in data.iterdir() if d.is_dir() and d.name.startswith("P")], key=lambda s: int(s[1:]))
cpz = P.EEG_CHANNELS.index("CPz")
A, ANORM, W, rows, info = [], [], [], [], None
for pid in pids:
    try:
        r = P.process_participant(data / pid)
    except Exception as e:
        print(f"{pid}: skipped ({e})"); continue
    if r["pct_rejected"] > P.DEFAULT_MAX_REJECTION_PCT:
        print(f"{pid}: excluded ({r['pct_rejected']:.1f}% rejected)"); continue
    a = r["template"]; a_norm = a / a[cpz]; C = r["covariance"]
    num = np.linalg.solve(C, a_norm); w = num / (a_norm @ num)
    A.append(a); ANORM.append(a_norm); W.append(w)
    if info is None:
        info = r["info"].copy()
        if info.get_montage() is None: info.set_montage("standard_1020", match_case=False)
    m = r["metrics"]; row = {"Participant": pid}
    for k in ["N400_difference", "Baseline_RMS", "SNR", "Cohens_d", "SME_difference", "Effect_to_SME"]:
        row[f"{k}_CPz"] = m["CPz"][k]; row[f"{k}_LCMV"] = m["LCMV"][k]
    row["CPz_weight"] = w[cpz]
    row["Top_weight_channel"] = P.EEG_CHANNELS[int(np.argmax(np.abs(w)))]
    rows.append(row)

df = pd.DataFrame(rows)
df["SNR_delta"] = df.SNR_LCMV - df.SNR_CPz
df["SNR_ratio"] = df.SNR_LCMV / df.SNR_CPz
df["d_delta"] = df.Cohens_d_LCMV - df.Cohens_d_CPz
df["Noise_reduction_pct"] = 100 * (1 - df.Baseline_RMS_LCMV / df.Baseline_RMS_CPz)
df = df.sort_values("SNR_delta", ascending=False)
df.to_csv(out / "method_difference_per_participant.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
cols = ["Participant", "SNR_CPz", "SNR_LCMV", "SNR_delta", "SNR_ratio", "Cohens_d_CPz", "Cohens_d_LCMV",
        "d_delta", "Baseline_RMS_CPz", "Baseline_RMS_LCMV", "Noise_reduction_pct", "N400_difference_CPz", "Top_weight_channel"]
print(f"N = {len(df)}")
print(df[cols].round(2).to_string(index=False))
print("\nTop 5 by SNR ratio:\n", df.sort_values("SNR_ratio", ascending=False)[cols].head(5).round(2).to_string(index=False))
print("\nTop 5 by Cohen's d delta:\n", df.sort_values("d_delta", ascending=False)[cols].head(5).round(2).to_string(index=False))

A, ANORM, W = map(np.array, (A, ANORM, W)); n = len(A)
mne.io.write_info(out / "group_topography_info.fif", info, overwrite=True)
np.savez(out / "method_topographies.npz", channels=P.EEG_CHANNELS, participants=df.Participant.values,
         template=A, template_norm=ANORM, lcmv_weights=W)

# ---------- figure ----------
mark = np.zeros(len(P.EEG_CHANNELS), bool); mark[cpz] = True
mp = dict(marker="o", markerfacecolor="white", markeredgecolor="black", markersize=9)
onehot = np.zeros(len(P.EEG_CHANNELS)); onehot[cpz] = 1.0
panels = [
    ("TRADITIONAL ERP", "N400 effect (Unrelated − Related)", A.mean(0), "µV",
     "Grand-average difference topography,\n300–500 ms. The traditional method\n"
     "reads this map at ONE electrode: CPz (○).\nN400 effect at CPz = %.2f µV." % A.mean(0)[cpz]),
    ("TRADITIONAL ERP", "Spatial weights", onehot, "weight",
     "Equivalent 'filter': weight 1 on CPz,\n0 everywhere else. All the noise\nat CPz passes straight through."),
    ("SPATIAL LCMV", "Spatial filter weights (group mean)", W.mean(0), "weight",
     "w = C⁻¹a / (aᵀC⁻¹a), per participant,\nthen averaged. Combines all 28 channels;\n"
     "negative weights subtract shared noise.\nUnit gain: wᵀa = 1 (amplitude preserved)."),
    ("SPATIAL LCMV", "Activation pattern (group mean)", ANORM.mean(0), "relative to CPz",
     "Haufe pattern Cw / (wᵀCw): the scalp field\nthe filter extracts. For this unit-gain LCMV\n"
     "it equals the CPz-normalized N400\ntemplate (CPz = 1)."),
]
fig, axes = plt.subplots(1, 4, figsize=(21, 7.4))
for ax, (grp, title, vals, unit, cap) in zip(axes, panels):
    lim = np.abs(vals).max()
    im, _ = mne.viz.plot_topomap(vals, info, axes=ax, cmap="RdBu_r", vlim=(-lim, lim), contours=6,
                                 show=False, mask=mark, mask_params=mp)
    fig.colorbar(im, ax=ax, shrink=0.72, label=unit)
    ax.set_title(f"{grp}\n{title}", fontsize=11.5)
    ax.text(0.0, -0.08, cap, transform=ax.transAxes, ha="left", va="top", fontsize=9.5,
            color="#333333", linespacing=1.45)
fig.add_artist(plt.Line2D([0.5, 0.5], [0.12, 0.9], color="#999999", lw=1, ls="--"))
fig.text(0.01, 0.03,
         f"N = {n} participants (P40 excluded: >25% trials rejected). Window 300–500 ms. Weights and patterns are "
         "dimensionless (template normalized to 1 at CPz); colour scales symmetric around 0, each map scaled to its own maximum. "
         "C = Ledoit–Wolf regularized residual covariance (N400 window). MNE plot_topomap, cubic interpolation.",
         fontsize=9, color="#555555", ha="left", wrap=True)
fig.suptitle("Traditional ERP (CPz) vs spatial LCMV: group topographies", x=0.01, ha="left", fontsize=14)
fig.tight_layout(rect=[0, 0.25, 1, 0.94])
fig.savefig(out / "group_topography_CPz_vs_LCMV.png", dpi=150)
print("saved")

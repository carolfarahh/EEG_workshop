"""Group-average N400 topographies (300-500 ms), using the same loading/rejection as the pipeline."""
import sys, warnings
from pathlib import Path
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pipeline"))
import numpy as np, mne, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.stats import ttest_1samp
import n400_lcmv_pipeline as P

out = REPO / "output"
data = P.DEFAULT_DATA
pids = sorted([d.name for d in data.iterdir() if d.is_dir() and d.name.startswith("P")],
              key=lambda s: int(s[1:]))

rel, unr, wts, used, info = [], [], [], [], None
for pid in pids:
    try:
        set_path = P.find_set_file(data / pid)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ep = mne.read_epochs_eeglab(set_path, verbose="ERROR").pick(P.EEG_CHANNELS)
        eeg = loadmat(set_path, simplify_cells=True); eeg = eeg.get("EEG", eeg)
        flags = np.asarray(eeg["reject"]["rejmanual"]).ravel()
        pct = 100 * (flags != 0).mean()
        if pct > P.DEFAULT_MAX_REJECTION_PCT:
            print(f"{pid}: excluded ({pct:.1f}% rejected)"); continue
        good = ep[flags == 0]
        t = good.times
        win = (t >= P.N400_WINDOW_S[0]) & (t <= P.N400_WINDOW_S[1])
        r = good[[e for e in good.event_id if e.startswith("B2(")]].get_data() * 1e6
        u = good[[e for e in good.event_id if e.startswith("B1(")]].get_data() * 1e6
        rel.append(r.mean(0)[:, win].mean(1)); unr.append(u.mean(0)[:, win].mean(1))
        used.append(pid)
        if info is None:
            info = good.info.copy()
            if info.get_montage() is None:
                info.set_montage("standard_1020", match_case=False)
    except Exception as e:
        print(f"{pid}: skipped ({type(e).__name__}: {e})")

rel, unr = np.array(rel), np.array(unr)
diff = unr - rel
n = len(used)
tval, pval = ttest_1samp(diff, 0)
print(f"N = {n}: {used}")
cpz = P.EEG_CHANNELS.index("CPz")
print(f"Grand-average difference at CPz: {diff.mean(0)[cpz]:.2f} uV; "
      f"most negative channel: {P.EEG_CHANNELS[int(np.argmin(diff.mean(0)))]} "
      f"({diff.mean(0).min():.2f} uV)")
np.savez(out / "group_topography_300-500ms.npz", channels=P.EEG_CHANNELS, participants=used,
         related=rel, unrelated=unr, difference=diff)

mne.io.write_info(out / "group_topography_info.fif", info, overwrite=True)  # electrode positions, for fast replots

fig, axes = plt.subplots(1, 4, figsize=(19, 7.2))
lim_c = np.abs(np.r_[rel.mean(0), unr.mean(0)]).max()
lim_d = np.abs(diff.mean(0)).max()
lim_t = np.abs(tval).max()
panels = [
    (rel.mean(0), lim_c, "Related", "µV",
     "Method: grand-average ERP\n"
     "• Per participant: average of accepted\n  Related trials (bin B2)\n"
     "• Mean amplitude 300–500 ms, each channel\n"
     f"• Averaged across participants (N = {n})"),
    (unr.mean(0), lim_c, "Unrelated", "µV",
     "Method: grand-average ERP\n"
     "• Per participant: average of accepted\n  Unrelated trials (bin B1)\n"
     "• Mean amplitude 300–500 ms, each channel\n"
     f"• Averaged across participants (N = {n})"),
    (diff.mean(0), lim_d, "N400 effect (Unrelated − Related)", "µV",
     "Method: grand-average difference wave\n"
     "• Per participant: Unrelated ERP − Related ERP\n"
     "• Mean amplitude 300–500 ms, each channel\n"
     f"• Averaged across participants (N = {n})\n"
     "• = mean of the LCMV spatial templates"),
    (tval, lim_t, "N400 effect: t-value across participants", "t",
     "Method: mass-univariate one-sample t-test\n"
     "• Per channel: participants' difference\n  amplitudes tested against 0\n"
     f"  (df = {n - 1})\n"
     "• White dots: p < .05, Bonferroni-corrected\n  over 28 channels (α = .0018)"),
]
for ax, (vals, lim, title, unit, method) in zip(axes, panels):
    mask = (pval < 0.05 / len(pval)) if unit == "t" else None
    im, _ = mne.viz.plot_topomap(vals, info, axes=ax, cmap="RdBu_r", vlim=(-lim, lim),
                                 contours=6, show=False, mask=mask,
                                 mask_params=dict(marker="o", markerfacecolor="white",
                                                  markeredgecolor="black", markersize=6))
    fig.colorbar(im, ax=ax, shrink=0.75, label=unit)
    ax.set_title(title, fontsize=11)
    ax.text(0.0, -0.08, method, transform=ax.transAxes, ha="left", va="top",
            fontsize=9.5, color="#333333", linespacing=1.45)
fig.text(0.01, 0.025,
         "All maps: preprocessed ERP CORE epochs, artifact-rejected trials removed (ERPLAB flags); "
         "participants with > 25% rejected trials excluded (P40). "
         "Plotted with MNE plot_topomap: cubic (Clough–Tocher) interpolation between the 28 scalp electrodes, "
         "extrapolated to the head outline; colour scale symmetric around 0 (red = positive, blue = negative).",
         fontsize=9, color="#555555", ha="left", wrap=True)
fig.suptitle(f"Grand-average topography, 300–500 ms (N = {n})", x=0.01, ha="left", fontsize=14)
fig.tight_layout(rect=[0, 0.30, 1, 0.94])
fig.savefig(out / "group_topography_300-500ms.png", dpi=150)
print("saved")

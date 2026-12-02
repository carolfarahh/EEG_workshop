"""
N400 batch pipeline: conventional CPz versus spatial LCMV, for every participant.

Applies the analysis in eeg_n400_corrected.ipynb, unchanged, to each participant folder
(P1, P2, ... P40), writes a summary report for each participant, and combines them into
group summaries.

Input layout (one folder per participant, each holding the preprocessed epoched .set/.fdt pair):
    Participants_data/
        P1/1_N400_shifted_ds_reref_ucbip_hpfilt_ica_corr_cbip_elist_bins_epoch_interp_ar.set (+ .fdt)
        P2/2_N400_..._ar.set (+ .fdt)
        ...

Output layout:
    <out>/
        P1/
            P1_summary.csv                        trial counts, amplitudes, noise and effect size, CPz vs LCMV
            P1_1_spatial_template_topomap.png     notebook section 4
            P1_2_covariance_matrix.png            notebook section 5
            P1_3_residual_variability.png         notebook section 5 (noisiest channel)
            P1_4_waveforms_CPz_vs_LCMV.png        notebook section 7
        P2/ ...
        group_ERP_summary.csv          every participant's values for each method, plus group mean / SD / SEM
        group_grand_average_ERP.csv    grand-average waveforms over time, for each method and condition
        group_grand_average_ERP.png    the same, plotted
        group_statistics.csv           paired comparison of the two methods on each measure
        pipeline_log.txt               full run log, including the reason for any failure

Usage:
    python pipeline/n400_lcmv_pipeline.py             (reads data/Participants_data, writes output/)
    python pipeline/n400_lcmv_pipeline.py --data "C:/path/Participants_data" --out "C:/path/output"
    python pipeline/n400_lcmv_pipeline.py --participants P1 P2 P3
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import traceback
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write figures to files, never open windows
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import ttest_rel, wilcoxon
from sklearn.covariance import LedoitWolf

# ----------------------------------------------------------------------------
# Settings (identical to eeg_n400_corrected.ipynb)
# ----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "data" / "Participants_data"
DEFAULT_OUT = REPO_ROOT / "output"

EEG_CHANNELS = [
    "FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "PO7", "PO3", "O1", "Oz", "Pz", "CPz",
    "FP2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8", "PO8", "PO4", "O2",
]
BASELINE_S = (-0.200, 0.0)
N400_WINDOW_S = (0.300, 0.500)
MEASURE_CHANNEL = "CPz"

# ERP CORE excluded participants with more than 25% of all trials rejected. In this dataset that is P40 only.
DEFAULT_MAX_REJECTION_PCT = 25.0

METHODS = {"CPz": "Conventional CPz", "LCMV": "Spatial LCMV"}

# Rows of each participant's summary: (section, metric key, label, unit)
SUMMARY_ROWS = [
    ("Trials", "Related_trials", "Related trials (accepted)", "count"),
    ("Trials", "Unrelated_trials", "Unrelated trials (accepted)", "count"),
    ("Trials", "Total_trials", "Total trials (accepted)", "count"),
    ("Amplitude 300-500 ms", "Related_mean", "Related mean amplitude", "uV"),
    ("Amplitude 300-500 ms", "Unrelated_mean", "Unrelated mean amplitude", "uV"),
    ("Amplitude 300-500 ms", "N400_difference", "N400 effect (Unrelated - Related)", "uV"),
    ("Noise", "Baseline_RMS", "Baseline RMS (-200 to 0 ms)", "uV"),
    ("Noise", "Related_SD", "Single-trial SD, Related", "uV"),
    ("Noise", "Unrelated_SD", "Single-trial SD, Unrelated", "uV"),
    ("Precision", "SME_related", "SME, Related", "uV"),
    ("Precision", "SME_unrelated", "SME, Unrelated", "uV"),
    ("Precision", "SME_difference", "SME, N400 effect", "uV"),
    ("Effect size", "SNR", "SNR (|N400 effect| / baseline RMS)", "ratio"),
    ("Effect size", "Cohens_d", "Cohen's d (positive = expected N400)", "d"),
    ("Effect size", "Effect_to_SME", "|N400 effect| / SME", "ratio"),
]
METRIC_KEYS = [key for _, key, _, _ in SUMMARY_ROWS]

# Measures compared between methods in group_statistics.csv
GROUP_TEST_METRICS = [
    "N400_difference", "Baseline_RMS", "SNR", "Cohens_d", "SME_difference", "Effect_to_SME",
]

log = logging.getLogger("n400")


# ----------------------------------------------------------------------------
# Analysis (from the notebook)
# ----------------------------------------------------------------------------
def calculate_metrics(related, unrelated, n400_mask, baseline_mask):
    """Notebook section 8. Inputs are trials x time samples."""
    assert related.ndim == 2 and unrelated.ndim == 2
    assert related.shape[1] == len(n400_mask) and unrelated.shape[1] == len(n400_mask)

    amp_r = related[:, n400_mask].mean(axis=1)
    amp_u = unrelated[:, n400_mask].mean(axis=1)
    n_r, n_u = len(amp_r), len(amp_u)
    assert n_r > 1 and n_u > 1

    mean_r, mean_u = amp_r.mean(), amp_u.mean()
    n400_difference = mean_u - mean_r  # Unrelated - Related

    baseline = np.concatenate([related[:, baseline_mask], unrelated[:, baseline_mask]], axis=0)
    baseline_rms = np.sqrt(np.mean(baseline ** 2))
    snr = np.abs(n400_difference) / baseline_rms if baseline_rms > 0 else np.nan

    sd_r, sd_u = amp_r.std(ddof=1), amp_u.std(ddof=1)
    pooled_sd = np.sqrt(((n_r - 1) * sd_r ** 2 + (n_u - 1) * sd_u ** 2) / (n_r + n_u - 2))
    cohens_d = (mean_r - mean_u) / pooled_sd if pooled_sd > 0 else np.nan  # positive = expected N400

    sme_related = sd_r / np.sqrt(n_r)
    sme_unrelated = sd_u / np.sqrt(n_u)
    sme_diff = np.sqrt(sme_related ** 2 + sme_unrelated ** 2)  # assumes independent errors
    effect_to_sme = np.abs(n400_difference) / sme_diff if sme_diff > 0 else np.nan

    return {
        "Related_trials": n_r, "Unrelated_trials": n_u, "Total_trials": n_r + n_u,
        "Related_mean": mean_r, "Unrelated_mean": mean_u, "N400_difference": n400_difference,
        "Baseline_RMS": baseline_rms, "SNR": snr,
        "Related_SD": sd_r, "Unrelated_SD": sd_u, "Cohens_d": cohens_d,
        "SME_related": sme_related, "SME_unrelated": sme_unrelated,
        "SME_difference": sme_diff, "Effect_to_SME": effect_to_sme,
    }


def find_set_file(folder: Path) -> Path:
    sets = sorted(folder.glob("*_ar.set")) or sorted(folder.glob("*.set"))
    if len(sets) != 1:
        raise FileNotFoundError(f"expected exactly one .set file in {folder}, found {len(sets)}")
    if not sets[0].with_suffix(".fdt").exists():
        raise FileNotFoundError(f"missing .fdt next to {sets[0].name}")
    return sets[0]


def process_participant(folder: Path) -> dict:
    """Runs notebook sections 1-8 on one participant and returns everything needed for the outputs."""
    set_path = find_set_file(folder)

    # Section 1: load
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "multiple events per epoch" notice
        epochs = mne.read_epochs_eeglab(set_path, verbose="ERROR")

    # Section 2: scalp channels + ERPLAB artifact rejection flags
    eeg = loadmat(set_path, simplify_cells=True)
    eeg = eeg.get("EEG", eeg)
    epochs_eeg = epochs.copy().pick(EEG_CHANNELS)
    n_total = int(eeg["trials"])
    assert len(epochs_eeg) == n_total, "MNE dropped epochs on import"
    assert np.array_equal(epochs_eeg.selection, np.arange(n_total))
    reject_flags = np.asarray(eeg["reject"]["rejmanual"]).ravel()
    assert len(reject_flags) == n_total, "rejection vector length does not match trial count"
    good_mask = reject_flags == 0

    good_epochs = epochs_eeg[good_mask]
    times = good_epochs.times
    baseline_mask = (times >= BASELINE_S[0]) & (times <= BASELINE_S[1])
    n400_mask = (times >= N400_WINDOW_S[0]) & (times <= N400_WINDOW_S[1])
    assert baseline_mask.any() and n400_mask.any()

    # Section 3: conditions and conventional ERP
    related_keys = [e for e in good_epochs.event_id if e.startswith("B2(")]
    unrelated_keys = [e for e in good_epochs.event_id if e.startswith("B1(")]
    X_related = good_epochs[related_keys].get_data() * 1e6
    X_unrelated = good_epochs[unrelated_keys].get_data() * 1e6
    assert len(X_related) + len(X_unrelated) == len(good_epochs)

    erp_related = X_related.mean(axis=0)
    erp_unrelated = X_unrelated.mean(axis=0)
    erp_diff = erp_unrelated - erp_related
    cpz_idx = good_epochs.ch_names.index(MEASURE_CHANNEL)

    # Section 4: spatial template, CPz-normalized
    a = erp_diff[:, n400_mask].mean(axis=1)
    if np.isclose(a[cpz_idx], 0):
        raise ValueError("CPz template amplitude is too small to normalize")
    a_norm = a / a[cpz_idx]

    # Section 5: residual covariance (N400 window, accepted trials)
    residuals = np.concatenate(
        [X_related - erp_related, X_unrelated - erp_unrelated], axis=0
    )[:, :, n400_mask]
    cov_data = residuals.transpose(0, 2, 1).reshape(-1, len(EEG_CHANNELS))
    C = LedoitWolf().fit(cov_data).covariance_

    # Section 6: LCMV weights with unit gain
    numerator = np.linalg.solve(C, a_norm)
    w = numerator / (a_norm @ numerator)
    assert np.isclose(w @ a_norm, 1.0)

    # Section 7: single-trial reconstruction
    slcmv_related = np.einsum("c,nct->nt", w, X_related)
    slcmv_unrelated = np.einsum("c,nct->nt", w, X_unrelated)
    lr, lu = slcmv_related.mean(axis=0), slcmv_unrelated.mean(axis=0)

    # Section 8: metrics
    metrics = {
        "CPz": calculate_metrics(X_related[:, cpz_idx], X_unrelated[:, cpz_idx], n400_mask, baseline_mask),
        "LCMV": calculate_metrics(slcmv_related, slcmv_unrelated, n400_mask, baseline_mask),
    }

    # Standard error across trials at every time point; the difference SEM assumes
    # independent trials in the two conditions (same assumption as SME_difference).
    def sem(x):
        return x.std(axis=0, ddof=1) / np.sqrt(len(x))

    cpz_sem_r, cpz_sem_u = sem(X_related[:, cpz_idx]), sem(X_unrelated[:, cpz_idx])
    lcmv_sem_r, lcmv_sem_u = sem(slcmv_related), sem(slcmv_unrelated)

    waveforms = pd.DataFrame({
        "time_ms": np.round(times * 1000, 3),
        "CPz_related": erp_related[cpz_idx],
        "CPz_unrelated": erp_unrelated[cpz_idx],
        "CPz_difference": erp_diff[cpz_idx],
        "LCMV_related": lr,
        "LCMV_unrelated": lu,
        "LCMV_difference": lu - lr,
        "CPz_related_sem": cpz_sem_r,
        "CPz_unrelated_sem": cpz_sem_u,
        "CPz_difference_sem": np.sqrt(cpz_sem_r ** 2 + cpz_sem_u ** 2),
        "LCMV_related_sem": lcmv_sem_r,
        "LCMV_unrelated_sem": lcmv_sem_u,
        "LCMV_difference_sem": np.sqrt(lcmv_sem_r ** 2 + lcmv_sem_u ** 2),
    })

    return {
        "set_file": set_path.name,
        "trials_recorded": n_total,
        "trials_rejected": int((~good_mask).sum()),
        "pct_rejected": 100.0 * (~good_mask).sum() / n_total,
        "metrics": metrics,
        "waveforms": waveforms,
        "info": good_epochs.info,
        "channels": good_epochs.ch_names,
        "template": a,
        "covariance": C,
        "residuals": residuals,
    }


# ----------------------------------------------------------------------------
# Per-participant report: one CSV + the notebook's graphs
# ----------------------------------------------------------------------------
def write_participant_summary(pid: str, r: dict, included: bool, max_rej: float, pdir: Path):
    rows = [
        {"Section": "Participant", "Measure": "Source file",
         "Conventional_CPz": r["set_file"], "Spatial_LCMV": r["set_file"], "Unit": ""},
        {"Section": "Participant", "Measure": "Included in group statistics",
         "Conventional_CPz": "yes" if included else "no", "Spatial_LCMV": "yes" if included else "no",
         "Unit": "" if included else f"excluded: more than {max_rej:g}% of trials rejected"},
        {"Section": "Trials", "Measure": "Trials recorded",
         "Conventional_CPz": r["trials_recorded"], "Spatial_LCMV": r["trials_recorded"], "Unit": "count"},
        {"Section": "Trials", "Measure": "Trials rejected (artifacts)",
         "Conventional_CPz": r["trials_rejected"], "Spatial_LCMV": r["trials_rejected"], "Unit": "count"},
        {"Section": "Trials", "Measure": "Percent rejected",
         "Conventional_CPz": round(r["pct_rejected"], 2), "Spatial_LCMV": round(r["pct_rejected"], 2),
         "Unit": "%"},
    ]
    for section, key, label, unit in SUMMARY_ROWS:
        cpz, lcmv = r["metrics"]["CPz"][key], r["metrics"]["LCMV"][key]
        lcmv_unit = "uV-equivalent" if unit == "uV" else unit
        rows.append({"Section": section, "Measure": label,
                     "Conventional_CPz": cpz if unit == "count" else round(float(cpz), 4),
                     "Spatial_LCMV": lcmv if unit == "count" else round(float(lcmv), 4),
                     "Unit": unit if unit == lcmv_unit else f"{unit} (LCMV: {lcmv_unit})"})
    pd.DataFrame(rows).to_csv(pdir / f"{pid}_summary.csv", index=False)


def write_participant_graphs(pid: str, r: dict, pdir: Path):
    channels = r["channels"]

    # 1. Spatial template topomap (notebook section 4)
    info = r["info"].copy()
    if info.get_montage() is None:
        info.set_montage("standard_1020", match_case=False)
    fig, ax = plt.subplots(figsize=(5, 5))
    im, _ = mne.viz.plot_topomap(r["template"], info, axes=ax, cmap="RdBu_r", contours=6, show=False)
    fig.colorbar(im, ax=ax, label="Amplitude (µV)")
    ax.set_title(f"{pid}: N400 spatial template, 300–500 ms")
    fig.savefig(pdir / f"{pid}_1_spatial_template_topomap.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2. Regularized covariance matrix (notebook section 5)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(r["covariance"], cmap="RdBu_r", aspect="equal")
    ax.set_xticks(range(len(channels)))
    ax.set_yticks(range(len(channels)))
    ax.set_xticklabels(channels, rotation=90)
    ax.set_yticklabels(channels)
    fig.colorbar(im, ax=ax, label="Covariance (µV²)")
    ax.set_title(f"{pid}: regularized spatial covariance matrix")
    fig.tight_layout()
    fig.savefig(pdir / f"{pid}_2_covariance_matrix.png", dpi=130)
    plt.close(fig)

    # 3. Residual variability across trials for the noisiest channel
    #    (the notebook plotted C5, which was participant 1's noisiest channel)
    noisy = int(np.argmax(np.diag(r["covariance"])))
    trial_sd = r["residuals"][:, noisy, :].std(axis=1)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(trial_sd, marker="o", markersize=3)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Residual SD (µV)")
    ax.set_title(f"{pid}: {channels[noisy]} residual variability across trials "
                 f"(highest-variance channel)")
    fig.tight_layout()
    fig.savefig(pdir / f"{pid}_3_residual_variability.png", dpi=130)
    plt.close(fig)

    # 4. Average waveforms, CPz vs LCMV (notebook section 7), with SEM bands across trials
    fig = plot_waveforms_with_error(
        r["waveforms"], f"{pid}: CPz vs LCMV",
        "Shaded bands: ±1 SEM across trials (difference: √(SEM²rel + SEM²unrel), "
        "independent trials). Grey window: 300–500 ms N400 window.")
    fig.savefig(pdir / f"{pid}_4_waveforms_CPz_vs_LCMV.png", dpi=130)
    plt.close(fig)


# Colours for the waveform plots (conditions, and the two methods in the comparison panel)
COND_COLORS = {"related": "#257de0", "unrelated": "#f47230", "difference": "#1a1a1a"}
METHOD_COLORS = {"CPz": "#8a8a8a", "LCMV": "#00a888"}


def plot_waveforms_with_error(wf: pd.DataFrame, title: str, note: str):
    """Three panels: CPz conditions, LCMV conditions, and the two difference waves overlaid.
    `wf` holds <method>_<condition> means and matching <method>_<condition>_sem columns."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.6), sharey=True)
    t = wf["time_ms"]

    def band(ax, mean, sem, color, label, ls="-"):
        ax.fill_between(t, mean - sem, mean + sem, color=color, alpha=0.22, linewidth=0)
        ax.plot(t, mean, color=color, linestyle=ls, linewidth=1.8, label=label)

    for ax, method in zip(axes[:2], METHODS):
        for cond, ls in (("related", "-"), ("unrelated", "-"), ("difference", "--")):
            band(ax, wf[f"{method}_{cond}"], wf[f"{method}_{cond}_sem"], COND_COLORS[cond],
                 cond.capitalize(), ls)
        ax.set_title(METHODS[method])
    for method in METHODS:
        band(axes[2], wf[f"{method}_difference"], wf[f"{method}_difference_sem"], METHOD_COLORS[method],
             f"{METHODS[method]} difference")
    axes[2].set_title("N400 effect (Unrelated − Related): CPz vs LCMV")

    for ax in axes:
        ax.axvspan(300, 500, color="gray", alpha=0.12)
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xlabel("Time (ms)")
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("Amplitude (µV-equivalent)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.01, note, fontsize=9, color="#555555", ha="left")
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    return fig


# ----------------------------------------------------------------------------
# Group outputs
# ----------------------------------------------------------------------------
def write_group_outputs(done: dict, status: dict, included: list, max_rej: float, out_dir: Path):
    # group_ERP_summary.csv: per method, every participant, then group mean / SD / SEM of included ones
    rows = []
    for method in METHODS:
        for pid, st in status.items():
            row = {"Method": METHODS[method], "Participant": pid, "Status": st["status"],
                   "Included_in_group": pid in included, "Pct_trials_rejected": st.get("pct_rejected", np.nan),
                   "Note": st.get("note", "")}
            if pid in done:
                row.update(done[pid]["metrics"][method])
            rows.append(row)
        inc = pd.DataFrame([done[p]["metrics"][method] for p in included])
        n = len(inc)
        for label, values in (("Group mean", inc.mean()), ("Group SD", inc.std(ddof=1)),
                              ("Group SEM", inc.std(ddof=1) / np.sqrt(n))):
            rows.append({"Method": METHODS[method], "Participant": f"{label} (N={n})", "Status": "",
                         "Included_in_group": "", "Pct_trials_rejected": np.nan, "Note": "",
                         **values.to_dict()})
    summary = pd.DataFrame(rows)
    front = ["Method", "Participant", "Status", "Included_in_group", "Pct_trials_rejected"]
    summary = summary[front + METRIC_KEYS + ["Note"]]
    for col in ("Related_trials", "Unrelated_trials", "Total_trials"):  # whole numbers for participants
        summary[col] = summary[col].map(
            lambda v: "" if pd.isna(v) else (str(int(v)) if float(v).is_integer() else f"{float(v):.2f}"))
    summary.to_csv(out_dir / "group_ERP_summary.csv", index=False, float_format="%.4f")

    # group_grand_average_ERP.csv: grand-average waveforms of included participants
    if included:
        t = done[included[0]]["waveforms"]["time_ms"]
        ga = pd.DataFrame({"time_ms": t})
        plot_wf = pd.DataFrame({"time_ms": t})
        n_inc = len(included)
        for method in METHODS:
            unit = "uV" if method == "CPz" else "uV_equivalent"
            for cond in ("related", "unrelated", "difference"):
                # participants x time; SEM across participants (the difference SEM comes from each
                # participant's own difference wave, so it is the correct within-subject error)
                stack = np.array([done[p]["waveforms"][f"{method}_{cond}"].to_numpy() for p in included])
                mean = stack.mean(axis=0)
                sem = stack.std(axis=0, ddof=1) / np.sqrt(n_inc) if n_inc > 1 else np.zeros_like(mean)
                ga[f"{method}_{cond}_{unit}"] = mean
                ga[f"{method}_{cond}_sem_{unit}"] = sem
                plot_wf[f"{method}_{cond}"] = mean
                plot_wf[f"{method}_{cond}_sem"] = sem
        ga.to_csv(out_dir / "group_grand_average_ERP.csv", index=False, float_format="%.4f")

        fig = plot_waveforms_with_error(
            plot_wf, f"Grand average (N = {n_inc}): CPz vs LCMV",
            "Shaded bands: ±1 SEM across participants (between-participant variability of each "
            "participant's average waveform). Grey window: 300–500 ms N400 window.")
        fig.savefig(out_dir / "group_grand_average_ERP.png", dpi=130)
        plt.close(fig)

    # group_statistics.csv: paired LCMV vs CPz on included participants
    stats_rows = []
    for metric in GROUP_TEST_METRICS:
        cpz = np.array([done[p]["metrics"]["CPz"][metric] for p in included], dtype=float)
        lcmv = np.array([done[p]["metrics"]["LCMV"][metric] for p in included], dtype=float)
        n = len(cpz)
        row = {"Measure": metric, "N": n,
               "CPz_mean": cpz.mean(), "CPz_SD": cpz.std(ddof=1),
               "LCMV_mean": lcmv.mean(), "LCMV_SD": lcmv.std(ddof=1),
               "Mean_difference_LCMV_minus_CPz": (lcmv - cpz).mean(),
               "t": np.nan, "df": n - 1, "p_ttest": np.nan, "W": np.nan, "p_wilcoxon": np.nan, "Note": ""}
        if n >= 2 and not np.allclose(lcmv, cpz):
            t = ttest_rel(lcmv, cpz)
            wx = wilcoxon(lcmv, cpz)
            row.update({"t": t.statistic, "p_ttest": t.pvalue, "W": wx.statistic, "p_wilcoxon": wx.pvalue})
        else:
            row["Note"] = "identical by construction (unit gain on the fitted template)"
        stats_rows.append(row)
    stats = pd.DataFrame(stats_rows)
    stats.to_csv(out_dir / "group_statistics.csv", index=False, float_format="%.6g")
    return stats


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------
def participant_number(name: str) -> int:
    return int(re.search(r"\d+", name).group())


def setup_logging(out_dir: Path):
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    fh = logging.FileHandler(out_dir / "pipeline_log.txt", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s"))
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(message)s"))
    ch.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(ch)
    mne.set_log_level("ERROR")


def main(argv=None):
    ap = argparse.ArgumentParser(description="N400 CPz vs spatial LCMV batch pipeline")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="folder containing P1, P2, ...")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    ap.add_argument("--participants", nargs="*", help="only these folders, e.g. P1 P2")
    ap.add_argument("--max-rejection-pct", type=float, default=DEFAULT_MAX_REJECTION_PCT,
                    help="exclude from group results if more than this %% of trials were rejected (ERP CORE: 25)")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    setup_logging(args.out)

    folders = sorted((p for p in args.data.iterdir() if p.is_dir() and re.fullmatch(r"P\d+", p.name)),
                     key=lambda p: participant_number(p.name))
    if args.participants:
        folders = [f for f in folders if f.name in set(args.participants)]
    if not folders:
        log.error("No participant folders (P1, P2, ...) found in %s", args.data)
        return 1

    log.info("N400 pipeline: %d participants\n  data: %s\n  out:  %s\n", len(folders), args.data, args.out)

    done, status, included = {}, {}, []
    for i, folder in enumerate(folders, 1):
        pid = folder.name
        try:
            r = process_participant(folder)
            ok = r["pct_rejected"] <= args.max_rejection_pct
            pdir = args.out / pid
            pdir.mkdir(parents=True, exist_ok=True)
            write_participant_summary(pid, r, ok, args.max_rejection_pct, pdir)
            write_participant_graphs(pid, r, pdir)

            done[pid] = {"metrics": r["metrics"], "waveforms": r["waveforms"]}
            status[pid] = {"status": "ok", "pct_rejected": round(r["pct_rejected"], 2),
                           "note": "" if ok else f"excluded: more than {args.max_rejection_pct:g}% of trials rejected"}
            if ok:
                included.append(pid)
            m = r["metrics"]
            log.info("[%2d/%d] %-4s ok   trials R/U %2d/%2d  rejected %5.1f%%  N400 effect %6.2f uV  "
                     "SNR CPz %.2f -> LCMV %.2f%s",
                     i, len(folders), pid, m["CPz"]["Related_trials"], m["CPz"]["Unrelated_trials"],
                     r["pct_rejected"], m["CPz"]["N400_difference"], m["CPz"]["SNR"], m["LCMV"]["SNR"],
                     "" if ok else "   EXCLUDED from group (rejection)")
        except Exception as exc:  # keep going; record the failure
            log.info("[%2d/%d] %-4s FAILED: %s", i, len(folders), pid, exc)
            log.debug(traceback.format_exc())
            status[pid] = {"status": "failed", "note": f"processing error: {exc}"}

    n_failed = sum(s["status"] == "failed" for s in status.values())
    if not included:
        log.error("\nNo participant could be included. See pipeline_log.txt.")
        return 1

    stats = write_group_outputs(done, status, included, args.max_rejection_pct, args.out)

    log.info("\nDone: %d processed, %d failed, %d included in group results.",
             len(done), n_failed, len(included))
    log.info("\nLCMV vs CPz, paired, N = %d:", len(included))
    log.info(stats.set_index("Measure")[["CPz_mean", "LCMV_mean", "t", "p_ttest"]]
             .to_string(float_format=lambda v: f"{v:.4g}"))
    log.info("\nOutputs written to %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

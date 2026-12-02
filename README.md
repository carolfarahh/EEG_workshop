# N400: conventional CPz versus spatial LCMV

Does a participant-specific spatial filter (sensor-space LCMV) measure the N400 more precisely than the conventional single electrode, CPz? This project runs both methods on the 40 participants of the ERP CORE N400 dataset and compares them.

## Contents

| Folder | What's in it |
|---|---|
| `data/Participants_data/P1` … `P40` | Preprocessed, epoched EEG for each participant (`*_ar.set` + `.fdt`, ERPLAB/EEGLAB format), from ERP CORE. Stored with Git LFS. |
| `notebooks/eeg_n400_corrected.ipynb` | The single-participant analysis (participant 1) that the pipeline is based on |
| `pipeline/n400_lcmv_pipeline.py` | Runs the notebook's analysis on every participant and builds the group results |
| `analysis/` | Follow-up group analyses run after the pipeline (see below) |
| `erplab/` | ERPLAB ERPsets (`.erp`) for participants 1 and 2. Stored with Git LFS. |
| `output/` | Results of the latest run (see below) |

## Running the pipeline

Requires Python 3.10+.

```
pip install -r requirements.txt
python pipeline/n400_lcmv_pipeline.py
```

It reads `data/Participants_data` and writes to `output/`. Options:

- `--participants P1 P2`: run only some participants
- `--data <folder>` / `--out <folder>`: use other folders
- `--max-rejection-pct 25`: exclusion threshold (see below)

## Outputs

Each participant gets a folder, `output/P1/` … `output/P40/`:

- `P1_summary.csv`: trial counts, mean amplitudes (300–500 ms), N400 effect, noise, precision and effect sizes, with CPz and LCMV side by side
- `P1_1_spatial_template_topomap.png`: scalp distribution of the N400 effect
- `P1_2_covariance_matrix.png`: regularized residual covariance used by LCMV
- `P1_3_residual_variability.png`: trial-by-trial residual SD of the noisiest channel
- `P1_4_waveforms_CPz_vs_LCMV.png`: average waveforms for both methods, plus the two N400 difference waves overlaid. Shaded bands are ±1 SEM across trials (for the difference wave, √(SEM²related + SEM²unrelated)).

Group files:

- `group_ERP_summary.csv`: every participant's values for each method, plus group mean, SD and SEM
- `group_grand_average_ERP.csv` / `.png`: grand-average waveforms for each method and condition, with ±1 SEM across participants (`_sem` columns in the CSV)
- `group_statistics.csv`: paired LCMV-versus-CPz tests (t-test and Wilcoxon)
- `pipeline_log.txt`: run log

## Follow-up analyses

Run these after the pipeline. Each one writes to `output/`.

```
python analysis/snr_delta_plot.py        # needs output/group_ERP_summary.csv
python analysis/group_topography.py      # reloads the data
python analysis/method_comparison.py     # reloads the data
```

- `group_SNR_delta_distribution.png`: SNR for each participant under both methods, the distribution of the LCMV − CPz difference, and a normal Q–Q plot of it, on raw and log scales, with Shapiro–Wilk, paired t and Wilcoxon results. The differences are right-skewed, so the Wilcoxon (or sign) test is the safer one to report.
- `group_topography_300-500ms.png` (+ `.npz` with the per-participant channel values): grand-average scalp maps for Related, Unrelated and the N400 effect, and a channel-by-channel t-map (one-sample t-test, Bonferroni over 28 channels)
- `group_topography_CPz_vs_LCMV.png`: the traditional method (N400 effect map, read at CPz only) next to the LCMV spatial filter weights and activation pattern, averaged across participants
- `method_difference_per_participant.csv`: each participant's SNR, Cohen's d, baseline noise and SME under both methods, with the gains, sorted by SNR gain (+ `method_topographies.npz` with each participant's template and LCMV weights)

## Analysis settings

These come from the notebook and are unchanged:

- 28 scalp electrodes, −200 to 800 ms epochs, −200 to 0 ms baseline window, 300–500 ms measurement window.
- Conditions: B1 = unrelated target words, B2 = related target words. Only correct trials are used. The N400 effect is unrelated minus related.
- Trials flagged by ERPLAB artifact rejection (`EEG.reject.rejmanual`) are removed.
- Participants with more than 25% of trials rejected are left out of the group results, following ERP CORE. That leaves 39 participants (P40 is excluded, with 65.7% rejected). P40 still gets its own outputs.

## Limitations

The LCMV weights are fitted on the same trials they are scored on. Its advantage in SNR, Cohen's d and SME is therefore optimistic, so treat the current group comparison as descriptive. A cross-validated version would compute the weights on some trials and score them on held-out trials. The N400 effect itself is identical for both methods by construction, because the weights have unit gain on the fitted template.

## Data source and license

The data come from ERP CORE (Kappenman, Farrens, Zhang, Stewart & Luck, 2021, *NeuroImage*, https://doi.org/10.1016/j.neuroimage.2020.117465; https://osf.io/thsqg). They are shared under CC BY-SA 4.0: see `LICENSE-ERP-CORE-DATA.txt`. Credit: *ERP CORE by Emily S. Kappenman and Steven J. Luck.* Under the same license, material derived from the data must also be shared under CC BY-SA 4.0.

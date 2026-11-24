import sys
import os

# Folder containing this file's modules. Use __file__ when run as a script,
# otherwise fall back to the known path (e.g. when run in the Python console).
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = r"D:\OneDrive - The University of Nottingham\OPM-MEG-analysis - OPM2\Scripts\dynemo"

sys.path.insert(0, HERE)                 # dynemo__utility_functions
sys.path.insert(0, os.path.dirname(HERE))  # paths, load, setup, ...

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

import paths
import setup
import load
import functions_analysis
from general_utility_functions import cprint, yprint, rprint
import dynemo__mixing_coefficients_utils as mc


# ============================================================
# DYNEMO TEMPORAL ANALYSIS  (MNE version)
# ------------------------------------------------------------
# Event-locked (evoked) response of the DyNeMo mode time courses (alpha),
# implemented with native MNE objects. This is a 1:1 translation of
# dynemo_VI_temporal_analysis.py meant for side-by-side comparison.
#
# Difference vs. the original V module:
#   - The original epochs the alpha *in alpha-index space* (windows can straddle
#     bad-segment gaps, treating concatenated samples as contiguous).
#   - Here each subject's alpha is mapped back onto a continuous 250 Hz
#     `RawArray` (one `misc` channel per mode) via mc.build_mode_raw, the
#     trimmed/bad-segment gaps are flagged from `valid_mask` as 'BAD_gap'
#     annotations, and epochs are cut with mne.Epochs. With
#     `reject_gap_epochs=True` (default) any epoch overlapping a gap is dropped,
#     which is the cleaner behaviour the valid mask enables. Set it to False to
#     keep all epochs (gap samples then contribute zeros) for a closer count
#     match to V.
# Everything else (events, windows, baseline, smoothing, stats, plots) is
# identical to the original module.
# Group results are kept per dataset (DA1/, DA2/ subfolders): different tasks,
# button boxes and recording lengths.
# ============================================================

################ SETUP ################
use_reweighted_alpha = True

SMOOTH_WINDOW = 1         # samples (~24 ms) used to smooth the evoked curves
RANDOM_STATE = 42
reject_gap_epochs = True  # drop epochs overlapping trimmed / bad-segment gaps

# Statistics: 1-D temporal cluster permutation across subjects (per mode)
run_permutations = False
pval_threshold = 0.05
# dict -> TFCE; float -> two-tailed p for a fixed cluster-forming t threshold
t_thresh = {"start": 0.0, "step": 0.2}
n_permutations = 1024

# Shaded band around each grand-average mode curve: 'sem', 'std', or None
error_band = 'sem'

# DyNeMo trimming used in the regression-spectra step (must match dynemo_II)
from dynemo_config import (n_modes as N_MODES, n_pca as N_PCA, n_embeddings as N_EMBEDDINGS,
                           sequence_length as SEQUENCE_LENGTH, ch_picks as CH_PICKS)

# ------------------------------------------------------------------
# Events to analyse
# ------------------------------------------------------------------
EVENT_JOBS = {
    "fix":       {"epoch_window": (-1.0, 1.0), "baseline": (-1.0, -0.5), "plot_window": (-1.0, 1.0), "limit": None},
    "sac":       {"epoch_window": (-1.0, 1.0), "baseline": (-1.0, -0.5), "plot_window": (-1.0, 1.0), "limit": None},
    "left_but":  {"epoch_window": (-2.0, 2.0), "baseline": (1.0, 1.5),   "plot_window": (-2.0, 2.0), "limit": None},
    "right_but": {"epoch_window": (-2.0, 2.0), "baseline": (1.0, 1.5),   "plot_window": (-2.0, 2.0), "limit": None}
}

# Which of the above to actually run this time
events_to_run = list(EVENT_JOBS.keys())

# ----------------------------
# Paths
# ----------------------------
infered_parameters_path = paths.dynemo_run_save_path(N_MODES, N_PCA, N_EMBEDDINGS, SEQUENCE_LENGTH, CH_PICKS, "DyNeMo_Infered_Parameters")
alpha_subdir = "alpha_reweighted" if use_reweighted_alpha else "alpha"
# Layout: DyNeMo / modes<..>_pca<..>_emb<..>_seq<..>_<ch_picks> / <analysis> / <alpha_subdir>
TEMPORAL_ANALYSIS = paths.dynemo_run_save_path(
    N_MODES, N_PCA, N_EMBEDDINGS, SEQUENCE_LENGTH, CH_PICKS, os.path.join("DyNeMo_Temporal_Analysis", alpha_subdir))
TEMPORAL_PLOTS = paths.dynemo_run_plots_path(
    N_MODES, N_PCA, N_EMBEDDINGS, SEQUENCE_LENGTH, CH_PICKS, os.path.join("Temporal_Analysis", alpha_subdir))

os.makedirs(TEMPORAL_ANALYSIS, exist_ok=True)
os.makedirs(TEMPORAL_PLOTS, exist_ok=True)

# tab10, same as plot_alpha_stack in stage V
mode_colors = [f"C{i}" for i in range(10)]


################ LOAD ALPHAS ################
alp = mc.load_alpha(use_reweighted=use_reweighted_alpha,
                    infered_parameters_path=infered_parameters_path)

exp_info = setup.exp_info()
subjects = exp_info.subjects_ids

cprint(f">>> Sujetos en alpha: {len(alp)}")
cprint(f">>> Sujetos en lista:  {len(subjects)}")

n_modes = alp[0].shape[1]
mode_indices = list(range(n_modes))


################ EVENT-LOCKED ALPHA ################
for epoch_id in events_to_run:

    if epoch_id not in EVENT_JOBS:
        yprint(f">>> Evento '{epoch_id}' sin configuración en EVENT_JOBS, lo salto.")
        continue

    job = EVENT_JOBS[epoch_id]
    epoch_start, epoch_end = job["epoch_window"]
    baseline_start, baseline_end = job["baseline"]
    plot_start, plot_end = job["plot_window"]
    limit = job.get("limit")

    cprint("\n" + "=" * 80)
    cprint(f">>> Evento: {epoch_id}")
    cprint("=" * 80)

    subject_evokeds = {}  # per-subject mean window (n_times, n_modes)
    subject_n_epochs = {}  # only for reporting
    times = None          # epoch time vector (set from the first valid subject)

    for i, subject_code in enumerate(subjects):

        if i >= len(alp):
            rprint(f">>> No hay alpha para {subject_code}")
            continue

        # Continuous 250 Hz mode "raw" (misc channels) + validity mask
        mode_raw, valid_mask, _ = mc.build_mode_raw(
            subject_code=subject_code, alpha_i=alp[i], ch_picks=CH_PICKS,
            n_pca=N_PCA, n_embeddings=N_EMBEDDINGS, sequence_length=SEQUENCE_LENGTH)
        fs = mode_raw.info["sfreq"]
        n_times_full = len(mode_raw.times)

        # Flag trimmed / bad-segment gaps so overlapping epochs can be rejected
        if reject_gap_epochs:
            mode_raw.set_annotations(mc.bad_annotations_from_mask(valid_mask, fs))

        # Define events with the project's own logic (0-based seconds)
        subject = setup.subject(subject_id=subject_code)
        meg_data = load.meg(subject_id=subject_code, meg_params={"data_type": "processed"})
        onset_seconds = mc.get_event_onsets_seconds(subject, meg_data, epoch_id)

        if len(onset_seconds) == 0:
            cprint(f">>> {subject_code}: 0 eventos ({epoch_id})")
            continue

        # Onsets (s) -> mode-raw sample indices
        ev_samples = np.round(onset_seconds * fs).astype(int)
        ev_samples = ev_samples[(ev_samples >= 0) & (ev_samples < n_times_full)]
        ev_samples = np.unique(ev_samples)

        # optionally subsample (e.g. fixations) to balance subjects
        if limit is not None and len(ev_samples) > limit:
            rng = np.random.default_rng(RANDOM_STATE)
            ev_samples = np.sort(rng.choice(ev_samples, size=limit, replace=False))

        events = np.column_stack([ev_samples,
                                  np.zeros_like(ev_samples),
                                  np.ones_like(ev_samples)]).astype(int)

        # NOTE: mne.Epochs(baseline=...) does NOT rescale 'misc' channels, so we
        # epoch WITHOUT baseline here and subtract the baseline-window mean
        # manually below (exactly like the original numpy module).
        epochs = mne.Epochs(mode_raw, events=events, event_id={epoch_id: 1},
                            tmin=epoch_start, tmax=epoch_end,
                            baseline=None,
                            picks="misc", preload=True, proj=False,
                            event_repeated="drop",
                            reject_by_annotation=reject_gap_epochs, verbose=False)

        if len(epochs) == 0:
            cprint(f">>> {subject_code}: 0 epochs válidos ({epoch_id})")
            continue

        cprint(f">>> {subject_code}: {len(epochs)} epochs válidos ({epoch_id})")

        if times is None:
            times = epochs.times.copy()

        data = epochs.get_data()                  # (n_epochs, n_modes, n_times)
        # Manual baseline correction (misc channels are skipped by MNE baseline)
        base_mask = (epochs.times >= baseline_start) & (epochs.times <= baseline_end)
        data = data - data[:, :, base_mask].mean(axis=2, keepdims=True)
        subject_evokeds[subject_code] = data.mean(axis=0).T   # (n_times, n_modes)
        subject_n_epochs[subject_code] = len(epochs)

    if len(subject_evokeds) == 0:
        yprint(f">>> No se generaron epochs para {epoch_id}")
        continue

    for dataset in ("DA1", "DA2"):
        ds_codes = [s for s in subject_evokeds if functions_analysis.subject_dataset(s) == dataset]
        if not ds_codes:
            continue
        out_path = os.path.join(TEMPORAL_ANALYSIS, dataset, epoch_id)
        plots_path = os.path.join(TEMPORAL_PLOTS, dataset)
        os.makedirs(out_path, exist_ok=True)
        os.makedirs(plots_path, exist_ok=True)
        n_epochs_total = sum(subject_n_epochs[s] for s in ds_codes)

        # Two-stage average: mean within subject, then across subjects, so every
        # subject weighs the same regardless of how many epochs survived. Keeps the
        # curve, the error band and the stats all derived from the same array.
        subj_arr = np.stack([subject_evokeds[s] for s in ds_codes], axis=0)  # (n_subjects, n_times, n_modes)
        n_subjects = subj_arr.shape[0]

        # Smooth each subject's curve; the grand mean inherits the smoothing
        kernel = np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW if (SMOOTH_WINDOW and SMOOTH_WINDOW > 1) else None
        if kernel is not None:
            subj_arr = np.apply_along_axis(
                lambda m: np.convolve(m, kernel, mode="same"), axis=1, arr=subj_arr)

        evoked = subj_arr.mean(axis=0)                    # (n_times, n_modes)

        ################ STATISTICS (per-mode temporal cluster permutation) ################
        # Variability band across subjects (per mode): (n_times, n_modes)
        band_err = None
        if error_band and n_subjects >= 2:
            band_err = subj_arr.std(axis=0, ddof=1)
            if error_band == 'sem':
                band_err = band_err / np.sqrt(n_subjects)

        sig_masks = None
        clusters = None
        if run_permutations and n_subjects >= 2:
            sig_masks = {}
            clusters = []
            for m in range(n_modes):
                sig_masks[m], found = mc.temporal_cluster_test(
                    data=subj_arr[:, :, m], t_thresh=t_thresh,
                    n_permutations=n_permutations, pval_threshold=pval_threshold,
                    return_clusters=True)
                clusters.append(found)
            cprint(f">>> {dataset}: permutaciones temporales hechas con N={n_subjects} sujetos")
        elif run_permutations:
            yprint(f">>> {dataset}: muy pocos sujetos con eventos para estadística.")

        # Save evoked table
        cols = {"time_from_event": times}
        for m in range(n_modes):
            cols[f"mode_{m + 1}_alpha_change"] = evoked[:, m]
            if sig_masks is not None:
                cols[f"mode_{m + 1}_significant"] = sig_masks[m]
        csv_path = os.path.join(out_path, f"{epoch_id}_evoked_alpha.csv")
        pd.DataFrame(cols).to_csv(csv_path, index=False)
        cprint(f">>> Tabla evoked guardada: {csv_path}")

        ################ PLOT ################
        fig, ax = plt.subplots(figsize=(10, 5))

        for m in mode_indices:
            color = mode_colors[m % len(mode_colors)]
            # Variability band across subjects
            if band_err is not None:
                ax.fill_between(times, evoked[:, m] - band_err[:, m], evoked[:, m] + band_err[:, m],
                                color=color, alpha=0.15, linewidth=0)
            ax.plot(times, evoked[:, m], color=color,
                    label=f"Mode {m + 1}", linewidth=2, alpha=0.95)

        ax.axvline(0, color="gray", linewidth=0.9, alpha=0.6, linestyle="--")
        ax.axvspan(baseline_start, baseline_end, color="gray", alpha=0.15, label="Baseline")
        ax.set_xlim(plot_start, plot_end)
        if clusters is not None:
            mc.draw_significance_bars(ax, times, clusters, mode_colors)
        ax.set_xlabel(f"Time from {epoch_id} (s)")
        ax.set_ylabel("Alpha change from baseline")
        ax.set_title(f"{dataset} {epoch_id}: DyNeMo alpha evoked response "
                     f"(MNE, N={n_subjects} subjects, {n_epochs_total} epochs)")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        plt.tight_layout()

        out_fig = os.path.join(plots_path, f"{epoch_id}_evoked_alpha.png")
        mc.save_figure(fig, out_fig)
        plt.close()
        cprint(f">>> Figura guardada: {out_fig}")


cprint(">>> Análisis temporal DyNeMo (MNE) terminado.")



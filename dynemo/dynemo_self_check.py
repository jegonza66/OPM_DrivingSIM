"""Small synthetic checks for the DyNeMo stats / plotting helpers.

Run:  python dynemo_self_check.py
"""

import sys
import os

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = r"D:\OneDrive - The University of Nottingham\OPM-MEG-analysis - OPM2\Scripts\dynemo"

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dynemo__mixing_coefficients_utils as mc
import dynemo_VIII_phase_entropy as phase


def main():
    rng = np.random.default_rng(3)

    # temporal_cluster_test: TFCE intervals cover the injected effect, nothing else
    data = rng.normal(size=(10, 40)) * 0.5
    data[:, 15:25] += 2.0
    mask, found = mc.temporal_cluster_test(
        data, t_thresh={"start": 0.0, "step": 0.2}, n_permutations=256,
        return_clusters=True)
    assert mask[15:25].all() and not mask[:10].any()
    assert all(15 <= start < stop <= 30 for start, stop, _ in found)
    assert all(p < 0.05 for _, _, p in found)
    # fixed-threshold path returns the same shape
    mask_t, found_t = mc.temporal_cluster_test(
        data, t_thresh=0.05, n_permutations=64, return_clusters=True)
    assert mask_t.shape == (40,) and found_t

    # stars
    assert mc.stars(0.0005) == "***" and mc.stars(0.2) == "n.s."

    # draw_significance_bars grows the figure and extends the y axis
    fig, ax = plt.subplots(figsize=(6, 4))
    times = np.linspace(-1, 1, 40)
    ax.plot(times, np.zeros(40))
    height = fig.get_figheight()
    top = ax.get_ylim()[1]
    mc.draw_significance_bars(ax, times, [found, []], ["tab:blue", "tab:red"])
    assert fig.get_figheight() > height and ax.get_ylim()[1] > top
    plt.close(fig)

    # entropy: pure profile 0 bits, uniform over 4 modes 2 bits, NaN propagates
    assert np.isclose(phase._entropy(np.array([1.0, 0, 0, 0])), 0.0)
    assert np.isclose(phase._entropy(np.full(4, 0.25)), 2.0)
    assert np.isnan(phase._entropy(np.array([np.nan, 0.5, 0.5])))

    # holm: monotone, bounded, smallest p multiplied by m
    adjusted = phase._holm([0.01, 0.04, 0.03])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])

    # JSD: identical subjects -> 0; each subject in its own mode -> log2(n)
    same = np.tile(np.array([0.7, 0.2, 0.1, 0.0]), (8, 3, 1))
    assert np.allclose(phase._jsd_per_window(same), 0.0)
    apart = np.stack([np.tile(np.eye(4)[s % 4], (3, 1)) for s in range(8)])
    assert np.allclose(phase._jsd_per_window(apart), 2.0)
    # too few subjects -> NaN
    assert np.isnan(phase._jsd_per_window(same[:3])).all()

    # group modal share: everyone in mode 2 -> share 1 for mode 2; padding ignored
    stacked = phase._stack_labels([np.full(10, 2, np.int8), np.full(6, 2, np.int8)] * 4)
    assert stacked.shape == (8, 10) and (stacked[1, 6:] == -1).all()
    share = phase._group_modal_share(stacked, 4)
    assert np.allclose(share, [0, 0, 1, 0])
    # shifting keeps each subject's own label counts and gap positions
    seq = np.tile(np.array([0, 1, 2, 3], np.int8), (8, 5))
    seq[:, -3:] = -1
    seq[:, 7:9] = -1
    shifted = phase._shift_each(seq, np.random.default_rng(0))
    assert np.array_equal(shifted < 0, seq < 0)
    assert np.array_equal(np.sort(shifted[0]), np.sort(seq[0]))
    assert not np.array_equal(shifted[0], seq[0])
    # few subjects per sample -> NaN
    assert np.isnan(phase._group_modal_share(stacked[:3], 4)).all()

    # paired tests: subjects without Audio (DA1) are out of the Friedman but in CF vs DA
    rng = np.random.default_rng(1)
    rows = [{"subject": f"s{i}", "phase": p, "entropy": rng.random()}
            for i in range(8) for p in phase.PHASES if not (i >= 5 and p == "Audio")]
    wide, _, pair_p, pair_n = phase._paired_tests(pd.DataFrame(rows), "entropy")
    assert pair_n["friedman"] == 5 and pair_n[("CF", "DA")] == 8 and pair_n[("CF", "Audio")] == 5
    assert wide.shape == (8, 3) and wide["Audio"].isna().sum() == 3

    # mode_cluster_test (TRFlearn, joint over modes x lags): effect injected in mode 0 only
    trf = rng.normal(size=(12, 3, 50)) * 0.5
    trf[:, 0, 20:30] += 2.0
    sig, runs = mc.mode_cluster_test(trf, {"start": 0.0, "step": 0.2}, n_permutations=256)
    assert sig.shape == (3, 50) and sig[0, 22:28].all() and not sig[1:].any()
    assert all(20 <= start and stop <= 31 for start, stop, _ in runs[0])
    assert mc.significant_runs(np.array([0.5, 0.01, 0.02, 0.5, 0.03])) == [(1, 3, 0.02), (4, 5, 0.03)]

    # TRF group fit (TRFlearn, shared ridge) recovers a known kernel; cache reloads it; permutation test finds it
    import tempfile
    import mne
    import functions_analysis
    sfreq, n_times, true_lag = 100, 6000, 10
    params = {'features': ['ev'], 'regularization': 'median', 'regularization_grid': np.logspace(-3, 1, 3),
              'tmin': {'default': -0.2}, 'tmax': {'default': 0.4}}

    def load_synthetic(subject_id):
        r = np.random.default_rng(int(subject_id))
        events = np.zeros(n_times)
        events[r.choice(np.arange(50, n_times - 50), 120, replace=False)] = 1
        y = r.normal(size=(2, n_times)) * 0.5
        y[0] += np.roll(events, true_lag) * 3  # only ch1 responds
        info = mne.create_info(['ch1', 'ch2'], sfreq, 'misc')
        return mne.io.RawArray(y, info, verbose=False), {'ev': events}

    with tempfile.TemporaryDirectory() as tmp:
        # two DA2-style and two DA1 subjects: each dataset gets its own regularization search
        subs = ['0', '1', *functions_analysis.exp_info.DA1_subjects[:2]]
        kernels, n_events, scales = functions_analysis.cached_trf_group(subs, load_synthetic, params, tmp)
        again, _, _ = functions_analysis.cached_trf_group(subs, None, params, tmp)  # cached: load_subject unused
    kernel = functions_analysis.kernel_units(kernels['0']['ev'], scales['0'], 'original')
    assert n_events['0']['ev'] == 120 and np.allclose(again['0']['ev'].data, kernels['0']['ev'].data)
    assert np.argmax(kernel.data[0]) == np.argmin(np.abs(kernel.times - true_lag / sfreq))
    assert np.abs(kernel.data[0]).max() > 5 * np.abs(kernel.data[1]).max()  # ch1 responds, ch2 is noise
    data = np.stack([kernels[s]['ev'].data.T for s in subs] * 3)  # (subjects, times, channels)
    mask, _ = functions_analysis.run_permutations_test(data, 0.05, {'start': 0, 'step': 0.2}, n_permutations=256)
    assert mask[np.argmin(np.abs(kernel.times - true_lag / sfreq)), 0]

    print("dynemo self-check OK")


if __name__ == "__main__":
    main()

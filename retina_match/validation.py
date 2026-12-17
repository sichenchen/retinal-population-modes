"""Permutation validation for posterior-weighted similarity."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd

from .final_similarity import BLOCKS, recording_similarity


def bh_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def feature_scramble_null(
    prepared,
    pairs,
    sigmas,
    n_permutations=500,
    seed=20261006,
    shuffle_names=None,
):
    """Independently permute mode rows within each feature block.

    Posterior profiles and the observed calibration are kept fixed. ``pairs``
    is an iterable of ``(recording_A, recording_B)`` tuples and supports both
    corresponding run1/run2 tests and all-pair run2 tests.  By default every
    recording appearing in ``pairs`` is shuffled.  For the directional
    run1-versus-scrambled-run2 test, pass only the run2 names in
    ``shuffle_names``.
    """
    pairs = list(pairs)
    names = sorted({name for pair in pairs for name in pair})
    shuffled_set = set(names if shuffle_names is None else shuffle_names)
    unknown = shuffled_set.difference(names)
    if unknown:
        raise ValueError(f"shuffle_names contains recordings not used in pairs: {sorted(unknown)}")
    rng = np.random.default_rng(seed)
    observed = {
        pair: recording_similarity(prepared[pair[0]], prepared[pair[1]], sigmas)
        for pair in pairs
    }
    rows = []
    for permutation in range(n_permutations):
        shuffled = {}
        for name in names:
            shuffled[name] = {}
            for block in BLOCKS:
                values = prepared[name][block]
                shuffled[name][block] = (
                    values[rng.permutation(len(values))]
                    if name in shuffled_set
                    else values
                )
            shuffled[name]["posterior"] = prepared[name]["posterior"]
        for a, b in pairs:
            rows.append({
                "permutation": permutation,
                "recording_A": a,
                "recording_B": b,
                "null_similarity_pct": recording_similarity(shuffled[a], shuffled[b], sigmas),
            })
    null = pd.DataFrame(rows)
    summaries = []
    for a, b in pairs:
        values = null.loc[
            (null.recording_A == a) & (null.recording_B == b), "null_similarity_pct"
        ].to_numpy()
        obs = observed[(a, b)]
        upper = float(np.quantile(values, 0.975))
        summaries.append({
            "recording_A": a,
            "recording_B": b,
            "observed_similarity_pct": obs,
            "null_mean_pct": float(values.mean()),
            "null_q025_pct": float(np.quantile(values, 0.025)),
            "null_q975_pct": upper,
            "p_value_one_sided": float((1 + np.sum(values >= obs)) / (n_permutations + 1)),
            "observed_above_null_q975": bool(obs > upper),
        })
    pair_summary = pd.DataFrame(summaries)
    pair_summary["p_fdr_bh"] = bh_adjust(pair_summary.p_value_one_sided)
    null_means = null.groupby("permutation").null_similarity_pct.mean().to_numpy()
    observed_mean = float(np.mean(list(observed.values())))
    group_summary = pd.DataFrame([{
        "n_pairs": len(pairs),
        "n_permutations": n_permutations,
        "observed_mean_pct": observed_mean,
        "null_mean_pct": float(null_means.mean()),
        "null_q025_pct": float(np.quantile(null_means, 0.025)),
        "null_q975_pct": float(np.quantile(null_means, 0.975)),
        "p_value_one_sided": float((1 + np.sum(null_means >= observed_mean)) / (n_permutations + 1)),
    }])
    return null, pair_summary, group_summary


def exact_identity_permutation(similarity_matrix, run1_names, run2_names):
    """Exact identity-label test for corresponding run1/run2 recordings."""
    run1_names, run2_names = list(run1_names), list(run2_names)
    if len(run1_names) != len(run2_names):
        raise ValueError("run1_names and run2_names must have equal length")
    values = np.asarray(similarity_matrix, dtype=float)
    n = len(run1_names)
    if values.shape != (n, n):
        raise ValueError(f"similarity_matrix must have shape {(n, n)}, got {values.shape}")
    observed = float(np.mean(np.diag(values)))
    null = np.fromiter(
        (np.mean(values[np.arange(n), order]) for order in permutations(range(n))),
        dtype=float,
    )
    return {
        "observed_mean_pct": observed,
        "null_mean_pct": float(null.mean()),
        "null_q025_pct": float(np.quantile(null, 0.025)),
        "null_q975_pct": float(np.quantile(null, 0.975)),
        "p_value_one_sided": float(np.mean(null >= observed)),
        "n_permutations": int(len(null)),
    }, null

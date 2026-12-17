"""Posterior-weighted cross-recording mode similarity.

This is the canonical similarity implementation used for the final analyses.
It deliberately does not perform Hungarian matching, greedy matching, or
distance gating.  Mode-pair similarities are integrated over aligned trial
time using mean posterior state probabilities.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


BLOCKS = ("emission", "temporal", "overlap")
PHI_QUANTILES = (0.25, 0.50, 0.75)


def _as_transition_matrix(fp):
    if "A" in fp:
        A = np.asarray(fp["A"], dtype=float)
    elif "A_row" in fp:
        A = np.asarray(fp["A_row"], dtype=float)
    else:
        raise KeyError("fingerprint must contain 'A' or 'A_row'")
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"transition matrix must be square, got {A.shape}")
    return A


def _reshape_training_modes(z_train_reps, rep_len=3000):
    Z = np.asarray(z_train_reps)
    if Z.ndim == 1:
        if Z.size % rep_len:
            raise ValueError(f"decoded sequence length {Z.size} is not divisible by {rep_len}")
        Z = Z.reshape(-1, rep_len)
    if Z.ndim != 2 or Z.shape[1] != rep_len:
        raise ValueError(f"z_train_reps must have shape (n_reps, {rep_len}), got {Z.shape}")
    return Z.astype(int, copy=False)


def _resolve_pair_probs_all(item):
    """Return Chow-Liu edge tables from a recording input dictionary."""
    if "pair_probs_all" in item:
        return item["pair_probs_all"]
    if "model" in item and hasattr(item["model"], "emission"):
        pair_probs_all = getattr(item["model"].emission, "pair_probs_all", None)
        if pair_probs_all is not None:
            return pair_probs_all
    if "emission" in item:
        pair_probs_all = getattr(item["emission"], "pair_probs_all", None)
        if pair_probs_all is not None:
            return pair_probs_all
    raise KeyError(
        "each recording must provide 'pair_probs_all', 'model' with "
        "model.emission.pair_probs_all, or an 'emission' object with "
        "emission.pair_probs_all"
    )


def _phi_quantile_features(pair_probs_all, K, quantiles=PHI_QUANTILES):
    """Summarize firing-rate-adjusted Chow-Liu edge dependence per mode."""
    if len(pair_probs_all) != K:
        raise ValueError(
            f"pair_probs_all must contain one edge-table dictionary per mode; "
            f"expected {K}, got {len(pair_probs_all)}"
        )
    features = np.zeros((K, len(quantiles)), dtype=float)
    for k, pair_tables in enumerate(pair_probs_all):
        phi_values = []
        for table in pair_tables.values():
            joint = np.asarray(table, dtype=float)
            if joint.shape != (2, 2) or not np.all(np.isfinite(joint)):
                raise ValueError(f"mode {k}: every edge table must be a finite 2x2 array")
            joint = np.clip(joint, 0.0, None)
            total = float(joint.sum())
            if total <= 0.0:
                continue
            joint = joint / total
            p_i = float(joint[1, :].sum())
            p_j = float(joint[:, 1].sum())
            denominator = np.sqrt(p_i * (1.0 - p_i) * p_j * (1.0 - p_j))
            if denominator > 1e-12:
                phi = (float(joint[1, 1]) - p_i * p_j) / denominator
                phi_values.append(float(np.clip(phi, -1.0, 1.0)))
        if phi_values:
            features[k] = np.quantile(np.asarray(phi_values), quantiles)
        # An empty/degenerate edge set is represented as zero dependence.
    return features


def raw_feature_blocks(
    fp,
    z_train_reps,
    *,
    pair_probs_all,
    phi_quantiles=PHI_QUANTILES,
    n_stimulus_epochs=10,
    overlap_threshold=0.60,
    absent_code=1.0,
    rep_len=3000,
):
    """Construct uncalibrated emission, temporal, and overlap blocks.

    Emission features are Q25, Q50, and Q75 of the Chow-Liu edge phi
    coefficients for each mode.  Phi removes the dependence expected from the
    two cells' marginal firing probabilities; firing-rate summaries are not
    included as features.  Temporal features are raw Aii, full transition-row
    entropy, and off-diagonal transition entropy.  Overlap is computed from
    training Viterbi sequences only.
    """
    p1 = np.asarray(fp["p1"], dtype=float)
    if p1.ndim != 2 or not np.all(np.isfinite(p1)):
        raise ValueError("fp['p1'] must be a finite (K, n_cells) array")
    K = p1.shape[0]

    emission = _phi_quantile_features(
        pair_probs_all,
        K,
        quantiles=phi_quantiles,
    )

    A = _as_transition_matrix(fp)
    if A.shape != (K, K):
        raise ValueError(f"transition matrix shape {A.shape} does not match K={K}")
    A_safe = np.clip(A, 0.0, None)
    row_sum = A_safe.sum(axis=1, keepdims=True)
    A_safe = np.divide(A_safe, row_sum, out=np.zeros_like(A_safe), where=row_sum > 0)
    Aii = np.diag(A_safe)
    H_full = -(A_safe * np.log(A_safe + 1e-12)).sum(axis=1)
    off_diagonal = A_safe.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    off_sum = off_diagonal.sum(axis=1, keepdims=True)
    off_diagonal = np.divide(
        off_diagonal,
        off_sum,
        out=np.zeros_like(off_diagonal),
        where=off_sum > 0,
    )
    H_off = -(off_diagonal * np.log(off_diagonal + 1e-12)).sum(axis=1)
    temporal_raw = np.column_stack([Aii, H_full, H_off])

    Z = _reshape_training_modes(z_train_reps, rep_len=rep_len)
    if Z.min() < 0 or Z.max() >= K:
        raise ValueError("z_train_reps contains a state label outside [0, K)")
    if rep_len % n_stimulus_epochs:
        raise ValueError("rep_len must be divisible by n_stimulus_epochs")
    epoch_len = rep_len // n_stimulus_epochs
    overlap = np.zeros((K, n_stimulus_epochs), dtype=float)
    for k in range(K):
        epoch_occupancy = np.array([
            np.mean(Z[:, b * epoch_len:(b + 1) * epoch_len] == k)
            for b in range(n_stimulus_epochs)
        ])
        maximum = float(epoch_occupancy.max())
        relative = epoch_occupancy / maximum if maximum > 1e-12 else np.zeros_like(epoch_occupancy)
        present = relative >= overlap_threshold
        overlap[k] = np.where(present, 0.0, absent_code)

    return {
        "emission_raw": emission,
        "temporal_raw": temporal_raw,
        "overlap_raw": overlap,
    }


def prepare_recordings(recordings):
    """Build final feature blocks for a calibration cohort.

    ``recordings`` maps names to dictionaries with ``fp``, ``z_train_reps``,
    ``posterior``, and either ``pair_probs_all`` or the fitted ``model``.
    Temporal median/IQR calibration is pooled across every mode in every
    supplied recording. Blocks are divided by sqrt(3), sqrt(3), and sqrt(10),
    respectively.
    """
    if len(recordings) < 2:
        raise ValueError("at least two recordings are required")
    raw = {
        name: raw_feature_blocks(
            item["fp"],
            item["z_train_reps"],
            pair_probs_all=_resolve_pair_probs_all(item),
        )
        for name, item in recordings.items()
    }
    pooled_temporal = np.concatenate([item["temporal_raw"] for item in raw.values()], axis=0)
    temporal_median = np.median(pooled_temporal, axis=0)
    temporal_iqr = np.quantile(pooled_temporal, 0.75, axis=0) - np.quantile(
        pooled_temporal, 0.25, axis=0
    )
    if np.any(~np.isfinite(temporal_iqr)) or np.any(temporal_iqr <= 1e-12):
        raise ValueError(f"invalid pooled temporal IQR: {temporal_iqr}")

    prepared = {}
    for name, item in recordings.items():
        posterior = np.asarray(item["posterior"], dtype=float)
        K = raw[name]["emission_raw"].shape[0]
        if posterior.ndim != 2 or posterior.shape[0] != K:
            raise ValueError(f"{name}: posterior must have shape (K, time), got {posterior.shape}")
        if not np.allclose(posterior.sum(axis=0), 1.0, atol=1e-6):
            raise ValueError(f"{name}: posterior columns must sum to one")
        prepared[name] = {
            "emission": raw[name]["emission_raw"] / np.sqrt(3.0),
            "temporal": ((raw[name]["temporal_raw"] - temporal_median) / temporal_iqr) / np.sqrt(3.0),
            "overlap": raw[name]["overlap_raw"] / np.sqrt(10.0),
            "posterior": posterior,
        }
    calibration = {
        "temporal_median": temporal_median,
        "temporal_iqr": temporal_iqr,
        "recording_names": list(recordings),
    }
    return prepared, calibration


def fit_block_sigmas(prepared, recording_names=None):
    """Pair-balanced block calibration across the requested recordings."""
    names = list(prepared) if recording_names is None else list(recording_names)
    if len(names) < 2:
        raise ValueError("at least two calibration recordings are required")
    pair_medians = {block: [] for block in BLOCKS}
    for a, b in combinations(names, 2):
        for block in BLOCKS:
            xa, xb = prepared[a][block], prepared[b][block]
            distances = np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=2)
            pair_medians[block].append(float(np.median(distances)))
    sigmas = {block: float(np.median(values)) for block, values in pair_medians.items()}
    if any(not np.isfinite(value) or value <= 1e-12 for value in sigmas.values()):
        raise ValueError(f"invalid block sigmas: {sigmas}")
    return sigmas


def mode_similarity_matrix(left, right, sigmas):
    """Equal mean of the three block-specific Gaussian kernels."""
    kernels = {}
    distances = {}
    for block in BLOCKS:
        distance = np.linalg.norm(
            left[block][:, None, :] - right[block][None, :, :], axis=2
        )
        distances[block] = distance
        kernels[block] = np.exp(-0.5 * (distance / float(sigmas[block])) ** 2)
    similarity = sum(kernels.values()) / len(BLOCKS)
    return similarity, distances, kernels


def recording_similarity(left, right, sigmas, return_details=False):
    """Posterior-weighted mean similarity over aligned time bins."""
    feature_similarity, distances, kernels = mode_similarity_matrix(left, right, sigmas)
    pa, pb = left["posterior"], right["posterior"]
    if pa.shape[1] != pb.shape[1]:
        raise ValueError(f"posterior time lengths differ: {pa.shape[1]} vs {pb.shape[1]}")
    aligned = (pa @ pb.T) / pa.shape[1]
    value = float(100.0 * np.sum(aligned * feature_similarity))
    if not return_details:
        return value
    return value, {
        "feature_similarity": feature_similarity,
        "posterior_overlap": aligned,
        "contribution": aligned * feature_similarity,
        "distances": distances,
        "block_kernels": kernels,
    }


def pairwise_similarity_table(prepared, sigmas, recording_names=None):
    names = list(prepared) if recording_names is None else list(recording_names)
    rows = []
    for a, b in combinations(names, 2):
        rows.append({
            "recording_A": a,
            "recording_B": b,
            "similarity_pct": recording_similarity(prepared[a], prepared[b], sigmas),
        })
    return pd.DataFrame(rows)


def mode_pair_contributions(left, right, sigmas):
    value, details = recording_similarity(left, right, sigmas, return_details=True)
    contribution = details["contribution"]
    rows = []
    for i, j in np.ndindex(contribution.shape):
        rows.append({
            "mode_A_0based": i,
            "mode_B_0based": j,
            "mode_feature_similarity_pct": 100.0 * details["feature_similarity"][i, j],
            "aligned_posterior_overlap_pct": 100.0 * details["posterior_overlap"][i, j],
            "share_of_recording_similarity_pct": 100.0 * contribution[i, j] / (value / 100.0),
        })
    return pd.DataFrame(rows).sort_values("share_of_recording_similarity_pct", ascending=False)


def mean_posterior_profile(model, repetitions):
    """Average posterior P(Z_t=k|X) across aligned repetitions.

    The fitted model is held fixed.  Every repetition is inferred separately,
    so the initial distribution is reset at the beginning of each trial.
    """
    reps = list(repetitions) if not isinstance(repetitions, np.ndarray) else repetitions
    if len(reps) == 0:
        raise ValueError("repetitions is empty")
    profiles = [np.asarray(model.posterior(X), dtype=float).T for X in reps]
    shapes = {x.shape for x in profiles}
    if len(shapes) != 1:
        raise ValueError(f"all posterior profiles must share one shape, got {shapes}")
    return np.mean(profiles, axis=0)

# -*- coding: utf-8 -*-
"""Utility functions for saving and loading the canonical Prentice-L1 HMM."""

import numpy as np

from .emissions_prentice_l1 import ChowLiuL1Emission


def logsumexp(a, axis=None, keepdims=False):
    a = np.asarray(a)
    a_max = np.max(a, axis=axis, keepdims=True)
    if np.isneginf(a_max).all():
        out = -np.inf
        if keepdims:
            return out
        return np.squeeze(out, axis=axis) if axis is not None else out
    out = a_max + np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True))
    if not keepdims and axis is not None:
        out = np.squeeze(out, axis=axis)
    return out


def save_chowliu_hmm(model, path, **meta):
    """Save HMM and Chow-Liu emission parameters to an NPZ file."""
    np.savez(
        path,
        pi=model.pi,
        A=model.A,
        p1_all=model.emission.p1_all,
        edges_all=model.emission.edges_all,
        pair_probs_all=model.emission.pair_probs_all,
        **meta,
    )


def load_chowliu_hmm(path):
    """Load an HMM using the canonical normalized Prentice-L1 emission."""
    data = np.load(path, allow_pickle=True)
    K = int(data["N_MODES"])
    N = int(data["N"])

    emission = ChowLiuL1Emission(
        K=K,
        N=N,
        random_state=int(data["random_state"]),
        eta=float(data["eta"]),
        alpha=float(data["alpha"]),
    )
    emission.p1_all = data["p1_all"]
    emission.edges_all = data["edges_all"]
    emission.pair_probs_all = data["pair_probs_all"]

    from .hmm_models import HMMModel

    model = HMMModel(K, emission, random_state=int(data["random_state"]))
    model.pi = data["pi"]
    model.A = data["A"]
    return model

# -*- coding: utf-8 -*-

import numpy as np


# ============================================================
# Scaling helpers
# ============================================================

def joint_zscore(XA, XB, eps=1e-12):
    Xall = np.vstack([XA, XB])
    mu = Xall.mean(axis=0, keepdims=True)
    sd = Xall.std(axis=0, keepdims=True) + eps
    return (XA - mu) / sd, (XB - mu) / sd


def joint_robust_scale(XA, XB, eps=1e-12):
    Xall = np.vstack([XA, XB])
    med = np.median(Xall, axis=0, keepdims=True)
    mad = np.median(np.abs(Xall - med), axis=0, keepdims=True)
    scale = 1.4826 * mad + eps
    return (XA - med) / scale, (XB - med) / scale


def columnwise_permutation_null(X, rng):
    X = np.asarray(X, float).copy()
    for j in range(X.shape[1]):
        X[:, j] = X[rng.permutation(X.shape[0]), j]
    return X


# ============================================================
# Time-profile / empirical temporal features
# ============================================================

def _get_run_starts_ends(mask_1d):
    """
    Find the start and end indices of contiguous True runs.

    Parameters
    ----------
    mask_1d : array-like, shape (T,)
        One-dimensional Boolean or binary mask. A True value
        indicates that the target HMM mode is active.

    Returns
    -------
    starts : np.ndarray
        Start index of every contiguous True run.

    ends : np.ndarray
        Inclusive end index of every contiguous True run.

    Notes
    -----
    This helper is used to identify individual visits to an HMM
    mode. For example, the mask [1, 1, 0, 1] contains two runs:
    indices 0-1 and index 3.
    """
    x = np.asarray(mask_1d)

    if x.ndim != 1:
        raise ValueError(f"mask_1d must be 1D, got shape={x.shape}")

    x = x.astype(bool).astype(np.int8)
    padded = np.concatenate(([0], x, [0]))
    dx = np.diff(padded)

    starts = np.flatnonzero(dx == 1)
    ends = np.flatnonzero(dx == -1) - 1

    if starts.size != ends.size:
        raise ValueError(
            f"Run parsing failed: starts.shape={starts.shape}, ends.shape={ends.shape}"
        )

    return starts, ends


def compute_dwell_and_gap_times(
    modes,
    K=None,
    bin_size_s=1.0,
    n_reps=10,
    rep_len=3000,
):
    """
    Compute empirical dwell times, gap times, visit counts, and
    occupancy for every HMM mode.

    Parameters
    ----------
    modes : array-like
        Decoded HMM mode labels. The input may have shape
        (n_reps * rep_len,) or (n_reps, rep_len).

    K : int or None, optional
        Total number of HMM modes. If None, K is inferred from
        the largest observed mode label.

    bin_size_s : float, optional
        Duration of one time bin in seconds.

    n_reps : int, optional
        Number of independent stimulus repetitions.

    rep_len : int, optional
        Number of time bins in each repetition.

    Returns
    -------
    dwell_times_per_mode : list of np.ndarray
        Empirical dwell durations, in seconds, for every mode.

    gap_times_per_mode : list of np.ndarray
        Time intervals, in seconds, between consecutive visits
        to the same mode.

    n_visits_per_mode : np.ndarray, shape (K,)
        Number of contiguous visits to every mode.

    occ_per_mode : np.ndarray, shape (K,)
        Fraction of all time bins assigned to every mode.

    Notes
    -----
    Dwell and gap events are calculated separately inside each
    repetition. Events are never joined across repetition
    boundaries, even when two adjacent repetitions end and begin
    with the same mode label.
    """
    Z = np.asarray(modes)

    if not np.issubdtype(Z.dtype, np.integer):
        if (
            np.all(np.isfinite(Z))
            and np.allclose(Z, np.round(Z))
        ):
            Z = np.round(Z).astype(int)
        else:
            raise ValueError(
                "modes must contain integer labels, "
                f"got dtype={Z.dtype}"
            )

    if bin_size_s <= 0:
        raise ValueError(
            "bin_size_s must be positive"
        )

    # Convert modes to shape (n_reps, rep_len)
    if Z.ndim == 1:
        expected_size = n_reps * rep_len

        if Z.size != expected_size:
            raise ValueError(
                f"Expected {expected_size} mode labels, "
                f"got {Z.size}"
            )

        Z_reps = Z.reshape(
            n_reps,
            rep_len,
        )

    elif Z.ndim == 2:
        if Z.shape != (n_reps, rep_len):
            raise ValueError(
                "Expected modes shape "
                f"{(n_reps, rep_len)}, "
                f"got {Z.shape}"
            )

        Z_reps = Z

    else:
        raise ValueError(
            "modes must be 1D or 2D, "
            f"got shape={Z.shape}"
        )

    if K is None:
        K = int(Z_reps.max()) + 1

    if Z_reps.min() < 0:
        raise ValueError(
            "Mode labels must be non-negative"
        )

    if Z_reps.max() >= K:
        raise ValueError(
            f"Found mode label {Z_reps.max()}, "
            f"but K={K}"
        )

    dwell_times_per_mode = []
    gap_times_per_mode = []

    n_visits_per_mode = np.zeros(
        K,
        dtype=float,
    )

    occ_per_mode = np.zeros(
        K,
        dtype=float,
    )

    for k in range(K):
        # Occupancy across all repetitions
        occ_per_mode[k] = np.mean(
            Z_reps == k
        )

        dwell_events = []
        gap_events = []

        # Process every repetition separately
        for repetition in range(n_reps):
            mask = (
                Z_reps[repetition] == k
            )

            starts, ends = _get_run_starts_ends(
                mask
            )

            if starts.size == 0:
                continue

            dwells = (
                ends
                - starts
                + 1
            ) * bin_size_s

            dwell_events.append(
                dwells.astype(float)
            )

            if starts.size > 1:
                gaps = (
                    starts[1:]
                    - ends[:-1]
                    - 1
                ) * bin_size_s

                gap_events.append(
                    gaps.astype(float)
                )

        if dwell_events:
            dwell_times = np.concatenate(
                dwell_events
            )
        else:
            dwell_times = np.array(
                [],
                dtype=float,
            )

        if gap_events:
            gap_times = np.concatenate(
                gap_events
            )
        else:
            gap_times = np.array(
                [],
                dtype=float,
            )

        dwell_times_per_mode.append(
            dwell_times
        )

        gap_times_per_mode.append(
            gap_times
        )

        n_visits_per_mode[k] = (
            dwell_times.size
        )

    return (
        dwell_times_per_mode,
        gap_times_per_mode,
        n_visits_per_mode,
        occ_per_mode,
    )


def summarize_event_times(
    times_per_mode,
    prefix,
    qs=(0.10, 0.25, 0.50, 0.75, 0.90),
):
    """
    Summarize empirical event durations separately for every mode.

    Parameters
    ----------
    times_per_mode : sequence of array-like
        One array of event durations for each HMM mode. Events may
        represent dwell times, gap times, or another duration.

    prefix : str
        Prefix used to construct the returned dictionary keys.
        For example, prefix="dwell" produces keys such as
        "mean_dwell_emp" and "dwell_quantiles_emp".

    qs : sequence of float, optional
        Quantile probabilities to calculate. Values must be
        strictly increasing and lie between 0 and 1.

    Returns
    -------
    summary : dict
        Dictionary containing the mean, median, standard deviation,
        coefficient of variation, number of events, and requested
        quantiles for every mode.

    Notes
    -----
    Modes with no observed events retain NaN summary values and an
    event count of zero. The coefficient of variation is defined
    as the standard deviation divided by the mean.
    """
    K = len(times_per_mode)

    mean_emp = np.full(K, np.nan, dtype=float)
    median_emp = np.full(K, np.nan, dtype=float)
    std_emp = np.full(K, np.nan, dtype=float)
    cv_emp = np.full(K, np.nan, dtype=float)
    n_emp = np.zeros(K, dtype=float)
    quantiles_emp = np.full((K, len(qs)), np.nan, dtype=float)

    for k, arr in enumerate(times_per_mode):
        arr = np.asarray(arr, dtype=float)

        if arr.size == 0:
            continue

        mean_emp[k] = arr.mean()
        median_emp[k] = np.median(arr)
        std_emp[k] = arr.std()
        cv_emp[k] = std_emp[k] / (mean_emp[k] + 1e-12)
        n_emp[k] = arr.size
        quantiles_emp[k] = np.quantile(arr, qs)

    return {
        f"mean_{prefix}_emp": mean_emp,
        f"median_{prefix}_emp": median_emp,
        f"std_{prefix}_emp": std_emp,
        f"cv_{prefix}_emp": cv_emp,
        f"n_{prefix}_emp": n_emp,
        f"{prefix}_quantiles_emp": quantiles_emp,
    }

def compute_time_profile(
    modes,
    K=None,
    n_bins_profile=30,
    n_reps=10,
    rep_len=3000,
    normalize_shape=True,
    eps=1e-12,
):
    """
    Compute the empirical mode-usage profile across trial time.

    Parameters
    ----------
    modes : array-like, shape (n_reps * rep_len,)
        One-dimensional decoded HMM mode sequence.

    K : int or None, optional
        Total number of HMM modes. If None, K is inferred from the
        observed labels.

    n_bins_profile : int, optional
        Number of coarse temporal bins used to divide one
        repetition.

    n_reps : int, optional
        Number of stimulus repetitions.

    rep_len : int, optional
        Number of time bins in each repetition.

    normalize_shape : bool, optional
        If True, normalize each mode's temporal profile so that it
        sums to one across coarse time bins.

    eps : float, optional
        Small numerical constant used to avoid division by zero.

    Returns
    -------
    prof : np.ndarray, shape (K, n_bins_profile)
        Mean occupancy of every mode in every coarse time bin,
        averaged across repetitions.

    prof_shape : np.ndarray, shape (K, n_bins_profile)
        Row-normalized temporal profile. Each row describes where
        a mode tends to occur within a repetition.

    Notes
    -----
    The raw profile approximates P(mode | time bin). When coarse
    bins have equal duration, the normalized profile is
    proportional to P(time bin | mode).
    """
    Z = np.asarray(modes)

    if Z.ndim != 1:
        raise ValueError(f"modes must be 1D, got shape={Z.shape}")

    if not np.issubdtype(Z.dtype, np.integer):
        if np.all(np.isfinite(Z)) and np.allclose(Z, np.round(Z)):
            Z = np.round(Z).astype(int)
        else:
            raise ValueError(f"modes must contain integer labels, got dtype={Z.dtype}")

    if K is None:
        K = int(np.nanmax(Z)) + 1

    expected = n_reps * rep_len
    if Z.size != expected:
        raise ValueError(f"Expected size {expected}, got {Z.size}")

    Zr = Z.reshape(n_reps, rep_len)

    edges = np.linspace(0, rep_len, n_bins_profile + 1, dtype=int)
    prof = np.zeros((K, n_bins_profile), dtype=float)

    for k in range(K):
        mask = (Zr == k).astype(float)
        for b in range(n_bins_profile):
            s, e = edges[b], edges[b + 1]
            prof[k, b] = mask[:, s:e].mean()

    if normalize_shape:
        row_sum = prof.sum(axis=1, keepdims=True)
        prof_shape = np.divide(
            prof,
            row_sum + eps,
            out=np.zeros_like(prof),
            where=row_sum > 0,
        )
    else:
        prof_shape = prof.copy()

    return prof, prof_shape


def extract_empirical_temporal_features(
    modes,
    bin_size_s,
    K=None,
    qs=(0.10, 0.25, 0.50, 0.75, 0.90),
    n_bins_profile=30,
    n_reps=10,
    rep_len=3000,
):
    """
    Extract empirical temporal summaries for every HMM mode.

    Parameters
    ----------
    modes : array-like
        Decoded HMM mode labels with shape
        (n_reps * rep_len,) or (n_reps, rep_len).

    bin_size_s : float
        Duration of one time bin in seconds.

    K : int or None, optional
        Total number of HMM modes. If None, K is inferred from the
        observed labels.

    qs : sequence of float, optional
        Quantile probabilities used to summarize dwell and gap
        durations.

    n_bins_profile : int, optional
        Number of coarse bins used for the trial-time profile.

    n_reps : int, optional
        Number of independent stimulus repetitions.

    rep_len : int, optional
        Number of time bins in each repetition.

    Returns
    -------
    features : dict
        Dictionary containing dwell durations, gap durations,
        visit counts, visit rates, empirical occupancy, temporal
        profiles, and summary statistics for every mode.

    Notes
    -----
    This function combines dwell/gap extraction, event-duration
    summaries, occupancy, visit rate, and trial-time profiles into
    one empirical temporal fingerprint.
    """
    (
        dwell_times_per_mode,
        gap_times_per_mode,
        n_visits_per_mode,
        occ_per_mode,
    ) = compute_dwell_and_gap_times(
        modes,
        K=K,
        bin_size_s=bin_size_s,
        n_reps=n_reps,
        rep_len=rep_len,
    )

    dwell_summary = summarize_event_times(
        dwell_times_per_mode,
        prefix="dwell",
        qs=qs,
    )

    gap_summary = summarize_event_times(
        gap_times_per_mode,
        prefix="gap",
        qs=qs,
    )

    Z = np.asarray(modes)

    # Use total number of time bins, whether Z is 1D or 2D.
    total_time_s = (
        Z.size
        * bin_size_s
    )

    visit_rate_emp = (
        n_visits_per_mode
        / (total_time_s + 1e-12)
    )

    # compute_time_profile currently expects a 1D sequence.
    Z_flat = Z.reshape(-1)

    (
        time_profile_emp,
        time_profile_shape_emp,
    ) = compute_time_profile(
        Z_flat,
        K=K,
        n_bins_profile=n_bins_profile,
        n_reps=n_reps,
        rep_len=rep_len,
        normalize_shape=True,
    )

    return {
        "dwell_times_emp": (
            dwell_times_per_mode
        ),
        "gap_times_emp": (
            gap_times_per_mode
        ),
        "n_visits_emp": (
            n_visits_per_mode
        ),
        "visit_rate_emp": (
            visit_rate_emp
        ),
        "occupancy_emp": (
            occ_per_mode
        ),
        "time_profile_emp": (
            time_profile_emp
        ),
        "time_profile_shape_emp": (
            time_profile_shape_emp
        ),
        **dwell_summary,
        **gap_summary,
    }

# ============================================================
# Graph helpers
# ============================================================

def _canonical_edge_set(edges):
    """
    Convert edges to a canonical undirected edge set.

    Examples
    --------
    (3, 1) becomes (1, 3).

    Duplicate edges are removed.

    Self-loops such as (2, 2) are excluded.
    """
    edge_set = set()

    for edge in edges:
        if len(edge) != 2:
            raise ValueError(
                "Each edge must contain exactly two nodes, "
                f"got {edge}"
            )

        u, v = edge
        u = int(u)
        v = int(v)

        # Exclude self-loops
        if u == v:
            continue

        edge_set.add(
            (min(u, v), max(u, v))
        )

    return edge_set


def _edges_to_adj(
    edges_set,
    n_nodes,
):
    """
    Convert an undirected edge set to a binary adjacency matrix.

    Parameters
    ----------
    edges_set : set of tuple
        Canonical undirected edges represented as node-index pairs.

    n_nodes : int
        Total number of graph nodes or cells.

    Returns
    -------
    adj : np.ndarray, shape (n_nodes, n_nodes)
        Symmetric binary adjacency matrix.

    Raises
    ------
    ValueError
        If n_nodes is not positive or an edge contains a node index
        outside the valid range.

    Notes
    -----
    For every edge (u, v), both adj[u, v] and adj[v, u] are set
    to one because the graph is undirected.
    """
    if n_nodes <= 0:
        raise ValueError(
            "n_nodes must be positive"
        )

    adj = np.zeros(
        (n_nodes, n_nodes),
        dtype=np.uint8,
    )

    for u, v in edges_set:
        if not (
            0 <= u < n_nodes
            and 0 <= v < n_nodes
        ):
            raise ValueError(
                f"Edge {(u, v)} is outside the valid "
                f"node range 0 to {n_nodes - 1}"
            )

        adj[u, v] = 1
        adj[v, u] = 1

    return adj
# ============================================================
# Fingerprint extraction
# ============================================================

def extract_fingerprint(
    model,
    X=None,
    modes=None,
    bin_size_s=None,
    n_bins_profile=30,
    n_reps=10,
    rep_len=3000,
):
    """
    Extract model-based and empirical fingerprints for all HMM modes.

    Parameters
    ----------
    model : object
        Fitted HMM-like model providing emission probabilities,
        graph edges, a transition matrix, an initial-state
        distribution, and optionally a Viterbi decoder.

    X : array-like or None, optional
        Observations used for Viterbi decoding when explicit mode
        labels are not supplied.

    modes : array-like or None, optional
        Decoded HMM mode labels. When supplied, these labels are
        used to calculate empirical temporal features and occupancy.

    bin_size_s : float or None, optional
        Duration of one time bin in seconds. Required when modes
        is supplied.

    n_bins_profile : int, optional
        Number of coarse bins used for the trial-time profile.

    n_reps : int, optional
        Number of stimulus repetitions.

    rep_len : int, optional
        Number of time bins in each repetition.

    Returns
    -------
    fingerprint : dict
        Structured fingerprint containing emission parameters,
        transition statistics, graph structure, occupancy,
        empirical temporal features, and experiment metadata.

    Notes
    -----
    The returned dictionary contains information for all modes.
    Empirical occupancy from supplied decoded modes is preferred
    over Viterbi-derived occupancy, which is preferred over the
    initial probability vector as a fallback.

    The normalized off-diagonal transition entropy is included to
    make transition diversity comparable across models with
    different numbers of modes.
    """
    p1 = np.asarray(
        model.emission.p1_all,
        dtype=float,
    )

    edges_all = model.emission.edges_all

    A = np.asarray(
        model.A,
        dtype=float,
    )

    pi = np.asarray(
        model.pi,
        dtype=float,
    )

    # --------------------------------------------------
    # Basic validation
    # --------------------------------------------------
    if p1.ndim != 2:
        raise ValueError(
            "model.emission.p1_all must be 2D, "
            f"got shape={p1.shape}"
        )

    if not np.all(np.isfinite(p1)):
        raise ValueError(
            "p1 contains non-finite values"
        )

    if np.any((p1 < 0) | (p1 > 1)):
        raise ValueError(
            "p1 emission probabilities must lie in [0, 1]"
        )

    K, N = p1.shape

    if A.shape != (K, K):
        raise ValueError(
            f"Expected A shape {(K, K)}, "
            f"got {A.shape}"
        )

    if pi.shape != (K,):
        raise ValueError(
            f"Expected pi shape {(K,)}, "
            f"got {pi.shape}"
        )

    if len(edges_all) != K:
        raise ValueError(
            "edges_all must contain one edge list "
            f"for each of the {K} modes"
        )

    # --------------------------------------------------
    # Theoretical HMM dynamics
    # --------------------------------------------------
    Aii = np.diag(A)

    mean_dwell = (
        1.0
        / (1.0 - Aii + 1e-12)
    )

    A_off = A.copy()
    np.fill_diagonal(
        A_off,
        0.0,
    )

    row_sum = A_off.sum(
        axis=1,
        keepdims=True,
    )

    P_off = np.divide(
        A_off,
        row_sum,
        out=np.zeros_like(A_off),
        where=row_sum > 0,
    )

    H_off = -(
        P_off
        * np.log(P_off + 1e-12)
    ).sum(axis=1)

    # Normalize entropy because its maximum is log(K - 1).
    if K > 2:
        H_off_norm = (
            H_off
            / np.log(K - 1)
        )
    else:
        # With two modes there is only one possible
        # off-diagonal destination.
        H_off_norm = np.zeros(
            K,
            dtype=float,
        )

    # --------------------------------------------------
    # Graph structure
    # --------------------------------------------------
    edge_sets = []
    adj_all = []

    n_edges = np.zeros(
        K,
        dtype=int,
    )

    deg_mean = np.zeros(
        K,
        dtype=float,
    )

    deg_std = np.zeros(
        K,
        dtype=float,
    )

    for k in range(K):
        edge_set = _canonical_edge_set(
            edges_all[k]
        )

        adjacency = _edges_to_adj(
            edge_set,
            N,
        )

        degree = adjacency.sum(
            axis=1,
            dtype=float,
        )

        edge_sets.append(
            edge_set
        )

        adj_all.append(
            adjacency
        )

        n_edges[k] = len(
            edge_set
        )

        deg_mean[k] = degree.mean()
        deg_std[k] = degree.std(
            ddof=0
        )

    # --------------------------------------------------
    # Default occupancy from pi
    # --------------------------------------------------
    pi_sum = pi.sum()

    if pi_sum > 0:
        occupancy = (
            pi / pi_sum
        )
    else:
        occupancy = np.zeros(
            K,
            dtype=float,
        )

    # If X is available, decoded occupancy is preferable
    # to the initial probability pi.
    if (
        modes is None
        and X is not None
        and hasattr(model, "viterbi")
    ):
        decoded_modes = np.asarray(
            model.viterbi(X)
        ).reshape(-1)

        counts = np.bincount(
            decoded_modes,
            minlength=K,
        ).astype(float)

        if counts.sum() > 0:
            occupancy = (
                counts / counts.sum()
            )

    # --------------------------------------------------
    # Assemble model fingerprint
    # --------------------------------------------------
    fingerprint = {
        "p1": p1,

        "edges_all": edges_all,
        "edge_set": edge_sets,
        "adj": adj_all,
        "n_edges": n_edges,
        "deg_mean": deg_mean,
        "deg_std": deg_std,

        "A": A,
        "Aii": Aii,
        "mean_dwell": mean_dwell,
        "H_off": H_off,
        "H_off_norm": H_off_norm,

        "pi": pi,
        "occupancy": occupancy,

        # Experiment metadata
        "bin_size_s": bin_size_s,
        "n_reps": n_reps,
        "rep_len": rep_len,
    }

    # --------------------------------------------------
    # Empirical temporal features
    # --------------------------------------------------
    if modes is not None:
        if bin_size_s is None:
            raise ValueError(
                "bin_size_s is required when modes is provided"
            )

        temporal_features = (
            extract_empirical_temporal_features(
                modes,
                bin_size_s,
                K=K,
                n_bins_profile=n_bins_profile,
                n_reps=n_reps,
                rep_len=rep_len,
            )
        )

        fingerprint.update(
            temporal_features
        )

        # Use the occupancy calculated from the supplied
        # decoded mode sequence.
        fingerprint["occupancy"] = (
            temporal_features["occupancy_emp"]
        )

    return fingerprint

# ============================================================
# Per-state split helper
# ============================================================

def split_fingerprint_by_state(fp):
    """
    Split a full fingerprint into one dictionary per HMM mode.

    Parameters
    ----------
    fp : dict
        Full fingerprint containing arrays whose first dimension
        indexes HMM modes.

    Returns
    -------
    state_fps : list of dict
        List containing one independent fingerprint dictionary for
        every HMM mode.

    Notes
    -----
    This function reorganizes existing fingerprint information but
    does not calculate new features or change their values. Arrays
    are copied so that modifying a state-level fingerprint does not
    alter the original full fingerprint.
    """
    p1 = np.asarray(
        fp["p1"],
        dtype=float,
    )

    if p1.ndim != 2:
        raise ValueError(
            "fp['p1'] must be 2D, "
            f"got shape={p1.shape}"
        )

    K = p1.shape[0]

    # Scalar value for each mode
    scalar_keys = (
        "deg_mean",
        "deg_std",
        "Aii",
        "mean_dwell",
        "H_off",
        "H_off_norm",
        "occupancy",

        "occupancy_emp",
        "n_visits_emp",
        "visit_rate_emp",

        "mean_dwell_emp",
        "median_dwell_emp",
        "std_dwell_emp",
        "cv_dwell_emp",
        "n_dwell_emp",

        "mean_gap_emp",
        "median_gap_emp",
        "std_gap_emp",
        "cv_gap_emp",
        "n_gap_emp",
    )

    # Array value for each mode
    array_keys = (
        "dwell_quantiles_emp",
        "dwell_times_emp",

        "gap_quantiles_emp",
        "gap_times_emp",

        "time_profile_emp",
        "time_profile_shape_emp",
    )

    state_fps = []

    for state_id in range(K):
        state_dict = {
            "state_id": state_id,

            # Copy so later modifications cannot alter
            # the original full fingerprint.
            "p1": p1[state_id].copy(),
        }

        # ----------------------------------------------
        # Scalar state features
        # ----------------------------------------------
        for key in scalar_keys:
            if key in fp:
                state_dict[key] = float(
                    fp[key][state_id]
                )

        # ----------------------------------------------
        # Array state features
        # ----------------------------------------------
        for key in array_keys:
            if key in fp:
                state_dict[key] = np.asarray(
                    fp[key][state_id],
                    dtype=float,
                ).copy()

        # ----------------------------------------------
        # Graph features
        # ----------------------------------------------
        if "n_edges" in fp:
            state_dict["n_edges"] = int(
                fp["n_edges"][state_id]
            )

        if "edge_set" in fp:
            state_dict["edge_set"] = set(
                fp["edge_set"][state_id]
            )

        if "adj" in fp:
            state_dict["adj"] = np.asarray(
                fp["adj"][state_id],
                dtype=np.uint8,
            ).copy()

        # ----------------------------------------------
        # Transition information
        # ----------------------------------------------
        if "A" in fp:
            state_dict["A_row"] = np.asarray(
                fp["A"][state_id],
                dtype=float,
            ).copy()

        if "pi" in fp:
            state_dict["pi"] = float(
                fp["pi"][state_id]
            )

        state_fps.append(
            state_dict
        )

    return state_fps


def compute_repwise_time_distance(
    z_repsA,
    z_repsB,
    K_A=None,
    K_B=None,
    time_bin_len=5,
    smooth_radius=1,
):
    """
    Compare mode timing repetition by repetition.

    For each mode and repetition, build a smoothed
    P(time | mode, repetition) profile. The distance between two modes
    is the root-mean-square Hellinger distance across repetitions in
    which both modes occur. Repetitions where either mode is absent are
    excluded rather than treated as zero-valued profiles.

    Returns
    -------
    D_time : ndarray, shape (K_A, K_B)
        Pairwise repetition-aware temporal distances in [0, 1].

    n_common_reps : ndarray, shape (K_A, K_B)
        Number of repetitions used for every mode pair.
    """
    ZA = np.asarray(z_repsA)
    ZB = np.asarray(z_repsB)

    if ZA.ndim != 2 or ZB.ndim != 2:
        raise ValueError(
            "z_repsA and z_repsB must both have shape "
            "(n_reps, n_time_bins)"
        )

    if ZA.shape != ZB.shape:
        raise ValueError(
            "z_repsA and z_repsB must have identical shapes, "
            f"got {ZA.shape} and {ZB.shape}"
        )

    if (
        not isinstance(time_bin_len, (int, np.integer))
        or time_bin_len <= 0
    ):
        raise ValueError("time_bin_len must be a positive integer")

    if (
        not isinstance(smooth_radius, (int, np.integer))
        or smooth_radius < 0
    ):
        raise ValueError(
            "smooth_radius must be a non-negative integer"
        )

    n_reps, n_time = ZA.shape

    if n_time % time_bin_len != 0:
        raise ValueError(
            f"n_time={n_time} is not divisible by "
            f"time_bin_len={time_bin_len}"
        )

    if K_A is None:
        K_A = int(ZA.max()) + 1

    if K_B is None:
        K_B = int(ZB.max()) + 1

    n_coarse = n_time // time_bin_len

    def _build_profiles(Z, K):
        profiles = np.zeros(
            (K, n_reps, n_coarse),
            dtype=float,
        )
        active = np.zeros(
            (K, n_reps),
            dtype=bool,
        )

        for mode in range(K):
            mode_mask = (Z == mode)
            active[mode] = mode_mask.any(axis=1)

            counts = (
                mode_mask
                .reshape(
                    n_reps,
                    n_coarse,
                    time_bin_len,
                )
                .sum(axis=2)
                .astype(float)
            )

            if smooth_radius > 0:
                window = 2 * smooth_radius + 1
                kernel = np.ones(window, dtype=float) / window

                for rep in range(n_reps):
                    padded = np.pad(
                        counts[rep],
                        (smooth_radius, smooth_radius),
                        mode="edge",
                    )
                    counts[rep] = np.convolve(
                        padded,
                        kernel,
                        mode="valid",
                    )

            totals = counts.sum(axis=1, keepdims=True)
            probabilities = np.divide(
                counts,
                totals,
                out=np.zeros_like(counts),
                where=totals > 0,
            )

            # Euclidean distance between these vectors is the
            # Hellinger distance.
            profiles[mode] = (
                np.sqrt(probabilities)
                / np.sqrt(2.0)
            )

        return profiles, active

    profiles_A, active_A = _build_profiles(ZA, K_A)
    profiles_B, active_B = _build_profiles(ZB, K_B)

    D_time = np.ones((K_A, K_B), dtype=float)
    n_common_reps = np.zeros((K_A, K_B), dtype=int)

    for mode_A in range(K_A):
        for mode_B in range(K_B):
            common = (
                active_A[mode_A]
                & active_B[mode_B]
            )

            n_common = int(common.sum())
            n_common_reps[mode_A, mode_B] = n_common

            if n_common == 0:
                continue

            delta = (
                profiles_A[mode_A, common]
                - profiles_B[mode_B, common]
            )

            distance_squared_by_rep = np.sum(
                delta * delta,
                axis=1,
            )

            D_time[mode_A, mode_B] = np.sqrt(
                np.mean(distance_squared_by_rep)
            )

    return D_time, n_common_reps


def compute_repwise_grouped_stimulus_distance(
    z_repsA,
    z_repsB,
    K_A=None,
    K_B=None,
    stim_block_len=300,
    phase_bins_per_block=10,
    stimulus_groups=(
        (0, 2, 4, 6, 8),
        (1,),
        (3,),
        (5,),
        (7,),
        (9,),
    ),
    smooth_radius=1,
):
    """
    Compare stimulus-locked mode profiles repetition by repetition.

    Each stimulus block is divided into coarse phase bins. Blocks in
    the same experimental condition are averaged at corresponding
    phases; therefore repeated contrast-zero blocks contribute one
    condition rather than five separate weights. Contrasts 50, 60,
    70, 80, and 90 remain separate when the default grouping is used.

    The distance between two modes is the root-mean-square Hellinger
    distance across repetitions in which both modes occur. A missing
    mode in a repetition is excluded instead of being represented as
    an all-zero profile.

    Returns
    -------
    D_stimulus : ndarray, shape (K_A, K_B)
        Pairwise repetition-aware grouped-stimulus distances in
        [0, 1].

    n_common_reps : ndarray, shape (K_A, K_B)
        Number of repetitions used for every mode pair.
    """
    ZA = np.asarray(z_repsA)
    ZB = np.asarray(z_repsB)

    if ZA.ndim != 2 or ZB.ndim != 2:
        raise ValueError(
            "z_repsA and z_repsB must both have shape "
            "(n_reps, n_time_bins)"
        )

    if ZA.shape != ZB.shape:
        raise ValueError(
            "z_repsA and z_repsB must have identical shapes, "
            f"got {ZA.shape} and {ZB.shape}"
        )

    if (
        not isinstance(stim_block_len, (int, np.integer))
        or stim_block_len <= 0
    ):
        raise ValueError("stim_block_len must be a positive integer")

    if (
        not isinstance(phase_bins_per_block, (int, np.integer))
        or phase_bins_per_block <= 0
    ):
        raise ValueError(
            "phase_bins_per_block must be a positive integer"
        )

    if stim_block_len % phase_bins_per_block != 0:
        raise ValueError(
            "stim_block_len must be divisible by "
            "phase_bins_per_block"
        )

    if (
        not isinstance(smooth_radius, (int, np.integer))
        or smooth_radius < 0
    ):
        raise ValueError(
            "smooth_radius must be a non-negative integer"
        )

    n_reps, n_time = ZA.shape

    if n_time % stim_block_len != 0:
        raise ValueError(
            f"n_time={n_time} is not divisible by "
            f"stim_block_len={stim_block_len}"
        )

    n_stimulus_blocks = n_time // stim_block_len
    groups = [
        tuple(int(block) for block in group)
        for group in stimulus_groups
    ]

    if not groups or any(len(group) == 0 for group in groups):
        raise ValueError(
            "stimulus_groups must contain non-empty groups"
        )

    flattened_blocks = [
        block
        for group in groups
        for block in group
    ]

    if (
        sorted(flattened_blocks)
        != list(range(n_stimulus_blocks))
    ):
        raise ValueError(
            "stimulus_groups must include every stimulus block "
            "exactly once; expected block indices "
            f"0 to {n_stimulus_blocks - 1}"
        )

    if K_A is None:
        K_A = int(ZA.max()) + 1

    if K_B is None:
        K_B = int(ZB.max()) + 1

    samples_per_phase = (
        stim_block_len
        // phase_bins_per_block
    )

    def _build_profiles(Z, K):
        profiles = np.zeros(
            (
                K,
                n_reps,
                len(groups),
                phase_bins_per_block,
            ),
            dtype=float,
        )

        active = np.zeros(
            (K, n_reps),
            dtype=bool,
        )

        for mode in range(K):
            mode_mask = (Z == mode)
            active[mode] = mode_mask.any(axis=1)

            block_profiles = np.zeros(
                (
                    n_reps,
                    n_stimulus_blocks,
                    phase_bins_per_block,
                ),
                dtype=float,
            )

            for block in range(n_stimulus_blocks):
                start = block * stim_block_len
                stop = start + stim_block_len

                block_profiles[:, block] = (
                    mode_mask[:, start:stop]
                    .reshape(
                        n_reps,
                        phase_bins_per_block,
                        samples_per_phase,
                    )
                    .mean(axis=2)
                )

            for group_id, group in enumerate(groups):
                profiles[:, :, group_id] = (
                    block_profiles[:, group].mean(axis=1)
                )

        if smooth_radius > 0:
            window = 2 * smooth_radius + 1
            kernel = np.ones(window, dtype=float) / window

            for mode in range(K):
                for rep in range(n_reps):
                    for group_id in range(len(groups)):
                        phase_profile = profiles[
                            mode,
                            rep,
                            group_id,
                        ]

                        padded = np.pad(
                            phase_profile,
                            (smooth_radius, smooth_radius),
                            mode="edge",
                        )

                        profiles[
                            mode,
                            rep,
                            group_id,
                        ] = np.convolve(
                            padded,
                            kernel,
                            mode="valid",
                        )

        profiles = profiles.reshape(
            K,
            n_reps,
            -1,
        )

        totals = profiles.sum(
            axis=2,
            keepdims=True,
        )

        probabilities = np.divide(
            profiles,
            totals,
            out=np.zeros_like(profiles),
            where=totals > 0,
        )

        return (
            np.sqrt(probabilities) / np.sqrt(2.0),
            active,
        )

    profiles_A, active_A = _build_profiles(ZA, K_A)
    profiles_B, active_B = _build_profiles(ZB, K_B)

    D_stimulus = np.ones(
        (K_A, K_B),
        dtype=float,
    )

    n_common_reps = np.zeros(
        (K_A, K_B),
        dtype=int,
    )

    for mode_A in range(K_A):
        for mode_B in range(K_B):
            common = (
                active_A[mode_A]
                & active_B[mode_B]
            )

            n_common = int(common.sum())
            n_common_reps[mode_A, mode_B] = n_common

            if n_common == 0:
                continue

            delta = (
                profiles_A[mode_A, common]
                - profiles_B[mode_B, common]
            )

            distance_squared_by_rep = np.sum(
                delta * delta,
                axis=1,
            )

            D_stimulus[mode_A, mode_B] = np.sqrt(
                np.mean(distance_squared_by_rep)
            )

    return D_stimulus, n_common_reps


def build_pairwise_state_distance(
    XA,
    XB,
    z_repsA,
    z_repsB,
    w_time_overlap=1.0,
    time_bin_len=5,
    smooth_radius=1,
):
    """
    Combine ordinary state features with repetition-aware timing.

    XA and XB should be built with ``w_time_overlap=0`` so that the
    old pooled time profile is not counted twice. The returned total
    distance is

        sqrt(D_static**2 + (w_time_overlap * D_time)**2).

    Returns
    -------
    D : ndarray
        Combined pairwise state-distance matrix.

    parts : dict
        ``static``, ``time_repwise``, and ``n_common_reps`` matrices
        for inspecting why any pair was selected.
    """
    XA = np.asarray(XA, dtype=float)
    XB = np.asarray(XB, dtype=float)

    if XA.ndim != 2 or XB.ndim != 2:
        raise ValueError("XA and XB must both be 2D matrices")

    if XA.shape[1] != XB.shape[1]:
        raise ValueError(
            "XA and XB must have the same number of columns, "
            f"got {XA.shape[1]} and {XB.shape[1]}"
        )

    if w_time_overlap < 0:
        raise ValueError("w_time_overlap must be non-negative")

    delta = XA[:, None, :] - XB[None, :, :]
    D_static = np.sqrt(np.sum(delta * delta, axis=2))

    D_time, n_common_reps = compute_repwise_time_distance(
        z_repsA=z_repsA,
        z_repsB=z_repsB,
        K_A=XA.shape[0],
        K_B=XB.shape[0],
        time_bin_len=time_bin_len,
        smooth_radius=smooth_radius,
    )

    D = np.sqrt(
        D_static * D_static
        + (w_time_overlap * D_time) ** 2
    )

    parts = {
        "static": D_static,
        "time_repwise": D_time,
        "n_common_reps": n_common_reps,
    }

    return D, parts


def build_pairwise_grouped_stimulus_distance(
    XA,
    XB,
    z_repsA,
    z_repsB,
    w_stimulus_phase=1.0,
    stim_block_len=300,
    phase_bins_per_block=10,
    stimulus_groups=(
        (0, 2, 4, 6, 8),
        (1,),
        (3,),
        (5,),
        (7,),
        (9,),
    ),
    smooth_radius=1,
):
    """
    Combine static features and grouped stimulus-phase distance.

    Static and stimulus distances are combined as a weighted
    root-mean-square rather than an unscaled sum. This prevents the
    addition of the stimulus block from mechanically inflating every
    distance solely because another feature block was added.
    """
    XA = np.asarray(XA, dtype=float)
    XB = np.asarray(XB, dtype=float)

    if XA.ndim != 2 or XB.ndim != 2:
        raise ValueError("XA and XB must both be 2D matrices")

    if XA.shape[1] != XB.shape[1]:
        raise ValueError(
            "XA and XB must have the same number of columns, "
            f"got {XA.shape[1]} and {XB.shape[1]}"
        )

    if w_stimulus_phase < 0:
        raise ValueError(
            "w_stimulus_phase must be non-negative"
        )

    delta = XA[:, None, :] - XB[None, :, :]
    D_static = np.sqrt(np.sum(delta * delta, axis=2))

    D_stimulus, n_common_reps = (
        compute_repwise_grouped_stimulus_distance(
            z_repsA=z_repsA,
            z_repsB=z_repsB,
            K_A=XA.shape[0],
            K_B=XB.shape[0],
            stim_block_len=stim_block_len,
            phase_bins_per_block=phase_bins_per_block,
            stimulus_groups=stimulus_groups,
            smooth_radius=smooth_radius,
        )
    )

    weight_denominator = np.sqrt(
        1.0 + w_stimulus_phase ** 2
    )

    D = (
        np.sqrt(
            D_static * D_static
            + (
                w_stimulus_phase
                * D_stimulus
            ) ** 2
        )
        / weight_denominator
    )

    parts = {
        "static": D_static,
        "stimulus_phase_repwise": D_stimulus,
        "n_common_reps": n_common_reps,
    }

    return D, parts


def build_state_features(
    fp,
    z_reps=None,
    qs_p1=(0.10, 0.25, 0.50, 0.75, 0.90),
    eps=1e-12,

    # Block weights
    w_emission=1.0,
    w_temporal=1.0,
    w_time_overlap=0.0,

    # Original 10-block presence/absence representation
    w_overlap=1.0,
    block_mean_thr=0.60,
    absent_code=1.0,

    # Optional continuous coarse stimulus profile
    w_stimulus=0.0,

    # Optional thresholded stimulus-support sensitivity analysis
    w_support=0.0,
    support_threshold=0.60,

    # Validated compact feature set used by the manuscript analysis
    validated_feature_set=True,

    stim_block_len=300,
    stimulus_groups=None,
    stimulus_group_names=None,
    stimulus_phase_bins=1,
    stimulus_ignore_absent_reps=False,
    time_bin_len=5,
    smooth_radius=1,
):
    """
    Build a matching feature vector for every HMM mode.

    Parameters
    ----------
    fp : dict
        Full fingerprint containing mode-specific emission and
        temporal information.

    z_reps : array-like or None, optional
        Decoded mode labels with shape (n_reps, T). Required when
        periodic-stimulus features are enabled.

    qs_p1 : sequence of float, optional
        Quantile probabilities used to summarize each mode's
        emission distribution across cells.

    eps : float, optional
        Small numerical constant used for stable probability and
        entropy calculations.

    w_emission : float, optional
        Weight applied to the emission-distribution block.

    w_temporal : float, optional
        Weight applied to the empirical temporal-dynamics block.

    w_time_overlap : float, optional
        Weight applied to the aligned, time-resolved occurrence
        distribution. It is disabled by default; enabling it adds
        many time-aligned columns.

    w_overlap : float, optional
        Weight applied to the original 10-block presence/absence
        representation. A mode receives zero in a block where its
        relative occurrence is at least ``block_mean_thr`` and
        ``absent_code`` otherwise.

    block_mean_thr : float, optional
        Within-mode relative occurrence threshold used by the
        original block presence/absence representation.

    absent_code : float, optional
        Penalty code assigned when a mode is absent from a stimulus
        block according to ``block_mean_thr``.

    w_stimulus : float, optional
        Weight applied to the legacy coarse stimulus-block profile.
        It is disabled by default because averaging an entire
        stimulus block discards within-block occurrence timing.

    w_support : float, optional
        Weight applied to the optional thresholded stimulus-support
        block. A value of zero disables this block.

    support_threshold : float, optional
        Relative threshold used to define major stimulus-block
        support for each mode.

    validated_feature_set : bool, optional
        When True (the default), use the validated compact summaries:
        emission q50/q90 and raw Aii/off-diagonal transition entropy.
        No data-fitted block calibration is performed here. Set False
        only to reproduce the older, larger emission/temporal feature set.

    stim_block_len : int, optional
        Number of time bins in each legacy stimulus block.

    stimulus_groups : sequence of sequences of int or None, optional
        Groups of zero-based stimulus-block indices that represent
        the same experimental condition. Block profiles are averaged
        within each group before matching. For example,
        ``((0, 2, 4, 6, 8), (1,), (3,), (5,), (7,), (9,))`` pools
        repeated contrast-zero blocks while retaining contrasts
        50, 60, 70, 80, and 90 separately.

    stimulus_group_names : sequence of str or None, optional
        Names corresponding to ``stimulus_groups``. When omitted,
        generic group names are generated.

    stimulus_phase_bins : int, optional
        Number of within-block time segments retained for every
        grouped stimulus condition. A value of 10 with six stimulus
        groups produces 60 stimulus-time feature columns.

    stimulus_ignore_absent_reps : bool, optional
        If True, a repetition contributes to a mode-condition mean
        only when that mode occurs at least once in that condition.
        Repetitions with zero occurrence are treated as absent rather
        than as zero-valued responses.

    time_bin_len : int, optional
        Number of original time bins combined into one aligned
        time-overlap bin.

    smooth_radius : int, optional
        Radius, in aggregated time bins, of the moving-average
        smoothing applied to time occurrence counts. A radius of
        one uses the current bin and one neighboring bin on either
        side.

    Returns
    -------
    X : np.ndarray, shape (K, d)
        Final feature matrix. Each row represents one HMM mode, and
        each column represents one weighted matching feature.

    names : list of str
        Names of the columns in X.

    Notes
    -----
    The primary feature representation contains three blocks:

    1. Emission-distribution summaries across cells.
    2. Empirical mode dynamics.
    3. Aligned time-resolved occurrence shape.

    Emission and temporal scalar blocks are divided by the square
    root of their feature count so that a block does not receive
    additional weight merely because it contains more columns.

    The time-resolved profile uses the Hellinger representation of
    P(time | mode). It compares when a mode occurs without letting
    the number of time bins inflate the block's Euclidean distance.

    No pair-specific z-scoring is required because the primary
    features are placed on fixed, interpretable scales.
    """
    # ==================================================
    # Validate p1
    # ==================================================
    p1 = np.asarray(
        fp["p1"],
        dtype=float,
    )

    if p1.ndim != 2:
        raise ValueError(
            "fp['p1'] must be 2D, "
            f"got shape={p1.shape}"
        )

    if not np.all(np.isfinite(p1)):
        raise ValueError(
            "fp['p1'] contains non-finite values"
        )

    if np.any((p1 < 0) | (p1 > 1)):
        raise ValueError(
            "p1 emission probabilities must lie in [0, 1]"
        )

    K = p1.shape[0]

    weights = {
        "w_emission": w_emission,
        "w_temporal": w_temporal,
        "w_time_overlap": w_time_overlap,
        "w_overlap": w_overlap,
        "w_stimulus": w_stimulus,
        "w_support": w_support,
    }

    for weight_name, weight_value in weights.items():
        if weight_value < 0:
            raise ValueError(
                f"{weight_name} must be non-negative"
            )

    blocks = []
    names = []

    def _append_block(
        X_block,
        block_names,
        weight,
        normalize_by_dimension=True,
    ):
        """
        Add one feature block.

        Dividing scalar-summary blocks by sqrt(number of features)
        prevents a block from receiving more total weight merely
        because it contains more columns.
        """
        if weight == 0:
            return

        X_block = np.asarray(
            X_block,
            dtype=float,
        )

        if X_block.ndim != 2:
            raise ValueError(
                "Feature block must be 2D, "
                f"got shape={X_block.shape}"
            )

        if X_block.shape[0] != K:
            raise ValueError(
                "Feature block mode count does not match p1"
            )

        if X_block.shape[1] == 0:
            return

        if not np.all(np.isfinite(X_block)):
            raise ValueError(
                "Feature block contains non-finite values"
            )

        if normalize_by_dimension:
            X_block = (
                X_block
                / np.sqrt(X_block.shape[1])
            )

        blocks.append(
            weight * X_block
        )

        names.extend(
            block_names
        )

    # ==================================================
    # 1. Emission distribution across cells
    # ==================================================
    quantiles = np.asarray(
        qs_p1,
        dtype=float,
    )

    if (
        quantiles.ndim != 1
        or quantiles.size == 0
        or np.any(
            (quantiles <= 0)
            | (quantiles >= 1)
        )
        or np.any(np.diff(quantiles) <= 0)
    ):
        raise ValueError(
            "qs_p1 must be strictly increasing "
            "and lie inside (0, 1)"
        )

    if validated_feature_set:
        validated_quantiles = np.asarray(
            [0.50, 0.90],
            dtype=float,
        )
        X_emission = np.quantile(
            p1,
            validated_quantiles,
            axis=1,
        ).T
        emission_names = [
            "p1_q50",
            "p1_q90",
        ]
    else:
        qfeat = np.quantile(
            p1,
            quantiles,
            axis=1,
        ).T

        mean_p1 = p1.mean(
            axis=1,
            keepdims=True,
        )

        sd_p1 = p1.std(
            axis=1,
            ddof=0,
            keepdims=True,
        )

        # For values in [0, 1], the maximum possible SD is 0.5.
        # Multiplying by 2 places the SD coordinate in [0, 1].
        sd_p1_scaled = 2.0 * sd_p1

        X_emission = np.concatenate(
            [
                qfeat,
                mean_p1,
                sd_p1_scaled,
            ],
            axis=1,
        )

        emission_names = (
            [
                f"p1_q{int(round(q * 100)):02d}"
                for q in quantiles
            ]
            + [
                "p1_mean",
                "p1_sd_x2",
            ]
        )

    _append_block(
        X_emission,
        emission_names,
        w_emission,
        normalize_by_dimension=True,
    )

    # ==================================================
    # 2. Empirical temporal dynamics
    # ==================================================
    if w_temporal != 0 and validated_feature_set:
        if "A" not in fp or fp["A"] is None:
            raise ValueError(
                "Validated temporal features require fp['A']"
            )

        A = np.asarray(
            fp["A"],
            dtype=float,
        )

        if A.shape != (K, K):
            raise ValueError(
                f"Expected A shape {(K, K)}, got {A.shape}"
            )

        Aii = np.clip(
            np.diag(A),
            0.0,
            1.0,
        )

        A_off = A.copy()
        np.fill_diagonal(A_off, 0.0)
        row_sum = A_off.sum(axis=1, keepdims=True)
        P_off = np.divide(
            A_off,
            row_sum,
            out=np.zeros_like(A_off),
            where=row_sum > 0,
        )
        H_off = -(
            P_off * np.log(P_off + eps)
        ).sum(axis=1)

        X_temporal = np.column_stack(
            [Aii, H_off]
        )
        temporal_names = [
            "Aii",
            "H_off",
        ]

        _append_block(
            X_temporal,
            temporal_names,
            w_temporal,
            normalize_by_dimension=True,
        )

    if w_temporal != 0 and not validated_feature_set:
        required_temporal_keys = (
            "dwell_quantiles_emp",
            "occupancy_emp",
            "bin_size_s",
            "rep_len",
        )

        missing_keys = [
            key
            for key in required_temporal_keys
            if key not in fp or fp[key] is None
        ]

        if missing_keys:
            raise ValueError(
                "Temporal features require empirical decoded modes. "
                f"Missing fingerprint keys: {missing_keys}"
            )

        dwell_quantiles = np.asarray(
            fp["dwell_quantiles_emp"],
            dtype=float,
        )

        if (
            dwell_quantiles.ndim != 2
            or dwell_quantiles.shape[0] != K
            or dwell_quantiles.shape[1] < 4
        ):
            raise ValueError(
                "dwell_quantiles_emp must contain at least "
                "q10, q25, q50, and q75 for every mode"
            )

        dwell_median = dwell_quantiles[:, 2]

        dwell_iqr = (
            dwell_quantiles[:, 3]
            - dwell_quantiles[:, 1]
        )

        dwell_iqr = np.maximum(
            dwell_iqr,
            0.0,
        )

        if (
            not np.all(np.isfinite(dwell_median))
            or not np.all(np.isfinite(dwell_iqr))
        ):
            bad_modes = np.flatnonzero(
                ~np.isfinite(dwell_median)
                | ~np.isfinite(dwell_iqr)
            )

            raise ValueError(
                "Some modes have no valid empirical dwell events: "
                f"{bad_modes.tolist()}"
            )

        bin_size_s = float(
            fp["bin_size_s"]
        )

        rep_len = int(
            fp["rep_len"]
        )

        if bin_size_s <= 0:
            raise ValueError(
                "bin_size_s must be positive"
            )

        if rep_len <= 0:
            raise ValueError(
                "rep_len must be positive"
            )

        max_duration_s = (
            rep_len
            * bin_size_s
        )

        duration_denominator = np.log1p(
            max_duration_s
            / bin_size_s
        )

        # Fixed experiment-based scaling to [0, 1].
        dwell_median_scaled = (
            np.log1p(
                np.clip(
                    dwell_median,
                    0.0,
                    max_duration_s,
                )
                / bin_size_s
            )
            / duration_denominator
        )[:, None]

        dwell_iqr_scaled = (
            np.log1p(
                np.clip(
                    dwell_iqr,
                    0.0,
                    max_duration_s,
                )
                / bin_size_s
            )
            / duration_denominator
        )[:, None]

        # Normalized off-diagonal transition entropy.
        if "H_off_norm" in fp:
            H_off_norm = np.asarray(
                fp["H_off_norm"],
                dtype=float,
            )

        elif "A" in fp:
            A = np.asarray(
                fp["A"],
                dtype=float,
            )

            if A.shape != (K, K):
                raise ValueError(
                    f"Expected A shape {(K, K)}, "
                    f"got {A.shape}"
                )

            A_off = A.copy()
            np.fill_diagonal(
                A_off,
                0.0,
            )

            row_sum = A_off.sum(
                axis=1,
                keepdims=True,
            )

            P_off = np.divide(
                A_off,
                row_sum,
                out=np.zeros_like(A_off),
                where=row_sum > 0,
            )

            H_off = -(
                P_off
                * np.log(P_off + eps)
            ).sum(axis=1)

            if K > 2:
                H_off_norm = (
                    H_off
                    / np.log(K - 1)
                )
            else:
                H_off_norm = np.zeros(
                    K,
                    dtype=float,
                )

        else:
            raise ValueError(
                "Temporal features require H_off_norm or A"
            )

        H_off_norm = np.asarray(
            H_off_norm,
            dtype=float,
        )

        if H_off_norm.shape != (K,):
            raise ValueError(
                "H_off_norm must have shape "
                f"{(K,)}, got {H_off_norm.shape}"
            )

        H_off_norm = np.clip(
            H_off_norm,
            0.0,
            1.0,
        )

        occupancy_emp = np.asarray(
            fp["occupancy_emp"],
            dtype=float,
        )

        if occupancy_emp.shape != (K,):
            raise ValueError(
                "occupancy_emp must have shape "
                f"{(K,)}, got {occupancy_emp.shape}"
            )

        if np.any(
            (occupancy_emp < 0)
            | (occupancy_emp > 1)
        ):
            raise ValueError(
                "occupancy_emp must lie in [0, 1]"
            )

        sqrt_occupancy = np.sqrt(
            occupancy_emp
        )

        X_temporal = np.column_stack(
            [
                dwell_median_scaled[:, 0],
                dwell_iqr_scaled[:, 0],
                H_off_norm,
                sqrt_occupancy,
            ]
        )

        temporal_names = [
            "log_dwell_median_scaled",
            "log_dwell_iqr_scaled",
            "H_off_normalized",
            "sqrt_occupancy_emp",
        ]

        _append_block(
            X_temporal,
            temporal_names,
            w_temporal,
            normalize_by_dimension=True,
        )

    # ==================================================
    # 3. Aligned time-resolved occurrence profile
    # ==================================================
    if w_time_overlap != 0:
        if z_reps is None:
            raise ValueError(
                "z_reps is required for time-overlap features"
            )

        Z_time = np.asarray(
            z_reps
        )

        if Z_time.ndim != 2:
            raise ValueError(
                "z_reps must be 2D, "
                f"got shape={Z_time.shape}"
            )

        if not np.issubdtype(
            Z_time.dtype,
            np.integer,
        ):
            if (
                np.all(np.isfinite(Z_time))
                and np.allclose(
                    Z_time,
                    np.round(Z_time),
                )
            ):
                Z_time = np.round(
                    Z_time
                ).astype(int)
            else:
                raise ValueError(
                    "z_reps must contain integer mode labels"
                )

        if (
            Z_time.min() < 0
            or Z_time.max() >= K
        ):
            raise ValueError(
                "z_reps contains mode labels "
                f"outside the valid range 0 to {K - 1}"
            )

        if (
            not isinstance(
                time_bin_len,
                (int, np.integer),
            )
            or time_bin_len <= 0
        ):
            raise ValueError(
                "time_bin_len must be a positive integer"
            )

        if (
            not isinstance(
                smooth_radius,
                (int, np.integer),
            )
            or smooth_radius < 0
        ):
            raise ValueError(
                "smooth_radius must be a non-negative integer"
            )

        _, T_time = Z_time.shape

        if T_time % time_bin_len != 0:
            raise ValueError(
                f"T={T_time} is not divisible by "
                f"time_bin_len={time_bin_len}"
            )

        n_time_bins = (
            T_time
            // time_bin_len
        )

        time_counts = np.zeros(
            (K, n_time_bins),
            dtype=float,
        )

        for mode in range(K):
            mode_mask = (
                Z_time == mode
            )

            counts_at_original_time = (
                mode_mask.sum(
                    axis=0,
                    dtype=float,
                )
            )

            time_counts[
                mode
            ] = (
                counts_at_original_time
                .reshape(
                    n_time_bins,
                    time_bin_len,
                )
                .sum(axis=1)
            )

        total_occurrences = (
            time_counts.sum(
                axis=1,
            )
        )

        missing_time_modes = np.flatnonzero(
            total_occurrences <= 0
        )

        if missing_time_modes.size:
            raise ValueError(
                "Some modes never occur in z_reps: "
                f"{missing_time_modes.tolist()}"
            )

        if smooth_radius > 0:
            smooth_window = (
                2 * smooth_radius
                + 1
            )

            smooth_kernel = (
                np.ones(
                    smooth_window,
                    dtype=float,
                )
                / smooth_window
            )

            smoothed_counts = np.zeros_like(
                time_counts
            )

            for mode in range(K):
                padded = np.pad(
                    time_counts[mode],
                    (
                        smooth_radius,
                        smooth_radius,
                    ),
                    mode="edge",
                )

                smoothed_counts[
                    mode
                ] = np.convolve(
                    padded,
                    smooth_kernel,
                    mode="valid",
                )

            time_counts = (
                smoothed_counts
            )

        P_time_given_mode = np.divide(
            time_counts,
            total_occurrences[:, None],
            out=np.zeros_like(time_counts),
            where=total_occurrences[:, None] > 0,
        )

        # Hellinger representation of P(time | mode).
        X_time_overlap = (
            np.sqrt(P_time_given_mode)
            / np.sqrt(2.0)
        )

        time_overlap_names = [
            f"sqrt_P_time{time_id + 1:04d}_given_mode"
            for time_id in range(n_time_bins)
        ]

        _append_block(
            X_time_overlap,
            time_overlap_names,
            w_time_overlap,
            normalize_by_dimension=False,
        )

    # ==================================================
    # 4. Legacy coarse periodic-stimulus profile
    # ==================================================
    if (
        w_overlap != 0
        or
        w_stimulus != 0
        or w_support != 0
    ):
        if z_reps is None:
            raise ValueError(
                "z_reps is required for stimulus features"
            )

        Z = np.asarray(
            z_reps
        )

        if Z.ndim != 2:
            raise ValueError(
                "z_reps must be 2D, "
                f"got shape={Z.shape}"
            )

        if not np.issubdtype(
            Z.dtype,
            np.integer,
        ):
            if (
                np.all(np.isfinite(Z))
                and np.allclose(Z, np.round(Z))
            ):
                Z = np.round(Z).astype(int)
            else:
                raise ValueError(
                    "z_reps must contain integer mode labels"
                )

        if Z.min() < 0 or Z.max() >= K:
            raise ValueError(
                "z_reps contains mode labels "
                f"outside the valid range 0 to {K - 1}"
            )

        if (
            stim_block_len is None
            or stim_block_len <= 0
        ):
            raise ValueError(
                "stim_block_len must be a positive integer"
            )

        if (
            not isinstance(
                stimulus_phase_bins,
                (int, np.integer),
            )
            or stimulus_phase_bins <= 0
        ):
            raise ValueError(
                "stimulus_phase_bins must be a positive integer"
            )

        if stim_block_len % stimulus_phase_bins != 0:
            raise ValueError(
                "stim_block_len must be divisible by "
                "stimulus_phase_bins"
            )

        n_reps, T = Z.shape

        if T % stim_block_len != 0:
            raise ValueError(
                f"T={T} is not divisible by "
                f"stim_block_len={stim_block_len}"
            )

        n_blocks = (
            T // stim_block_len
        )

        phase_len = (
            stim_block_len
            // stimulus_phase_bins
        )

        # block_phase_props_rep[k, r, b, p] =
        # P(mode=k | repetition=r, block=b,
        #   within-block phase=p)
        block_phase_props_rep = np.zeros(
            (
                K,
                n_reps,
                n_blocks,
                stimulus_phase_bins,
            ),
            dtype=float,
        )

        for block in range(n_blocks):
            start = (
                block
                * stim_block_len
            )

            stop = (
                start
                + stim_block_len
            )

            for mode in range(K):
                block_phase_props_rep[
                    mode,
                    :,
                    block,
                ] = (
                    (Z[:, start:stop] == mode)
                    .reshape(
                        n_reps,
                        stimulus_phase_bins,
                        phase_len,
                    )
                    .mean(axis=2)
                )

        # ==============================================
        # Original thresholded 10-block overlap feature
        # ==============================================
        if w_overlap != 0:
            if not (
                0 < block_mean_thr <= 1
            ):
                raise ValueError(
                    "block_mean_thr must lie in (0, 1]"
                )

            if absent_code < 0:
                raise ValueError(
                    "absent_code must be non-negative"
                )

            # First average within each block while retaining the
            # repetition dimension:
            #
            # block_props_rep[k, r, b] =
            # P(mode=k | repetition=r, block=b)
            block_props_rep = (
                block_phase_props_rep.mean(axis=3)
            )

            if validated_feature_set:
                # Match the validated implementation exactly: compute the
                # per-repetition occupancy of each full stimulus block, then
                # average those occupancies across all repetitions.
                block_props = np.zeros(
                    (K, n_blocks),
                    dtype=float,
                )
                for mode in range(K):
                    props = np.zeros(
                        (n_reps, n_blocks),
                        dtype=float,
                    )
                    for repetition in range(n_reps):
                        for block in range(n_blocks):
                            start = block * stim_block_len
                            stop = (block + 1) * stim_block_len
                            props[repetition, block] = np.mean(
                                Z[repetition, start:stop] == mode
                            )
                    block_props[mode] = props.mean(axis=0)

            elif stimulus_ignore_absent_reps:
                # A repetition contributes to a mode-block mean only
                # when that mode occurs at least once in that block.
                # This prevents absent repetitions from being treated
                # as zero-valued responses.
                active_rep = (
                    block_props_rep > 0
                )

                block_props = np.divide(
                    (
                        block_props_rep
                        * active_rep
                    ).sum(axis=1),
                    active_rep.sum(axis=1),
                    out=np.zeros(
                        (K, n_blocks),
                        dtype=float,
                    ),
                    where=active_rep.sum(axis=1) > 0,
                )

            else:
                block_props = (
                    block_props_rep.mean(axis=1)
                )

            profile_max = block_props.max(
                axis=1,
                keepdims=True,
            )

            if validated_feature_set:
                relative_profile = np.divide(
                    block_props,
                    profile_max + eps,
                    out=np.zeros_like(block_props),
                    where=profile_max > eps,
                )
            else:
                relative_profile = np.divide(
                    block_props,
                    profile_max,
                    out=np.zeros_like(block_props),
                    where=profile_max > eps,
                )

            X_overlap = np.where(
                relative_profile >= block_mean_thr,
                0.0,
                float(absent_code),
            )

            overlap_names = [
                f"stim{block + 1}_poscode"
                for block in range(n_blocks)
            ]

            _append_block(
                X_overlap,
                overlap_names,
                w_overlap,
                normalize_by_dimension=True,
            )

        # Average blocks that represent the same experimental
        # condition. Averaging, rather than summing, prevents a
        # condition repeated many times (for example contrast zero)
        # from receiving extra weight merely because it has more
        # blocks.
        if stimulus_groups is None:
            grouped_phase_props_rep = block_phase_props_rep
            grouped_names = [
                f"stim{block + 1}"
                for block in range(n_blocks)
            ]
        else:
            groups = [
                tuple(int(block) for block in group)
                for group in stimulus_groups
            ]

            if not groups or any(len(group) == 0 for group in groups):
                raise ValueError(
                    "stimulus_groups must contain non-empty groups"
                )

            flattened_blocks = [
                block
                for group in groups
                for block in group
            ]

            if (
                sorted(flattened_blocks)
                != list(range(n_blocks))
            ):
                raise ValueError(
                    "stimulus_groups must include every stimulus "
                    "block exactly once; expected block indices "
                    f"0 to {n_blocks - 1}"
                )

            grouped_phase_props_rep = np.stack(
                [
                    block_phase_props_rep[:, :, group].mean(axis=2)
                    for group in groups
                ],
                axis=2,
            )

            if stimulus_group_names is None:
                grouped_names = [
                    f"group{group_id + 1}"
                    for group_id in range(len(groups))
                ]
            else:
                grouped_names = [
                    str(name)
                    for name in stimulus_group_names
                ]

                if len(grouped_names) != len(groups):
                    raise ValueError(
                        "stimulus_group_names must have the same "
                        "length as stimulus_groups"
                    )

        if not isinstance(
            stimulus_ignore_absent_reps,
            (bool, np.bool_),
        ):
            raise ValueError(
                "stimulus_ignore_absent_reps must be boolean"
            )

        if stimulus_ignore_absent_reps:
            present = (
                grouped_phase_props_rep > 0
            )

            grouped_phase_sum = (
                grouped_phase_props_rep
                * present
            ).sum(axis=1)

            grouped_phase_count = present.sum(axis=1)

            grouped_phase_props = np.divide(
                grouped_phase_sum,
                grouped_phase_count,
                out=np.zeros_like(grouped_phase_sum),
                where=grouped_phase_count > 0,
            )
        else:
            grouped_phase_props = (
                grouped_phase_props_rep.mean(axis=1)
            )

        grouped_props = grouped_phase_props.reshape(K, -1)

        n_stimulus_features = grouped_props.shape[1]

        # Convert to P(condition | mode).
        block_sum = grouped_props.sum(
            axis=1,
            keepdims=True,
        )

        P_block_given_mode = np.divide(
            grouped_props,
            block_sum,
            out=np.zeros_like(grouped_props),
            where=block_sum > 0,
        )

        missing_stimulus_modes = np.flatnonzero(
            block_sum[:, 0] == 0
        )

        if missing_stimulus_modes.size:
            raise ValueError(
                "Some modes never occur in any stimulus block: "
                f"{missing_stimulus_modes.tolist()}"
            )

        # sqrt(P) gives Hellinger geometry.
        #
        # ||sqrt(P)-sqrt(Q)|| / sqrt(2)
        # is bounded between 0 and 1.
        X_stimulus = (
            np.sqrt(P_block_given_mode)
            / np.sqrt(2.0)
        )

        if stimulus_phase_bins == 1:
            stimulus_names = [
                f"sqrt_P_{name}_given_mode"
                for name in grouped_names
            ]
        else:
            stimulus_names = [
                (
                    f"sqrt_P_{name}_phase"
                    f"{phase + 1:02d}_given_mode"
                )
                for name in grouped_names
                for phase in range(stimulus_phase_bins)
            ]

        _append_block(
            X_stimulus,
            stimulus_names,
            w_stimulus,

            # Already normalized as Hellinger distance;
            # do not divide by sqrt(n_blocks) again.
            normalize_by_dimension=False,
        )

        # ==============================================
        # Optional thresholded support sensitivity block
        # ==============================================
        if w_support != 0:
            if not (
                0 < support_threshold <= 1
            ):
                raise ValueError(
                    "support_threshold must lie in (0, 1]"
                )

            profile_max = (
                P_block_given_mode.max(
                    axis=1,
                    keepdims=True,
                )
            )

            relative_profile = np.divide(
                P_block_given_mode,
                profile_max,
                out=np.zeros_like(
                    P_block_given_mode
                ),
                where=profile_max > 0,
            )

            support = (
                relative_profile
                >= support_threshold
            ).astype(float)

            # Euclidean distance now equals:
            # sqrt(proportion of mismatched blocks).
            X_support = (
                support
                / np.sqrt(n_stimulus_features)
            )

            support_names = [
                f"{name}_support"
                for name in grouped_names
            ]

            _append_block(
                X_support,
                support_names,
                w_support,
                normalize_by_dimension=False,
            )

    # ==================================================
    # Final feature matrix
    # ==================================================
    if len(blocks) == 0:
        raise ValueError(
            "No feature blocks were added"
        )

    X = np.concatenate(
        blocks,
        axis=1,
    )

    if not np.all(np.isfinite(X)):
        bad_positions = np.argwhere(
            ~np.isfinite(X)
        )

        raise ValueError(
            "Final feature matrix contains non-finite values "
            f"at {bad_positions[:10].tolist()}"
        )

    if X.shape[1] != len(names):
        raise RuntimeError(
            "Number of feature names does not match "
            "the number of feature columns"
        )

    return X, names

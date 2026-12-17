"""Three-way feature-block comparison using only the current Google Drive artifacts.

The canonical cohort is defined by the 30 posterior files on Drive.  The Full
scores are read from the Drive-produced all_pair_similarities.csv.  Stimulus-only
scores are recomputed from the Drive bundle/posterior files following
retina_match/final_similarity.py.  Because the canonical Full mode kernel is the
equal mean of emission, temporal, and overlap kernels, Emission+Temporal is
recovered exactly as (3*Full - StimulusOnly)/2 while retaining the fixed block
sigmas and posterior weighting.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
POSTERIOR_DIR = ROOT / "data/posterior_profiles_final_15rep"
BUNDLE_DIR = ROOT / "data/bundle"
FULL_CSV = ROOT / "results/reference/similarity/all_pair_similarities.csv"
OUT = ROOT / "results/reproduced/block_ablation"
OUT.mkdir(parents=True, exist_ok=True)


def canonical_name(path: Path) -> str:
    suffix = "_posterior_15rep.npz"
    if not path.name.endswith(suffix):
        raise ValueError(path.name)
    return path.name[:-len(suffix)]


def bundle_path(name: str) -> Path:
    rd = re.fullmatch(r"rd(\d+)_run1_pre", name)
    if rd:
        return BUNDLE_DIR / f"rd{rd.group(1)}pre_bundle.npz"
    wt = re.fullmatch(r"wt(\d+)_run([12])(?:_(ap4|wo))?", name)
    if not wt:
        raise ValueError(f"Unrecognized recording name: {name}")
    retina, run, condition = wt.groups()
    suffix = f"_{condition}" if condition else ""
    return BUNDLE_DIR / f"wt{retina}{run}{suffix}_bundle.npz"


def overlap_features(modes_train: np.ndarray, k_modes: int) -> np.ndarray:
    z = np.asarray(modes_train, dtype=int).reshape(-1, 3000)
    if z.shape[0] != 10:
        raise ValueError(f"Expected ten training repetitions, got {z.shape}")
    epoch_len = 300
    out = np.zeros((k_modes, 10), dtype=float)
    for k in range(k_modes):
        occupancy = np.array([
            np.mean(z[:, b * epoch_len:(b + 1) * epoch_len] == k)
            for b in range(10)
        ])
        maximum = float(occupancy.max())
        relative = occupancy / maximum if maximum > 1e-12 else np.zeros_like(occupancy)
        out[k] = np.where(relative >= 0.60, 0.0, 1.0)
    return out / np.sqrt(10.0)


def load_drive_recordings() -> dict[str, dict[str, np.ndarray]]:
    recordings = {}
    for posterior_path in sorted(POSTERIOR_DIR.glob("*_posterior_15rep.npz")):
        name = canonical_name(posterior_path)
        with np.load(posterior_path) as p:
            posterior = np.asarray(p["mean_posterior"], dtype=float)
            k_modes = int(p["K"])
            n_trials = int(p["n_trials"])
        if n_trials != 15:
            raise ValueError(f"{name}: expected 15 posterior repetitions, got {n_trials}")
        path = bundle_path(name)
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path) as b:
            overlap = overlap_features(b["modes_train"], k_modes)
        if posterior.shape != (k_modes, 3000):
            raise ValueError(f"{name}: unexpected posterior shape {posterior.shape}")
        recordings[name] = {"overlap": overlap, "posterior": posterior}
    if len(recordings) != 30:
        raise ValueError(f"Expected 30 canonical recordings, got {len(recordings)}")
    return recordings


def fit_overlap_sigma(recordings: dict[str, dict[str, np.ndarray]]) -> float:
    medians = []
    for a, b in combinations(recordings, 2):
        xa, xb = recordings[a]["overlap"], recordings[b]["overlap"]
        distances = np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=2)
        medians.append(float(np.median(distances)))
    sigma = float(np.median(medians))
    if not np.isfinite(sigma) or sigma <= 1e-12:
        raise ValueError(f"Invalid overlap sigma: {sigma}")
    return sigma


def stimulus_only_similarity(left: dict[str, np.ndarray], right: dict[str, np.ndarray], sigma: float) -> float:
    distance = np.linalg.norm(
        left["overlap"][:, None, :] - right["overlap"][None, :, :], axis=2
    )
    kernel = np.exp(-0.5 * (distance / sigma) ** 2)
    posterior_overlap = (left["posterior"] @ right["posterior"].T) / 3000.0
    return float(100.0 * np.sum(posterior_overlap * kernel))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, part in df.groupby("pair_group", sort=False):
        for variant, column in (
            ("Full", "full_pct"),
            ("Emission + temporal", "emission_temporal_pct"),
            ("Stimulus-only", "stimulus_only_pct"),
        ):
            values = part[column].to_numpy(float)
            rows.append({
                "pair_group": group,
                "variant": variant,
                "n_pairs": len(values),
                "mean_pct": values.mean(),
                "median_pct": np.median(values),
                "min_pct": values.min(),
                "max_pct": values.max(),
            })
    return pd.DataFrame(rows)


def selected_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    def add(label: str, part: pd.DataFrame, rows: list[dict]):
        for variant, col in (
            ("Full", "full_pct"),
            ("Emission + temporal", "emission_temporal_pct"),
            ("Stimulus-only", "stimulus_only_pct"),
        ):
            x = part[col].to_numpy(float)
            rows.append({
                "comparison": label,
                "variant": variant,
                "n_pairs": len(x),
                "mean_pct": x.mean(),
                "median_pct": np.median(x),
                "min_pct": x.min(),
                "max_pct": x.max(),
            })

    rows = []
    wt_ids = ("1", "2", "7", "11", "12", "13", "14", "16", "17", "18")
    matched = {
        tuple(sorted((f"wt{x}_run1", f"wt{x}_run2"))) for x in wt_ids
    }
    key = df.apply(lambda r: tuple(sorted((r.recording_A, r.recording_B))), axis=1)
    add("Matched WT run1-run2", df[key.isin(matched)], rows)

    wt_run2 = {f"wt{x}_run2" for x in ("1", "2", "7", "8", "11", "12", "13", "14", "16", "17", "18")}
    rd = {f"rd{x}_run1_pre" for x in range(1, 6)}
    both_wt_run2 = df.recording_A.isin(wt_run2) & df.recording_B.isin(wt_run2)
    wt_run2_rd = (
        (df.recording_A.isin(wt_run2) & df.recording_B.isin(rd))
        | (df.recording_B.isin(wt_run2) & df.recording_A.isin(rd))
    )
    add("WT run2-WT run2", df[both_wt_run2], rows)
    add("WT run2-RD", df[wt_run2_rd], rows)

    for condition in ("ap4", "wo"):
        pairs = {
            tuple(sorted((f"wt{x}_run1", f"wt{x}_run1_{condition}")))
            for x in ("14", "17")
        }
        add(f"Paired baseline-{condition.upper()}", df[key.isin(pairs)], rows)
    return pd.DataFrame(rows)


def main() -> None:
    recordings = load_drive_recordings()
    sigma = fit_overlap_sigma(recordings)
    full = pd.read_csv(FULL_CSV)
    expected = set(recordings)
    if set(full.recording_A) | set(full.recording_B) != expected:
        raise ValueError("Full result cohort does not match the 30 Drive posterior files")

    stim = []
    for row in full.itertuples(index=False):
        stim.append(stimulus_only_similarity(recordings[row.recording_A], recordings[row.recording_B], sigma))
    result = full.rename(columns={"similarity_pct": "full_pct"}).copy()
    result["stimulus_only_pct"] = stim
    result["emission_temporal_pct"] = (3.0 * result["full_pct"] - result["stimulus_only_pct"]) / 2.0
    result["full_minus_stimulus_pct"] = result["full_pct"] - result["stimulus_only_pct"]
    result["full_minus_emission_temporal_pct"] = result["full_pct"] - result["emission_temporal_pct"]

    result.to_csv(OUT / "block_ablation_all_pairs.csv", index=False)
    summarize(result).to_csv(OUT / "block_ablation_group_summary.csv", index=False)
    selected_contrasts(result).to_csv(OUT / "block_ablation_selected_comparisons.csv", index=False)

    correlations = pd.DataFrame([
        {
            "overlap_sigma": sigma,
            "n_recordings": len(recordings),
            "n_pairs": len(result),
            "pearson_full_vs_emission_temporal": result.full_pct.corr(result.emission_temporal_pct),
            "pearson_full_vs_stimulus_only": result.full_pct.corr(result.stimulus_only_pct),
            "mean_abs_full_minus_emission_temporal": np.mean(np.abs(result.full_pct - result.emission_temporal_pct)),
            "mean_abs_full_minus_stimulus_only": np.mean(np.abs(result.full_pct - result.stimulus_only_pct)),
        }
    ])
    correlations.to_csv(OUT / "block_ablation_diagnostics.csv", index=False)
    print(correlations.to_string(index=False))
    print(selected_contrasts(result).to_string(index=False))


if __name__ == "__main__":
    main()

"""Recompute all 435 recording similarities from the bundled fitted artifacts."""
from pathlib import Path
import argparse
import json
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from retina_match import prepare_recordings, fit_block_sigmas, pairwise_similarity_table
from retina_match.io import load_state_fps, state_list_to_matrix_fp


def bundle_name(name):
    match = re.fullmatch(r"rd(\d+)_run1_pre", name)
    if match:
        return f"rd{match[1]}pre_bundle.npz"
    match = re.fullmatch(r"wt(\d+)_run([12])(?:_(ap4|wo))?", name)
    if not match:
        raise ValueError(name)
    retina, run, condition = match.groups()
    return f"wt{retina}{run}{'_' + condition if condition else ''}_bundle.npz"


def load_recordings(root=ROOT):
    records = {}
    for path in sorted((root / 'data/posterior_profiles_final_15rep').glob('*_posterior_15rep.npz')):
        name = path.name.removesuffix('_posterior_15rep.npz')
        with np.load(path) as posterior, np.load(root / 'data/bundle' / bundle_name(name)) as bundle:
            if int(posterior['n_trials']) != 15:
                raise ValueError(f'{name}: expected 15 trials')
            # These are the trusted project NPZ artifacts; edge tables/state_fps
            # contain Python dictionaries and therefore require allow_pickle.
            with np.load(root / 'data/models' / (name + '.npz'), allow_pickle=True) as model:
                k = int(model['N_MODES'])
                n = int(model['N'])
                if (k, n) != (int(posterior['K']), int(posterior['N'])):
                    raise ValueError(f'{name}: model/posterior dimensions disagree')
                records[name] = {
                    'fp': state_list_to_matrix_fp(load_state_fps(root / 'data/fp' / (name + '_fingerprint.npz'))),
                    'z_train_reps': bundle['modes_train'].reshape(10, 3000),
                    'posterior': posterior['mean_posterior'],
                    'pair_probs_all': list(model['pair_probs_all']),
                }
    if len(records) != 30:
        raise ValueError(f'Expected 30 recordings, found {len(records)}')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reproduced/similarity')
    args = parser.parse_args()
    prepared, calibration = prepare_recordings(load_recordings())
    sigmas = fit_block_sigmas(prepared)
    table = pairwise_similarity_table(prepared, sigmas)
    reference = pd.read_csv(ROOT / 'results/reference/similarity/all_pair_similarities.csv')
    def keyed(frame):
        return {tuple(sorted((r.recording_A, r.recording_B))): r.similarity_pct for r in frame.itertuples()}
    expected, actual = keyed(reference), keyed(table)
    if set(expected) != set(actual):
        raise AssertionError('Reference and recomputed recording pairs differ')
    max_error = max(abs(expected[k] - actual[k]) for k in expected)
    if max_error > 1e-8:
        raise AssertionError(f'Similarity differs from reference by {max_error} percentage points')
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / 'all_pair_similarities.csv', index=False)
    report = {'n_recordings': len(prepared), 'n_pairs': len(table),
              'max_abs_error_percentage_points': max_error,
              'sigmas': {k: float(v) for k, v in sigmas.items()},
              'temporal_median': calibration['temporal_median'].tolist(),
              'temporal_iqr': calibration['temporal_iqr'].tolist()}
    (args.output / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

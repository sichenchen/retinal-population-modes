# Data definitions and figure sources

Figure numbers in these source notes follow the archived analysis snapshot and may differ from later manuscript versions.

## Bundled analysis inputs

- `models/<recording>.npz`: selected fitted model; model name, original folder and recording mapping are documented in `data/recordings.csv`.
- `fp/<recording>_fingerprint.npz`: per-state fingerprint dictionaries (`state_fps`).
- `bundle/*_bundle.npz`: `modes_train` (30,000 bins), `modes_test` (15,000 bins), and training `contrast` labels. Each repetition has 3,000 10-ms bins.
- `posterior_profiles_final_15rep/*_posterior_15rep.npz`: `mean_posterior` (K by 3,000), N, K, trial counts and source-model metadata.

The selected cohort has 21 baseline WT recordings, two L-AP4 recordings, two washout recordings and five rd1 recordings. Raw IDs in file names differ from manuscript numbering; use `recordings.csv`.

## Category proportions: Figs. 4D, 5D, 6C

`mode_composition/wt_ap4_rd_*` contains source rows for all retained WT runs plus AP4 and rd1. Select WT run 2 only to obtain the manuscript cohort of 11 retinas. `paired_ap4_*` contains both baseline runs and paired treatment/washout rows; select baseline run 2 only for the manuscript comparison of two retinas. The general `cohort_summary` exports pool additional baseline runs, so they are deliberately not included as final manuscript summaries. Recompute means and SEM from the selected per-recording rows.

For each recording and contrast, the denominator is `total_nonbackground_modes`, after removing modes with no final category. The background mode is the state most frequent during C0. The supplied tables have zero `excluded_unclassifiable_modes`; therefore the three category counts sum to the denominator. These tables describe non-background active modes, not every active mode.

Original `wt14_run1_wo` corresponds to manuscript `wt8_wash_run1`; original `wt17_run1_wo` corresponds to manuscript `wt10_wash_run1`. All 60 and 59 contrast-by-mode counts, respectively, were checked against the final similarity bundles and agree exactly. This validates Fig. 5D's washout counts; it does not establish the source of the separate raster or polar illustrations in Fig. 5B/E.

## Reference results

`results/reference/similarity/` preserves final CSV outputs, including 500-permutation feature-scramble values, identity permutation summaries and recording similarity matrices. The large exact-identity null-distribution NPZ and duplicate figure exports are omitted; the exact permutation algorithm is retained in `retina_match/validation.py` and the original reference notebook.

`results/reference/block_ablation/` preserves the original ablation tables. The ablation script recomputes the stimulus-only kernel, then derives emission-plus-temporal as `(3*Full - StimulusOnly)/2` under the original equal-weight kernel definition. Its ancillary paired baseline/AP4 and baseline/washout rows use baseline run 1; the main Fig. 5 similarity uses baseline run 2. Do not substitute those ancillary rows for Fig. 5.

`results/reference/model_comparison/` covers all 22 WT recordings. The selected Chow–Liu L1 HMM has the highest held-out likelihood in all 22. These source tables are retained for inspection; full CV/refit regeneration requires raw data and the original training workflow.

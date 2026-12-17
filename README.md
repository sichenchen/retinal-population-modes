# Retinal population modes

How similar are retinal activity patterns when the same visual stimulus is replayed to the same retina, to another retina, or after a change in circuit state?

This project compares **30 recordings** using hidden Markov models (HMMs). The analysis scores all **435 unique recording pairs** and tests how the scores change when individual groups of features are removed.

[Run the walkthrough](notebooks/quickstart.ipynb) · [Explore the method](retina_match/final_similarity.py) · [Inspect the data](docs/DATA.md)

## What we observed

Repeated recordings of the same wild-type (WT) retina averaged **79.8%** similarity. Different WT retinas averaged **75.4%**, a difference of **4.4 percentage points**. The ranges overlap. WT and rd1 recordings averaged **54.0%** similarity.

![Mean and range of similarity for five groups of recording pairs](figures/similarity.png)

These are descriptive scores. A recording can appear in several pairs, so the pair counts exceed the number of independent samples. Each drug and washout comparison includes only two pairs. The treatment rows use baseline run 1 for this sensitivity analysis. The main manuscript comparison uses run 2. The lines show observed ranges, not confidence intervals.

## How the analysis works

1. **Represent each recording.** A fitted HMM describes latent activity modes across 15 stimulus repetitions. Ten repetitions were used for fitting and five for held-out evaluation. The similarity analysis uses posterior profiles averaged over all 15.
2. **Compare modes.** Three equally weighted feature groups describe how cells fire together, how modes evolve over time and how they align with the stimulus.
3. **Compare recordings.** At each aligned time bin, the posterior probabilities weight the contributions of all mode pairs. This lets recordings have different numbers of modes without assigning a single best match.
4. **Check sensitivity.** Compare the full score with a stimulus-only score and an emission-plus-temporal score. The latter follows algebraically from the equal weights. See the [comparison table](results/reference/block_ablation/block_ablation_selected_comparisons.csv).

## My contributions

**Sichen Chen, PhD** · SUNY Upstate Medical University

- **HMM implementation.** I wrote the [hidden Markov model code](hmm_pkg/) from scratch and compared models using time-ordered validation and held-out likelihood.
- **Cross-recording similarity.** I proposed and implemented the [posterior-weighted similarity method](retina_match/final_similarity.py). It compares activity patterns across recordings by weighting all mode pairs at aligned time bins, without requiring a one-to-one match between states.
- **Statistical validation.** I developed permutation tests to assess reproducibility across recordings and visualized the results for our research team.

## Methodological foundations

The retinal population model builds on [Prentice et al. (2016)](https://doi.org/10.1371/journal.pcbi.1005148). Within each latent mode, a [Chow–Liu dependence tree](https://doi.org/10.1109/TIT.1968.1054142) represents dependencies among cells. My [emission implementation](hmm_pkg/emissions_prentice_l1.py) follows Equation 27 of Prentice et al. to apply an L1 soft threshold to weighted within-mode covariances.

## Reproduce the results

Use Python 3.12 and NumPy 2 for compatibility with the saved model arrays. The two analysis scripts were verified with Python 3.12. Run these commands from the repository root on macOS or Linux. Only load model files from a trusted copy of the project because some NumPy files contain pickled objects.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce_similarity.py
python scripts/reproduce_block_ablation.py
python scripts/verify_results.py
python scripts/plot_similarity.py
```

Expect `Verified 435 recording pairs and 15 feature comparisons.` The scripts write tables to `results/reproduced/` and regenerate the chart in `figures/`. The ablation script uses the archived full scores as its baseline. The similarity script independently recomputes and checks those scores.

The example starts with **fitted models and derived data**. It covers recording similarity and feature sensitivity. Retraining from raw spikes, the full model selection pipeline and the remaining manuscript analyses require separate inputs.

## Contents

| Path | Purpose |
| --- | --- |
| `notebooks/quickstart.ipynb` | Guided reproduction of the selected comparisons |
| `hmm_pkg/` | HMM inference, new L1 emission, fitting utilities |
| `data_processing/` | Raw-input preprocessing utilities |
| `analysis/`, `viz/` | Mode statistics and plotting helpers |
| `retina_match/` | Final similarity, feature construction, permutation procedures, fingerprint IO |
| `scripts/` | Portable reproduction entry points |
| `notebooks/mode_dynamics.ipynb` | Fig. 6 dynamics from bundled fingerprints; normalized entropy is dimensionless |
| `notebooks/final_similarity_reference.ipynb` | Original analysis workflow, with outputs and execution metadata removed; see limitations below |
| `data/models/` | 30 selected Prentice L1 fitted models, renamed by recording ID |
| `data/fp/` | 30 corresponding fingerprint files |
| `data/bundle/` | 30 corresponding Viterbi train/test sequences |
| `data/posterior_profiles_final_15rep/` | 30 mean posterior profiles over all 15 aligned repetitions |
| `data/recordings.csv` | Original recording IDs, manuscript IDs, N, K, and input paths |
| `data/source_tables/mode_composition/` | Inspected category-count source tables for Figs. 4D, 5D and 6C |
| `results/reference/` | Final numerical outputs for similarity, ablation and model comparison |
| `docs/` | Data definitions, scope, and verification notes |
| `MANIFEST.csv` | SHA-256 checksums and file sizes for this snapshot |

## What the similarity measures

Each mode has three feature blocks: emission phi quartiles, temporal features, and stimulus-overlap features. Mode-pair kernels are averaged with equal block weights. Recording-level similarity integrates these similarities using aligned mean posterior probabilities. No Hungarian assignment or hard matching threshold is used.

`hmm_pkg.ChowLiuEmission` resolves to `ChowLiuL1Emission`. The file `hmm_pkg/emissions.py` is retained because the package imports its independent Bernoulli implementation and exposes a legacy compatibility class; it is not the selected Chow–Liu implementation. Dated emission backups and legacy hard-matching directories are omitted.

## Recording identity

Original WT IDs `[1, 2, 7, 8, 11, 12, 13, 14, 16, 17, 18]` map in order to manuscript WT1–WT11. In particular, original `wt14` is manuscript WT8 and original `wt17` is manuscript WT10. Original `wt8_run1` (manuscript WT4 run 1) is excluded from the downstream 30-recording cohort. It remains part of the 22-recording model-comparison source table. Both washout inputs in the final similarity use run 1.

## Reproduction scope

The analysis scripts run using bundled artifacts without Google Drive or Colab. The original similarity notebook is retained as reference because it includes raw-data loading, posterior generation, plotting, and permutation settings. It expects the original raw-recording directory layout, so it is not a clean-machine entry point. Raw spike files, stimulus JSON, synchronization files, and all CV/refit runs are not included in this compact snapshot. A complete rerun from raw data requires a separate data archive and those training inputs.

Model and fingerprint NPZ files contain Python dictionary arrays. Load only trusted project artifacts when using `allow_pickle=True`.

The mode-composition tables were added from the inspected local Prentice plot pack. Numerical columns are unchanged; machine-specific `bundle_path` and `run_dir` columns were removed from the detailed tables. In the archived figure numbering, Figs. 4D and 6C use WT run 2 only; Fig. 5D uses baseline run 2 for manuscript WT8 and WT10. Do not pool run 1 and run 2 rows as independent retinas. See `docs/DATA.md`.

## References and related work

### Methods

- Chow, C. K., & Liu, C. N. (1968). [Approximating discrete probability distributions with dependence trees](https://doi.org/10.1109/TIT.1968.1054142). *IEEE Transactions on Information Theory*, 14(3), 462–467.
- Prentice, J. S., et al. (2016). [Error-Robust Modes of the Retinal Population Code](https://doi.org/10.1371/journal.pcbi.1005148). *PLOS Computational Biology*, 12(11), e1005148.

### Related research

- Chen, S., Jin, J., Shaik, M. J., & Babino, D. *Retinal ganglion cell populations share a common set of latent activity modes that reorganize with circuit state*. Manuscript submitted for publication.
- Shaik, M. J., Chen, S., Jin, J., & Babino, D. (2026). [PHASOR: An Open-Source Pipeline for Hidden Markov Model Analysis of Stimulus-Locked Retinal Multielectrode-Array Population Activity](https://doi.org/10.64898/2026.10.27.762251). *bioRxiv* preprint.

### AI-Assisted Development

> AI tools were used to assist with code organization, debugging, documentation, and visualization. The statistical methodology, model design, and research decisions were developed by the authors. All AI-assisted outputs were reviewed and validated by the authors.

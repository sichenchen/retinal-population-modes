"""Check regenerated similarity and ablation outputs against the study snapshot."""
from pathlib import Path
import json
import pandas as pd

results = Path(__file__).resolve().parents[1] / "results"
report = json.loads((results / "reproduced/similarity/verification.json").read_text())
if (report["n_recordings"], report["n_pairs"]) != (30, 435) or not 0 <= report["max_abs_error_percentage_points"] <= 1e-8:
    raise ValueError("Unexpected cohort size or similarity error")
name = "block_ablation/block_ablation_selected_comparisons.csv"
reference, actual = [pd.read_csv(results / folder / name).set_index(["comparison", "variant"]).sort_index()
                     for folder in ("reference", "reproduced")]
pd.testing.assert_frame_equal(reference, actual, check_exact=False, atol=1e-8, rtol=0)
print(f"Verified 435 recording pairs and {len(actual)} feature comparisons.")

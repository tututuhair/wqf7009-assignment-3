"""Run after Task 5 in the same kernel: %run -i /content/task6_seed_repeat.py"""
from itertools import combinations
from pathlib import Path
import json

import numpy as np


def repeat_c3(gray, segments, n_masks, predict_masks, weighted_ridge, lime_weights):
    n_regions = int(segments.max()) + 1
    rows = []
    for keep in (0.50, 0.90):
        for seed in (42, 43, 44):
            masks = np.random.default_rng(seed).random((n_masks, n_regions)) < keep
            masks[0] = True
            scores = predict_masks(gray, segments, masks)
            beta, intercept, r2 = weighted_ridge(masks, scores, lime_weights(masks))
            strongest = np.lexsort((np.arange(n_regions), -np.abs(beta)))[:5]
            positives = sorted(np.where(beta > 0)[0], key=lambda i: (-beta[i], i))[:5]
            rows.append({
                "keep": keep, "seed": seed, "weighted_r2": float(r2),
                "full_image_abs_error": float(abs(intercept + beta.sum() - scores[0])),
                "top5_abs": list(map(int, strongest)),
                "top5_positive": list(map(int, positives)),
                "region8_weight": float(beta[8]),
            })
    return rows


def overlap(a, b):
    left, right = set(a), set(b)
    return len(left & right) / len(left | right) if left | right else None


def main(namespace):
    c3 = namespace["arrays"]["C3"]
    rows = repeat_c3(c3["gray"], c3["segments"], namespace["N_PERTURBATIONS"],
                     namespace["predict_masks"], namespace["weighted_ridge"], namespace["lime_weights"])
    for keep in (0.50, 0.90):
        group = [row for row in rows if row["keep"] == keep]
        for key in ("top5_abs", "top5_positive"):
            values = [overlap(a[key], b[key]) for a, b in combinations(group, 2)]
            observed = [value for value in values if value is not None]
            mean = f"{np.mean(observed):.6f}" if observed else "undefined"
            print(f"{keep:.2f} {key}: pairwise {values}, mean {mean}")
    out = Path(namespace["OUTPUT"]) / "c3_seed_repeat.json"
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main(globals())

"""Write the unit matrices A and B of the Saltelli design for block M2_sobol.

Usage (from the repository root): python -I scripts/make_sobol_sample.py [--n 512] [--k 9]
A scrambled Sobol sequence of dimension 2k is split into A (first k columns)
and B (last k columns), as in Saltelli et al. (2010).
"""
import argparse
import json
from pathlib import Path

from scipy.stats import qmc

CODE = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--seed", type=int, default=107000)
    args = parser.parse_args()
    points = qmc.Sobol(d=2 * args.k, scramble=True, seed=args.seed).random(args.n)
    sample = {
        "n": args.n, "k": args.k, "seed": args.seed, "generator": "scipy.stats.qmc.Sobol",
        "A": [[round(float(x), 12) for x in row[: args.k]] for row in points],
        "B": [[round(float(x), 12) for x in row[args.k:]] for row in points],
    }
    out = CODE / "configs" / f"sobol_sample_N{args.n}.json"
    out.write_text(json.dumps(sample), encoding="utf-8")
    print(out, len(sample["A"]))


if __name__ == "__main__":
    main()

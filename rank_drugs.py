#!/usr/bin/env python3
"""Rank drugs by similarity in a learned embedding space.

Exploratory hypothesis generation only. Not medical advice.
"""
import argparse
import os
import re
import sys

from ranker import artifacts, names, rank


def safe(text):
    """A filename that survives drug names with slashes, brackets and spaces."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_").lower() or "query"


def main():
    parser = argparse.ArgumentParser(
        description="Rank drugs similar to a query drug. "
                    "Exploratory hypothesis generation only, not medical advice.")
    parser.add_argument("drug", nargs="?", help="drug name, e.g. imatinib")
    parser.add_argument("--smiles", help="rank a molecule not in the dataset, by structure")
    parser.add_argument("--name", default="query", help="label for a --smiles query")
    parser.add_argument("--top", type=int, default=10, help="how many neighbours (default 10)")
    parser.add_argument("--figures", action="store_true", help="also write PNG figures")
    parser.add_argument("--outdir", default=".", help="where figures go (default here)")
    parser.add_argument("--artifacts", default="artifacts", help="artifacts folder")
    args = parser.parse_args()

    if bool(args.drug) == bool(args.smiles):
        parser.error("give either a drug name or --smiles, not both and not neither")

    try:
        art = artifacts.load(args.artifacts)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.drug:
        try:
            i, matched, how = names.resolve(args.drug, art)
        except names.DrugNotFound as e:
            print(e, file=sys.stderr)
            return 1
        label, query_vec, query_row, exclude = matched, art.embeddings[i], art.index.iloc[i], i
        query_smiles = query_row.smiles
    else:
        from ranker import features
        try:
            query_vec = features.embed_new(args.smiles, art, args.artifacts)
        except (ValueError, FileNotFoundError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        label, query_row, exclude, how = args.name, None, None, "structure only"
        query_smiles = args.smiles

    results = rank.rank(query_vec, art, top=args.top, exclude=exclude)
    print(rank.format_results(label, results, query_row, how))

    if args.figures:
        from ranker import plots
        os.makedirs(args.outdir, exist_ok=True)
        stem = os.path.join(args.outdir, safe(label))
        moa = query_row.primary_moa if query_row is not None else None
        written = [plots.neighbour_bars(label, moa, results, f"{stem}_neighbours.png"),
                   plots.neighbourhood_mix(label, moa, query_vec, art, f"{stem}_mix.png")]
        grid = plots.structure_grid(label, query_smiles, results, art,
                                    f"{stem}_structures.png", art.config,
                                    n_hits=min(5, len(results)))
        if grid:
            written.append(grid)
        print("\nfigures written:")
        for p in written:
            print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

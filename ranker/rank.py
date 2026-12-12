"""Rank drugs by similarity in the learned embedding space. Pure numpy."""
import numpy as np

CAVEAT = (
    "NOTE: this ranks similarity of molecular structure and known protein\n"
    "targets. It is exploratory hypothesis generation. It says nothing about\n"
    "what any drug treats, whether it is safe, or whether any pairing has\n"
    "clinical meaning. Not medical advice."
)


def rank(query_vec, art, top=10, exclude=None):
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    scores = art.embeddings @ q
    order = np.argsort(-scores)
    if exclude is not None:
        order = order[order != exclude]
    order = order[:top]
    out = art.index.iloc[order][["drug", "primary_moa", "clinical_phase"]].copy()
    out.insert(0, "similarity", scores[order])
    out.insert(0, "rank", range(1, len(order) + 1))
    return out.reset_index(drop=True)


def format_results(query_label, results, query_row=None, matched_how=None):
    lines = [f"Query: {query_label}"]
    if matched_how and matched_how != "exact":
        lines.append(f"  matched       {matched_how}")
    if query_row is not None:
        lines.append(f"  mechanism     {query_row.primary_moa}")
        lines.append(f"  phase         {query_row.clinical_phase}")
    else:
        lines.append("  mechanism     unknown (structure-only query, target features zeroed)")
    lines.append("")
    lines.append(f"  {'rank':>4}  {'similarity':>10}  {'drug':<28} mechanism")
    for r in results.itertuples(index=False):
        lines.append(f"  {r.rank:>4}  {r.similarity:>10.3f}  {str(r.drug):<28} {r.primary_moa}")
    lines.append("")
    lines.append(CAVEAT)
    return "\n".join(lines)

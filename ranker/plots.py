"""Figures produced by a lookup. Matches the styling used in the notebook."""
import numpy as np

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SAME, DIFF, MARK = "#257de0", "#bbbbbb", "#191919"
CAVEAT = "Exploratory similarity ranking - hypothesis generation, not treatment advice"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "text.color": INK, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "font.size": 10,
    })
    return plt


def neighbour_bars(query_label, query_moa, results, path):
    """Top-k similarities, coloured by whether each neighbour shares the query's mechanism."""
    plt = _style()
    from matplotlib.patches import Patch

    rows = results.iloc[::-1]                      # highest at the top
    same = (rows.primary_moa == query_moa).values if query_moa else np.zeros(len(rows), bool)
    colours = [SAME if s else DIFF for s in same]

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 2.4))
    ax.barh(range(len(rows)), rows.similarity, color=colours, height=0.62)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows.drug, fontsize=9)
    for i, (v, m) in enumerate(zip(rows.similarity, rows.primary_moa)):
        ax.text(v + 0.008, i, f"{v:.3f}  {str(m)[:34]}", va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, 1.45)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("cosine similarity in the learned space")
    subtitle = f"query mechanism: {query_moa}" if query_moa else "structure-only query"
    ax.set_title(f"Nearest drugs to {query_label}\n{subtitle}", fontsize=11, color=INK)
    ax.legend(handles=[Patch(color=SAME, label="same mechanism as query"),
                       Patch(color=DIFF, label="different mechanism")],
              frameon=False, fontsize=9, labelcolor=INK2, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.16 - 0.02 * len(rows)))
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    fig.text(0.5, 0.012, CAVEAT, ha="center", fontsize=8.5, color=INK2)
    plt.tight_layout(rect=[0, 0.09, 1, 1]); plt.savefig(path, dpi=150); plt.close(fig)
    return path


def neighbourhood_mix(query_label, query_moa, query_vec, art, path, n_neighbours=50, top_classes=8):
    """What kinds of drugs surround the query: mechanism mix of its nearest neighbours.

    A 2-d scatter of a neighbourhood is tempting but unreadable here - the
    nearest 50 drugs sit almost on top of each other, so the points pile up and
    the labels collide. Counting mechanisms answers the useful question instead:
    what is this drug surrounded by?
    """
    plt = _style()
    import pandas as pd

    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    scores = art.embeddings @ q
    near = np.argsort(-scores)[:n_neighbours]
    counts = pd.Series(art.index.primary_moa.values[near]).value_counts()
    if len(counts) > top_classes:
        counts = pd.concat([counts.head(top_classes),
                            pd.Series({"all other mechanisms": counts[top_classes:].sum()})])
    counts = counts.iloc[::-1]
    colours = [SAME if c == query_moa else DIFF for c in counts.index]

    fig, ax = plt.subplots(figsize=(9, 0.44 * len(counts) + 2.6))
    ax.barh(range(len(counts)), counts.values, color=colours, height=0.62)
    ax.set_yticks(range(len(counts)))
    ax.set_yticklabels([str(c)[:44] for c in counts.index], fontsize=9)
    for i, v in enumerate(counts.values):
        ax.text(v + 0.4, i, str(int(v)), va="center", fontsize=9, color=INK2)
    ax.set_xlabel(f"drugs among the {n_neighbours} nearest neighbours")
    ax.set_xlim(0, counts.max() * 1.18)
    subtitle = f"query mechanism: {query_moa}" if query_moa else "structure-only query"
    ax.set_title(f"What surrounds {query_label}\n{subtitle}", fontsize=11, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    fig.text(0.5, 0.012, CAVEAT, ha="center", fontsize=8.5, color=INK2)
    plt.tight_layout(rect=[0, 0.05, 1, 1]); plt.savefig(path, dpi=150); plt.close(fig)
    return path


def structure_grid(query_label, query_smiles, results, art, path, config, n_hits=5):
    """Draw the query beside its top hits.

    Under each hit: structural Tanimoto against the query, and learned
    similarity. Repeating that contrast across several hits makes the point
    far better than a single pair - you can see the learned score stay high
    while the structural score wanders.

    Returns None (and says why) if RDKit is not installed or nothing can be
    drawn, so a missing optional dependency never kills a run that has already
    printed good results.
    """
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Draw, DataStructs, rdFingerprintGenerator
    except ImportError:
        print("  (skipping the structure figure: RDKit is not installed. "
              "pip install rdkit)")
        return None

    RDLogger.DisableLog("rdApp.*")
    plt = _style()

    query_mol = Chem.MolFromSmiles(query_smiles) if isinstance(query_smiles, str) else None
    if query_mol is None:
        print("  (skipping the structure figure: RDKit could not parse the query structure)")
        return None

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=config["fp_radius"],
                                                    fpSize=config["fp_bits"])
    query_fp = gen.GetFingerprint(query_mol)

    panels = [(query_mol, f"{query_label}\n(query)", True)]
    smiles_by_drug = dict(zip(art.index.drug, art.index.smiles))
    for row in results.head(n_hits).itertuples(index=False):
        smiles = smiles_by_drug.get(row.drug)
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            continue
        tanimoto = DataStructs.TanimotoSimilarity(query_fp, gen.GetFingerprint(mol))
        panels.append((mol, f"{row.drug}\nTanimoto {tanimoto:.2f}  |  learned {row.similarity:.2f}",
                       False))

    if len(panels) < 2:
        print("  (skipping the structure figure: no hit structures could be drawn)")
        return None

    ncols = min(3, len(panels))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (mol, caption, is_query) in zip(axes, panels):
        ax.imshow(Draw.MolToImage(mol, size=(400, 340)))
        ax.set_xticks([]); ax.set_yticks([])
        # imshow keeps the image's aspect, so the drawing can be shorter than
        # its axes box. Anchor it to the top, or the next row's title lands on it.
        ax.set_anchor("N")
        ax.set_title(caption, fontsize=9.5, color=INK,
                     weight="bold" if is_query else "normal")
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in axes[len(panels):]:
        ax.axis("off")

    fig.suptitle(f"{query_label} and its top {len(panels) - 1} hits: "
                 "structure against learned similarity", fontsize=12.5, color=INK)
    fig.text(0.5, 0.012, CAVEAT, ha="center", fontsize=8.5, color=INK2)
    plt.tight_layout(rect=[0, 0.035, 1, 0.95], h_pad=3.0); plt.savefig(path, dpi=150); plt.close(fig)
    return path

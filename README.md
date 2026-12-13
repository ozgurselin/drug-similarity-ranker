# Drug Similarity Ranker

Rank existing drugs by similarity to a query drug using Morgan fingerprints derived from SMILES information and target gene information. 

## What it does

Given a drug name, it returns the drugs most similar to it in a learned
128-dimensional space, built from 2,048-bit Morgan fingerprints and 388
protein-target columns for 3,911 drugs in the Broad Institute's Drug
Repurposing Hub.

A small PyTorch network is trained with a supervised contrastive loss, so
drugs sharing a mechanism of action are pulled together and everything else
is pushed apart. The mechanism labels are used only during training; at query
time the model sees features alone.

## Result
![Imatinib and its five nearest neighbours](docs/imatinib_structures.png)

*Structural similarity to imatinib ranges from 0.18 to 0.64 across these five
drugs, while learned similarity stays at 0.95 to 0.96. All five are Bcr-Abl
kinase inhibitors.*

## Install

```bash
git clone https://github.com/ozgurselin/drug-similarity-ranker.git
cd drug-similarity-ranker
pip install numpy pandas
```

That is enough for name lookups. For `--smiles` queries and `--figures`:

```bash
pip install torch rdkit matplotlib scikit-learn
```

The split is deliberate. Loading the data and ranking by name need numpy and
pandas only; PyTorch and RDKit are imported lazily, inside the functions that
need them, so the common case runs without a deep learning stack installed.

## Usage

```bash
python rank_drugs.py imatinib
python rank_drugs.py sildenafil --top 5 --figures --outdir figures
python rank_drugs.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --name "my compound"
```

| flag | meaning |
|---|---|
| `--top N` | how many neighbours to return (default 10) |
| `--smiles S` | rank a molecule that is not in the dataset, by structure |
| `--name L` | label for a `--smiles` query |
| `--figures` | also write three PNG figures |
| `--outdir D` | where figures go (default: current directory) |
| `--artifacts D` | artifacts folder (default: `artifacts`) |

### Names

Lookup is case-insensitive and understands 3,266 aliases covering 2,532 of the
3,911 drugs — synonyms, salt forms and some brand names. `Glucophage`, `STI571`
and `Acetylsalicylic acid` all resolve. Coverage is strong on chemical synonyms
and patchy on brand names: `Glucophage` works, `Viagra` does not.

A misspelling gets suggestions:

```
$ python rank_drugs.py metphormin
'metphormin' is not one of the 3911 drugs in this dataset.

Did you mean:
    metformin
    methoxamine

If the drug really is absent, you can still rank it by structure:
    python rank_drugs.py --smiles "<SMILES string>" --name "metphormin"
```

### Figures

With `--figures`, each lookup writes three PNGs: the ranked neighbours coloured
by whether they share the query's mechanism, the mechanism mix of the 50 nearest
drugs, and the structure grid shown above. All on white backgrounds, all
carrying the exploratory caveat inside the image.

---

## How the model was trained

The full pipeline is in `notebooks/` — data download, feature construction,
training, evaluation and every figure, as numbered cells with their expected
output.

1. **Data.** 6,798 drugs from the Drug Repurposing Hub, each with a name, SMILES
   structure, protein targets, clinical phase and mechanism of action.
2. **Working set.** Restricted to drugs whose mechanism class has at least 10
   members, so a top-10 ranking is measurable: 3,911 drugs in 159 classes.
3. **Features.** A 2,048-bit Morgan fingerprint (RDKit, radius 2) concatenated
   with a 388-column target-gene vector, for 2,436 features per drug.
4. **Model.** 2,436 → 512 → ReLU → dropout 0.2 → 128, L2-normalised output.
   About 1.3M parameters.
5. **Training.** Supervised contrastive loss, temperature 0.1, Adam at 1e-3,
   batch 256, 60 epochs. Same-mechanism drugs are pulled together, everything
   else pushed apart. Under a minute on CPU.
6. **Evaluation.** 20% of each mechanism class held out, scored by precision@k
   against the training drugs. Mechanism labels are used only as the training
   signal and the evaluation target; at query time the model sees features alone.

## Limitations

**It fails on small, chemically distinctive classes.** Query `metformin` and all
five neighbours are nitric oxide synthase inhibitors. Metformin's guanidine
group dominates its fingerprint, it has only two annotated targets, and its
class has just 10 members, so the model leans on chemistry and lands in the
wrong neighbourhood. Note that the similarity scores drop to 0.69 where
imatinib's are 0.96: the model is visibly less confident where it is wrong.

**A `--smiles` query is weaker, measurably.** An unknown compound has no Hub
target annotations, so its 388 target columns are zeros and the model sees
chemistry alone. Querying aspirin by name returns five cyclooxygenase inhibitors
at about 0.98. Querying the same molecule by its SMILES returns one of five, with
similarities falling to 0.59 — roughly back to the structural baseline.

**The ground truth is itself an annotation.** Mechanism of action is a curated
label, not a measurement. A drug with a vague or missing mechanism cannot be
scored, and multi-mechanism drugs are reduced to their first listed mechanism.

**The evaluation is within one dataset.** Nothing here has been tested against
an external resource or any clinical outcome.

## Data

Drug Repurposing Hub, Broad Institute, file version 3/24/2020.
https://repo-hub.broadinstitute.org/repurposing

> Corsello SM, Bittker JA, Liu Z, et al. The Drug Repurposing Hub: a
> next-generation drug library and information resource. *Nature Medicine*
> 2017;23(4):405-408. doi:10.1038/nm.4306

The Drug Repurposing Hub data is provided by the Broad Institute **for
non-commercial research use only**, and the files under `artifacts/` are derived
from it — the drug index carries Hub names, structures, targets and mechanism
labels, and the model was trained on those mechanism labels. Any use of this
repository inherits that restriction.

## Repository layout

```
rank_drugs.py        the command-line entry point
ranker/
  artifacts.py       load and validate the exported files
  names.py           name, alias and fuzzy-match resolution
  rank.py            similarity ranking and output formatting
  features.py        SMILES -> fingerprint -> embedding (needs rdkit + torch)
  plots.py           the three figures
artifacts/           trained weights, embeddings, drug index, aliases, config
notebooks/           the full training pipeline
docs/                figures used in this README
```

## Licence

Code: MIT. Data and derived artifacts: see the Drug Repurposing Hub restriction
above.

Selin Ozgur PhD, December 2026

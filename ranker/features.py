"""Build features for a molecule that is not in the table. Needs rdkit + torch."""
import numpy as np


def fingerprint(smiles, radius, n_bits):
    """Morgan fingerprint, or None if RDKit cannot parse the SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return np.asarray(generator.GetFingerprintAsNumPy(mol), dtype=np.float32)


def feature_vector(smiles, config):
    """Fingerprint + an all-zero target block, in the same column order as training."""
    fp = fingerprint(smiles, config["fp_radius"], config["fp_bits"])
    if fp is None:
        return None
    # An unknown compound has no Drug Repurposing Hub target annotations, so the
    # 388 gene columns are zeros. The model therefore sees chemistry only, and
    # the answer is measurably weaker than for a drug already in the table.
    targets = np.zeros(len(config["genes"]), dtype=np.float32)
    return np.concatenate([fp, targets])


def build_model(config):
    """Rebuild the Cell 13 architecture. Must match it exactly or the weights will not load."""
    import torch.nn as nn
    import torch.nn.functional as F

    class DrugEmbedder(nn.Module):
        def __init__(self, n_in, hidden, emb):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, emb))

        def forward(self, x):
            return F.normalize(self.net(x), dim=1)

    return DrugEmbedder(config["n_features"], config["hidden"], config["emb_dim"])


def embed_new(smiles, art, artifact_dir="artifacts"):
    """SMILES -> 128-d embedding in the same space as the stored drugs."""
    import os
    import torch

    x = feature_vector(smiles, art.config)
    if x is None:
        raise ValueError(
            f"RDKit could not parse that SMILES string: {smiles!r}\n"
            "Copy the canonical SMILES from the compound's PubChem page."
        )
    weights = os.path.join(artifact_dir, "drug_embedder.pt")
    if not os.path.exists(weights):
        raise FileNotFoundError(
            f"{weights} is needed for --smiles queries. Name lookups work without it."
        )
    model = build_model(art.config)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x).unsqueeze(0)).squeeze(0).numpy()

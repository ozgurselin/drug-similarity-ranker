"""Load the files exported from the training notebook."""
import json, os
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Artifacts:
    index: pd.DataFrame
    embeddings: np.ndarray
    config: dict
    aliases: dict


def load(artifact_dir="artifacts"):
    required = ["drug_index.csv", "drug_embeddings.npy", "feature_config.json"]
    missing = [f for f in required if not os.path.exists(os.path.join(artifact_dir, f))]
    if missing:
        raise FileNotFoundError(
            f"missing {', '.join(missing)} in '{artifact_dir}'. "
            "Run the export cell in the training notebook and unzip artifacts.zip here."
        )
    index = pd.read_csv(os.path.join(artifact_dir, "drug_index.csv"))
    embeddings = np.load(os.path.join(artifact_dir, "drug_embeddings.npy"))
    with open(os.path.join(artifact_dir, "feature_config.json")) as f:
        config = json.load(f)

    aliases = {}
    alias_path = os.path.join(artifact_dir, "drug_aliases.csv")
    if os.path.exists(alias_path):
        table = pd.read_csv(alias_path)
        aliases = dict(zip(table.alias, table.drug))

    if len(index) != embeddings.shape[0]:
        raise ValueError(
            f"drug_index.csv has {len(index)} rows but drug_embeddings.npy has "
            f"{embeddings.shape[0]}. They came from different runs."
        )
    if config["fp_bits"] + len(config["genes"]) != config["n_features"]:
        raise ValueError("feature_config.json is inconsistent: fp_bits + genes != n_features")
    return Artifacts(index, embeddings, config, aliases)

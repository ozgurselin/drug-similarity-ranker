"""Turn whatever the user typed into a row of the drug table."""
import difflib


class DrugNotFound(Exception):
    def __init__(self, query, suggestions, total):
        self.query, self.suggestions, self.total = query, suggestions, total
        super().__init__(self._message())

    def _message(self):
        lines = [f"'{self.query}' is not one of the {self.total} drugs in this dataset."]
        if self.suggestions:
            lines.append("")
            lines.append("Did you mean:")
            lines += [f"    {s}" for s in self.suggestions]
        lines.append("")
        lines.append("If the drug really is absent, you can still rank it by structure:")
        lines.append(f'    python rank_drugs.py --smiles "<SMILES string>" --name "{self.query}"')
        lines.append("Get a SMILES string from PubChem: https://pubchem.ncbi.nlm.nih.gov")
        return "\n".join(lines)


def resolve(query, art, n_suggestions=5):
    """Return (row_index, matched_name, how). Raise DrugNotFound with suggestions."""
    wanted = query.strip().lower()
    names = art.index.drug.astype(str)
    lowered = names.str.lower()

    hit = lowered == wanted
    if hit.any():
        i = int(hit.idxmax())
        return i, names[i], "exact"

    if wanted in art.aliases:
        real = art.aliases[wanted]
        hit = lowered == real.lower()
        if hit.any():
            i = int(hit.idxmax())
            return i, names[i], f"alias of '{real}'"

    pool = list(lowered) + list(art.aliases)
    close = difflib.get_close_matches(wanted, pool, n=n_suggestions, cutoff=0.72)
    if not close:
        close = [n for n in pool if wanted in n][:n_suggestions]
    suggestions, seen = [], set()
    for c in close:
        real = art.aliases.get(c, c)
        canonical = names[lowered == real.lower()]
        label = canonical.iloc[0] if len(canonical) else real
        if label.lower() not in seen:
            seen.add(label.lower())
            suggestions.append(label if c == label.lower() else f"{label}   (matched '{c}')")
    raise DrugNotFound(query, suggestions, len(art.index))

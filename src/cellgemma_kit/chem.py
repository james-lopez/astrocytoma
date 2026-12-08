"""Small-molecule helpers: get a verified SMILES and put it in CellGemma's format.

CellGemma's published examples use RDKit canonical SMILES (aromatic, lowercase form);
for example RDKit canonicalization of PubChem's Panobinostat structure gives exactly
the string in the model card. So the recommended route is:

    PubChem (verified structure)  ->  RDKit canonical SMILES  ->  prompt

Never type a SMILES from memory or let a chatbot generate one.
``pubchem_smiles`` sends the drug *name* to PubChem (NIH). Do not use it for
confidential internal compound names; canonicalize your own structures locally instead.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
import warnings

PUBCHEM_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/SMILES,IsomericSMILES,CanonicalSMILES/JSON"


def canonical_smiles(smiles: str) -> str:
    """RDKit canonical SMILES (``pip install rdkit``). Returns the input unchanged, with a
    warning, if RDKit is not installed."""
    try:
        from rdkit import Chem
    except ImportError:
        warnings.warn("RDKit not installed; SMILES left as given. pip install rdkit", stacklevel=2)
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    return Chem.MolToSmiles(mol)


def pubchem_smiles(name: str, canonicalize: bool = True, timeout: float = 20) -> dict[str, str | int]:
    """Look up a compound by name in PubChem. Returns ``{"name", "cid", "smiles", "pubchem_smiles"}``."""
    url = PUBCHEM_URL.format(urllib.parse.quote(name))
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        props = json.loads(resp.read().decode())["PropertyTable"]["Properties"][0]
    raw = props.get("SMILES") or props.get("IsomericSMILES") or props.get("CanonicalSMILES")
    if not raw:
        raise ValueError(f"PubChem returned no SMILES for {name!r}")
    return {
        "name": name,
        "cid": props.get("CID"),
        "pubchem_smiles": raw,
        "smiles": canonical_smiles(raw) if canonicalize else raw,
    }

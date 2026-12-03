"""Stain roles: what a channel shows, independent of the antibody or dye used.

Every measurement asks for a channel by its role, so a dataset can use any stain that does the same job (Myo7a or
parvalbumin instead of Calb2 for hair cell bodies, Hoechst instead of DAPI). Datasets keep their real stain names;
role_of() maps a name to its role. New stains are added in the dataset settings ("stain_roles") or in a pipeline
settings copy (STAIN_ROLES_EXTRA) without changing code.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

ROLES = {
    "actin": "F-actin of stereocilia, cuticular plates and cell borders",
    "hc_body": "fills hair cell bodies, usually brightest in inner hair cells",
    "ohc_marker": "marks outer hair cell bodies",
    "bundle_marker": "marks the stereocilia membrane",
    "nuclei": "DNA",
    "ribbon": "presynaptic ribbons",
    "psd": "postsynaptic glutamate receptor patches",
    "efferent": "efferent terminals",
    "neurite": "nerve fibers",
}

# stain name: (role, file-name pattern)
STAINS = {
    # the first eight in the order the plugin has always listed them
    "Ocm": ("ohc_marker", r"ocm|oncm|oncomodulin"),
    "Calb2": ("hc_body", r"calb2|calretinin"),
    "PMCA2": ("bundle_marker", r"pmca2|atp2b2"),
    "Phalloidin": ("actin", r"phall"),
    "Prestin": ("ohc_marker", r"prestin|slc26a5"),
    "CtBP2": ("ribbon", r"ctbp2|ctbp"),
    "Myo7a": ("hc_body", r"myo7a|myo7|myosin ?7|myo(?=[^a-z0-9]|$)"),
    "DAPI": ("nuclei", r"dapi|hoechst"),
    "Hoechst": ("nuclei", r"hoechst"),
    "Myo6": ("hc_body", r"myo6|myosin ?6"),
    "Parvalbumin": ("hc_body", r"parvalbumin|pvalb"),
    "RIBEYE": ("ribbon", r"ribeye"),
    "GluR2": ("psd", r"glur2|glua2|gria2"),
    "vAChT": ("efferent", r"vacht|slc18a3"),
    "ChAT": ("efferent", r"\bchat\b(?!cre)"),
    "NF200": ("neurite", r"nf200|nefh"),
    "Tuj1": ("neurite", r"tuj1|tubb3"),
}


def table(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """stain name -> role, with extra stains (name -> role) added or overriding."""
    t = {s: r for s, (r, _) in STAINS.items()}
    t.update(extra or {})
    return t


def role_of(stain, extra: Optional[Dict[str, str]] = None) -> str:
    """Role of a stain name (any case); a role name passes through; an unknown name is returned unchanged."""
    s = str(stain)
    if s in ROLES:
        return s
    low = {k.lower(): v for k, v in table(extra).items()}
    return low.get(s.lower(), s)


def roles(stains: Iterable, extra: Optional[Dict[str, str]] = None) -> List[str]:
    return [role_of(s, extra) for s in stains]


def stain_with_role(stains: Iterable, role: str, extra: Optional[Dict[str, str]] = None) -> Optional[str]:
    for s in stains:
        if role_of(s, extra) == role:
            return str(s)
    return None


def stains_in_name(name: str) -> List[str]:
    """Stains named in a file name, in table order."""
    low = name.lower()
    return [s for s, (_, pat) in STAINS.items() if re.search(pat, low)]

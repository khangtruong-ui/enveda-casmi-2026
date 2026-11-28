"""Cheminformatics, adduct mass physics, fingerprints, descriptors, and neutral-loss SMARTS."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Exact electron mass = 0.00054858 Da
# Mapping: adduct_str -> (n_mer, charge_z, delta_da_on_z_pmz)
# Formula: neutral_mass = (charge_z * precursor_mz - delta) / n_mer
# i.e. precursor_mz = (n_mer * neutral_mass + delta) / charge_z
ADDUCT_MASS_TABLE: Dict[str, Tuple[int, int, float]] = {
    "[M+H]+": (1, 1, 1.007276466812),
    "[M-H]-": (1, 1, -1.007276466812),
    "[M+Na]+": (1, 1, 22.989220702),
    "[M+K]+": (1, 1, 38.963157906),
    "[M+NH4]+": (1, 1, 18.033825553),
    "[M+Cl]-": (1, 1, 34.969401283),
    "[M+CH2O2-H]-": (1, 1, 44.99820285),      # Formate adduct (+HCOO-)
    "[M+FA-H]-": (1, 1, 44.99820285),
    "[M+C2H4O2-H]-": (1, 1, 59.01385291),     # Acetate adduct (+CH3COO-)
    "[M+HAc-H]-": (1, 1, 59.01385291),
    "[M-H2O+H]+": (1, 1, -17.00328823),
    "[M+H-H2O]+": (1, 1, -17.00328823),
    "[M-2H2O+H]+": (1, 1, -35.01385293),
    "[M-H2O-H]-": (1, 1, -19.01784116),
    "[M-H2O]+": (1, 1, -18.01111334),
    "[M]+": (1, 1, -0.00054858),
    "[M]-": (1, 1, 0.00054858),
    "[M+2H]2+": (1, 2, 2.014552933624),
    "[M-2H]2-": (1, 2, -2.014552933624),
    "[M-2H]-": (1, 1, -2.01510151),
    "[M-CH3]-": (1, 1, -15.02292652),
    "[2M+H]+": (2, 1, 1.007276466812),
    "[2M+Na]+": (2, 1, 22.989220702),
    "[2M+K]+": (2, 1, 38.963157906),
    "[2M+NH4]+": (2, 1, 18.033825553),
    "[2M-H]-": (2, 1, -1.007276466812),
    "[2M+Na-2H]-": (2, 1, 20.97466777),
    "[2M+CH2O2-H]-": (2, 1, 44.99820285),
    "[2M+FA-H]-": (2, 1, 44.99820285),
}

# Fixed vocabulary for adduct embeddings (index 0 = UNK)
KNOWN_ADDUCTS: List[str] = [
    "<UNK>",
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M+CH2O2-H]-",
    "[M+C2H4O2-H]-",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M]+",
    "[M+2H]2+",
    "[2M+H]+",
    "[2M+Na]+",
    "[2M-H]-",
    "[2M+Na-2H]-",
    "[2M+CH2O2-H]-",
    "[M-H2O]+",
    "[M-CH3]-",
    "[M-2H]-",
]
ADDUCT_TO_ID: Dict[str, int] = {a: i for i, a in enumerate(KNOWN_ADDUCTS)}

# Fingerprint constants: Morgan r=2 (2048) + Morgan r=3 (1024) + MACCS (167) = 3239 bits -> 405 packed bytes
FP_MORGAN2_BITS = 2048
FP_MORGAN3_BITS = 1024
FP_MACCS_BITS = 167
FP_TOTAL_BITS = FP_MORGAN2_BITS + FP_MORGAN3_BITS + FP_MACCS_BITS  # 3239
FP_PACKED_BYTES = (FP_TOTAL_BITS + 7) // 8  # 405

_MORGAN2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_MORGAN2_BITS)
_MORGAN3_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP_MORGAN3_BITS)

DESC_NAMES: List[str] = [
    "ExactMolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "NumAromaticRings",
    "NumAliphaticRings",
    "RingCount",
    "FractionCSP3",
    "HeavyAtomCount",
    "NumHeteroatoms",
    "MolMR",
    "BertzCT",
    "Count_C",
    "Count_H",
    "Count_N",
    "Count_O",
    "Count_P",
    "Count_S",
    "Count_F",
    "Count_Cl",
    "Count_Br",
    "Count_I",
]
N_DESC = len(DESC_NAMES)  # 24

# Diagnostic neutral losses: (name, neutral_loss_da, smarts_list)
DIAGNOSTIC_NEUTRAL_LOSSES: List[Tuple[str, float, Tuple[str, ...]]] = [
    ("H2O", 18.010565, ("[OX2H]",)),
    ("CO2", 43.989829, ("C(=O)[OX2H,OX2]", "cC(=O)O")),
    ("CO", 27.994915, ("[CX3]=[OX1]", "c[OX2H]", "c1ccoc1")),
    ("NH3", 17.026549, ("[NX3;H2]", "[NX3;H1]")),
    ("CH3", 15.023475, ("[OX2][CH3]", "[NX3][CH3]", "[SX2][CH3]")),
    ("CH3OH", 32.026215, ("[OX2][CH3]", "C(=O)O[CH3]")),
    ("C2H2O", 42.010565, ("CC(=O)[OX2,NX3]",)),
    ("Hexose", 162.052823, ("C1OC(CO)C(O)C(O)C1O", "OC1OCC(O)C(O)C1O")),
    ("Deoxyhexose", 146.057909, ("CC1OC(O)C(O)C(O)C1O",)),
    ("Pentose", 132.042259, ("C1OCC(O)C(O)C1O",)),
    ("Glucuronide", 176.032088, ("O=C(O)C1OC(O)C(O)C(O)C1O",)),
    ("SO3", 79.956815, ("OS(=O)(=O)[O,OX2H]", "NS(=O)(=O)[O,OX2H]")),
]
_COMPILED_NL_SMARTS = [
    (name, loss_da, [Chem.MolFromSmarts(s) for s in smarts])
    for name, loss_da, smarts in DIAGNOSTIC_NEUTRAL_LOSSES
]


def adduct_to_id(adduct: Optional[str]) -> int:
    if not adduct:
        return 0
    return ADDUCT_TO_ID.get(str(adduct), 0)


def precursor_to_neutral_mass(precursor_mz: float, adduct: Optional[str]) -> Optional[float]:
    if adduct is None:
        return None
    entry = ADDUCT_MASS_TABLE.get(str(adduct))
    if entry is None:
        return None
    n_mer, z, delta = entry
    return (float(z) * float(precursor_mz) - delta) / float(n_mer)


def infer_candidate_neutral_masses(
    precursor_mz: float, adduct: Optional[str], polarity: Optional[str] = None
) -> List[Tuple[str, float]]:
    """Return primary (adduct, neutral_mass) plus polarity fallbacks if adduct unknown."""
    m = precursor_to_neutral_mass(precursor_mz, adduct)
    if m is not None and m > 10.0:
        return [(str(adduct), m)]
    pol = (polarity or "").lower()
    if "neg" in pol or (adduct and str(adduct).endswith("-")):
        candidates = ["[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M+C2H4O2-H]-"]
    else:
        candidates = ["[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+K]+"]
    out = []
    for a in candidates:
        nm = precursor_to_neutral_mass(precursor_mz, a)
        if nm is not None and nm > 10.0:
            out.append((a, nm))
    return out


def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    if not smiles:
        return None
    return Chem.MolFromSmiles(str(smiles))


def smiles_to_ik14(smiles: str) -> Optional[str]:
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    try:
        ik = Chem.MolToInchiKey(mol)
        return ik[:14] if ik and len(ik) >= 14 else None
    except Exception:
        return None


def canonicalize_smiles(smiles: str) -> Optional[str]:
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def exact_neutral_mass(smiles: str) -> Optional[float]:
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    return float(Descriptors.ExactMolWt(mol))


def compute_multi_fp_bits(mol: Chem.Mol) -> np.ndarray:
    """Return uncompressed uint8 bit vector of length FP_TOTAL_BITS (3239)."""
    fp2 = _MORGAN2_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
    fp3 = _MORGAN3_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
    maccs_bv = MACCSkeys.GenMACCSKeys(mol)
    maccs = np.zeros(FP_MACCS_BITS, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(maccs_bv, maccs)
    return np.concatenate([fp2, fp3, maccs], axis=0)


def compute_multi_fp_packed(mol: Chem.Mol) -> np.ndarray:
    """Return packed uint8 array of length FP_PACKED_BYTES (405)."""
    bits = compute_multi_fp_bits(mol)
    return np.packbits(bits, bitorder="big")


def unpack_fp_batch(packed: np.ndarray) -> np.ndarray:
    """Unpack (N, 405) uint8 -> (N, 3239) uint8 {0,1}."""
    unpacked = np.unpackbits(packed, axis=1, bitorder="big")
    return unpacked[:, :FP_TOTAL_BITS]


def compute_descriptors(mol: Chem.Mol) -> np.ndarray:
    """Compute 24 RDKit physicochemical + elemental count descriptors (float32)."""
    atom_counts = {6: 0, 1: 0, 7: 0, 8: 0, 15: 0, 16: 0, 9: 0, 17: 0, 35: 0, 53: 0}
    total_h = 0
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z in atom_counts:
            atom_counts[z] += 1
        total_h += atom.GetTotalNumHs()
    atom_counts[1] += total_h

    try:
        mol_logp, mol_mr = rdMolDescriptors.CalcCrippenDescriptors(mol)
    except Exception:
        mol_logp, mol_mr = 0.0, 0.0
    try:
        bertz_val = float(Descriptors.BertzCT(mol))
    except Exception:
        bertz_val = 0.0

    vec = np.array(
        [
            float(rdMolDescriptors.CalcExactMolWt(mol)),
            float(mol_logp),
            float(rdMolDescriptors.CalcTPSA(mol)),
            float(rdMolDescriptors.CalcNumHBD(mol)),
            float(rdMolDescriptors.CalcNumHBA(mol)),
            float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
            float(rdMolDescriptors.CalcNumRings(mol)),
            float(rdMolDescriptors.CalcFractionCSP3(mol)),
            float(mol.GetNumHeavyAtoms()),
            float(rdMolDescriptors.CalcNumHeteroatoms(mol)),
            float(mol_mr),
            bertz_val,
            float(atom_counts[6]),
            float(atom_counts[1]),
            float(atom_counts[7]),
            float(atom_counts[8]),
            float(atom_counts[15]),
            float(atom_counts[16]),
            float(atom_counts[9]),
            float(atom_counts[17]),
            float(atom_counts[35]),
            float(atom_counts[53]),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def compute_nl_smarts_flags(mol: Chem.Mol) -> np.ndarray:
    """Compute 12 binary flags indicating presence of diagnostic neutral-loss functional groups."""
    flags = np.zeros(len(_COMPILED_NL_SMARTS), dtype=np.uint8)
    for i, (_, _, pat_list) in enumerate(_COMPILED_NL_SMARTS):
        for pat in pat_list:
            if pat is not None and mol.HasSubstructMatch(pat):
                flags[i] = 1
                break
    return flags


def featurize_smiles_worker(smiles: str) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray, str, float]:
    """Compute (valid, packed_fp[405], desc[24], nl_flags[12], ik14, exact_mass) for one SMILES."""
    mol = smiles_to_mol(smiles)
    if mol is None:
        return (
            False,
            np.zeros(FP_PACKED_BYTES, dtype=np.uint8),
            np.zeros(N_DESC, dtype=np.float32),
            np.zeros(len(_COMPILED_NL_SMARTS), dtype=np.uint8),
            "",
            0.0,
        )
    try:
        ik14 = Chem.MolToInchiKey(mol)[:14]
    except Exception:
        ik14 = ""
    fp = compute_multi_fp_packed(mol)
    desc = compute_descriptors(mol)
    nl = compute_nl_smarts_flags(mol)
    return True, fp, desc, nl, ik14, float(desc[0])


def _self_test() -> None:
    smi = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
    ok, fp, desc, nl, ik14, mw = featurize_smiles_worker(smi)
    assert ok and ik14 == "BSYNRYMUTXBXSQ"
    assert fp.shape == (FP_PACKED_BYTES,)
    assert desc.shape == (N_DESC,)
    assert nl.shape == (len(DIAGNOSTIC_NEUTRAL_LOSSES),)
    unpacked = unpack_fp_batch(fp[None, :])[0]
    assert unpacked.shape == (FP_TOTAL_BITS,)
    assert abs(mw - 180.042259) < 1e-4
    nm = precursor_to_neutral_mass(181.049535, "[M+H]+")
    assert nm is not None and abs(nm - mw) < 1e-4
    print("chemistry.py self-test PASSED: Aspirin MW=", round(mw, 6), "bits_on=", int(unpacked.sum()))


if __name__ == "__main__":
    _self_test()

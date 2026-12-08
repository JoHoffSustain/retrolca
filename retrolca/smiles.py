import functools
import logging

import olca_schema as o
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, Descriptors

log = logging.getLogger(__name__)


def of_flow(flow: o.Flow) -> str | None:
    if not flow or not flow.other_properties:
        return None
    smiles = flow.other_properties.get("SMILES")
    if not smiles:
        smiles = flow.other_properties.get("Absolute-SMILES")
    if not smiles:
        smiles = flow.other_properties.get("Connectivity-SMILES")
    if not isinstance(smiles, str):
        return None
    return canonicalize(smiles)


def canonicalize(smiles: str) -> str:
    if not smiles or smiles == "":
        return ""
    mol = Chem.MolFromSmiles(smiles)  # ty: ignore
    if not mol:
        return smiles
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)  # ty: ignore


def reaction_smiles(reactants: list[str], product: str) -> str:
    """Returns a stable reaction SMILES key for the given reaction.

    The key follows the reaction SMILES standard
    ``reactants>agents>products`` with an empty agents section. The reactants
    are canonicalized and sorted so that the key does not depend on the order
    in which a retrosynthesis tool returns them.
    """
    codes = [canonicalize(code) for code in reactants]
    codes = sorted(code for code in codes if code)
    return f"{'.'.join(codes)}>>{canonicalize(product)}"


def mol_weight(smiles: str) -> float | None:
    if not smiles or smiles == "":
        return None
    mol = Chem.MolFromSmiles(smiles)  # ty: ignore
    if not mol:
        return None
    return Descriptors.MolWt(mol)


def element_mass(counts: dict[str, int]) -> float | None:
    """The mass in g/mol of the given atoms, by element.

    None if one of the symbols is not an element.
    """
    if not counts:
        return None
    table = Chem.GetPeriodicTable()  # ty: ignore
    total = 0.0
    for symbol, n in counts.items():
        try:
            total += table.GetAtomicWeight(symbol) * n
        except Exception:
            return None
    return total if total > 0 else None


def formula_of(counts: dict[str, int]) -> str:
    """The formula of the given atoms, by element, in Hill order."""
    rest = sorted(s for s in counts if s not in ("C", "H"))
    order = [s for s in ("C", "H") if s in counts] + rest
    out = ""
    for symbol in order:
        n = counts[symbol]
        out += symbol if n == 1 else f"{symbol}{n}"
    return out


@functools.lru_cache(maxsize=512)
def _reaction_of_smarts(template: str):
    with rdBase.BlockLogs():  # ty: ignore
        try:
            rxn = AllChem.ReactionFromSmarts(template)  # ty: ignore
        except Exception:
            return None
        if not rxn or rxn.GetNumReactantTemplates() != 1:
            # a retro template has the product as its single reactant
            return None
        try:
            rxn.Initialize()
        except Exception:
            return None
        return rxn


def apply_template(template: str, product: str) -> list[list[str]]:
    """Applies a retrosynthesis template to a product.

    The template is a reaction SMARTS of the retro direction, i.e. the
    product is its single reactant, as returned by the retrosynthesis tool
    for a reaction. The result is the list of the reactant sets that the
    template yields for the given product, each as canonical SMILES codes.
    It is empty if the template does not apply or does not yield valid
    molecules.

    This allows to apply the same transformation again, to a reactant of a
    reaction, when the expansion policy of the tool does not propose it.
    """
    rxn = _reaction_of_smarts(template)
    if not rxn:
        return []
    mol = Chem.MolFromSmiles(product)  # ty: ignore
    if not mol:
        return []
    results: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    with rdBase.BlockLogs():  # ty: ignore
        try:
            outcomes = rxn.RunReactants((mol,))
        except Exception:
            return []
        for outcome in outcomes:
            codes: list[str] = []
            for p in outcome:
                try:
                    Chem.SanitizeMol(p)  # ty: ignore
                    code = Chem.MolToSmiles(p)  # ty: ignore
                except Exception:
                    codes = []
                    break
                if not code:
                    codes = []
                    break
                codes.append(code)
            if not codes:
                continue
            key = tuple(sorted(codes))
            if key in seen:
                continue
            seen.add(key)
            results.append(codes)
    return results


HALOGENS = ("F", "Cl", "Br", "I")

HYDROGEN = "[H][H]"
"""Molecular hydrogen, as a reactant that a tool does not return."""


def atom_counts(smiles: str) -> dict[str, int] | None:
    """Counts the atoms of a molecule, hydrogen included."""
    mol = Chem.MolFromSmiles(smiles)  # ty: ignore
    if not mol:
        return None
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
        h = atom.GetTotalNumHs()
        if h:
            counts["H"] = counts.get("H", 0) + h
    return counts


def _generic_query(mol):
    """The molecule as a query of its atoms, with any bond between them.

    A reagent binds with a bond that it does not have in its free form: the
    carbonyl of an aldehyde becomes a single bond when the aldehyde is added
    to a carbon, so its skeleton is only found when the bond orders are left
    open.
    """
    params = Chem.AdjustQueryParameters()  # ty: ignore
    params.makeBondsGeneric = True
    params.adjustDegree = False
    params.adjustRingCount = False
    return Chem.AdjustQueryProperties(mol, params)  # ty: ignore


def replace_substituent(
    substrate: str, reagent: str, leaving: str | None
) -> list[str]:
    """Removes a substituent of the substrate that comes from the reagent.

    The substituent is the group the reagent leaves behind: the ethoxy group
    of ethanol that took the place of a chlorine, or the hydroxymethyl group
    of formaldehyde that was added to a carbon. With a leaving group given,
    the group is replaced by it, as in a substitution of a halide; without
    one, the group is only removed and the atom it was bound to takes a
    hydrogen again, as in an addition. The result is the substrate as it was
    before that step, one entry for each group of the substrate that
    matches, and it is empty when the reagent is not bound in the substrate.

    The skeleton of the reagent is searched with its own bonds first and
    with any bond after that, so a group that is bound through a bond of
    another order is still found.
    """
    sub = Chem.MolFromSmiles(substrate)  # ty: ignore
    nuc = Chem.MolFromSmiles(reagent)  # ty: ignore
    if not sub or not nuc:
        return []
    if leaving is not None and leaving not in HALOGENS:
        return []
    atom = Chem.Atom(leaving) if leaving else None  # ty: ignore
    with rdBase.BlockLogs():  # ty: ignore
        for query in (nuc, _generic_query(nuc)):
            results = _without_group(sub, nuc, query, atom)
            if results:
                return results
    return []


def _without_group(sub, nuc, query, atom) -> list[str]:
    results: list[str] = []
    for match in sub.GetSubstructMatches(query):
        matched = set(match)
        bonds = [
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            for b in sub.GetBonds()
            if (b.GetBeginAtomIdx() in matched)
            != (b.GetEndAtomIdx() in matched)
        ]
        if len(bonds) != 1:
            continue  # the group is not a substituent of the substrate
        i, j = bonds[0]
        inside, outside = (i, j) if i in matched else (j, i)
        # the nucleophile binds with the atom that carries a hydrogen
        if nuc.GetAtomWithIdx(match.index(inside)).GetTotalNumHs() == 0:
            continue
        rw = Chem.RWMol(sub)  # ty: ignore
        rw.GetAtomWithIdx(outside).SetAtomMapNum(999)
        for idx in sorted(matched, reverse=True):
            rw.RemoveAtom(idx)
        anchors = [a for a in rw.GetAtoms() if a.GetAtomMapNum() == 999]
        if len(anchors) != 1:
            continue
        anchors[0].SetAtomMapNum(0)
        if atom is not None:
            rw.AddBond(
                anchors[0].GetIdx(),
                rw.AddAtom(atom),
                Chem.BondType.SINGLE,
            )
        else:
            # the atom takes a hydrogen in place of the group
            anchors[0].SetNoImplicit(False)
            anchors[0].SetNumExplicitHs(0)
        mol = rw.GetMol()
        try:
            Chem.SanitizeMol(mol)  # ty: ignore
            code = Chem.MolToSmiles(mol)  # ty: ignore
        except Exception:
            continue
        if code and code not in results:
            results.append(code)
    return results


def contains(host: str, guest: str) -> bool:
    """Is the whole guest molecule a part of the host molecule?

    A reactant that contains the whole product is a protected or otherwise
    derivatised form of it: the reaction removes a group instead of
    building the product.
    """
    h = Chem.MolFromSmiles(host)  # ty: ignore
    g = Chem.MolFromSmiles(guest)  # ty: ignore
    if not h or not g:
        return False
    if h.GetNumHeavyAtoms() <= g.GetNumHeavyAtoms():
        return False
    with rdBase.BlockLogs():  # ty: ignore
        matches = h.GetSubstructMatches(g)
    # the match of a molecule as a query compares the elements and the
    # bonds, not the charges, so a nitro group would match an amine
    for match in matches:
        if all(
            h.GetAtomWithIdx(i).GetFormalCharge()
            == g.GetAtomWithIdx(k).GetFormalCharge()
            for k, i in enumerate(match)
        ):
            return True
    return False


def heavy_atoms(code: str) -> int:
    mol = Chem.MolFromSmiles(code)  # ty: ignore
    return mol.GetNumHeavyAtoms() if mol else 0


def polar_hydrogens(code: str) -> int:
    """The hydrogen atoms that sit on a nitrogen, an oxygen or a sulfur.

    A molecule that carries more of them than another is the freer form of
    it: an acid next to its ester, an amine next to its amide.
    """
    mol = Chem.MolFromSmiles(code)  # ty: ignore
    if not mol:
        return 0
    return sum(
        a.GetTotalNumHs()
        for a in mol.GetAtoms()
        if a.GetSymbol() in ("N", "O", "S")
    )

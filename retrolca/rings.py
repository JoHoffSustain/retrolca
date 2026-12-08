"""Ring systems of molecules and their availability as building blocks.

Whether a ring-forming reaction is a realistic route depends on the ring
system: a ring that is available as a building block is functionalized in a
synthesis, while a ring that is not available has to be built. This module
extracts the bare ring systems of a molecule (the rings without their
substituents) and checks whether they are available in the database.
"""

import functools
import logging

from rdkit import Chem, rdBase

log = logging.getLogger(__name__)


def _canon(smiles: str) -> str | None:
    with rdBase.BlockLogs():  # ty: ignore
        mol = Chem.MolFromSmiles(smiles)  # ty: ignore
    return Chem.MolToSmiles(mol) if mol else None  # ty: ignore


def strip_stereo(smiles: str) -> str:
    """Returns the SMILES code without stereochemistry."""
    with rdBase.BlockLogs():  # ty: ignore
        mol = Chem.MolFromSmiles(smiles)  # ty: ignore
    if not mol:
        return smiles
    Chem.RemoveStereochemistry(mol)  # ty: ignore
    return Chem.MolToSmiles(mol)  # ty: ignore


@functools.lru_cache(maxsize=8192)
def ring_systems(smiles: str) -> tuple[str, ...]:
    """Returns the bare ring systems of a molecule as SMILES codes.

    Fused rings form one system; rings connected by a chain are separate
    systems. The substituents and the stereochemistry are removed, so that
    the result is the parent ring. Returns an empty tuple for molecules
    without rings.

    Note that the parent ring of a ring with an exocyclic double bond cannot
    always be written in its aromatic form, so that such a ring system may
    not match the SMILES code of the same ring in a database.
    """
    mol = Chem.MolFromSmiles(smiles)  # ty: ignore
    if not mol:
        return ()
    Chem.RemoveStereochemistry(mol)  # ty: ignore
    rings = mol.GetRingInfo().AtomRings()
    if not rings:
        return ()

    # merge rings that share atoms into fused systems
    systems: list[set[int]] = []
    for ring in rings:
        current = set(ring)
        rest: list[set[int]] = []
        for other in systems:
            if other & current:
                current |= other
            else:
                rest.append(other)
        rest.append(current)
        systems = rest

    codes: list[str] = []
    for atoms in systems:
        code = _system_of(mol, atoms)
        if code and code not in codes:
            codes.append(code)
    return tuple(codes)


@functools.lru_cache(maxsize=8192)
def ring_count(smiles: str) -> int:
    """Returns the number of rings of a molecule."""
    with rdBase.BlockLogs():  # ty: ignore
        mol = Chem.MolFromSmiles(smiles)  # ty: ignore
    return mol.GetRingInfo().NumRings() if mol else 0


def _system_of(mol, atoms: set[int]) -> str | None:
    """Returns the bare ring system of the given atoms as a SMILES code."""
    try:
        frag = Chem.MolFragmentToSmiles(  # ty: ignore
            mol, atomsToUse=sorted(atoms), canonical=True
        )
    except Exception:
        return None
    code = _canon(frag)
    if code:
        return code
    # aromatic atoms of a ring that carries an exocyclic double bond (e.g.
    # a pyridone) cannot always be read on their own; the Kekulized form
    # usually can. RDKit logs its own warnings for these cases, which are
    # expected here and therefore suppressed.
    with rdBase.BlockLogs():  # ty: ignore
        try:
            kek = Chem.Mol(mol)  # ty: ignore
            Chem.Kekulize(kek, clearAromaticFlags=True)  # ty: ignore
            frag = Chem.MolFragmentToSmiles(  # ty: ignore
                kek,
                atomsToUse=sorted(atoms),
                canonical=True,
                kekuleSmiles=True,
            )
        except Exception:
            return None
        return _canon(frag)


class RingAvailability:
    """Decides whether a ring system is available as a building block.

    A ring system is available when a process producing it exists in the
    database. Such a ring is bought and functionalized, so that the ring
    does not have to be built. A ring system that is not in the database
    cannot be linked either, so it has to be built.

    Args:
        lookup:
            A function that returns `True` when a ring system is available
            in the database. The process builder sets a lookup in its
            provider index. Without a lookup, no ring system is available.
        extra_rings:
            Optional SMILES codes that should be considered available
            although they are not in the database, e.g. building blocks
            that are bought but not modelled. These can be ring systems or
            whole molecules; of a molecule the ring systems are taken.
    """

    def __init__(self, lookup=None, extra_rings: list[str] | None = None):
        self.lookup = lookup
        self.rings: set[str] = set()
        for code in extra_rings or []:
            self.rings.add(strip_stereo(code))
            self.rings.update(ring_systems(code))
        self.__warned = False

    def is_available(self, ring_system: str) -> bool:
        if ring_system in self.rings:
            return True
        if self.lookup is None:
            if not self.__warned:
                self.__warned = True
                log.warning(
                    "No database lookup for ring systems configured; no ring "
                    "system is considered available"
                )
            return False
        try:
            return bool(self.lookup(ring_system))
        except Exception as err:  # a lookup must never break the run
            log.warning("Ring lookup failed for %s: %s", ring_system, err)
            return False

    def missing(self, smiles: str) -> list[str]:
        """Returns the ring systems of a molecule that are not available."""
        return [s for s in ring_systems(smiles) if not self.is_available(s)]

"""How much of a generated chain has a background behind it.

An input of a generated process is in one of three states. It is
*grounded* when a process of the background database provides it, so it
carries an upstream burden. It is *internal* when another generated
process provides it, which pushes the question one level down. It is
*open* when nothing provides it at all.

Only an open input is a gap, and it is a silent one: it contributes no
upstream burden, so the result is biased low by exactly what is missing
behind it, with no error and nothing in the result to mark it.

The module reports three things and never adds them up. A single
percentage would hide the failure it is meant to expose, because the
share of the inputs by count, by mass and by the atoms of the target are
three different numbers on the same chain and they come apart exactly
when it matters:

* `mass_coverage` is the share of the boundary mass that is grounded. It
  is what predicts how wrong the LCIA is, so it is the one to read first.
* `skeletal_coverage` is the share of the carbon atoms of the target
  whose origin reaches a grounded flow. It answers whether the route
  explains where the molecule comes from, which is a different question.
* `gaps` is the list itself, unaggregated. It is the only one of the
  three that says what to do about it.

Run this over a finished chain, after the cleanup and the relinking: the
whole input of the calculation is which provider every input ended up
with, and that is only settled once the variants that lost are gone.
"""

import logging
from dataclasses import dataclass, field

import olca_schema as o
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

from . import oipc

log = logging.getLogger(__name__)

MISSING_REAGENT = "missing reagent, "

# why an input is open
DEPTH = "depth"
MISSING_REAGENT_GAP = "missing_reagent"
UNRESOLVED = "unresolved"

REMEDIES = {
    DEPTH: "the chain was cut by max_levels; raise it and build again",
    MISSING_REAGENT_GAP: (
        "the builder's own placeholder; replace it by the real reagent, "
        "which is a modelling decision and does not close on its own"
    ),
    UNRESOLVED: (
        "no reaction was used and nothing in the background makes it; "
        "try another model, decorate the flow, or accept the cut-off"
    ),
}


@dataclass
class Gap:
    """One open input: an input of a generated process with no provider."""

    flow: str
    mass: float
    """kg per kg of the target."""
    reason: str
    process: str
    level: int

    def remedy(self) -> str:
        return REMEDIES.get(self.reason, "")


@dataclass
class Coverage:
    """What a chain grounds and what it leaves open."""

    target: str = ""
    mass_coverage: float = 1.0
    skeletal_coverage: float | None = None
    """None when it was not computed."""
    grounded_mass: float = 0.0
    open_mass: float = 0.0
    internal_mass: float = 0.0
    processes: int = 0
    gaps: list[Gap] = field(default_factory=list)
    unpriced_units: list[str] = field(default_factory=list)
    """Inputs that were skipped because they are not a mass."""

    def worst(self, n: int = 10) -> list[Gap]:
        """The gaps that carry the most mass."""
        return sorted(self.gaps, key=lambda g: -g.mass)[:n]

    def by_reason(self) -> dict[str, float]:
        """The open mass per reason."""
        out: dict[str, float] = {}
        for g in self.gaps:
            out[g.reason] = out.get(g.reason, 0.0) + g.mass
        return out

    def __str__(self) -> str:
        skeletal = (
            "not computed"
            if self.skeletal_coverage is None
            else f"{self.skeletal_coverage:.1%}"
        )
        return (
            f"{self.target}: mass coverage {self.mass_coverage:.1%}, "
            f"skeletal coverage {skeletal}, {len(self.gaps)} open input(s) "
            f"carrying {self.open_mass:.4g} kg per kg of target"
        )


def dq_completeness(mass_coverage: float) -> int:
    """The completeness indicator of the pedigree matrix, 1 to 5.

    The builder writes a flat `(5;5;5;5;5)`, the worst case in every
    indicator. The second one is completeness, and a measured coverage
    belongs there: it is the one place in the output that openLCA carries
    through to a result without a method of its own.

    The thresholds are a deliberate choice and not a standard; change
    them here rather than in a caller, so that a run can be read against
    one scale.
    """
    if mass_coverage >= 0.95:
        return 2
    if mass_coverage >= 0.85:
        return 3
    if mass_coverage >= 0.70:
        return 4
    return 5


def dq_entry(mass_coverage: float, entry: str = "(5;5;5;5;5)") -> str:
    """The data quality entry with the completeness indicator replaced."""
    parts = entry.strip("()").split(";")
    if len(parts) != 5:
        log.warning("Cannot read the data quality entry '%s'", entry)
        return entry
    parts[1] = str(dq_completeness(mass_coverage))
    return "(" + ";".join(parts) + ")"


def _is_missing_reagent(flow: o.Flow | o.Ref | None) -> bool:
    return bool(flow and (flow.name or "").startswith(MISSING_REAGENT))


def _mass_amount(exchange: o.Exchange, ctx: oipc.IpcContext) -> float | None:
    """The amount in kg, or None when the exchange is not a mass."""
    prop = exchange.flow_property
    if prop is not None and prop.id != ctx.mass.id:
        return None
    unit = exchange.unit
    if unit is not None and unit.name != ctx.kg.name:
        return None
    return exchange.amount or 0.0


class _Chain:
    """The generated processes of one chain, read once."""

    def __init__(self, ctx: oipc.IpcContext, category: str):
        self.ctx = ctx
        self.category = category
        self.by_id: dict[str, o.Process] = {}
        self.__smiles: dict[str, str | None] = {}
        for ref in ctx.client.get_descriptors(o.Process):
            if not oipc.under(ref.category, category):
                continue
            process = ctx.client.get(o.Process, ref.id)
            if process is not None and process.id:
                self.by_id[process.id] = process
        log.info(
            "Coverage: %d generated process(es) under '%s'",
            len(self.by_id),
            category,
        )

    def root(self) -> o.Process | None:
        """The process nothing else in the chain buys from."""
        used: set[str] = set()
        for process in self.by_id.values():
            for e in process.exchanges or []:
                if e.is_input and e.default_provider is not None:
                    used.add(e.default_provider.id or "")
        roots = [p for p in self.by_id.values() if p.id not in used]
        if not roots:
            log.warning("Coverage: every process is bought by another one")
            return None
        if len(roots) > 1:
            log.warning(
                "Coverage: %d processes are bought by nothing; '%s' is "
                "taken as the target. Give the category of one chain.",
                len(roots),
                roots[0].name,
            )
        return roots[0]

    def smiles_of(self, ref: o.Flow | o.Ref | None) -> str | None:
        """The SMILES code a flow carries, read once per flow."""
        if ref is None or not ref.id:
            return None
        if ref.id not in self.__smiles:
            flow = self.ctx.client.get(o.Flow, ref.id)
            code = None
            if flow is not None and flow.other_properties:
                value = flow.other_properties.get("SMILES")
                code = value if isinstance(value, str) else None
            self.__smiles[ref.id] = code
        return self.__smiles[ref.id]

    def reference(self, process: o.Process) -> o.Exchange | None:
        return next(
            (
                e
                for e in process.exchanges or []
                if e.is_quantitative_reference and not e.is_input
            ),
            None,
        )


def coverage_of(
    ctx: oipc.IpcContext,
    category: str,
    max_levels: int | None = None,
    skeletal: bool = False,
    timeout: int = 5,
) -> Coverage:
    """The coverage of the chain under a category.

    category:
        The category of one chain, e.g.
        `Retrosynthesis/aizynth/paracetamol`. It is also what counts as
        the foreground: a provider under it is a generated process.
    max_levels:
        What the build ran with. An open input on a process at that depth
        was cut off by the setting rather than by ignorance, and is
        reported as `depth`. Without it no gap is attributed to the depth.
    skeletal:
        Also count the carbon atoms of the target whose origin reaches a
        grounded flow. It is off by default: it reads the SMILES code of
        every flow of the chain and runs a maximum common substructure
        per input, which costs far more than the mass coverage and is an
        approximation, as `skeletal_coverage` describes.
    timeout:
        Seconds per common substructure, for `skeletal`.
    """
    chain = _Chain(ctx, category)
    result = Coverage(processes=len(chain.by_id))
    root = chain.root()
    if root is None:
        return result

    ref = chain.reference(root)
    result.target = (ref.flow.name if ref and ref.flow else root.name) or ""
    ref_amount = _mass_amount(ref, ctx) if ref else None
    if not ref_amount:
        log.warning(
            "Coverage: the reference of '%s' is not a mass, so the chain "
            "is read per reference flow and not per kg",
            root.name,
        )
        ref_amount = ref.amount if ref and ref.amount else 1.0

    _walk(ctx, chain, root, 1.0 / ref_amount, 0, set(), result, max_levels)

    if skeletal:
        result.skeletal_coverage = skeletal_coverage(
            ctx, chain, root, timeout
        )

    boundary = result.grounded_mass + result.open_mass
    result.mass_coverage = (
        result.grounded_mass / boundary if boundary > 0 else 1.0
    )
    return result


def _walk(
    ctx: oipc.IpcContext,
    chain: _Chain,
    process: o.Process,
    scale: float,
    level: int,
    path: set[str],
    result: Coverage,
    max_levels: int | None,
):
    """Adds the inputs of one process, and follows the generated ones."""
    pid = process.id or ""
    if pid in path:
        log.warning("Coverage: '%s' is in a cycle; it is not followed", process.name)
        return
    path = path | {pid}

    for e in process.exchanges or []:
        if not e.is_input or e.is_quantitative_reference:
            continue
        if e.is_avoided_product:
            continue
        flow = e.flow
        if flow is not None and flow.flow_type == o.FlowType.ELEMENTARY_FLOW:
            continue
        amount = _mass_amount(e, ctx)
        if amount is None:
            name = (flow.name if flow else "") or ""
            if name not in result.unpriced_units:
                result.unpriced_units.append(name)
            continue
        mass = scale * amount

        provider = e.default_provider
        inner = (
            chain.by_id.get(provider.id or "") if provider is not None else None
        )
        if inner is not None:
            # internal: its own inputs are the boundary, one level down
            result.internal_mass += mass
            inner_ref = chain.reference(inner)
            inner_amount = (
                _mass_amount(inner_ref, ctx) if inner_ref else None
            ) or 1.0
            _walk(
                ctx,
                chain,
                inner,
                mass / inner_amount,
                level + 1,
                path,
                result,
                max_levels,
            )
            continue

        if provider is not None:
            result.grounded_mass += mass
            continue

        result.open_mass += mass
        result.gaps.append(
            Gap(
                flow=(flow.name if flow else "") or "",
                mass=mass,
                reason=_reason(flow, level, max_levels),
                process=process.name or "",
                level=level,
            )
        )


def _reason(flow: o.Flow | o.Ref | None, level: int, max_levels: int | None) -> str:
    """Why an input is open, as far as it can be told afterwards.

    Only two reasons can be read off the result. A missing reagent names
    itself, and a gap on a process at the depth the build ran to was cut
    off by that setting. Everything else arrives here as one reason: the
    builder does not record whether its tool returned no reaction, every
    reaction was a protecting-group step, or nothing in the background
    makes the chemical, and its own report says as much when it counts
    the unlinked inputs. Separating them would mean recording it while
    the chain is built.
    """
    if _is_missing_reagent(flow):
        return MISSING_REAGENT_GAP
    if max_levels is not None and level >= max_levels:
        return DEPTH
    return UNRESOLVED


def skeletal_coverage(
    ctx: oipc.IpcContext,
    chain: "_Chain",
    process: o.Process,
    timeout: int = 5,
    memo: dict[str, float] | None = None,
    path: frozenset[str] = frozenset(),
) -> float | None:
    """The share of the carbon atoms of a product that has a traced origin.

    A carbon of the product is attributed to the input that supplies it,
    found with the maximum common substructure of the input and the
    product. The atom counts as grounded when that input is grounded, as
    open when the input is open, and when the input is made by another
    generated process it counts in the proportion in which that process
    grounds its own skeleton.

    That last step is a weighting and not an atom-by-atom chain: the
    origin of a single atom is not followed through the route. The
    maximum common substructure is also not an atom mapping, so an atom
    can be attributed to the wrong input where two inputs share a motif.
    It is accurate enough for a percentage and no more; read the gap list
    for anything that has to be right.

    Returns None when the product carries no SMILES code or no carbon.
    """
    RDLogger.DisableLog("rdApp.*")
    if memo is None:
        memo = {}
    pid = process.id or ""
    if pid in memo:
        return memo[pid]
    if pid in path:
        return None
    path = path | {pid}

    ref = chain.reference(process)
    product = _mol(chain.smiles_of(ref.flow) if ref else None)
    if product is None:
        return None
    carbons = [a.GetIdx() for a in product.GetAtoms() if a.GetSymbol() == "C"]
    if not carbons:
        return None

    # the inputs, largest common substructure first, so a big precursor
    # takes its atoms before a small reagent that shares a motif
    supplies: list[tuple[int, set[int], o.Exchange]] = []
    for e in process.exchanges or []:
        if not e.is_input or e.is_quantitative_reference or e.is_avoided_product:
            continue
        if e.flow is not None and e.flow.flow_type == o.FlowType.ELEMENTARY_FLOW:
            continue
        reactant = _mol(chain.smiles_of(e.flow))
        if reactant is None:
            continue
        matched = _common_atoms(reactant, product, timeout)
        if matched:
            supplies.append((len(matched), matched, e))
    supplies.sort(key=lambda s: -s[0])

    taken: dict[int, o.Exchange] = {}
    for _, matched, e in supplies:
        for idx in matched:
            if idx in carbons and idx not in taken:
                taken[idx] = e

    grounded = 0.0
    for idx in carbons:
        e = taken.get(idx)
        if e is None:
            # no input accounts for this atom: it came from a reagent the
            # retrosynthesis tool did not return
            continue
        provider = e.default_provider
        inner = chain.by_id.get(provider.id or "") if provider else None
        if inner is not None:
            share = skeletal_coverage(ctx, chain, inner, timeout, memo, path)
            grounded += share if share is not None else 0.0
        elif provider is not None:
            grounded += 1.0
    value = grounded / len(carbons)
    memo[pid] = value
    return value


def _mol(code: str | None):
    if not code:
        return None
    return Chem.MolFromSmiles(code)


def _common_atoms(reactant, product, timeout: int) -> set[int]:
    """The atoms of the product that the reactant supplies."""
    try:
        mcs = rdFMCS.FindMCS(
            [reactant, product],
            timeout=timeout,
            ringMatchesRingOnly=True,
            completeRingsOnly=False,
        )
    except Exception as err:  # noqa: BLE001
        log.warning("Coverage: the common substructure failed: %s", err)
        return set()
    if not mcs or not mcs.smartsString:
        return set()
    if mcs.canceled:
        log.info(
            "Coverage: the common substructure timed out after %d s; the "
            "skeletal coverage of this step is a lower bound",
            timeout,
        )
    patt = Chem.MolFromSmarts(mcs.smartsString)
    if patt is None:
        return set()
    match = product.GetSubstructMatch(patt)
    return set(match) if match else set()


def chain_categories(ctx: oipc.IpcContext, root: str) -> list[str]:
    """The categories of the chains one level below a root category.

    A queue writes every target into a folder of its own, so the chains
    of a job are the categories directly under it.
    """
    depth = len([p for p in root.split("/") if p]) + 1
    found: set[str] = set()
    for ref in ctx.client.get_descriptors(o.Process):
        if not oipc.under(ref.category, root):
            continue
        parts = [p for p in (ref.category or "").split("/") if p]
        if len(parts) >= depth:
            found.add("/".join(parts[:depth]))
    return sorted(found)


def apply_dq_entry(
    ctx: oipc.IpcContext,
    category: str,
    result: Coverage,
    dry_run: bool = False,
) -> int:
    """Writes the measured completeness into the processes of a chain.

    The builder writes a flat `(5;5;5;5;5)`, the worst case in every
    indicator of the pedigree matrix. The second one is completeness, and
    this replaces it by what the chain actually grounds, so the number
    reaches a result without a method of its own. The other four are left
    as they are: they were not measured.
    """
    written = 0
    for ref in ctx.client.get_descriptors(o.Process):
        if not oipc.under(ref.category, category):
            continue
        process = ctx.client.get(o.Process, ref.id)
        if process is None or not process.dq_entry:
            continue
        entry = dq_entry(result.mass_coverage, process.dq_entry)
        if entry == process.dq_entry:
            continue
        process.dq_entry = entry
        if not dry_run:
            ctx.client.put(process)
        written += 1
    return written

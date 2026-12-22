"""Fills in the names that a build without a naming service left open.

A build with `naming=None` names every chemical by its SMILES code. It
needs no network and is the fast way to generate many variants of a route,
of which most are deleted again in the cleanup: the builder asks for the
name of every reactant and product of every process it writes, so the
lookups of a large run take longer than the retrosynthesis itself.

`name_smiles_named_flows` fills the names in afterwards, over the routes
that are kept. A flow whose name is still its own SMILES code is looked
up, and the name it gets is carried into the processes and the reaction
sources that quote it: the builder writes the name of the flow into the
name of the process when it creates it, so renaming the flows alone would
leave the SMILES codes in the process tree, which is where they are read.
"""

import logging
from dataclasses import dataclass, field

import olca_schema as o
from rdkit import Chem, RDLogger

from . import oipc
from .naming import NamingInfo, NamingService

log = logging.getLogger(__name__)

_PRODUCTION_OF = "production of "
_SCHEME_FOR = "Reaction scheme for "


@dataclass
class RenameReport:
    """What a run of `name_smiles_named_flows` changed."""

    flows: int = 0
    processes: int = 0
    sources: int = 0
    unresolved: list[str] = field(default_factory=list)
    """The SMILES codes the naming service did not resolve."""

    def __str__(self) -> str:
        return (
            f"{self.flows} flow(s), {self.processes} process(es) and "
            f"{self.sources} source(s) renamed; "
            f"{len(self.unresolved)} chemical(s) unresolved"
        )


def apply_identifiers(flow: o.Flow, info: NamingInfo | None):
    """Writes the identifiers of a naming info onto a product flow.

    The name is not touched: a flow can carry a name of its own, given to
    the build, that a lookup must not overwrite. This is the one place
    that knows how a `NamingInfo` maps onto the fields of a flow, so that
    a flow named while it is built and a flow named afterwards carry the
    same ones.
    """
    if not info:
        return
    if info.formula:
        flow.formula = info.formula
    if info.inchi or info.inchi_key:
        props = flow.other_properties
        if props is None:
            props = {}
            flow.other_properties = props
        if info.inchi:
            props["InChI-String"] = info.inchi
        if info.inchi_key:
            props["InChI-Key"] = info.inchi_key


def name_smiles_named_flows(
    ctx: oipc.IpcContext,
    naming: NamingService,
    category: str | None = None,
    dry_run: bool = False,
) -> RenameReport:
    """Names the flows that still carry their SMILES code as their name.

    Only a flow whose name is exactly the SMILES code of its own `SMILES`
    property is touched, so a chemical that was named while it was built,
    and a target that was built under a name of its own, are left alone.

    category:
        The category under which to look, e.g. `Retrosynthesis`. Without
        it every flow of the database is read, which is slow on a database
        with a background in it.
    dry_run:
        Logs what would be written without writing it.
    """
    report = RenameReport()
    flow_names = _rename_flows(ctx, naming, category, dry_run, report)
    if not flow_names:
        log.info("No flow carries a SMILES code as its name")
        return report
    process_names = _rename_processes(
        ctx, flow_names, category, dry_run, report
    )
    if process_names:
        _rename_sources(ctx, process_names, category, dry_run, report)
    return report


def _rename_flows(
    ctx: oipc.IpcContext,
    naming: NamingService,
    category: str | None,
    dry_run: bool,
    report: RenameReport,
) -> dict[str, str]:
    """The flows that were renamed, by their old name."""
    renamed: dict[str, str] = {}
    RDLogger.DisableLog("rdApp.*")
    for ref in ctx.client.get_descriptors(o.Flow):
        if ref.flow_type == o.FlowType.ELEMENTARY_FLOW:
            continue
        if not _in_category(ref.category, category):
            continue
        # the name of an unnamed flow is its SMILES code, so a name that
        # is no SMILES code cannot be one and the flow is not read at all
        if not ref.name or Chem.MolFromSmiles(ref.name) is None:
            continue

        flow = ctx.client.get(o.Flow, ref.id)
        if not flow or not flow.other_properties:
            continue
        code = flow.other_properties.get("SMILES")
        if not isinstance(code, str) or flow.name != code:
            continue

        info = naming.get_info(code)
        if not info or not info.name or info.name == code:
            report.unresolved.append(code)
            continue

        flow.name = info.name
        apply_identifiers(flow, info)
        log.info("Name %s: %s", code, flow.name)
        if not dry_run:
            ctx.client.put(flow)
        renamed[code] = flow.name
        report.flows += 1
    return renamed


def _rename_processes(
    ctx: oipc.IpcContext,
    flow_names: dict[str, str],
    category: str | None,
    dry_run: bool,
    report: RenameReport,
) -> dict[str, str]:
    """The processes that were renamed, by their old name."""
    renamed: dict[str, str] = {}
    for ref in ctx.client.get_descriptors(o.Process):
        if not _in_category(ref.category, category):
            continue
        new_name = _renamed_process(ref.name, flow_names)
        if not new_name:
            continue
        process = ctx.client.get(o.Process, ref.id)
        if not process:
            continue
        renamed[process.name or ""] = new_name
        process.name = new_name
        if not dry_run:
            ctx.client.put(process)
        report.processes += 1
    return renamed


def _renamed_process(
    name: str | None, flow_names: dict[str, str]
) -> str | None:
    """The new name of a process, or None when it keeps its own.

    The builder writes `production of <flow> | variant <n> | c = <score>`,
    so the name of the flow is the first part. A SMILES code never holds a
    vertical bar, so the parts cannot be confused.
    """
    if not name or not name.startswith(_PRODUCTION_OF):
        return None
    parts = name.split(" | ")
    code = parts[0][len(_PRODUCTION_OF) :]
    flow_name = flow_names.get(code)
    if not flow_name:
        return None
    parts[0] = _PRODUCTION_OF + flow_name
    return " | ".join(parts)


def _rename_sources(
    ctx: oipc.IpcContext,
    process_names: dict[str, str],
    category: str | None,
    dry_run: bool,
    report: RenameReport,
):
    """Renames the reaction sources of the processes that were renamed."""
    for ref in ctx.client.get_descriptors(o.Source):
        if not _in_category(ref.category, category):
            continue
        if not ref.name or not ref.name.startswith(_SCHEME_FOR):
            continue
        old = ref.name[len(_SCHEME_FOR) :]
        new = process_names.get(old)
        if not new:
            continue
        source = ctx.client.get(o.Source, ref.id)
        if not source:
            continue
        source.name = _SCHEME_FOR + new
        # the name of the process is quoted in the description as well
        if source.description:
            source.description = source.description.replace(old, new)
        if not dry_run:
            ctx.client.put(source)
        report.sources += 1


def _in_category(path: str | None, category: str | None) -> bool:
    if not category:
        return True
    if not path:
        return False
    return path == category or path.startswith(category + "/")

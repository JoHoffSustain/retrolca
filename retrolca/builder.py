import base64
import collections
import dataclasses
import io
import logging
from typing import Any

import olca_ipc as ipc
import olca_schema as o
from rdkit import Chem
from rdkit.Chem import Draw

from . import losses, oipc, smiles, tool
from .naming import CIR, NamingService
from .res import Res, nil, unwrap

log = logging.getLogger(__name__)

REPORT_DETAILS = 25
"""The processes a build can create and still be reported in detail.

The report at the end of a build lists the processes that do not close by
mass and the elementary flows that were created. Above this many processes
in one build, it keeps the numbers and leaves the lines out: a build of
five levels with five variants generates processes by the hundred, and the
numbers are the part that is read.
"""


def _atoms(counts: dict[str, int]) -> str:
    """Formats atom counts as e.g. 'Na 1, H 2'."""
    return ", ".join(f"{s} {n}" for s, n in sorted(counts.items())) or "-"


def _find_provider(
    process_uid: str, providers: list[o.TechFlow]
) -> o.TechFlow | None:
    for p in providers:
        if p.provider and p.provider.id == process_uid:
            return p
    log.warning("Could not find process: %s", process_uid)
    return None


def _is_waste(ctx: oipc.IpcContext, p: o.TechFlow | None) -> bool:
    if not p or not p.provider or not p.flow:
        return False
    flow_type = p.flow.flow_type
    if flow_type is None and p.flow.id:
        # references do not always carry the flow type
        flow = ctx.client.get(o.Flow, p.flow.id)
        flow_type = flow.flow_type if flow else None
        p.flow.flow_type = flow_type
    return flow_type == o.FlowType.WASTE_FLOW


def _provider_name(p: o.TechFlow) -> str:
    return p.provider.name if p.provider and p.provider.name else "?"


def _linked(p: o.TechFlow | None, instead: str | None = None) -> str:
    """The name of a linked process, for the report of a build."""
    if p:
        return _provider_name(p)
    return instead if instead else "absent"


@dataclasses.dataclass
class _Counters:
    """What a build did, for the report at the end of it."""

    processes: int = 0
    """The processes that were created and stored."""

    flows: int = 0
    """The product flows that were created from a SMILES code."""

    unlinked: int = 0
    """The inputs that were linked without a provider."""

    reagents: int = 0
    """The processes that got an input for a missing reagent."""

    formulas: set[str] = dataclasses.field(default_factory=set)
    """The formulas of those missing reagents."""

    unbalanced: list[tuple[str, float, str]] = dataclasses.field(
        default_factory=list
    )
    """The processes that do not close by mass: name, gap in kg, reason."""


class ProcessBuilder:
    def __init__(
        self,
        ctx: oipc.IpcContext,
        tool: tool.RetroTool,
        max_levels=3,
        max_variants=1,
        missing_reagent_flow: bool = True,
        gen_process: str | None = None,
        bal_process: str | None = None,
        naming: NamingService = CIR(),
        yield_: float | None = 0.95,
        yield_per_process: bool = False,
        emission_share: float = 0.05,
        waste_process: str | None = None,
        dq_entry: str | None = "(5;5;5;5;5)",
        dq_system: str | None = None,
    ):
        """Constructs a new process builder.

        Args:
            ctx:
                The IPC context for data exchange with openLCA.
            tool:
                The retrosynthesis tool.
            max_levels:
                The maximum number of levels, or supply-chain depth, to
                generate. At each level, the builder tries to link providers.
                If no provider can be linked earlier, generation continues up
                to this depth. Default is 3.
            max_variants:
                The maximum number of process variants that can be created at
                each level. Default is 1.
            missing_reagent_flow:
                If true (default), a reaction the reactants of which are
                incomplete gets an input flow for the reagent that is
                missing. A retrosynthesis tool returns the precursors of a
                reaction and often not its reagents, e.g. the chlorinating
                agent of a chlorination, so the product carries atoms that
                no reactant brings. The flow stands for that reagent and
                carries the mass of the missing atoms, which is the mass
                the reagent brings into the product and therefore the
                smallest mass it can have. It is named after the elements
                it covers, e.g. `missing reagent, ClH`, is linked without a
                provider, and has to be replaced by the real reagent, which
                usually brings more mass and its own by-products: a missing
                chlorine can come from chlorine itself, from hydrogen
                chloride, from thionyl chloride and from several more, and
                that choice is a modelling decision and not arithmetic.
                Hydrogen is the exception that is completed with the real
                molecule, as it can only be H2. The flow is not part of the
                yield losses, so no excess and no emission is calculated
                from it.
            gen_process:
                An optional ID of a generic chemical production process that
                should be linked to the generated processes. This process needs
                to have a single product output measured in mass. It is linked
                as an input to the generated processes. Each generated process
                has an output of 1 kg of the respective product. Thus, the
                generic production process is also linked with 1 kg input.
            bal_process:
                An optional ID of a "balancing" process. This process needs to
                have a reference flow, a waste input or product output, given in
                mass. For a generated process of a reaction, if the mass of the
                reactants is smaller than the mass of the output, the balancing
                process is linked with that mass difference. Typically a waste
                treatment process is used in this case and the mass difference
                is then added as waste output linked to that waste treatment
                process. If a production process is used, the difference is
                linked as avoided product output to the balancing process.
            naming:
                The naming service that should be used to translate SMILES codes
                into names of chemicals. By default CIR is used if not specified
                otherwise.
            yield_:
                The reaction yield, default 0.95. The reactant inputs are the
                stoichiometric amounts divided by the yield. The value is
                stored as global parameter `retro_yield` in openLCA and the
                exchange amounts are formulas of it; if that parameter already
                exists, its value is used. `None` switches the yield losses
                off (100% yield, as in earlier versions).
            yield_per_process:
                If false (default), the yield is the global parameter
                `retro_yield`, so one value applies to all generated
                processes. If true, each generated process gets its own local
                parameter `retro_yield` with the value of `yield_`, so the
                yield can be changed per process in openLCA.
            emission_share:
                The share of the yield excess (the unreacted reactants) that
                is emitted directly, default 0.05; the rest goes to the waste
                process. Stored as global parameter `retro_em_share`. The
                emissions are mapped to elementary flows (emission to air and
                water, unspecified) by CAS number, or by name and formula. If
                an emission to air exists, the emission is split 50/50 between
                air and water, otherwise it goes to water. If no flow is found,
                a new elementary flow (emission to water) without
                characterisation factors is created.
            waste_process:
                An optional ID of a waste treatment process for the waste part
                of the yield excess. If not given, the balancing process is
                used when it is a waste treatment process.
            dq_entry:
                The data quality entry of the direct emissions, by default
                `(5;5;5;5;5)`, the lowest score of every indicator of a
                five-indicator system: the emissions are calculated from a
                predicted reaction and a yield that was assumed, so they
                are an estimate and are marked as one. A semicolon, a
                colon or a comma separates the scores, and the brackets
                are optional. `None` leaves the data quality of the
                emissions empty.
            dq_system:
                The ID or the name of the data quality system of that
                entry. An entry means nothing without the system that
                defines its indicators, so the process links the system as
                its exchange data quality system. Without this argument
                the pedigree matrix of the openLCA reference data is used,
                `ecoinvent Data Quality System` with the ID
                `e7ac7cf6-5457-453e-99f9-d889826fffe8`; a database that
                has it under another name is served by the search that
                follows, which takes the first system with an indicator
                for every score and a score of that value. A warning is
                written when the database has none.
        """
        self.ctx = ctx
        log.info("Build provider and flow index")
        all_flows = ctx.client.get_all(o.Flow)
        self.__count = _Counters()
        self.providers = oipc.ProviderIndex.of(ctx, all_flows)
        self.flows = oipc.FlowIndex.of(ctx, all_flows)
        self.tool = tool
        self.max_variants = max_variants
        self.max_levels = max_levels

        self.missing_reagent_flow = missing_reagent_flow
        self.__reagent_flows: dict[str, o.Flow] = {}

        self.gen_provider: o.TechFlow | None = None
        self.bal_provider: o.TechFlow | None = None
        waste_provider: o.TechFlow | None = None
        if gen_process or bal_process or waste_process:
            providers = ctx.client.get_providers()
            if gen_process:
                self.gen_provider = _find_provider(gen_process, providers)
            if bal_process:
                self.bal_provider = _find_provider(bal_process, providers)
            if waste_process:
                waste_provider = _find_provider(waste_process, providers)
        if waste_provider and not _is_waste(ctx, waste_provider):
            log.error("The waste process must treat a waste flow; ignored")
            waste_provider = None
        if not self.bal_provider:
            log.warning(
                "No balancing process given: the reactants of a reaction "
                "weigh less or more than its product, so no generated "
                "process will close by mass. Pass bal_process to take the "
                "difference up, as a waste output when it is a waste "
                "treatment process, as an avoided product otherwise."
            )
        if not waste_process and _is_waste(ctx, self.bal_provider):
            waste_provider = self.bal_provider
            self.__waste_is_bal = True
        else:
            self.__waste_is_bal = False
        self.waste_provider = waste_provider
        self.naming = naming

        self.yield_model: losses.YieldModel | None = None
        if yield_ is not None:
            self.yield_model = losses.YieldModel(
                ctx,
                yield_,
                emission_share,
                waste_provider,
                naming,
                all_flows,
                yield_per_process=yield_per_process,
                dq_entry=dq_entry,
                dq_system=dq_system,
            )

    def expand_process(self, process_id: str, category: str | None):
        process = self.ctx.client.get(o.Process, process_id)
        if not process:
            log.error("could not find process: %s", process_id)
            return
        if not process.exchanges:
            return
        expanded = 0
        log.info("expand process: %s", process.name)
        for e in process.exchanges:
            if (
                not e.is_input
                or e.default_provider
                or e.is_avoided_product
                or not e.flow
            ):
                continue
            flow = self.ctx.client.get(o.Flow, e.flow.id)
            if not flow or flow.flow_type != o.FlowType.PRODUCT_FLOW:
                continue
            smiles_code = smiles.of_flow(flow)
            if not smiles_code:
                continue

            log.info("expand input of: %s", flow.name)
            tech_flow = self.providers.get(smiles_code)
            if not tech_flow:
                self.build(smiles_code, flow.name, category, 0)
                tech_flow = self.providers.get(smiles_code)
            if not tech_flow or not tech_flow.provider:
                continue
            e.default_provider = tech_flow.provider
            expanded += 1

        if expanded == 0:
            log.info("could not expand any inputs in: %s", process.name)
            return

        log.info(
            "update process %s with %d new providers", process.name, expanded
        )
        self.ctx.client.put(process)

    def build(
        self,
        smiles_code: str,
        name: str | None = None,
        category: str | None = None,
        level=0,
        expanded_reactions: frozenset[str] = frozenset(),
    ) -> list[o.Process]:
        """Build process variants for a product SMILES code.

        Args:
            smiles_code:
                The product SMILES code for which retrosynthesis processes
                should be generated.
            name:
                An optional display name for the product flow. If omitted, the
                naming service is used and falls back to the SMILES code.
            category:
                An optional root category path under which generated processes,
                flows, and sources are stored in openLCA. For generated
                processes, subcategories for the respective levels are created
                under that path.
            level:
                The current recursion level. This is managed internally during
                recursive expansion and usually stays at the default value.
            expanded_reactions:
                The reaction SMILES keys that have already been expanded on
                the current path to this product. Reactions that are already
                in this set are not expanded again, which avoids cycles in
                the generated process graph. This is managed internally
                during recursive expansion and usually stays at the default
                value.
                recursive expansion and usually stays at the default value.
        """
        smiles_code = smiles.canonicalize(smiles_code)
        log.info(
            "Create processes for SMILES=%s at level=%d", smiles_code, level
        )
        ref_flow = self.__resolve_product(smiles_code, name, category)
        if not ref_flow:
            return []
        mm_prod = self.ctx.molar_mass_of(ref_flow)
        if not mm_prod:
            return []
        reactions = self.__get_reactions(
            smiles_code, expanded_reactions
        )
        if len(reactions) == 0:
            return []

        variant = 0
        processes = []
        for reaction in reactions:
            variant += 1
            reaction_key = smiles.reaction_smiles(reaction.smiles, smiles_code)
            next_expanded = expanded_reactions | {reaction_key}
            process = self.__init_process(
                ref_flow, reaction, variant, smiles_code, category, level
            )

            input_mass = 0.0
            reactants: list[losses.Reactant] = []
            counts = collections.Counter(
                smiles.canonicalize(si) for si in reaction.smiles
            )
            for smiles_i, factor in counts.items():
                provider = self.__resolve_provider(
                    smiles_i, category, level + 1, next_expanded
                )
                if not provider:
                    log.warning(
                        "Could not resolve an input flow for SMILES=%s",
                        smiles_i,
                    )
                    continue
                flow = unwrap(provider.flow)
                mm_react = self.ctx.molar_mass_of(flow)
                if not mm_react:
                    log.warning(
                        "No molar mass for input flow '%s'; skipping input",
                        flow.name,
                    )
                    continue

                # with n: chemical amount, m: mass, and mm: molar mass
                # as we have a reaction of 1 mol reactant (input) and
                # 1 mol product (output) with mm = m / n
                # n_inp = n_out = 1 mol
                # n_out = m_out / mm_out
                # m_inp = n_inp * mm_inp
                # m_inp = n_out * mm_inp
                # m_inp = (m_out / mm_out) * mm_inp
                # m_inp = m_out * mm_inp / mm_out  | m_out = 1 (kg)
                # m_inp = mm_inp / mm_out
                amount = factor * mm_react / mm_prod
                input_mass += amount
                inp = o.new_input(process, flow, amount, self.ctx.kg)
                inp.flow_property = self.ctx.mass.to_ref()
                inp.default_provider = provider.provider
                if self.yield_model:
                    inp.amount, inp.amount_formula = (
                        self.yield_model.input_amount(amount)
                    )
                    reactants.append(
                        losses.Reactant(
                            smiles=smiles_i,
                            flow=flow,
                            product_flow=self.flows.data.get(smiles_i),
                            stoich_amount=amount,
                        )
                    )

            # the balancing flow covers the by-products of the reaction
            # (e.g. water of a condensation); it is calculated from the
            # stoichiometric amounts only, without the yield excess
            if input_mass > 1.0 and self.bal_provider:
                self.__add_bal_exchange(process, input_mass - 1.0)
            if self.yield_model:
                self.yield_model.add_process_parameters(process)
                self.yield_model.add_losses(process, reactants)
                process.other_properties = process.other_properties or {}
                process.other_properties["Retrosynthesis-Yield"] = (
                    self.yield_model.yield_value
                )
                process.other_properties["Retrosynthesis-Emission-Share"] = (
                    self.yield_model.emission_share
                )
            self.__check_balance(
                process, input_mass, counts, smiles_code, category
            )

            # Store the process only after its inputs have been resolved and
            # register it as the provider for this product afterwards. If the
            # provider was registered earlier, a reaction that links back to
            # an ancestor would be short-circuited by the provider index and
            # the path filter could not cut the cycle.
            self.ctx.client.put(process)
            self.__count.processes += 1
            if variant == 1:
                self.providers.put(smiles_code, process)
            log.info("Stored process %s", process.name)
            processes.append(process)

        if level == 0:
            self.log_report()
        return processes

    def log_report(self) -> None:
        """Reports what the build did, and resets the counters.

        It is written at the end of every build of a target, i.e. of every
        call of `build` with the default level. A run that builds several
        targets therefore gets one report per target.
        """
        c = self.__count
        log.info("--- retrolca build report ---")
        log.info(
            "Processes:        %d created, %d close by mass, %d do not",
            c.processes,
            c.processes - len(c.unbalanced),
            len(c.unbalanced),
        )
        log.info("Product flows:    %d created from a SMILES code", c.flows)
        log.info(
            "Unlinked inputs:  %d (maximum level reached, or the tool "
            "returned no reaction)",
            c.unlinked,
        )
        formulas = sorted(c.formulas)
        if len(formulas) > 8:
            rest = len(formulas) - 8
            formulas = formulas[:8] + [f"and {rest} more"]
        log.info(
            "Missing reagents: %d process(es), for %s",
            c.reagents,
            ", ".join(formulas) if formulas else "-",
        )
        log.info("Generic process:  %s", _linked(self.gen_provider))
        log.info("Balancing:        %s", _linked(self.bal_provider))
        log.info(
            "Waste treatment:  %s",
            _linked(
                self.waste_provider,
                "the balancing process" if self.__waste_is_bal else None,
            ),
        )
        # five levels with five variants each generate processes by the
        # hundred, and a line per process would bury the numbers above
        details = c.processes <= REPORT_DETAILS
        if self.yield_model:
            self.yield_model.log_summary(details=details)
        if c.unbalanced:
            log.warning(
                "%d process(es) do not close by mass; the difference is on "
                "each of them as Retrosynthesis-Balance-Gap",
                len(c.unbalanced),
            )
            if details:
                for name, gap, hint in sorted(
                    c.unbalanced, key=lambda r: -r[1]
                ):
                    log.warning("  %.5f kg  %s (%s)", gap, name, hint)
            else:
                log.warning(
                    "  not listed, as this build created more than %d "
                    "processes; sort the processes of the build on "
                    "Retrosynthesis-Balance-Gap in openLCA to see them",
                    REPORT_DETAILS,
                )
        self.__count = _Counters()

    @staticmethod
    def __element_gap(
        counts: "collections.Counter[str]", product: str
    ) -> dict[str, int] | None:
        """The atoms that leave the reaction, per element.

        A positive number is an atom that leaves with the by-products, a
        negative one an atom the reaction is short of, i.e. an atom the
        product carries that no reactant brings. None if an atom count of
        a molecule could not be determined.
        """
        out = smiles.atom_counts(product)
        if not out:
            return None
        into: dict[str, int] = {}
        for code, factor in counts.items():
            counts_i = smiles.atom_counts(code)
            if not counts_i:
                return None
            for symbol, n in counts_i.items():
                into[symbol] = into.get(symbol, 0) + factor * n
        gap = {
            s: into.get(s, 0) - out.get(s, 0) for s in set(into) | set(out)
        }
        return {s: n for s, n in gap.items() if n != 0}

    @staticmethod
    def __carried_hydrogen(leaving: dict[str, int]) -> int:
        """The hydrogen that leaves with the by-products of a reduction.

        When hydrogen is the only element a reaction is short of, it is a
        reduction, and the reagent brings more hydrogen than the product
        keeps: the atoms that leave take hydrogen with them, an oxygen as
        water, a nitrogen as ammonia, a halogen as a hydrogen halide. Zero
        when an atom leaves that cannot be carried away like that, as the
        by-product is then something else and the missing hydrogen is only
        what the product itself carries.
        """
        carried = 0
        for symbol, n in leaving.items():
            if symbol == "H" or n <= 0:
                continue
            if symbol == "O":
                carried += 2 * n  # leaves as water
            elif symbol == "N":
                carried += 3 * n  # leaves as ammonia
            elif symbol in smiles.HALOGENS:
                carried += n  # leaves as a hydrogen halide
            else:
                return 0  # an atom that does not leave with hydrogen
        return carried

    def __add_missing_reagent(
        self,
        process: o.Process,
        missing: dict[str, int],
        product: str,
        category: str | None,
    ) -> float:
        """Adds an input for the reagent the tool did not return.

        The amount is the mass of the missing atoms per kg of product,
        which is the mass that reagent brings into the product and so the
        smallest mass it can have. Returns that mass, or 0 when it could
        not be determined.
        """
        mass = smiles.element_mass(missing)
        mm = smiles.mol_weight(product)
        if not mass or not mm:
            return 0.0
        amount = mass / mm
        formula = smiles.formula_of(missing)
        flow = self.__reagent_flows.get(formula)
        if flow is None:
            flow = o.new_product(f"missing reagent, {formula}", self.ctx.mass)
            flow.category = category
            flow.formula = formula
            flow.description = (
                "This flow stands for a reagent that the retrosynthesis tool "
                "did not return. The product of the reaction carries the "
                "atoms of this flow and no reactant brings them. The amount "
                "is the mass of those atoms, which is the smallest mass the "
                "reagent can have; the real reagent usually brings more mass "
                "and its own by-products, so replace this flow by it. It is "
                "not part of the yield losses of the process."
            )
            flow.other_properties = {
                "Retrosynthesis-Missing-Elements": _atoms(missing)
            }
            self.ctx.client.put(flow)
            self.__reagent_flows[formula] = flow
        inp = o.new_input(process, flow, amount, self.ctx.kg)
        inp.flow_property = self.ctx.mass.to_ref()
        inp.description = (
            "the reagent the retrosynthesis tool did not return; replace it "
            "by the real one"
        )
        process.other_properties = process.other_properties or {}
        process.other_properties["Retrosynthesis-Missing-Reagent"] = formula
        self.__count.reagents += 1
        self.__count.formulas.add(formula)
        log.warning(
            "The reactants of '%s' are incomplete, the reaction is short of "
            "%s; added the input 'missing reagent, %s' with %.5f kg, which "
            "has to be replaced by the real reagent",
            process.name,
            _atoms(missing),
            formula,
            amount,
        )
        return amount

    def __check_balance(
        self,
        process: o.Process,
        stoich_mass: float,
        counts: "collections.Counter[str]",
        product: str,
        category: str | None = None,
    ):
        """Checks the balance of a generated process, by element and by mass.

        Per kg of product, the stoichiometric reactant mass minus 1 kg is the
        mass of the by-products, which is linked to the balancing process.
        The mass alone can hide a missing element behind an excess of
        another, e.g. a sodium that no reactant brings while a water leaves,
        so the atoms of the reactants and of the product are compared
        element by element as well. An element the product carries and no
        reactant brings means that the retrosynthesis tool did not return
        all reactants, hydrogen above all. The yield losses are not part of
        the check, as they are balanced by construction.
        """
        gap = stoich_mass - 1.0
        leaving = self.__element_gap(counts, product)
        missing = (
            {s: -n for s, n in leaving.items() if n < 0} if leaving else {}
        )
        if missing and self.missing_reagent_flow:
            if set(missing) == {"H"}:
                # a reduction: the reagent brings the hydrogen the product
                # keeps and the hydrogen that leaves with the by-products
                missing["H"] += self.__carried_hydrogen(leaving or {})
            added = self.__add_missing_reagent(
                process, missing, product, category
            )
            if added:
                # the atoms are brought in by that flow now, so what is
                # left is the mass of the by-products
                stoich_mass += added
                gap = stoich_mass - 1.0
                leaving = {
                    s: n + missing.get(s, 0)
                    for s, n in (leaving or {}).items()
                }
                leaving = {s: n for s, n in leaving.items() if n > 0}
                missing = {}
        if missing:
            self.__count.unbalanced.append(
                (process.name or "", abs(gap), "the reactants are incomplete")
            )
            log.warning(
                "Balance of '%s' does not close: the reaction is short of "
                "%s; the reactants are incomplete, i.e. the retrosynthesis "
                "tool did not return every reactant (reactants %.5f kg, "
                "product 1 kg)",
                process.name,
                _atoms(missing),
                stoich_mass,
            )
            return
        # 0.1 g per kg of product. The molar masses of the flows are
        # stored as a conversion factor with a few digits, so the mass of
        # a balanced reaction misses the kg by some milligrams; an atom
        # that is really missing weighs far more, as even one hydrogen of
        # a molecule of 1000 g/mol is a gram per kg.
        if abs(gap) <= 1e-4:
            return
        if gap < 0:
            # no element is missing, so the amounts and not the reactants
            # are the problem, e.g. a molar mass that does not fit a flow
            hint = (
                "no element is missing, so a molar mass of a flow does not "
                "fit its SMILES code"
            )
        elif not self.bal_provider:
            hint = (
                f"no balancing process takes up the by-products "
                f"({_atoms(leaving or {})})"
            )
        else:
            return
        self.__count.unbalanced.append((process.name or "", abs(gap), hint))
        process.other_properties = process.other_properties or {}
        process.other_properties["Retrosynthesis-Balance-Gap"] = round(
            abs(gap), 5
        )
        process.description = (
            f"{process.description or ''}\n\nThe mass balance of this "
            f"process does not close: {stoich_mass:.5f} kg of reactants "
            f"for 1 kg of product, a difference of {abs(gap):.5f} kg; "
            f"{hint}."
        ).strip()
        log.warning(
            "Mass balance of '%s' does not close: reactants %.5f kg, "
            "product 1 kg (gap %.5f kg); %s",
            process.name,
            stoich_mass,
            abs(gap),
            hint,
        )

    def __get_reactions(
        self,
        smiles_code: str,
        expanded_reactions: frozenset[str],
    ) -> list[tool.Reaction]:
        reactions, err = self.tool.expand(smiles_code)
        if err:
            log.info(
                "No retrosynthesis results retrieved for %s: %s",
                smiles_code,
                err,
            )
            return []
        if not isinstance(reactions, list) or len(reactions) == 0:
            log.info("No retrosynthesis results retrieved for: %s", smiles_code)
            return []

        # Reactions that have already been expanded on the current path
        # would close a cycle in the generated process graph and are
        # therefore ignored. The filter is applied before the variants are
        # truncated so that a cycle does not consume a variant slot.
        skipped: list[str] = []
        candidates: list[tool.Reaction] = []
        for reaction in reactions:
            key = smiles.reaction_smiles(reaction.smiles, smiles_code)
            if key in expanded_reactions:
                skipped.append(key)
            else:
                candidates.append(reaction)
        if skipped:
            log.info(
                "Ignoring %d reaction(s) already expanded on the current "
                "path for SMILES=%s: %s",
                len(skipped),
                smiles_code,
                ", ".join(skipped),
            )
        if not candidates:
            log.info(
                "All reactions for SMILES=%s are on the current path; "
                "cutting the cycle",
                smiles_code,
            )
            return []

        candidates.sort(key=lambda r: r.score * r.feasibility, reverse=True)
        if len(candidates) > self.max_variants:
            candidates = candidates[0 : self.max_variants]
        return candidates

    def __init_process(
        self,
        ref_flow: o.Flow,
        reaction: tool.Reaction,
        variant: int,
        product_smiles: str,
        category: str | None,
        level: int,
    ) -> o.Process:
        score = reaction.score * reaction.feasibility
        name = (
            f"production of {ref_flow.name} | variant {variant} "
            f"| c = {score:.4f}"
        )
        process = o.new_process(name)
        process.category = category
        if level > 0 and process.category:
            process.category += f"/level {level}"

        qref = o.new_output(process, ref_flow, 1, self.ctx.kg)
        qref.flow_property = self.ctx.mass.to_ref()
        qref.is_quantitative_reference = True
        process.other_properties = {
            "Retrosynthesis-Score": reaction.score,
            "Retrosynthesis-Feasibility": reaction.feasibility,
        }
        if reaction.policy:
            process.other_properties["Retrosynthesis-Policy"] = reaction.policy
        process.description = (
            f"score={reaction.score:.4f} "
            f"feasibility={reaction.feasibility:.4f} "
            f"policy={reaction.policy or '-'}"
        )
        self.__add_reaction_source(process, product_smiles, reaction, category)
        self.__add_gen_input(process)
        return process

    def __resolve_provider(
        self,
        smiles_code: str,
        category: str | None,
        level: int,
        expanded_reactions: frozenset[str] = frozenset(),
    ) -> o.TechFlow | None:
        if p := self.providers.get(smiles_code):
            return p
        if level <= self.max_levels:
            processes = self.build(
                smiles_code,
                category=category,
                level=level,
                expanded_reactions=expanded_reactions,
            )
            if len(processes) > 0:
                return self.providers.put(smiles_code, processes[0])
            log.info(
                "No process generated for SMILES=%s; linking the product "
                "flow as an input without a provider",
                smiles_code,
            )
        # Either the maximum depth is reached or no process could be generated
        # for this chemical (e.g. the retrosynthesis tool returned no
        # reaction). In both cases we still link the product flow as an input
        # without a provider so that the generated process does not silently
        # miss this input.
        flow = self.__resolve_product(smiles_code, category=category)
        if not flow:
            return None
        self.__count.unlinked += 1
        return o.TechFlow(flow=flow.to_ref())

    def __resolve_product(
        self,
        smiles_code: str,
        name: str | None = None,
        category: str | None = None,
    ) -> o.Flow | None:
        flow = self.flows.data.get(smiles_code)
        if flow:
            return flow
        log.info("Create flow for SMILES: %s", smiles_code)
        flow, err = self.create_product(smiles_code, name, category)
        if err:
            log.error("Failed to create flow for SMILES: %s", smiles_code)
            return None
        assert flow
        self.flows.data[smiles_code] = flow
        self.__count.flows += 1
        return flow

    def __add_reaction_source(
        self,
        process: o.Process,
        smiles_code: str,
        reaction: tool.Reaction,
        category: str | None,
    ):
        image_data = self.__reaction_image(smiles_code, reaction)
        if not image_data:
            return
        source = o.Source(name=f"Reaction scheme for {process.name}")
        source.category = category
        source.description = (
            "This source was automatically generated for the retrosynthesis "
            f"reaction assigned to the process '{process.name}'. It includes "
            "an image showing the reactant molecules together with the product "
            "molecule."
        )
        source_ref = self.ctx.client.put(source)
        if not source_ref:
            log.error("Failed to create reaction source for %s", process.name)
            return

        uploaded = self.ctx.client.put_source_file(
            source_ref, ipc.FileData("reaction.png", image_data)
        )
        if not uploaded:
            log.error(
                "Failed to upload reaction image for process %s",
                process.name,
            )

        process.process_documentation = o.ProcessDocumentation()
        process.process_documentation.sources = [source_ref]

    def __reaction_image(
        self, product_smiles: str, reaction: tool.Reaction
    ) -> str | None:
        codes = [smiles.canonicalize(code) for code in reaction.smiles]
        codes.append(product_smiles)

        mols = []
        labels = []
        for code in codes:
            mol = Chem.MolFromSmiles(code)
            if not mol:
                log.warning("Could not render molecule for SMILES: %s", code)
                continue
            mols.append(mol)
            labels.append(self.naming.get_name(code))

        if len(mols) == 0:
            return None

        img = Draw.MolsToGridImage(
            mols,
            molsPerRow=len(mols),
            subImgSize=(200, 200),
            legends=labels,
        )
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def __add_gen_input(self, process: o.Process):
        if not self.gen_provider or not self.gen_provider.flow:
            return
        inp = o.new_input(
            process,
            unwrap(self.gen_provider.flow),
            1,
            self.ctx.kg,
        )
        inp.flow_property = self.ctx.mass.to_ref()
        inp.default_provider = self.gen_provider.provider

    def __add_bal_exchange(self, process: o.Process, amount: float):
        if not self.bal_provider or not self.bal_provider.flow:
            return
        flow = unwrap(self.bal_provider.flow)
        exchange: o.Exchange
        if flow.flow_type == o.FlowType.PRODUCT_FLOW:
            exchange = o.new_input(process, flow, amount, self.ctx.kg)
            exchange.is_avoided_product = True
            exchange.description = (
                "Excess Process Mass (by-products) as avoided product"
            )
        else:
            exchange = o.new_output(process, flow, amount, self.ctx.kg)
            exchange.description = (
                "Excess Process Mass (by-products) to waste treatment"
            )
        exchange.flow_property = self.ctx.mass.to_ref()
        exchange.default_provider = self.bal_provider.provider

    def create_product(
        self,
        smiles_code: str,
        name: str | None = None,
        category: str | None = None,
    ) -> Res[o.Flow]:
        info = self.naming.get_info(smiles_code)
        product: str
        if name:
            product = name
        elif info:
            product = info.name
        else:
            product = smiles_code

        flow = o.new_product(product, self.ctx.mass)
        if not flow or not flow.flow_properties:
            return nil, "Could not create product flow"
        flow.category = category
        flow.description = (
            "This product flow was automatically generated from it's SMILES code. "
            "See also see the additional properties of the flow for more "
            "information."
        )

        # add the chemical amount as flow property
        mw = smiles.mol_weight(smiles_code)
        if not mw:
            return nil, f"Could not calculate the molar mass of: {smiles_code}"
        flow.flow_properties.append(
            o.FlowPropertyFactor(
                conversion_factor=1000 / mw,
                flow_property=self.ctx.chem_amount.to_ref(),
            )
        )

        # additional properties
        props: dict[str, Any] = {}
        flow.other_properties = props
        props["SMILES"] = smiles_code
        props["MolarMass"] = mw
        if info:
            flow.formula = info.formula
            if info.inchi:
                props["InChI-String"] = info.inchi
            if info.inchi_key:
                props["InChI-Key"] = info.inchi_key

        self.ctx.client.put(flow)
        return flow, nil

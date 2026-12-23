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

from . import losses, oipc, renaming, rings, smiles, tool
from .naming import CIR, NamingService, NoNaming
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

    derivatives: int = 0
    """The derivative-taking reactions that were dropped, or built."""

    detours: int = 0
    """The reactions that were dropped as they lead back into the path."""

    merged: int = 0
    """The processes that merged more than one identical step."""

    merged_steps: int = 0
    """The steps those processes cover."""

    reagents: int = 0
    """The processes that got an input for a missing reagent."""

    formulas: set[str] = dataclasses.field(default_factory=set)
    """The formulas of those missing reagents."""

    unbalanced: list[tuple[str, float, str]] = dataclasses.field(
        default_factory=list
    )
    """The processes that do not close by mass: name, gap in kg, reason."""


# Molecular hydrogen, in the two ways it is written: RDKit
# canonicalises [HH] and [H][H] to different strings, and a
# decorator can have written either of them onto the flow.
_HYDROGEN_CODES = ("[HH]", "[H][H]")

class ProcessBuilder:
    def __init__(
        self,
        ctx: oipc.IpcContext,
        tool: tool.RetroTool,
        max_levels=3,
        max_variants=1,
        protecting_groups: bool = False,
        ring_variants: int | None = 1,
        skip_available_ring_closures: bool = True,
        max_swapped_carbons: int = 4,
        telescope_repeated_steps: bool = True,
        max_telescope_steps: int = 4,
        missing_reagent_flow: bool = True,
        gen_process: str | None = None,
        bal_process: str | None = None,
        naming: NamingService | None = CIR(),
        yield_: float | None = 0.95,
        yield_per_process: bool = False,
        emission_share: float = 0.05,
        waste_process: str | None = None,
        costs: bool = False,
        own_category: str | None = None,
        generated_root: str | None = None,
        coverage: bool = False,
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
            protecting_groups:
                If false (default), a reaction that takes a derivative of
                the product apart is not built. Policies trained on patent
                reactions are full of protecting-group chemistry, so the
                best-scored route to a molecule is often the deprotection
                of a protected form of that same molecule, and a build can
                spend most of its variants on such steps. They are a step
                of a synthesis and not a synthesis, and for an inventory
                they add a process whose input is the product itself under
                another name. A reactant counts as a derivative when it
                contains the whole product, or when it differs from the
                product only by a group of at most `max_swapped_carbons`
                carbons, has no more polar hydrogen than the product, and
                the reaction loses carbon, as a group is only exchanged
                when the old one leaves.
                If true, those reactions are built, ranked behind the
                others, and marked: the name of the process ends in
                `| protecting group`, and it carries the reason as the
                property `Retrosynthesis-Protecting-Group`. A product
                whose reactions are all derivatives gets no process, and
                its flow is linked as an input without a provider, which
                is reported.
            max_swapped_carbons:
                The largest group of carbons by which a reactant may
                differ from the product and still count as a derivative
                of it, default 4. A larger group is a part of the product
                itself: benzene differs from dodecylbenzene by a dodecyl
                group, and that reaction is the way dodecylbenzene is
                made. A reactant smaller than 60% of the product is not
                compared at all, for the same reason.
            ring_variants:
                The maximum number of variants from ring-forming reactions
                that are created at each level, in addition to the
                `max_variants` variants of the other reactions. Default is 1,
                so that a ring closure is always offered but never pushes a
                route of the general model out of the ranking. `None` puts
                all reactions into one ranking. Only effective with a
                retrosynthesis tool that reports the policy of a reaction,
                such as `ZynthTool`.
            skip_available_ring_closures:
                If true (default), reactions that build a ring system which
                is available in the database are ignored: such a ring is
                linked and functionalized instead of being closed. If all
                reactions of a product would be ignored, they are kept.
            telescope_repeated_steps:
                If true (default), consecutive reactions that apply the same
                reaction template are merged into one process. A reaction
                that substitutes one group is often applied several times at
                the same site, e.g. once at each of the equivalent
                positions of a symmetric substrate. The retrosynthesis
                tool returns these steps one by one, although
                they are carried out in one operation and the intermediates
                are not isolated. Merging them avoids a separate process,
                with its own generic production and yield losses, for every
                step. The merged steps have to consume one of the reactants
                again, e.g. the same alcohol in each substitution, as only
                then are they the same substitution at the same site and not
                just two steps of a sequence. The reactant inputs of a merged
                process are divided by the yield of every merged step, and
                its yield excess is the excess of all of them. An
                intermediate for which a provider exists in the database is
                not merged, as it can be bought. This requires a
                retrosynthesis tool that reports the template of a reaction,
                such as `ZynthTool`.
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
            max_telescope_steps:
                The maximum number of identical steps that are merged into
                one process, default 4.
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
                otherwise. `None` switches the lookups off: every chemical is
                then named by its SMILES code and the build needs no network.
                This is the faster way to build many variants, of which most
                are deleted again in the cleanup, as the builder asks for the
                name of every reactant and product of every process it writes.
                The names of the routes that are kept are filled in afterwards
                with `retrolca.renaming.name_smiles_named_flows`.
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
            costs:
                If true, every input that the generated process buys from
                the background gets a cost: the amount times the price of
                its flow, with the currency of the prices set, as openLCA
                reads a cost only when the exchange has one. An input that
                another generated process makes gets none, and no output
                gets a revenue, so the total net costs of a product system
                are the purchase bill per kg of product and nothing is
                counted twice. The price is read from the flow, from an
                additional property or from its description. The cost
                follows the amount: an input with an amount formula gets a
                cost formula of the same shape, so the yield moves both.
                A flow without a price gets no cost rather than a guessed
                one, and the flows that were bought without one are listed
                at the end of a build.
            own_category:
                The category under which this run writes its processes,
                e.g. `Retrosynthesis/reaxys`. When it is given, a process
                that another run generated is not linked as a provider:
                several runs of the same database, one per retrosynthesis
                model, would otherwise reach into each other, so that a
                chain of one model ends in the processes of another and
                stops there. The background of the database is linked as
                always. It has to be the category that is passed to
                `build`, or a category above it.
            coverage:
                Measure, while the chain is built, how much of the mass
                that enters each process comes from a provider and how
                much from an input that nothing provides, and write the
                share onto the process as
                `Retrosynthesis-Mass-Coverage`. It costs no request of
                its own, as the builder knows the provider of every
                input at the moment it links it. The same number can be
                read back afterwards with `retrolca.coverage`, which is
                what to use once a chain has been relinked by hand.
            generated_root:
                The category under which the generated processes of every
                run live, `Retrosynthesis` for the example above. Taken
                from the first segment of `own_category` when not given.
                Only providers below it are excluded; everything else is
                background.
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
        self.costs = costs
        self.currency = oipc.currency_of(ctx.client) if costs else None
        self.__priced = 0
        self.__unpriced: dict[str, int] = {}
        self.own_category = own_category
        self.coverage = coverage
        # grounded and open mass per kg of product, by SMILES code,
        # of the variant that was registered as the provider
        self.__coverage_per_kg: dict[str, tuple[float, float]] = {}
        # the reaction source of the process being built, so that its
        # name can follow the name of the process when that changes
        self.__pending_source: o.Source | None = None
        self.generated_root = generated_root or (
            own_category.split("/")[0] if own_category else None
        )
        self.providers = oipc.ProviderIndex.of(
            ctx, all_flows, accept=self.__accepts_provider
        )
        self.flows = oipc.FlowIndex.of(ctx, all_flows)
        self.tool = tool
        self.__expansions: dict[str, Any] = {}
        self.max_variants = max_variants
        self.ring_variants = ring_variants
        self.max_levels = max_levels

        self.protecting_groups = protecting_groups
        # ring systems that are available in the database are linked
        # instead of being built; the lookup is shared with the tool, which
        # uses it to select its expansion policies
        self.skip_available_ring_closures = skip_available_ring_closures
        self.max_swapped_carbons = max_swapped_carbons
        self.__derivatives: dict[str, str] = {}
        self.telescope_repeated_steps = telescope_repeated_steps
        self.missing_reagent_flow = missing_reagent_flow
        self.__reagent_flows: dict[str, o.Flow] = {}
        self.max_telescope_steps = max(1, max_telescope_steps)
        self.ring_availability = (
            getattr(tool, "ring_availability", None) or rings.RingAvailability()
        )
        known = {rings.strip_stereo(code) for code in self.providers.data}
        self.ring_availability.lookup = (
            lambda ring: ring in known or self.providers.get(ring) is not None
        )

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
        # None switches the lookups off: every chemical is then named
        # by its SMILES code and the build needs no network
        self.naming: NamingService = (
            naming if naming is not None else NoNaming()
        )

        self.yield_model: losses.YieldModel | None = None
        if yield_ is not None:
            self.yield_model = losses.YieldModel(
                ctx,
                yield_,
                emission_share,
                waste_provider,
                self.naming,
                all_flows,
                yield_per_process=yield_per_process,
                dq_entry=dq_entry,
                dq_system=dq_system,
            )

    def __input_coverage(
        self,
        smiles_code: str,
        amount: float,
        provider: o.TechFlow,
    ) -> tuple[float, float]:
        """How much of one input is grounded, and how much is open.

        An input that the background provides carries an upstream burden
        and counts as grounded. An input that nothing provides carries
        none, so it is open: the result is biased low by exactly what is
        missing behind it. An input that another generated process makes
        counts as what that process is itself short of, as its own
        inputs are the boundary.

        A chain that was generated by an earlier run is linked but its
        numbers are not known here, so it counts as grounded; read the
        chain back with `retrolca.coverage` to measure it.
        """
        if provider.provider is None:
            return 0.0, amount
        if not oipc.under(provider.provider.category, self.generated_root):
            return amount, 0.0
        inner = self.__coverage_per_kg.get(smiles_code)
        if inner is None:
            return amount, 0.0
        grounded, open_mass = inner
        return amount * grounded, amount * open_mass

    def __add_costs(
        self,
        inp: o.Exchange,
        smiles_code: str,
        flow: o.Flow | o.Ref,
        provider: o.TechFlow,
    ) -> None:
        """Prices an input that is bought from the background.

        An input that another generated process makes is not priced: it is
        made and not bought, and pricing it as well would count the same
        purchase twice, once in the chain below it and once here.
        """
        if not self.costs or not self.currency:
            return
        if provider.provider and oipc.under(
            provider.provider.category, self.generated_root
        ):
            return
        # the price is documented on the flow of the database, and the
        # exchange only carries a reference to it
        full = self.flows.data.get(smiles_code)
        if full is None and flow.id:
            full = self.ctx.client.get(o.Flow, flow.id)
        price = oipc.price_of(full) if full else None
        if price is None:
            name = flow.name or ""
            self.__unpriced[name] = self.__unpriced.get(name, 0) + 1
            return
        inp.cost_value = (inp.amount or 0) * price
        if inp.amount_formula:
            inp.cost_formula = f"({inp.amount_formula}) * {price}"
        inp.currency = self.currency
        self.__priced += 1

    def report_costs(self, details: bool = True) -> None:
        """Logs what was priced and which bought flows have no price.

        Part of the report of a build; the numbers are those of the whole
        run, as a flow is bought by one target after the other. A bought
        flow without a price contributes nothing, so it is where the
        costing underestimates: without `details` those flows are counted
        and not listed.
        """
        if not self.costs:
            return
        log.info(
            "Costs:            %d input(s) priced, %d bought flow(s) "
            "without a price (run total)",
            self.__priced,
            len(self.__unpriced),
        )
        if not self.__unpriced:
            return
        if not details:
            log.warning(
                "  %d bought flow(s) have no price and contribute nothing; "
                "they are not listed here",
                len(self.__unpriced),
            )
            return
        for name, n in sorted(self.__unpriced.items(), key=lambda kv: -kv[1]):
            log.warning(
                "No price for '%s', bought in %d exchange(s)", name, n
            )

    def __accepts_provider(self, p: o.TechFlow) -> bool:
        """Is this provider one that this run may link?

        Everything outside the categories of the generated runs is the
        background of the database and is always linked. Below them, only
        what this run generated itself is linked, so that the runs of
        several models stay apart.
        """
        if not self.generated_root or not p.provider:
            return True
        if not oipc.under(p.provider.category, self.generated_root):
            return True
        return oipc.under(p.provider.category, self.own_category)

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
        expanded_products: frozenset[str] = frozenset(),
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
            expanded_products:
                The SMILES codes of the products that are already on the
                current path to this product. Reactions that use one of them
                as a reactant are not expanded, as the product would then be
                a precursor of itself, e.g. when a protecting group is added
                and removed again. This is managed internally during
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
        next_products = expanded_products | {smiles_code}
        reactions = self.__get_reactions(
            smiles_code, expanded_reactions, next_products
        )
        if len(reactions) == 0:
            return []

        variant = 0
        processes = []
        for reaction in reactions:
            variant += 1
            derivative = self.__derivatives.pop(
                smiles.reaction_smiles(reaction.smiles, smiles_code), None
            )
            reaction, steps, merged_keys = self.__telescope(
                reaction, smiles_code, next_products
            )
            if steps > 1:
                self.__count.merged += 1
                self.__count.merged_steps += steps
            reaction_key = smiles.reaction_smiles(reaction.smiles, smiles_code)
            next_expanded = (
                expanded_reactions | {reaction_key} | set(merged_keys)
            )
            process = self.__init_process(
                ref_flow,
                reaction,
                variant,
                smiles_code,
                category,
                level,
                steps,
                derivative,
            )

            input_mass = 0.0
            grounded_mass = 0.0
            open_mass = 0.0
            reactants: list[losses.Reactant] = []
            counts = collections.Counter(
                smiles.canonicalize(si) for si in reaction.smiles
            )
            for smiles_i, factor in counts.items():
                provider = self.__resolve_provider(
                    smiles_i, category, level + 1, next_expanded, next_products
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
                        self.yield_model.input_amount(amount, steps)
                    )
                    reactants.append(
                        losses.Reactant(
                            smiles=smiles_i,
                            flow=flow,
                            product_flow=self.flows.data.get(smiles_i),
                            stoich_amount=amount,
                        )
                    )
                # after the yield, as what is bought is what goes in
                self.__add_costs(inp, smiles_i, flow, provider)
                if self.coverage:
                    g, o_ = self.__input_coverage(
                        smiles_i, inp.amount or 0.0, provider
                    )
                    grounded_mass += g
                    open_mass += o_

            # the balancing flow covers the by-products of the reaction
            # (e.g. water of a condensation); it is calculated from the
            # stoichiometric amounts only, without the yield excess
            if input_mass > 1.0 and self.bal_provider:
                self.__add_bal_exchange(process, input_mass - 1.0)
            if self.yield_model:
                self.yield_model.add_process_parameters(process)
                self.yield_model.add_losses(process, reactants, steps)
                process.other_properties = process.other_properties or {}
                process.other_properties["Retrosynthesis-Yield"] = (
                    self.yield_model.yield_value
                )
                if steps > 1:
                    # the yield of a single step applies in each merged step
                    process.other_properties["Retrosynthesis-Yield-Total"] = (
                        self.yield_model.overall_yield(steps)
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
            if self.coverage:
                boundary = grounded_mass + open_mass
                share = grounded_mass / boundary if boundary > 0 else 1.0
                process.other_properties = process.other_properties or {}
                process.other_properties["Retrosynthesis-Mass-Coverage"] = (
                    share
                )
                # openLCA shows the description but not the additional
                # properties, so the number goes into both, beside the
                # score and the feasibility of the reaction
                process.description = (
                    f"{process.description or ''} "
                    f"mass_coverage={share:.4f}"
                ).strip()
                if level == 0:
                    self.__add_coverage_to_name(process, share)
                if open_mass > 0:
                    process.description += (
                        f"\n\nOf the {boundary:.4g} kg that enters this "
                        f"process per kg of its product, {open_mass:.4g} kg "
                        "comes from an input that nothing provides, so it "
                        "carries no upstream burden and the result is "
                        "biased low by what is missing behind it."
                    )
            self.ctx.client.put(process)
            self.__count.processes += 1
            if variant == 1:
                self.providers.put(smiles_code, process)
                if self.coverage:
                    # the reference of a generated process is 1 kg, so
                    # these are already per kg of the product
                    self.__coverage_per_kg[smiles_code] = (
                        grounded_mass,
                        open_mass,
                    )
            log.info("Stored process %s", process.name)
            processes.append(process)

        if level == 0:
            if self.coverage:
                self.__log_coverage(processes)
            self.log_report()
        return processes

    def __add_coverage_to_name(self, process: o.Process, share: float):
        """Puts the coverage into the name of a variant of the target.

        Only the target carries it, as its variants are the routes there
        is a choice between and the name is what is read in the tree of
        openLCA. The reaction source quotes the name of the process in
        its own name and in its description, and it was written before
        the coverage was known, so it is written again here rather than
        left pointing at a name that no longer exists.
        """
        old_name = process.name or ""
        process.name = f"{old_name} | coverage = {share:.2f}"
        source = self.__pending_source
        if source is None:
            return
        source.name = f"Reaction scheme for {process.name}"
        if source.description:
            source.description = source.description.replace(
                old_name, process.name
            )
        self.ctx.client.put(source)

    def __log_coverage(self, processes: list[o.Process]) -> None:
        """Reports the variants of a target with c and their coverage.

        c says how good the model thinks a route is and nothing about
        whether the inventory behind it exists; the coverage says the
        other way round. Where the two disagree is where the choice
        between the variants is worth making deliberately.
        """
        if not processes:
            return
        log.info("--- coverage of the variants ---")
        for process in processes:
            props = process.other_properties or {}
            value = props.get("Retrosynthesis-Mass-Coverage")
            log.info(
                "%-58s %s",
                (process.name or "")[:58],
                "n/a" if value is None else f"mass coverage {value:.1%}",
            )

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
        log.info(
            "Protecting group: %d reaction(s) %s",
            c.derivatives,
            "built and marked" if self.protecting_groups else "dropped",
        )
        log.info(
            "Detours:          %d reaction(s) dropped that lead back into "
            "the path",
            c.detours,
        )
        log.info(
            "Merged steps:     %d process(es) cover %d identical step(s)",
            c.merged,
            c.merged_steps,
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
        self.report_costs(details=details)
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

    def __derivative_of(
        self, reaction: tool.Reaction, product: str
    ) -> str | None:
        """Does the reaction take a derivative of the product apart?

        Two kinds of reactant are a derivative rather than a building
        block. One that contains the whole product carries it with a group
        on top, as a protected form does, so the reaction removes that
        group. One that differs from the product only by a hydrocarbon
        fragment carries another alkyl group at the same place, as the
        methyl ester of an acid does next to its ethyl ester, so the
        reaction exchanges one group for another. Neither builds the
        product, and a chain of them walks through the protected forms of
        one molecule instead of reaching its raw materials.

        The reactant has to be of the size of the product, and the fragment
        small, as a larger hydrocarbon fragment is a part of the product
        itself: benzene differs from dodecylbenzene by a dodecyl
        group, and that reaction is the way dodecylbenzene is made.
        """
        atoms = smiles.heavy_atoms(product)
        if not atoms:
            return None
        # exchanging a group for another one means that the old group
        # leaves the reaction, as the methanol of a transesterification
        # does. When no carbon leaves, every carbon of the reactants is in
        # the product, so a reactant that is smaller by a few carbons is a
        # building block of the product and not another form of it: the
        # methylation of a ring is such a reaction.
        whole = collections.Counter(
            smiles.canonicalize(si) for si in reaction.smiles
        )
        balance = self.__element_gap(whole, product)
        swaps = balance is not None and balance.get("C", 0) > 0
        for code in (smiles.canonicalize(si) for si in reaction.smiles):
            if smiles.contains(code, product):
                return f"{code} contains the whole product"
            if not swaps or smiles.heavy_atoms(code) < 0.6 * atoms:
                continue
            # a reactant with more hydrogen on its nitrogen, oxygen or
            # sulfur is the freer form of the product, an acid next to its
            # ester: that reaction builds the group instead of exchanging it
            if smiles.polar_hydrogens(code) > smiles.polar_hydrogens(product):
                continue
            gap = self.__element_gap(collections.Counter([code]), product)
            if gap is None or set(gap) - {"C", "H"}:
                continue
            carbons = abs(gap.get("C", 0))
            if 0 < carbons <= self.max_swapped_carbons:
                return (
                    f"{code} differs from the product by {_atoms(
                        {s: abs(n) for s, n in gap.items()})} only"
                )
        return None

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

    def __link_hydrogen(self, process: o.Process, amount: float) -> bool:
        """Links a gap of hydrogen alone to hydrogen of the background.

        A reaction that is short of hydrogen and of nothing else is a
        reduction, and the reagent is hydrogen. The amount does not
        change: the gap is the mass of the hydrogen atoms the product
        carries, and that is the mass the hydrogen brings, whether the
        gap is written H2 or H4.

        Returns False when the background has no hydrogen with a SMILES
        code, so that the caller falls back to the placeholder.
        """
        provider: o.TechFlow | None = None
        for code in _HYDROGEN_CODES:
            provider = self.providers.get(code)
            if provider is not None:
                break
        if provider is None or provider.flow is None:
            return False
        inp = o.new_input(
            process, unwrap(provider.flow), amount, self.ctx.kg
        )
        inp.flow_property = self.ctx.mass.to_ref()
        inp.default_provider = provider.provider
        inp.description = (
            "hydrogen as the reagent of a reaction that is short of "
            "hydrogen alone; the retrosynthesis tool did not return it"
        )
        return True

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

        # a gap of hydrogen alone has a reagent that needs no placeholder
        if set(missing) == {"H"} and self.__link_hydrogen(process, amount):
            process.other_properties = process.other_properties or {}
            process.other_properties["Retrosynthesis-Inferred-Reagent"] = (
                formula
            )
            log.info(
                "The reactants of '%s' are short of %s; hydrogen of the "
                "background is linked as the reagent, %.5f kg",
                process.name,
                _atoms(missing),
                amount,
            )
            return amount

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

    def __expand(self, smiles_code: str):
        """Expands a molecule, with the results of this build.

        The same molecule is expanded again in another branch of the chain,
        for another variant of the same product, and when a step is merged,
        so the results are kept for the lifetime of the builder. This saves
        the time of the retrosynthesis tool, which dominates the build.
        """
        cached = self.__expansions.get(smiles_code)
        if cached is not None:
            return cached
        result = self.tool.expand(smiles_code)
        self.__expansions[smiles_code] = result
        return result

    def __get_reactions(
        self,
        smiles_code: str,
        expanded_reactions: frozenset[str],
        expanded_products: frozenset[str],
    ) -> list[tool.Reaction]:
        reactions, err = self.__expand(smiles_code)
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

        candidates = self.__drop_detours(
            candidates, smiles_code, expanded_products
        )
        candidates = self.__drop_ring_closures(candidates, smiles_code)
        derivatives = {
            id(r): self.__derivative_of(r, smiles_code) for r in candidates
        }
        demoted = [r for r in candidates if derivatives[id(r)]]
        if not demoted:
            candidates.sort(key=lambda r: -r.score * r.feasibility)
            return self.__select_variants(candidates, smiles_code)
        reasons = "; ".join(sorted({derivatives[id(r)] or "" for r in demoted}))
        if not self.protecting_groups:
            # the reaction is not built at all: for an inventory it adds a
            # process whose input is the product itself under another name
            self.__count.derivatives += len(demoted)
            log.info(
                "Dropping %d of %d reaction(s) for SMILES=%s, as they take "
                "a derivative of the product apart instead of building it: "
                "%s; pass protecting_groups=True to build them",
                len(demoted),
                len(candidates),
                smiles_code,
                reasons,
            )
            candidates = [r for r in candidates if not derivatives[id(r)]]
            if not candidates:
                log.warning(
                    "Every reaction for SMILES=%s takes a derivative of it "
                    "apart, so no process is generated and the flow is "
                    "linked as an input without a provider; pass "
                    "protecting_groups=True to build these reactions",
                    smiles_code,
                )
                return []
            candidates.sort(key=lambda r: -r.score * r.feasibility)
            return self.__select_variants(candidates, smiles_code)

        log.info(
            "Ranking %d reaction(s) for SMILES=%s last, as they take a "
            "derivative of the product apart instead of building it: %s",
            len(demoted),
            smiles_code,
            reasons,
        )
        demoted_ids = {id(r) for r in demoted}
        candidates.sort(
            key=lambda r: (id(r) in demoted_ids, -r.score * r.feasibility)
        )
        selected = self.__select_variants(candidates, smiles_code, demoted_ids)
        for r in selected:
            reason = derivatives[id(r)]
            if reason:
                key = smiles.reaction_smiles(r.smiles, smiles_code)
                self.__derivatives[key] = reason
        return selected

    def __telescope(
        self,
        reaction: tool.Reaction,
        smiles_code: str,
        expanded_products: frozenset[str],
    ) -> tuple[tool.Reaction, int, list[str]]:
        """Merges consecutive reactions that apply the same template.

        Returns the merged reaction, the number of merged steps and the
        reaction keys of the merged steps. A reactant is only replaced by its
        own reaction when the same template applies to it and no provider for
        it exists in the database, as an available intermediate is bought
        instead of being made.
        """
        if not self.telescope_repeated_steps or not reaction.template:
            return reaction, 1, []
        reactants = list(reaction.smiles)
        keys: list[str] = []
        reasons: list[str] = []
        # the kind of substitution the reaction is, taken from the reaction
        # itself, so that it still describes the step when the intermediates
        # of the merged steps are substituted back
        rule = None
        for i in range(len(reactants)):
            rule = self.__substitution_rule(reaction, smiles_code, i)
            if rule:
                break
        while len(keys) + 1 < self.max_telescope_steps:
            reasons = []
            step = self.__same_template_step(
                reactants, reaction, rule, reasons
            )
            if not step:
                break
            index, code, sub = step
            if any(
                smiles.canonicalize(si) in expanded_products
                for si in sub.smiles
            ):
                reasons = [
                    f"the step of {code} uses a product of the current path"
                ]
                break
            keys.append(smiles.reaction_smiles(sub.smiles, code))
            reactants = (
                reactants[:index] + list(sub.smiles) + reactants[index + 1 :]
            )
        if not keys:
            log.info(
                "No identical step merged into the process for SMILES=%s: %s",
                smiles_code,
                "; ".join(reasons) if reasons else "no reactant to merge",
            )
            return reaction, 1, []
        log.info(
            "Merging %d identical steps into the process for SMILES=%s; the "
            "intermediates are not isolated",
            len(keys) + 1,
            smiles_code,
        )
        merged = tool.Reaction(
            score=reaction.score,
            feasibility=reaction.feasibility,
            smiles=reactants,
            policy=reaction.policy,
            template=reaction.template,
        )
        return merged, len(keys) + 1, keys

    def __same_template_step(
        self,
        reactants: list[str],
        reaction: tool.Reaction,
        rule: tuple[str, str] | None = None,
        reasons: list[str] | None = None,
    ) -> tuple[int, str, tool.Reaction] | None:
        """Finds a reactant that is made by the same step again.

        Such a reactant is the substrate of a repeated substitution: the same
        template applies to it and the step consumes one of the co-reactants
        of the current step again, e.g. the same alcohol in each of several
        substitutions at the same site. Without a co-reactant that is used
        again, the two steps are not the same substitution but just two steps
        of a sequence, and merging them would only hide an intermediate.

        The step is taken from the expansion of the reactant if the tool
        proposes it there. The expansion policy ranks the templates of a
        molecule and often does not propose the template again for the
        intermediate, so if it is not among the candidates, the template of
        the reaction is applied to the reactant directly.
        """
        template = reaction.template
        codes = [smiles.canonicalize(si) for si in reactants]
        notes = reasons if reasons is not None else []
        for index, code in enumerate(codes):
            if self.providers.get(code):
                # the intermediate can be bought
                notes.append(f"{code} has a provider in the database")
                continue
            co_reactants = {c for i, c in enumerate(codes) if i != index}
            if not co_reactants:
                notes.append(
                    f"{code} is the only reactant, so no reactant can be "
                    "used again"
                )
                continue
            candidates, err = self.__expand(code)
            proposed = [
                r
                for r in (candidates if not err else [])
                if self.__repeats(r.smiles, co_reactants)
            ]
            # the template of the step, or another template that does the
            # same to the molecule: the same reagent is consumed again and
            # the same thing is lost. A step the tool proposes itself is
            # preferred over one that is built here, as it is a step that
            # was seen in the literature
            same = [r for r in proposed if r.template == template]
            if not same:
                same = [
                    r
                    for r in proposed
                    if self.__same_transformation(r, code, rule)
                ]
            if same:
                same.sort(key=lambda r: r.score * r.feasibility, reverse=True)
                return index, code, same[0]
            applied = self.__apply_template(reaction, code, co_reactants)
            if applied:
                return index, code, applied
            again = self.__substitute_again(reaction, rule, code)
            if again:
                return index, code, again
            notes.append(
                f"the template {template} is not proposed for {code} and "
                f"does not apply to it with one of "
                f"{sorted(co_reactants)} (template SMARTS: "
                f"{reaction.template_smarts or '-'})"
            )
        return None

    @staticmethod
    def __repeats(
        sub_reactants: list[str], co_reactants: set[str]
    ) -> bool:
        """Is one of the co-reactants of the step used again?"""
        return any(
            smiles.canonicalize(si) in co_reactants for si in sub_reactants
        )

    def __apply_template(
        self,
        reaction: tool.Reaction,
        code: str,
        co_reactants: set[str],
    ) -> tool.Reaction | None:
        """Applies the template of the reaction to one of its reactants.

        The result keeps the score and the feasibility of the reaction, as it
        is the same transformation. Only an outcome that uses one of the
        co-reactants again and yields a single other molecule is taken: with
        more than one other molecule, the step is not a substitution of the
        same kind at the same site.
        """
        if not reaction.template_smarts:
            return None
        for outcome in smiles.apply_template(reaction.template_smarts, code):
            if not self.__repeats(outcome, co_reactants):
                continue
            rest = [si for si in outcome if si not in co_reactants]
            if len(rest) != 1 or rest[0] == code:
                continue
            log.info(
                "The tool proposes no step for SMILES=%s, applied the "
                "template %s of the reaction to it: %s",
                code,
                reaction.template,
                ".".join(outcome),
            )
            return tool.Reaction(
                score=reaction.score,
                feasibility=reaction.feasibility,
                smiles=list(outcome),
                policy=reaction.policy,
                template=reaction.template,
                template_smarts=reaction.template_smarts,
            )
        return None

    def __same_transformation(
        self,
        candidate: tool.Reaction,
        product: str,
        rule: tuple[str, str | None] | None,
    ) -> bool:
        """Does the candidate do to its product what the rule describes?

        The template of the candidate may be another one than the template of
        the step, as a template carries the environment of the reaction
        centre and the environment of an intermediate differs. What has to
        agree is the reagent that is consumed again and what the step loses.
        """
        if not rule:
            return False
        reagent, halogen = rule
        codes = [smiles.canonicalize(si) for si in candidate.smiles]
        if reagent not in codes:
            return False
        lost = smiles.atom_counts(product)
        if not lost:
            return False
        lost = dict(lost)
        for code in codes:
            counts = smiles.atom_counts(code)
            if not counts:
                return False
            for symbol, n in counts.items():
                lost[symbol] = lost.get(symbol, 0) - n
        lost = {s: -n for s, n in lost.items() if n != 0}
        if halogen is None:
            return not lost
        return (
            len(lost) == 2
            and lost.get("H") == 1
            and lost.get(halogen) == 1
        )

    def __substitution_rule(
        self, reaction: tool.Reaction, product: str, index: int
    ) -> tuple[str, str | None] | None:
        """Is the reaction a step that can be repeated at the same site?

        Two kinds of step can: the substitution of a halide by a reagent,
        which loses a hydrogen halide, and the addition of a reagent, which
        loses nothing. Returns the reagent and the halogen of the hydrogen
        halide, or the reagent and None for an addition; None when it is
        another kind of reaction, e.g. a condensation. The reactant at the
        given index is the substrate of the step.
        """
        codes = [smiles.canonicalize(si) for si in reaction.smiles]
        if index >= len(codes):
            return None
        counts = smiles.atom_counts(codes[index])
        product_counts = smiles.atom_counts(product)
        if not counts or not product_counts:
            return None
        for i, code in enumerate(codes):
            if i == index:
                continue
            reagent = smiles.atom_counts(code)
            if not reagent:
                continue
            # what the reaction loses: substrate + reagent - product
            lost = dict(product_counts)
            for symbol, n in list(counts.items()) + list(reagent.items()):
                lost[symbol] = lost.get(symbol, 0) - n
            lost = {s: -n for s, n in lost.items() if n != 0}
            if not lost:
                return code, None  # an addition
            halogen = [s for s in lost if s in smiles.HALOGENS]
            if (
                len(lost) == 2
                and len(halogen) == 1
                and lost.get("H") == 1
                and lost[halogen[0]] == 1
            ):
                return code, halogen[0]
        return None

    def __substitute_again(
        self,
        reaction: tool.Reaction,
        rule: tuple[str, str | None] | None,
        substrate: str,
    ) -> tool.Reaction | None:
        """Repeats a substitution or an addition at the same site.

        A template of the retrosynthesis tool describes the environment of
        the reaction centre, so the template of a substitution that gives the
        fully substituted product does not apply to the substrate of the step
        before it, where the site still carries a halogen. The expansion
        policy often proposes no step at all for such an intermediate, as it
        is not isolated and hardly appears in the literature.

        This builds that step from the step at hand instead. A step that
        consumes a reagent and loses a hydrogen halide is a substitution of a
        halide, and it is repeated as long as the substrate still carries one
        of the reagent's groups, which is replaced by the halogen again: the
        stepwise esterification of a phosphorus or sulfur halide, or of an
        acid chloride. A step that loses nothing is an addition, and it is
        repeated by removing one of the reagent's groups, the atom it was
        bound to taking a hydrogen again: the hydroxymethylation of a carbon
        with formaldehyde, for example.
        """
        if not rule:
            return None
        reagent, halogen = rule
        for candidate in smiles.replace_substituent(
            substrate, reagent, halogen
        ):
            if candidate == substrate:
                continue
            log.info(
                "The tool proposes no step for SMILES=%s, the %s is "
                "repeated at the same site: %s",
                substrate,
                f"substitution of {halogen} by {reagent}"
                if halogen
                else f"addition of {reagent}",
                f"{candidate}.{reagent}",
            )
            return tool.Reaction(
                score=reaction.score,
                feasibility=reaction.feasibility,
                smiles=[candidate, reagent],
                policy=reaction.policy,
                template=reaction.template,
                template_smarts=reaction.template_smarts,
            )
        return None

    def __drop_detours(
        self,
        candidates: list[tool.Reaction],
        smiles_code: str,
        expanded_products: frozenset[str],
    ) -> list[tool.Reaction]:
        """Drops reactions that use a product of the current path.

        Such a reaction would make a product a precursor of itself, e.g. when
        a protecting group is added and removed again. The product is then
        built twice and its demand is counted twice, although nothing is
        synthesized in between. If all reactions of a product are dropped,
        the product flow is linked as an input without a provider, as when no
        reaction was found.
        """
        kept: list[tool.Reaction] = []
        dropped: set[str] = set()
        for reaction in candidates:
            used = {
                code
                for code in (
                    smiles.canonicalize(si) for si in reaction.smiles
                )
                if code in expanded_products
            }
            if used:
                dropped.update(used)
            else:
                kept.append(reaction)
        if not dropped:
            return candidates
        self.__count.detours += len(candidates) - len(kept)
        log.info(
            "Ignoring %d reaction(s) for SMILES=%s that use a product of "
            "the current path as a reactant: %s",
            len(candidates) - len(kept),
            smiles_code,
            ", ".join(sorted(dropped)),
        )
        if not kept:
            log.info(
                "All reactions for SMILES=%s would make it a precursor of "
                "itself; no process is generated",
                smiles_code,
            )
        return kept

    def __drop_ring_closures(
        self, candidates: list[tool.Reaction], smiles_code: str
    ) -> list[tool.Reaction]:
        """Drops reactions that build a ring that is available.

        A ring system that exists in the database is linked and
        functionalized, so a reaction that closes it is not a realistic
        route. If all reactions of a product would be dropped, they are kept,
        as the product could not be generated otherwise.
        """
        if not self.skip_available_ring_closures:
            return candidates
        product_rings = set(rings.ring_systems(smiles_code))
        if not product_rings:
            return candidates
        ring_count = rings.ring_count(smiles_code)
        kept: list[tool.Reaction] = []
        dropped: set[str] = set()
        for reaction in candidates:
            # a reaction only builds a ring when the product has more rings
            # than its reactants; otherwise a ring system that differs from
            # the ones of the reactants only belongs to another fused system,
            # as with a cyclic protecting group
            if sum(rings.ring_count(c) for c in reaction.smiles) >= ring_count:
                kept.append(reaction)
                continue
            formed = set(product_rings)
            for code in reaction.smiles:
                formed -= set(rings.ring_systems(code))
            available = [
                f for f in formed if self.ring_availability.is_available(f)
            ]
            if available:
                dropped.update(available)
            else:
                kept.append(reaction)
        if not dropped:
            return candidates
        if not kept:
            log.warning(
                "All reactions for SMILES=%s build the available ring "
                "system(s) %s; they are kept as no other route was proposed",
                smiles_code,
                ", ".join(sorted(dropped)),
            )
            return candidates
        log.info(
            "Ignoring %d reaction(s) for SMILES=%s that build the available "
            "ring system(s) %s",
            len(candidates) - len(kept),
            smiles_code,
            ", ".join(sorted(dropped)),
        )
        return kept

    def __select_variants(
        self,
        candidates: list[tool.Reaction],
        smiles_code: str,
        demoted: set[int] | None = None,
    ) -> list[tool.Reaction]:
        """Selects the variants of a product from the sorted candidates.

        Ring-forming reactions get their own quota, as the scores of the
        ring-forming model and of the general model are not comparable: a
        plausible ring closure can rank below the reactions of the general
        model and would never be built otherwise.
        """
        if self.ring_variants is None:
            selected = candidates[0 : self.max_variants]
            ids = demoted or set()
            selected.sort(
                key=lambda r: (id(r) in ids, -r.score * r.feasibility)
            )
            return selected
        ring = [r for r in candidates if r.policy == tool.RING_POLICY]
        other = [r for r in candidates if r.policy != tool.RING_POLICY]
        selected = other[0 : self.max_variants] + ring[0 : self.ring_variants]
        if ring:
            log.info(
                "Selected %d reaction(s) of the general model and %d "
                "ring-forming reaction(s) for SMILES=%s",
                min(len(other), self.max_variants),
                min(len(ring), self.ring_variants),
                smiles_code,
            )
        ids = demoted or set()
        selected.sort(key=lambda r: (id(r) in ids, -r.score * r.feasibility))
        return selected

    def __init_process(
        self,
        ref_flow: o.Flow,
        reaction: tool.Reaction,
        variant: int,
        product_smiles: str,
        category: str | None,
        level: int,
        steps: int = 1,
        derivative: str | None = None,
    ) -> o.Process:
        score = reaction.score * reaction.feasibility
        name = (
            f"production of {ref_flow.name} | variant {variant} "
            f"| c = {score:.4f}"
        )
        if derivative:
            # it is in the name and not only in a property, as this is not
            # a synthesis of the product but a step of one
            name += " | protecting group"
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
        if steps > 1:
            process.other_properties["Retrosynthesis-Steps"] = steps
            process.description += (
                f" steps={steps} (identical steps merged into this process)"
            )
        if derivative:
            self.__count.derivatives += 1
            process.other_properties["Retrosynthesis-Protecting-Group"] = (
                derivative
            )
            process.description += (
                "\n\nThis reaction takes a derivative of the product apart "
                f"rather than building it: {derivative}. It is a step of a "
                "synthesis and not a synthesis, so its input is the product "
                "itself under another name. It was generated because "
                "protecting_groups is switched on."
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
        expanded_products: frozenset[str] = frozenset(),
    ) -> o.TechFlow | None:
        if p := self.providers.get(smiles_code):
            return p
        if level <= self.max_levels:
            processes = self.build(
                smiles_code,
                category=category,
                level=level,
                expanded_reactions=expanded_reactions,
                expanded_products=expanded_products,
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
        self.__pending_source = None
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
        self.__pending_source = source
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
        renaming.apply_identifiers(flow, info)

        self.ctx.client.put(flow)
        return flow, nil

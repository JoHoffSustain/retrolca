import logging as log
import re
from dataclasses import dataclass
from collections.abc import Callable
from typing import Protocol, cast, override

import olca_ipc as ipc
import olca_schema as o

from . import smiles
from .res import Res, nil, unwrap

# The official openLCA IDs of the quantity types 'mass' and 'chemical amount'.
# see https://github.com/GreenDelta/data/blob/master/refdata/flow_properties.csv
_MASS_ID = "93a60a56-a3c8-11da-a746-0800200b9a66"
_CHEMICAL_AMOUNT_ID = "341fd786-b2ad-4552-a762-5eafcab45dee"

DEFAULT_DQ_SYSTEMS = [
    # the pedigree matrix of the openLCA reference data, by ID and by
    # name, as a database can carry it under either
    "e7ac7cf6-5457-453e-99f9-d889826fffe8",
    "ecoinvent Data Quality System",
]
"""The data quality systems that are looked for when none is given.

The first one that is in the database and fits the entry is taken; a
system of another name is found by the search that follows.
"""


class ProviderSelector(Protocol):
    """Protocol for provider selectors.

    When building process chains and for an input of a chemical a process
    producing that chemical already exists in the database, that process is
    linked as provider for the input. In case there are multiple processes
    producing that chemical, a rule needs to be defined how the linked provider
    is then selected. This is the role of a ProviderSelector then.
    """

    def select(self, providers: list[o.TechFlow]) -> o.TechFlow | None: ...


class DefaultProviderSelector(ProviderSelector):
    """Selects the provider that is linked for an input.

    A market is preferred over a production process, as a market is what
    a consumer of the chemical buys, and the location decides only between
    the processes of the same kind. With `prefer_market` set to False, the
    kind of process and the location count the same, which is how it was
    before.
    """

    def __init__(
        self, preferred_location: str = "GLO", prefer_market: bool = True
    ):
        self.preferred_location = preferred_location
        self.prefer_market = prefer_market

    @override
    def select(self, providers: list[o.TechFlow]) -> o.TechFlow | None:
        if not providers:
            return None
        best: o.TechFlow | None = None
        best_score = 0.0
        for p in providers:
            score = self.__score_of(p)
            if not best or score > best_score:
                best = p
                best_score = score
        return best

    def __score_of(self, p: o.TechFlow) -> float:
        if not p or not p.flow or not p.provider:
            return 0.0
        score = 0.0
        if p.flow.name and p.provider.name:
            name = p.provider.name
            kind = 0.0
            if name.startswith("market for " + p.flow.name) or name.startswith(
                "market group for " + p.flow.name
            ):
                kind = 8
            elif name.startswith(p.flow.name + " production"):
                kind = 5
            elif name.startswith("market for ") or name.startswith(
                "market group for "
            ):
                kind = 4
            # a market is what a consumer of the chemical buys, so it
            # outweighs the location of a process of another kind
            score += kind * 100 if self.prefer_market else kind

        if p.provider.location:
            if p.provider.location == self.preferred_location:
                score += 10
            elif p.provider.location == "GLO":
                score += 5
            elif p.provider.location == "RoW":
                score += 2
        return score


@dataclass
class IpcContext:
    client: ipc.ProtoClient
    mass: o.FlowProperty
    chem_amount: o.FlowProperty
    kg: o.Unit
    mole: o.Unit
    provider_selector: ProviderSelector

    @staticmethod
    def of(
        client: ipc.ProtoClient,
        provider_selector: ProviderSelector | None = None,
    ) -> Res["IpcContext"]:
        mass = client.get(o.FlowProperty, _MASS_ID)
        if not mass:
            return nil, f"Flow property 'Mass' (id={_MASS_ID}) not found"
        if mass.name != "Mass":
            log.warning(
                "The name of the flow property '%s' (id=%s) should be 'Mass'",
                mass.name,
                _MASS_ID,
            )
        if not mass.unit_group or not mass.unit_group.id:
            return nil, "Flow property for 'Mass' does not link a unit group"

        mass_units = client.get(o.UnitGroup, mass.unit_group.id)
        if not mass_units or not mass_units.units:
            return nil, "No valid unit group for mass units found"
        kg = next((u for u in mass_units.units if u.name == "kg"), None)
        if not kg or not kg.is_ref_unit:
            return nil, "'kg' is not the reference unit of mass"

        chem_amount = client.get(o.FlowProperty, _CHEMICAL_AMOUNT_ID)
        if not chem_amount:
            return nil, (
                f"Flow property 'Chemical amount' (id={_CHEMICAL_AMOUNT_ID}) "
                f"not found"
            )
        if chem_amount.name != "Chemical amount":
            log.warning(
                "The name of the flow property '%s' (id=%s) should be "
                "'Chemical amount'",
                chem_amount.name,
                _CHEMICAL_AMOUNT_ID,
            )
        if not chem_amount.unit_group or not chem_amount.unit_group.id:
            return nil, (
                "Flow property for 'Chemical amount' does not link a unit group"
            )
        chem_amount_units = client.get(o.UnitGroup, chem_amount.unit_group.id)
        if not chem_amount_units or not chem_amount_units.units:
            return nil, "No valid unit group for chemical amount units found"
        mole = next(
            (u for u in chem_amount_units.units if u.name == "mol"), None
        )
        if not mole or not mole.is_ref_unit:
            return nil, "'mol' is not the reference unit of chemical amount"

        return (
            IpcContext(
                client=client,
                mass=mass,
                chem_amount=chem_amount,
                kg=kg,
                mole=mole,
                provider_selector=(
                    provider_selector
                    if provider_selector
                    else DefaultProviderSelector()
                ),
            ),
            nil,
        )

    def mass_prop_of(self, flow: o.Flow) -> o.FlowPropertyFactor | None:
        if not flow or not flow.flow_properties:
            return None
        for f in flow.flow_properties:
            if f.flow_property and f.flow_property.id == self.mass.id:
                return f
        return None

    def chem_prop_of(self, flow: o.Flow) -> o.FlowPropertyFactor | None:
        if not flow or not flow.flow_properties:
            return None
        for f in flow.flow_properties:
            if f.flow_property and f.flow_property.id == self.chem_amount.id:
                return f
        return None

    def molar_mass_of(self, flow: o.Flow | o.Ref) -> float | None:
        """Returns the molar mass in g/mol of the flow for this context.

        Returns ``None`` if the respective flow properties for mass and chemical
        amount are not defined in the flow.
        """
        if not flow:
            return None
        if isinstance(flow, o.Ref):
            f = self.client.get(o.Flow, flow.id)
            if not f:
                return None
            flow = f
        if not flow.flow_properties:
            return None

        mass_prop = self.mass_prop_of(flow)
        chem_prop = self.chem_prop_of(flow)
        if not mass_prop or not chem_prop:
            return None
        if mass_prop.is_ref_flow_property:
            return 1000 / cast(float, chem_prop.conversion_factor)
        if chem_prop.is_ref_flow_property:
            return 1000 * cast(float, mass_prop.conversion_factor)
        return None


@dataclass
class FlowIndex:
    data: dict[str, o.Flow]

    @staticmethod
    def of(ctx: IpcContext, flows: list[o.Flow] | None = None) -> "FlowIndex":
        log.info(
            "Build index of chemical products in openLCA with SMILES codes"
        )
        data = {}
        if flows is None:
            flows = ctx.client.get_all(o.Flow)
        for flow in flows:
            if flow.flow_type == o.FlowType.ELEMENTARY_FLOW:
                continue
            code = smiles.of_flow(flow)
            if not code:
                continue
            mm = ctx.molar_mass_of(flow)
            if not mm:
                continue
            data[code] = flow
        log.info("Created index with %d chemical products", len(data))
        return FlowIndex(data)


_CAS_PATTERN = re.compile(r"^0*(\d{2,7})-(\d{2})-(\d)$")


def parse_dq_entry(entry: str | None) -> list[int] | None:
    """The scores of a data quality entry, e.g. `(5;5;5;5;5)`.

    A semicolon, a colon or a comma separates the scores, with or without
    the brackets. None when the entry holds no scores.
    """
    if not entry:
        return None
    raw = entry.strip().strip("()").strip()
    parts = [p.strip() for p in re.split(r"[;:,]", raw) if p.strip() != ""]
    if not parts:
        return None
    try:
        scores = [int(p) for p in parts]
    except ValueError:
        return None
    return scores if all(s > 0 for s in scores) else None


def format_dq_entry(scores: list[int]) -> str:
    """The data quality entry of the given scores, as openLCA writes it."""
    return "(" + ";".join(str(s) for s in scores) + ")"


def dq_system_of(
    client: ipc.ProtoClient,
    scores: list[int],
    system: str | None = None,
) -> o.DQSystem | None:
    """The data quality system that fits the given scores.

    An entry of an exchange means nothing without the system that defines
    what its positions and scores are, so the system has to be in the
    database and the process has to link it. With `system` it is looked up
    by ID or by name. Without one, the systems of `DEFAULT_DQ_SYSTEMS` are
    tried in order, and then every system of the database, so that a
    database that carries the pedigree matrix under another name is served
    as well.
    """
    systems: list[o.DQSystem] = []
    if system:
        systems = _dq_systems_of(client, system)
        if not systems:
            log.warning("Data quality system '%s' not found", system)
            return None
    else:
        for default in DEFAULT_DQ_SYSTEMS:
            systems += [
                s
                for s in _dq_systems_of(client, default)
                if s.id not in {x.id for x in systems}
            ]
        known = {s.id for s in systems}
        systems += [
            s for s in client.get_all(o.DQSystem) if s.id not in known
        ]

    for s in systems:
        indicators = s.indicators or []
        if len(indicators) != len(scores):
            continue
        fits = True
        for indicator, score in zip(
            sorted(indicators, key=lambda i: i.position or 0), scores
        ):
            if len(indicator.scores or []) < score:
                fits = False
                break
        if fits:
            return s
    log.warning(
        "No data quality system in the database has %d indicators with "
        "%d scores; the data quality of the emissions is not set",
        len(scores),
        max(scores),
    )
    return None


def _dq_systems_of(
    client: ipc.ProtoClient, key: str
) -> list[o.DQSystem]:
    """The data quality systems with the given ID or name."""
    found = client.get(o.DQSystem, key)
    if found:
        return [found]
    return [s for s in client.get_all(o.DQSystem) if s.name == key]


PRICE_PROPERTIES = ["Price", "price", "Costs", "costs"]
"""The additional properties of a flow that are read as a price."""

PRICE_PATTERN = re.compile(
    r"price\s*[:=]?\s*([0-9]+(?:[.,][0-9]+)?)", re.IGNORECASE
)
"""How a price is written in the description of a flow.

Both `price: 0.74 EUR2005` and `Price: 0.74 EUR/kg` are read. The price is
per reference unit of the flow.
"""

_NUMBER_PATTERN = re.compile(r"^\s*([0-9]+(?:[.,][0-9]+)?)")

CURRENCY_HINTS = ["eur2005", "eur"]
"""How the currency of the prices is recognised, lower case, no spaces."""


def price_of(flow: o.Flow) -> float | None:
    """The price of a flow per its reference unit, if it documents one.

    An additional property is read first, then the description, which is
    where the price of a chemical usually stays after the costs of the
    exchanges have been deleted.
    """
    props = flow.other_properties or {}
    for key in PRICE_PROPERTIES:
        raw = props.get(key)
        if raw is None:
            continue
        # the value of such a property is the price, with or without the
        # word, e.g. `1.25 EUR/kg`
        value = _price_in(str(raw)) or _price_in(str(raw), keyword=False)
        if value is not None:
            return value
    return _price_in(flow.description or "")


def _price_in(text: str, keyword: bool = True) -> float | None:
    pattern = PRICE_PATTERN if keyword else _NUMBER_PATTERN
    match = pattern.search(text)
    if not match:
        return None
    try:
        value = float(match.group(1).replace(",", "."))
    except ValueError:
        return None
    return value if value > 0 else None


def currency_of(client: ipc.ProtoClient) -> o.Ref | None:
    """The currency the costs are written in.

    The reference currency of the database comes first, as openLCA
    converts the cost of an exchange into it with the conversion factor
    of the currency of that exchange: a cost written in a currency whose
    factor is 0 contributes nothing, which is how the costs of the
    background are kept out of the result (see examples/set_costs.jy).
    Without a reference currency, the currency of the prices is taken by
    its code or its name.
    """
    currencies = list(client.get_all(o.Currency))
    for c in currencies:
        ref = c.ref_currency
        if ref and ref.id and ref.id == c.id:
            return c.to_ref()
    for c in currencies:
        for text in [c.code, c.name]:
            if text and text.lower().replace(" ", "") in CURRENCY_HINTS:
                return c.to_ref()
    if currencies:
        log.warning(
            "No currency of the prices found; the costs are not written. "
            "The database has: %s",
            ", ".join(c.name or "?" for c in currencies),
        )
    else:
        log.warning("The database has no currency; the costs are not written")
    return None


def under(path: str | None, prefix: str | None) -> bool:
    """Is the path the given category path, or below it?

    A prefix match alone is not enough: `Retrosynthesis/Acids` is not the
    category `Retrosynthesis/Acids and bases` nor above it.
    """
    if not prefix:
        return False
    if not path:
        return False
    p = path.strip("/").lower()
    q = prefix.strip("/").lower()
    return p == q or p.startswith(q + "/")


def normalize_cas(cas: str | None) -> str | None:
    """Normalizes a CAS registry number, e.g. `000811-97-2` to `811-97-2`.

    Leading zeros (as used in some databases) and surrounding white space are
    removed. Returns `None` when the value is not a valid CAS number, also
    when its check digit is wrong.
    """
    if not isinstance(cas, str):
        return None
    m = _CAS_PATTERN.match(cas.strip())
    if not m:
        return None
    a, b, check = m.groups()
    digits = (a + b)[::-1]
    total = sum((i + 1) * int(d) for i, d in enumerate(digits))
    if total % 10 != int(check):
        return None
    return f"{int(a)}-{b}-{check}"


def normalize_name(name: str | None) -> str | None:
    if not isinstance(name, str):
        return None
    n = " ".join(name.lower().split())
    return n if n else None


def normalize_formula(formula: str | None) -> str | None:
    if not isinstance(formula, str):
        return None
    f = "".join(formula.split())
    return f if f else None


class Compartment:
    AIR = "air"
    WATER = "water"


# the categories of the elementary flows to which direct emissions are
# mapped; only the unspecified sub-compartments are used
_COMPARTMENT_PATHS = {
    Compartment.AIR: "elementary flows/emission to air/unspecified",
    Compartment.WATER: "elementary flows/emission to water/unspecified",
}


def compartment_of(flow: o.Flow) -> str | None:
    if not flow or not flow.category:
        return None
    path = "/".join(p.strip() for p in flow.category.lower().split("/"))
    for comp, comp_path in _COMPARTMENT_PATHS.items():
        if path == comp_path:
            return comp
    return None


def compartment_path(comp: str) -> str:
    """Returns the category path of new elementary flows of a compartment."""
    if comp == Compartment.AIR:
        return "Elementary flows/Emission to air/unspecified"
    return "Elementary flows/Emission to water/unspecified"


@dataclass
class ElementaryFlowIndex:
    """An index of elementary flows for mapping chemicals to emissions.

    Elementary flows typically have no SMILES codes, but a CAS number, a
    formula, a name, and synonyms. Flows are matched by CAS number first. The
    name and synonyms are only used when the formula matches too. Elementary
    flows that have a SMILES code in their additional properties (e.g. flows
    generated by retrolca) are matched by that code.
    """

    by_cas: dict[tuple[str, str], o.Flow]
    by_name: dict[tuple[str, str], list[o.Flow]]
    by_smiles: dict[tuple[str, str], o.Flow]
    without_formula: int = 0
    """How many indexed flows carry no formula.

    A name only matches when the formula matches as well, so a flow
    without one can be found by its CAS number or its SMILES code but
    never by its name.
    """

    @staticmethod
    def of(
        ctx: IpcContext, flows: list[o.Flow] | None = None
    ) -> "ElementaryFlowIndex":
        idx = ElementaryFlowIndex({}, {}, {})
        if flows is None:
            flows = ctx.client.get_all(o.Flow)
        for flow in flows:
            if flow.flow_type != o.FlowType.ELEMENTARY_FLOW:
                continue
            comp = compartment_of(flow)
            if not comp:
                continue
            mass_prop = ctx.mass_prop_of(flow)
            if not mass_prop or not mass_prop.is_ref_flow_property:
                continue
            idx.put(flow, comp)
        total = len({id(f) for fs in idx.by_name.values() for f in fs})
        log.info(
            "Indexed %d elementary flow(s) for emissions: %d by CAS number, "
            "%d by SMILES code, %d name(s) and synonym(s); a name only "
            "matches together with the formula, and %d flow(s) have none",
            total,
            len(idx.by_cas),
            len(idx.by_smiles),
            len(idx.by_name),
            idx.without_formula,
        )
        return idx

    def put(self, flow: o.Flow, comp: str):
        if not normalize_formula(flow.formula):
            self.without_formula += 1
        cas = normalize_cas(flow.cas)
        if cas and (cas, comp) not in self.by_cas:
            self.by_cas[(cas, comp)] = flow
        code = smiles.of_flow(flow)
        if code:
            self.by_smiles[(code, comp)] = flow
        names = [flow.name]
        if flow.synonyms:
            names.extend(flow.synonyms.split(";"))
        for name in names:
            n = normalize_name(name)
            if not n:
                continue
            self.by_name.setdefault((n, comp), []).append(flow)

    def find(
        self,
        comp: str,
        smiles_code: str | None = None,
        cas_numbers: list[str] | None = None,
        names: list[str] | None = None,
        formula: str | None = None,
    ) -> o.Flow | None:
        flow, _ = self.find_match(comp, smiles_code, cas_numbers, names, formula)
        return flow

    def find_match(
        self,
        comp: str,
        smiles_code: str | None = None,
        cas_numbers: list[str] | None = None,
        names: list[str] | None = None,
        formula: str | None = None,
    ) -> tuple[o.Flow | None, str | None]:
        """Like `find`, but also returns how the flow was matched."""
        if smiles_code and (f := self.by_smiles.get((smiles_code, comp))):
            return f, "SMILES"
        for cas in cas_numbers or []:
            c = normalize_cas(cas)
            if c and (f := self.by_cas.get((c, comp))):
                return f, f"CAS {c}"
        formula = normalize_formula(formula)
        if not formula:
            return None, None
        for name in names or []:
            n = normalize_name(name)
            if not n:
                continue
            for f in self.by_name.get((n, comp), []):
                if normalize_formula(f.formula) == formula:
                    return f, f"name '{name}' + formula {formula}"
        return None, None


@dataclass
class ProviderIndex:
    data: dict[str, o.TechFlow]

    @classmethod
    def of(
        cls,
        ctx: IpcContext,
        flows: list[o.Flow] | None = None,
        accept: Callable[[o.TechFlow], bool] | None = None,
    ) -> "ProviderIndex":
        """Indexes the providers of the chemicals of the database.

        With `accept`, a provider can be excluded from the index, e.g. a
        process that another run has generated. A chemical whose providers
        are all excluded is not in the index, so the builder generates a
        process for it instead of linking one.
        """
        data = {}
        ignored = 0
        provider_idx = cls.__index_providers(ctx.client)
        if flows is None:
            flows = ctx.client.get_all(o.Flow)
        for flow in flows:
            smiles_code = smiles.of_flow(flow)
            if not smiles_code:
                continue
            mm = ctx.molar_mass_of(flow)
            if not mm:
                continue
            providers = provider_idx.get(unwrap(flow.id))
            if not providers:
                continue
            if accept:
                kept = [p for p in providers if accept(p)]
                ignored += len(providers) - len(kept)
                providers = kept
                if not providers:
                    continue
            provider = ctx.provider_selector.select(providers)
            if provider:
                data[smiles_code] = provider
        if ignored:
            log.info(
                "Ignored %d provider(s) of other generated runs", ignored
            )
        return cls(data)

    @staticmethod
    def __index_providers(
        client: ipc.ProtoClient,
    ) -> dict[str, list[o.TechFlow]]:
        provider_idx = {}
        for p in client.get_providers():
            if not p.flow or not p.flow.id:
                continue
            ps = provider_idx.get(p.flow.id)
            if not ps:
                ps = []
                provider_idx[p.flow.id] = ps
            ps.append(p)
        return provider_idx

    def get(self, smiles_code: str) -> o.TechFlow | None:
        return self.data.get(smiles_code)

    def put(self, smiles_code: str, process: o.Process) -> o.TechFlow:
        flow_ref: o.Ref | None = None
        for e in unwrap(process.exchanges):
            if e.is_quantitative_reference:
                flow_ref = e.flow
                break
        provider = o.TechFlow(flow=flow_ref, provider=process.to_ref())
        self.data[smiles_code] = provider
        return provider

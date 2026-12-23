"""Builds a list of chemicals with several retrosynthesis models.

The file is not called queue.py: a module of that name in this folder
shadows the queue module of the standard library for every script that
is started from it, and the libraries below olca-ipc import that one.

Every job in the queue is one model with its own settings, and it writes
to a folder of its own. A job never links what another job generated, so
a chain does not end early in a process of another model and the results
of the models stay comparable.

The builder asks the naming service for the name of every reactant and
product of every process it writes, which is the slowest part of a run
with many variants. NAME_WHILE_BUILDING switches the lookups off, and
the names are then filled in afterwards over the routes that are kept,
with examples/name_flows.py.

Nothing is written into the project folder. The one file the queue
writes is the cache of the names, in the home folder, and only while the
lookups are on. A target that the job already built is skipped, so the
queue can be stopped and started again.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import olca_ipc as ipc

import retrolca as retro

log = logging.getLogger("retrolca.queue")

# ----------------------------------------------------------------- settings

# The chemicals to build, as SMILES code and name.
TARGETS = [
    ("CCCCN1CCCC1=O", "1-butylpyrrolidin-2-one"),
    ("CC(=O)Nc1ccc(O)cc1", "paracetamol"),
]

# The folder of every job. Each one writes to ROOT/<job>/<chemical>.
ROOT = "Retrosynthesis"

# The processes that take the by-products and the generic production, as
# openLCA IDs. Without a balancing process no generated process closes by
# mass, so set it before a run that is meant to be calculated.
BAL_PROCESS = None
GEN_PROCESS = None

# The depth and the number of variants of a job that names none of its
# own, per backend. AiZynthFinder runs locally and costs nothing but
# time, so it can afford more of both; ASKCOS answers over its API, where
# every expansion is a request, so it gets what you are willing to spend.
ZYNTH_LEVELS, ZYNTH_VARIANTS = 4, 4
ASKCOS_LEVELS, ASKCOS_VARIANTS = 2, 3

# The AiZynthFinder configuration and the ASKCOS credentials.
ROOT_DIR = Path(__file__).parent.parent
ZYNTH_CONFIG = ROOT_DIR / "models/config.yml"
ASKCOS_LOGIN = ROOT_DIR / "auth/remote-askcos.json"

# Measure while building how much of the mass that enters each process
# comes from a provider and how much from an input that nothing
# provides, and write the share onto the process as
# Retrosynthesis-Mass-Coverage. The builder knows the provider of every
# input at the moment it links it, so this costs no request of its own;
# switch it off if a run shows otherwise. The same number can be read
# back afterwards with examples/coverage_report.py, which is what to use
# once a chain has been relinked by hand.
MEASURE_COVERAGE = True

# Look the names of the chemicals up while the routes are built. The
# builder asks for the name of every reactant and product of every
# process it writes, so this is the slowest part of a run with many
# variants, and most of what it names is deleted again in the cleanup.
# Switched off, every chemical is named by its SMILES code and the build
# needs no network at all; the names are filled in afterwards over the
# routes that are kept, with examples/name_flows.py.
NAME_WHILE_BUILDING = True

# The cache of the names, used only while the lookups are on. It is kept
# outside the project folder, so that it is not committed and so that it
# survives a fresh checkout, and between runs, so that a restarted queue
# does not look a name up again. None switches the cache off, and the
# queue writes no file.
NAME_CACHE = Path.home() / ".retrolca/names.db"

# The model of a job that asks AiZynthFinder.
AIZYNTH = "aizynth"


@dataclass
class Job:
    """One model with its settings.

    Args:
        model:
            `AIZYNTH` for AiZynthFinder, or a template set of ASKCOS,
            e.g. `retro.AskcosModel.REAXYS`.
        costs:
            Price the inputs that are bought from the background, for a
            screening LCC. The prices are read from the flows.
        biosynthesis:
            Ask the biocatalysis template set of the model, for a
            chemical that is made by fermentation or with enzymes. Only
            for ASKCOS.
        protecting_groups:
            Build the reactions that take a derivative of the product
            apart, e.g. a deprotection, instead of dropping them.
        levels:
            The depth of the chains of this job. When it is not given,
            the job takes what its backend spends by default,
            `ZYNTH_LEVELS` or `ASKCOS_LEVELS`.
        variants:
            The number of variants per chemical of this job,
            `ZYNTH_VARIANTS` or `ASKCOS_VARIANTS` when not given.
        label:
            The name of the folder of this job. Built from the model and
            the settings that are on when it is not given. Give one to
            two jobs that differ only in their depth or variants, as
            those are not part of the name.
    """

    model: str
    costs: bool = False
    biosynthesis: bool = False
    protecting_groups: bool = False
    levels: int | None = None
    variants: int | None = None
    label: str = ""

    def n_levels(self) -> int:
        if self.levels is not None:
            return self.levels
        return ZYNTH_LEVELS if self.model == AIZYNTH else ASKCOS_LEVELS

    def n_variants(self) -> int:
        if self.variants is not None:
            return self.variants
        return ZYNTH_VARIANTS if self.model == AIZYNTH else ASKCOS_VARIANTS

    def name(self) -> str:
        if self.label:
            return self.label
        parts = [self.model]
        if self.biosynthesis:
            parts.append("bio")
        if self.protecting_groups:
            parts.append("pg")
        if self.costs:
            parts.append("costs")
        return "-".join(parts)


# The queue. A setting that is not named is off, so `Job(AIZYNTH)` builds
# without costs, without biosynthesis and without protecting groups.
#
# Which model proposes the better route is rarely clear in advance, and it
# differs from chemical to chemical, so running all of them and comparing
# the chains in openLCA is usually worth it where ASKCOS is available.
JOBS = [
    Job(AIZYNTH),
    Job(retro.AskcosModel.REAXYS),
    Job(retro.AskcosModel.PISTACHIO),
]

# --------------------------------------------------------------------------


def tool_of(job: Job, login: retro.AskcosLogin | None):
    """The retrosynthesis tool of a job."""
    if job.model == AIZYNTH:
        if job.biosynthesis:
            log.warning(
                "%s: AiZynthFinder has no biocatalysis policy; the setting "
                "is ignored",
                job.name(),
            )
        # "auto": RingBreaker for a ring that the database does not have,
        # the general policy otherwise
        return retro.ZynthTool(ZYNTH_CONFIG, policies="auto")
    assert login, "no ASKCOS login"
    return retro.AskcosClient(
        login, model=job.model, biosynthesis=job.biosynthesis
    )


def built_by(builder, code: str, own: str) -> bool:
    """Did this job already build this chemical?

    A provider in the background database does not count: a chemical that
    can be bought is still built by the queue, as the point of the run is
    the route and not the link.
    """
    p = builder.providers.get(code)
    if not p or not p.provider:
        return False
    category = p.provider.category or ""
    return category == own or category.startswith(own + "/")


def run(
    ctx: retro.IpcContext,
    job: Job,
    login,
    naming: retro.NamingService | None,
) -> tuple[int, int, int]:
    """Builds every target with one job. Returns built, skipped, failed."""
    own = f"{ROOT}/{job.name()}"
    log.info(
        "=== %s: %d target(s) into %s, %d level(s), %d variant(s) ===",
        job.name(),
        len(TARGETS),
        own,
        job.n_levels(),
        job.n_variants(),
    )
    built = skipped = failed = 0
    tool = tool_of(job, login)
    try:
        builder = retro.ProcessBuilder(
            ctx,
            tool,
            max_levels=job.n_levels(),
            max_variants=job.n_variants(),
            costs=job.costs,
            coverage=MEASURE_COVERAGE,
            protecting_groups=job.protecting_groups,
            gen_process=GEN_PROCESS,
            bal_process=BAL_PROCESS,
            naming=naming,
            own_category=own,
            generated_root=ROOT,
        )
        for code, name in TARGETS:
            if built_by(builder, code, own):
                log.info("%s: %s is already built; skipped", job.name(), name)
                skipped += 1
                continue
            try:
                builder.build(code, name, category=f"{own}/{name}")
                built += 1
            except Exception as err:  # noqa: BLE001
                # one target must not stop the queue, whatever went wrong
                log.error("%s: %s failed: %s", job.name(), name, err)
                failed += 1
    finally:
        close = getattr(tool, "close", None)
        if close:
            close()
    return built, skipped, failed


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    ctx, err = retro.IpcContext.of(
        ipc.Client(),
        provider_selector=retro.DefaultProviderSelector(
            preferred_location="RER", prefer_market=True
        ),
    )
    assert ctx, err

    login = None
    if any(j.model != AIZYNTH for j in JOBS):
        login = retro.AskcosLogin.from_file(ASKCOS_LOGIN)

    naming: retro.NamingService | None = None
    if NAME_WHILE_BUILDING:
        naming = retro.CIR()
        if NAME_CACHE:
            NAME_CACHE.parent.mkdir(parents=True, exist_ok=True)
            naming = retro.CachingNamingService(NAME_CACHE, naming)
    else:
        log.info(
            "The names are not looked up; every chemical is named by its "
            "SMILES code. Run examples/name_flows.py over the routes that "
            "are kept."
        )

    results = []
    try:
        for job in JOBS:
            results.append((job, run(ctx, job, login, naming)))
    finally:
        close = getattr(naming, "close", None)
        if close:
            close()

    log.info("=== queue done ===")
    for job, (built, skipped, failed) in results:
        log.info(
            "%-24s %d built, %d skipped, %d failed",
            job.name(),
            built,
            skipped,
            failed,
        )


if __name__ == "__main__":
    main()

"""Names the chemicals that a build without a naming service left unnamed.

A build with `naming=None` names every chemical by its SMILES code, which
needs no network and is the fast way to generate many variants of a route.
This script fills the names in afterwards, over the routes that are kept:
a flow whose name is still its own SMILES code is looked up, and the name
it gets is carried into the processes and the reaction sources that quote
it.

Run it after the cleanup and before the costing, as the chemicals that are
deleted there do not have to be looked up at all.
"""

import logging
from pathlib import Path

import olca_ipc as ipc

import retrolca as retro

log = logging.getLogger("retrolca.naming")

# ----------------------------------------------------------------- settings

# The category to look under. Without it every flow of the database is
# read, which is slow on a database with a background in it.
CATEGORY = "Retrosynthesis"

# The cache of the names. It is kept outside the project folder, so that
# it is not committed and so that it survives a fresh checkout, and
# between runs, so that a name is not looked up again.
NAME_CACHE = Path.home() / ".retrolca/names.db"

# Logs what would be written, without writing it. Run it like this first.
DRY_RUN = True

# --------------------------------------------------------------------------


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    ctx, err = retro.IpcContext.of(ipc.Client())
    assert ctx, err

    NAME_CACHE.parent.mkdir(parents=True, exist_ok=True)
    naming = retro.CachingNamingService(NAME_CACHE, retro.CIR())
    try:
        report = retro.name_smiles_named_flows(
            ctx, naming, category=CATEGORY, dry_run=DRY_RUN
        )
    finally:
        naming.close()

    if DRY_RUN:
        log.info("DRY RUN, nothing was written")
    log.info("%s", report)
    if report.unresolved:
        log.info(
            "The naming service did not resolve %d chemical(s); they keep "
            "their SMILES code as their name:",
            len(report.unresolved),
        )
        for code in report.unresolved:
            log.info("  %s", code)


if __name__ == "__main__":
    main()

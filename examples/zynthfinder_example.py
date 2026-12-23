import logging
from pathlib import Path

import olca_ipc as ipc

import retrolca as retro

# Price the inputs that the generated processes buy from the background,
# for a screening life cycle costing. The price is read from the flow, so
# the background flows have to document one.
COSTS = False

# Measure while building how much of the mass that enters each
# process comes from a provider, and write the share onto the process
# as Retrosynthesis-Mass-Coverage. It costs no request of its own.
COVERAGE = True

# The category this run writes to. With it, the builder does not link
# what a run of another retrosynthesis model generated, so that the
# results of two models stay comparable.
CATEGORY = "Retrosynthesis/aizynth/Inbox"


def main():
    logging.basicConfig(level=logging.INFO)
    config = Path(__file__).parent.parent / "models/config.yml"
    # "auto": RingBreaker + USPTO for molecules with a ring, USPTO otherwise
    tool = retro.ZynthTool(config, policies="auto")
    ctx, _ = retro.IpcContext.of(ipc.Client())
    assert ctx
    builder = retro.ProcessBuilder(
        ctx,
        tool,
        max_levels=3,
        max_variants=2,
        gen_process="83083965-4104-4c87-88af-bc200b6a520c",
        bal_process="4ad86534-aba4-3106-ac12-81e322834704",
        costs=COSTS,
        coverage=COVERAGE,
        own_category=CATEGORY,
    )
    builder.build(
        "CCCCN1CCCC1=O",
        "1-butylpyrrolidin-2-one",
        category=CATEGORY,
    )


if __name__ == "__main__":
    main()

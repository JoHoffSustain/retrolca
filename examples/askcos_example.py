import logging as log
from pathlib import Path

import olca_ipc as ipc

import retrolca as retro

# The template set that answers. Pass it explicitly: without a model the
# client uses Pistachio.
MODEL = retro.AskcosModel.REAXYS

# Set this for a chemical that is made by fermentation or with enzymes,
# e.g. lactic acid from glucose. The biocatalysis set of the model is
# asked, reaxys_biocatalysis instead of reaxys, as the reactions of such a
# route are in that set and not in the general one.
BIOSYNTHESIS = False

# Price the inputs that the generated processes buy from the background,
# for a screening life cycle costing. The price is read from the flow, so
# the background flows have to document one.
COSTS = False

# The category this run writes to. It carries the model, so that the
# results of two models can be compared in openLCA, and the builder does
# not link what a run of another model generated.
CATEGORY = f"ASKCOS/{MODEL}/Inbox"


def main():
    log.basicConfig(
        level=log.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    login = retro.AskcosLogin.from_file(
        Path(__file__).parent.parent / "auth/remote-askcos.json"
    )

    ctx, err = retro.IpcContext.of(ipc.Client())
    assert ctx, err

    with retro.AskcosClient(
        login, model=MODEL, biosynthesis=BIOSYNTHESIS
    ) as tool:
        builder = retro.ProcessBuilder(
            ctx,
            tool,
            max_variants=2,
            max_levels=2,
            costs=COSTS,
            own_category=CATEGORY,
        )
        builder.build(
            "CCCCN1CCCC1=O",
            name="1-butylpyrrolidin-2-one",
            category=CATEGORY,
        )


if __name__ == "__main__":
    main()

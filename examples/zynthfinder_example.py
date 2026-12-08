import logging
from pathlib import Path

import olca_ipc as ipc

import retrolca as retro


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
    )
    builder.build(
        "CCCCN1CCCC1=O",
        "1-butylpyrrolidin-2-one",
        category="Retrosynthesis/Inbox",
    )


if __name__ == "__main__":
    main()

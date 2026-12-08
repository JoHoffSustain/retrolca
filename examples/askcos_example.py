import logging as log
from pathlib import Path

import olca_ipc as ipc

import retrolca as retro


def main():
    log.basicConfig(
        level=log.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    login = retro.AskcosLogin.from_file(
        Path(__file__).parent.parent / "auth/remote-askcos.json"
    )

    ctx, err = retro.IpcContext.of(ipc.Client())
    assert ctx, err

    # the template set that ASKCOS should ask; without it the client
    # cannot say which model produced a result
    model = retro.AskcosModel.REAXYS

    with retro.AskcosClient(login, model=model) as tool:
        builder = retro.ProcessBuilder(
            ctx,
            tool,
            max_variants=2,
            max_levels=2,
        )
        builder.build(
            "CC(=O)Nc1ccc(O)cc1",
            name="paracetamol",
            category=f"ASKCOS/{model}/Inbox",
        )


if __name__ == "__main__":
    main()

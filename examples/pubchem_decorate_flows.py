"""Decorate openLCA product flows with PubChem data.

This example enriches the chemical product flows of an openLCA database
with information from PubChem: the SMILES codes that `retrolca` needs to
link a flow, the InChI, the synonyms and, when the flow has no molar mass
yet, the flow property `Chemical amount`.

The collected information is written to a JSON file as well, which can be
applied to another database with `LOAD = True`. That only works for a
database derived from the same background, as the flows are looked up by
their ID; for any other database, collect the information again.
"""

import logging as log
from pathlib import Path

import olca_ipc as ipc

import retrolca as retro
import retrolca.pubchem as pub

# The category path of the flows to decorate: every product flow whose
# category path contains this text is taken up. Start narrow, as every
# flow costs a request to PubChem.
IN_PATH = "manufacture of chemicals and chemical products"

# Where the collected information is stored, and read from with LOAD.
DUMP = Path(__file__).parent.parent / "pubchem_deco.json"

# Apply the information of an earlier run from DUMP instead of asking
# PubChem. Only for a database with the same flow IDs.
LOAD = False


def main():
    log.basicConfig(
        level=log.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    client = ipc.Client()
    ctx, err = retro.IpcContext.of(client)
    if err:
        print(f"Failed to load context: {err}")
        return
    assert ctx

    if LOAD:
        if not DUMP.exists():
            print(f"There is no dump to load: {DUMP}")
            return
        pub.load_decorations(ctx, DUMP)
        return

    # A flow that was checked before but still has neither a SMILES code
    # nor a molar mass is checked again, so this can simply be run again
    # after flows were added or renamed. With retry_failed=False, only the
    # flows that were never checked are taken up.
    pub.IpcFlowDecorator(ctx).try_all(in_path=IN_PATH, retry_failed=True)
    pub.dump_decorations(ctx, DUMP)


if __name__ == "__main__":
    main()

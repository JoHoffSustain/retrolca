"""Export openLCA chemical product flows to a CSV file.

This script exports chemical products for which mass, chemical amount, and a
SMILES code are defined. It writes both the declared molar mass and the molar
mass calculated from the SMILES code so these values can be compared.
"""

import csv
from pathlib import Path

import olca_ipc as ipc

from retrolca import oipc, smiles

# Written outside the project folder, so that an export of a database is
# not committed with the code.
OUT_PATH = Path.home() / "retrolca_chemical_flows.csv"


def main() -> None:
    client = ipc.Client()
    ctx, err = oipc.IpcContext.of(client)
    if err:
        print(f"ERROR: {err}")
        return
    assert ctx

    flow_idx = oipc.FlowIndex.of(ctx)
    out_path = OUT_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Flow",
                "UUID",
                "Mass - declared [kg]",
                "Chemical amount - declared [mol]",
                "Molar mass - declared [g/mol]",
                "SMILES",
                "Molar mass - from SMILES [g/mol]",
            ]
        )

        for code, flow in flow_idx.data.items():
            mm_decl = ctx.molar_mass_of(flow)
            mm_calc = smiles.mol_weight(code)
            assert flow.flow_properties
            mass_prop = next(
                prop
                for prop in flow.flow_properties
                if prop.flow_property and prop.flow_property.id == oipc._MASS_ID
            )
            chem_prop = next(
                prop
                for prop in flow.flow_properties
                if prop.flow_property
                and prop.flow_property.id == oipc._CHEMICAL_AMOUNT_ID
            )
            w.writerow(
                [
                    flow.name,
                    flow.id,
                    mass_prop.conversion_factor,
                    chem_prop.conversion_factor,
                    mm_decl,
                    code,
                    mm_calc,
                ]
            )


if __name__ == "__main__":
    main()

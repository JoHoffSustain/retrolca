"""Reports how much of each generated chain has a background behind it.

An input of a generated process that has no provider contributes no
upstream burden, so the result is biased low by exactly what is missing
behind it, silently and with nothing in the result to mark it. This
script reports, per chain, how much of the boundary mass is grounded,
which inputs are open, and how much mass each of them carries.

Run it over the finished chains, after the cleanup and the relinking:
which provider an input ended up with is the whole input of this
calculation, and that is only settled once the variants that lost are
gone.

Read the gap list, not only the percentage. Two chains at the same
coverage can be in completely different shape, and the reason a gap is
open decides what to do about it.
"""

import logging

import olca_ipc as ipc

import retrolca as retro

log = logging.getLogger("retrolca.coverage")

# ----------------------------------------------------------------- settings

# The category of a job, e.g. the folder a queue wrote. Every category
# directly under it is read as one chain.
ROOT = "Retrosynthesis/aizynth"

# What the build ran with. An open input on a process at that depth was
# cut off by the setting rather than by ignorance, and is reported as
# 'depth'. Leave it None to attribute nothing to the depth.
MAX_LEVELS = 5

# Also count the carbon atoms of the target whose origin reaches a
# grounded flow. It costs a maximum common substructure per input and is
# an approximation; the mass coverage is the number to read first.
SKELETAL = False

# How many open inputs to list per chain.
WORST = 5

# Write the measured completeness into the data quality entry of the
# processes, in place of the flat worst case the builder writes.
WRITE_DQ = False

# Reports what would be written without writing it. Only WRITE_DQ writes
# at all; without it this script is read-only.
DRY_RUN = True

# --------------------------------------------------------------------------


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    ctx, err = retro.IpcContext.of(ipc.Client())
    assert ctx, err

    categories = retro.chain_categories(ctx, ROOT)
    if not categories:
        log.warning("No chain found under '%s'", ROOT)
        return
    log.info("%d chain(s) under '%s'", len(categories), ROOT)

    results = []
    for category in categories:
        result = retro.coverage_of(
            ctx, category, max_levels=MAX_LEVELS, skeletal=SKELETAL
        )
        results.append((category, result))
        if WRITE_DQ:
            n = retro.apply_dq_entry(ctx, category, result, dry_run=DRY_RUN)
            log.info("  data quality entry of %d process(es)", n)

    results.sort(key=lambda r: r[1].mass_coverage)
    log.info("--- coverage, worst first ---")
    for category, result in results:
        log.info("%s", result)
        for gap in result.worst(WORST):
            log.info(
                "    %-44s %9.4g kg  %-16s %s",
                gap.flow[:44],
                gap.mass,
                gap.reason,
                gap.remedy(),
            )
        if result.unpriced_units:
            log.info(
                "    %d input(s) were not a mass and were skipped: %s",
                len(result.unpriced_units),
                ", ".join(result.unpriced_units[:5]),
            )

    grounded = sum(r.grounded_mass for _, r in results)
    openm = sum(r.open_mass for _, r in results)
    total = grounded + openm
    log.info(
        "--- %d chain(s), %.1f%% of the boundary mass grounded over all ---",
        len(results),
        100 * grounded / total if total else 100.0,
    )
    if WRITE_DQ and DRY_RUN:
        log.info("DRY RUN, no data quality entry was written")


if __name__ == "__main__":
    main()

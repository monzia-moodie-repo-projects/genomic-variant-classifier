"""Conformal prediction subpackage: from-scratch numpy, no external dependency.

Modules
-------
scores      nonconformity scores -- Least Ambiguous set-valued Classifier (LAC),
            Adaptive Prediction Sets (APS), Regularized APS (RAPS)
split       split conformal, and the finite-sample conformal_quantile used by
            every other module here
mondrian    class-conditional (Mondrian) conformal -- coverage per class rather
            than on average, which is what marginal coverage hides
grouped     group-level conformal: the group is the exchangeable unit and the output an
            assignment region over its members (exact projections and count image)
group_calibration
            group-aware calibration: the declared biological group is the calibration
            unit; hierarchical conformal prediction (HCP), random member, group
            maximum, group fraction and the two class-conditional targets, with exact
            masses
rank_policy the one rank authority: which order statistic an alpha selects, under a
            declared and versioned alpha policy
coverage    coverage and efficiency diagnostics
calibrate   conformal calibration of a completed run: the group contract, the
            historical row replay and the forensic inspection
ordinal     ordinal conformal for the American College of Medical Genetics and
            Genomics / Association for Molecular Pathology five-tier scale;
            every prediction set is a CONTIGUOUS interval of adjacent tiers
risk_control
            risk-controlling prediction sets -- bound a CLINICAL risk such
            as the pathogenic false-negative rate at a chosen level and a
            chosen confidence, where every other module here bounds
            miscoverage instead

Every module on disk must appear in the import below and in __all__.
tests/unit/test_conformal_package_exports.py enforces that by walking this
directory and asserting each module is reachable as a package attribute. The
list went stale twice -- once for calibrate, once for ordinal -- because nothing
connected "a file exists here" to "its name appears on that line". Now something
does, and adding a submodule without exporting it turns the suite red.
"""
from . import (  # noqa: F401
    calibrate,
    coverage,
    group_calibration,
    grouped,
    mondrian,
    ordinal,
    rank_policy,
    risk_control,
    scores,
    split,
)

__all__ = [
    "calibrate",
    "coverage",
    "group_calibration",
    "grouped",
    "mondrian",
    "ordinal",
    "rank_policy",
    "risk_control",
    "scores",
    "split",
]

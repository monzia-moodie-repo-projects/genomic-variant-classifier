#!/usr/bin/env python
"""run_conformal_calibration.py -- conformal calibration of a completed run, or a forensic inspection of a legacy file.

Set ax (2026-11-30, owner rulings 410b9765 and 3bebb5f6). Two separate requests, two separate outputs:

* `--run-dir` calibrates a COMPLETED run's bound split predictions (the selected score). The split role and the purpose
  are declared, with no default: `--purpose historical_replay --replay-of <result>` (any role), `method_development`
  (the val split) or `final_heldout_claim --exposure-record <json>` (test or holdout, unexposed). Writes
  conformal_calibration_summary.json and conformal_calibration_report.md through the scientific writer.
* `--inspect-unbound` inspects a legacy UNBOUND parquet file whose columns are named, under a declared `--scope`.
  Writes conformal_forensic_inspection.json and .md through the forensic writer; never a calibration summary.
* `--substrate` (the pre-ax spelling that sent an unbound file to the scientific path) is refused.

`--alpha` is kept as the text written and parsed by the rank authority (set cd, CONFORMAL-RANK-NUMERIC-POLICY-1):
decimal text with one to six places under decimal-micro-v1 (the default), or, with `--rank-policy legacy-binary64-v1`,
the historical binary64 evaluation, for an explicit historical replay only.

THE CALIBRATION UNIT (set cd, CONFORMAL-CALIBRATION-UNIT-MISMATCH-1, owner rulings 0f7f6db1 and 9e4b64f3). Only a
historical replay runs the row-ranked procedure. Every other purpose declares a group contract, with no default:
`--grouping`, `--member-identity`, `--sampling-target` and `--group-method` (plus `--beta` for group-fraction-v1,
`--selection-seed` for a random-member method, and optionally `--class-method` with `--class-target`), and the group
membership as a JSON object {source_observation_id: group} in `--group-manifest`.

AUROC is printed as descriptive; it is not a gate. The Markdown is rendered from the JSON text written, and the console
lines are printed from that same written JSON, so the console, the JSON and the Markdown report the same numbers.

Examples:
  python scripts/run_conformal_calibration.py --run-dir outputs/run16/full --role val \
      --purpose method_development --alpha 0.1 --cal-frac 0.5 --seed 42 \
      --grouping canonical_component --member-identity source_observation \
      --sampling-target new_group_uniform_member --group-method group-hcp-member-v1 \
      --group-manifest outputs/run16/component_manifest.json --outdir outputs/conformal_run16_val

  python scripts/run_conformal_calibration.py --run-dir outputs/run16/full --role test \
      --purpose historical_replay --replay-of "conformal demo 2026-05" --outdir outputs/conformal_run16_replay

  python scripts/run_conformal_calibration.py \
      --inspect-unbound outputs/ablation_run15/full/test_predictions.parquet \
      --score-col ensemble_prob --label-col label --group-col gene_symbol --stratum-col consequence \
      --scope "reproduce the 2026-05 methods demonstration's threshold" --outdir outputs/conformal_forensic_run15
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Support both package and direct-script execution.
try:
    from genomic_variant_classifier.conformal import calibrate as CAL
    from genomic_variant_classifier.conformal import rank_policy as RP
    from genomic_variant_classifier.evaluation.prediction_artifacts import IncompleteRunError
    from genomic_variant_classifier.evaluation.split_identity import SPLIT_ROLES
    from genomic_variant_classifier.prediction_contract import ContractError
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from genomic_variant_classifier.conformal import calibrate as CAL
    from genomic_variant_classifier.conformal import rank_policy as RP
    from genomic_variant_classifier.evaluation.prediction_artifacts import IncompleteRunError
    from genomic_variant_classifier.evaluation.split_identity import SPLIT_ROLES
    from genomic_variant_classifier.prediction_contract import ContractError

SCIENTIFIC_ONLY = ("role", "purpose", "replay_of", "exposure_record")
CONTRACT = ("grouping", "member_identity", "sampling_target", "group_method", "beta", "selection_seed", "class_method",
            "class_target", "group_manifest")
FORENSIC_ONLY = ("score_col", "label_col", "group_col", "stratum_col", "scope")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Conformal calibration of a completed run, or a forensic inspection.")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", help="a COMPLETED run directory: its bound split predictions are calibrated")
    source.add_argument("--inspect-unbound", metavar="PARQUET", help="a legacy unbound file, inspected forensically")
    source.add_argument("--substrate", help="refused: an unbound file is not scientific input (use --inspect-unbound)")
    ap.add_argument("--role", choices=sorted(SPLIT_ROLES), help="with --run-dir: the split (required)")
    ap.add_argument("--purpose", choices=sorted(CAL.PURPOSES), help="with --run-dir: the declared purpose (required)")
    ap.add_argument("--replay-of", help="with --purpose historical_replay: the result being reproduced")
    ap.add_argument("--exposure-record", help="with --purpose final_heldout_claim: a split exposure record (JSON)")
    ap.add_argument("--score-col", help="with --inspect-unbound: the score column (required)")
    ap.add_argument("--label-col", help="with --inspect-unbound: the label column (required)")
    ap.add_argument("--group-col", help="with --inspect-unbound: the gene column (required)")
    ap.add_argument("--stratum-col", help="with --inspect-unbound: an optional stratum column")
    ap.add_argument("--scope", help="with --inspect-unbound: the methodological scope (required)")
    ap.add_argument("--alpha", default="0.1", help="decimal text, one to six places (kept as written)")
    ap.add_argument("--rank-policy", choices=(RP.DECIMAL_MICRO_V1, RP.LEGACY_BINARY64_V1), default=RP.DECIMAL_MICRO_V1,
                    help="legacy-binary64-v1 only for the explicit replay of a historical result")
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--small-group-rule", choices=("pooled_fallback", "classwise"), default="pooled_fallback")
    ap.add_argument("--min-group", type=int, default=50)
    ap.add_argument("--grouping", choices=CAL.GROUPINGS, help="group contract: what the group identities are")
    ap.add_argument("--member-identity", help="group contract: the member identity (source_observation)")
    ap.add_argument("--sampling-target", help="group contract: the coverage target the method serves")
    ap.add_argument("--group-method", help="group contract: the group calibration method")
    ap.add_argument("--beta", help="group contract: tolerated uncovered fraction (group-fraction-v1 only)")
    ap.add_argument("--selection-seed", type=int, help="group contract: random-member selection seed")
    ap.add_argument("--class-method", help="group contract: an optional class method")
    ap.add_argument("--class-target", help="group contract: the class method's target")
    ap.add_argument("--group-manifest", help="JSON object {source_observation_id: group}")
    ap.add_argument("--outdir", required=True)
    return ap


def _console(doc: dict) -> None:
    print(f"AUROC (descriptive): {CAL._f(doc['auroc'])} -- {doc['auroc_use']}")
    if doc.get("procedure") == CAL.GROUP_PROCEDURE:
        th = doc["group_conformal"]["threshold"]
        prof = doc["group_conformal"]["evaluation"]["coverage_profile"]
        print(f"Group calibration ({th['method']}, target {th['sampling_target']}): threshold "
              f"{CAL._f(th['threshold'])} ({th['state']}); required mass {th['target_mass_exact']} of finite mass "
              f"{th['finite_mass_exact']} over {th['contributing_groups']} groups")
        print(f"Coverage: row-weighted {CAL._exact(prof['row_weighted'])}; group-member {CAL._exact(prof['group_member'])}"
              f"; group-all {CAL._exact(prof['group_all'])}")
        for r in doc["class_conformal"]["per_class"]:
            print(f"Class {r['target_class']}: {r['statement']}")
    else:
        split = doc["split_conformal"]
        c = split["coverage"]
        print(f"Split conformal (row-historical-replay-v1): threshold {CAL._f(split['threshold'])} ({split['state']}); "
              f"marginal coverage {CAL._f(c['marginal_coverage'])} (target {CAL._f(c['target'])})")
        for r in doc["mondrian"]["per_class"]:
            print(f"Mondrian class {r['target_class']}: {r['threshold_kind']} (source {r['threshold_source']}, "
                  f"{r['eligible_calibration_units']} calibration units); coverage {CAL._f(r['observed_coverage'])} "
                  f"on {r['evaluation_support']}")
    print(f"{doc['disclaimer']}.")


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    if a.substrate:
        print(f"REFUSED: unbound_scientific_input: {a.substrate} is not scientific input; a forensic inspection is "
              "requested explicitly with --inspect-unbound and --scope")
        return 2
    misplaced = [n for n in ((FORENSIC_ONLY + (CONTRACT if a.purpose == "historical_replay" else ())) if a.run_dir
                             else SCIENTIFIC_ONLY + CONTRACT) if getattr(a, n) is not None]
    if misplaced:
        print(f"REFUSED: argument_not_applicable: {['--' + n.replace('_', '-') for n in misplaced]} do not apply to "
              f"{'--run-dir' if a.run_dir else '--inspect-unbound'}")
        return 2
    if a.run_dir and (a.role is None or a.purpose is None):
        print("REFUSED: split_use_undeclared: --run-dir requires --role and --purpose (there is no default split)")
        return 2
    try:
        alpha = (RP.LegacyBinary64Alpha(float(a.alpha)) if a.rank_policy == RP.LEGACY_BINARY64_V1
                 else RP.DecimalAlpha.parse(a.alpha))
        method = CAL.CalibrationMethod(alpha=alpha, cal_frac=a.cal_frac, seed=a.seed,
                                       small_group_rule=a.small_group_rule, min_group=a.min_group)
        if a.run_dir:
            exposure = (None if a.exposure_record is None
                        else CAL.SplitExposureRecord.from_json_bytes(Path(a.exposure_record).read_bytes()))
            contract = groups = None
            if a.purpose != "historical_replay":
                contract = CAL.CalibrationContract(a.grouping, a.member_identity, a.sampling_target, a.group_method,
                                                   a.beta, a.selection_seed, a.class_method, a.class_target)
                if a.group_manifest is None:
                    print("REFUSED: group_manifest_required: --group-manifest names the {source_observation_id: group} "
                          "JSON object")
                    return 2
                groups = json.loads(Path(a.group_manifest).read_text(encoding="utf-8"))
            print(f"Calibrating the {a.role} split of {a.run_dir} for {a.purpose} ...")
            res = CAL.calibrate_completed_run(a.run_dir, role=a.role, purpose=a.purpose, replay_of=a.replay_of,
                                              exposure=exposure, method=method, contract=contract, groups=groups)
            json_path, md_path = CAL.write_calibration_result(res, a.outdir)
        else:
            if None in (a.score_col, a.label_col, a.group_col):
                print("REFUSED: invalid_columns: --inspect-unbound names --score-col, --label-col and --group-col")
                return 2
            columns = CAL.ForensicColumns(score=a.score_col, label=a.label_col, group=a.group_col,
                                          stratum=a.stratum_col)
            print(f"Forensic inspection of the unbound file {a.inspect_unbound} (not calibrated evidence) ...")
            res = CAL.inspect_unbound_substrate(a.inspect_unbound, columns=columns, scope=a.scope or "",
                                                method=method)
            json_path, md_path = CAL.write_forensic_inspection(res, a.outdir)
    except IncompleteRunError as e:
        print(f"NOT A VERIFIED COMPLETED RUN: {e}")
        return 2
    except CAL.CalibrationRefused as e:
        print(f"REFUSED: {e}")
        return 2
    except (ContractError, ValueError, RuntimeError, OSError) as e:
        print(f"ERROR: {e}")
        return 2
    print(f"WROTE: {json_path}")
    print(f"WROTE: {md_path}")
    _console(json.loads(json_path.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

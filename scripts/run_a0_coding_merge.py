"""A0-1 blind-coding merge: agreement, unsealing of the groups, class shares and the plan-3.5 verdict (CPU).

Inputs: an official A0-1 run (``--a0-run``: ``coding_sheet.csv``, ``user_subset.csv``, ``sealed_groups.csv``,
``summary.json``), Claude's codes for all panels and the user's codes for the subset (both tracked under
``docs/a0/coding/``). Rules (plan 3.4 / 3.5): M counts as its dominant class; on the user subset the user's code
replaces Claude's; the coding conclusion is drawn on DDAD; the KITTI peer-group (b) I4 median comes from the
A0-1 summary. Claude's codes are auxiliary, so shares are also reported for each rater alone.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.eval import a0_precheck as a0  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

GROUPS = ("failure", "control", "control_fallback")


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def shares(hashes, cls):
    c = Counter(cls[h] for h in hashes)
    n = len(hashes)
    return {"frames": n, "counts": {k: c.get(k, 0) for k in a0.CODE_CLASSES},
            "share": {k: (c.get(k, 0) / n if n else float("nan")) for k in a0.CODE_CLASSES}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a0-run", required=True, help="official A0-1 run directory")
    ap.add_argument("--claude-codes", default="docs/a0/coding/a0_claude_codes_102.csv")
    ap.add_argument("--user-codes", default="docs/a0/coding/a0_user_codes_26.csv")
    ap.add_argument("--name", default="a0_coding_merge_dev")
    args = ap.parse_args()
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    a0_run = Path(args.a0_run).resolve()
    m_in = json.loads((a0_run / "manifest.json").read_text(encoding="utf-8"))
    if m_in.get("status") != "completed":
        raise SystemExit(f"{a0_run} is not a completed run")
    f_claude, f_user = (REPO / args.claude_codes).resolve(), (REPO / args.user_codes).resolve()
    files = [a0_run / n for n in ("manifest.json", "summary.json", "coding_sheet.csv", "user_subset.csv",
                                  "sealed_groups.csv")] + [f_claude, f_user]
    inputs = {str(p): sha256_file(p) for p in files}

    sheet = {r["hash"]: r["dataset"] for r in read_csv(a0_run / "coding_sheet.csv")}
    subset = {r["hash"] for r in read_csv(a0_run / "user_subset.csv")}
    claude = {r["hash"]: r for r in read_csv(f_claude)}
    user = {r["hash"]: r for r in read_csv(f_user)}
    if set(claude) != set(sheet) or len(claude) != len(read_csv(f_claude)):
        raise SystemExit("Claude's codes must cover every panel of the coding sheet exactly once")
    if set(user) != subset:
        raise SystemExit("the user's codes must cover exactly the user subset")
    for codes in (claude, user):
        for h, r in codes.items():
            if r["dataset"] != sheet[h]:
                raise SystemExit(f"{h}: dataset differs from the coding sheet")
    a0_summary = json.loads((a0_run / "summary.json").read_text(encoding="utf-8"))
    i4_b = float(a0_summary["kitti_i4"]["group_b"]["group_median"]["I4"])

    run_dir = make_run_dir(REPO / paths["outputs_root"], args.name)
    rc = {"stage": "a0_coding_merge", "a0_run": str(a0_run),
          "a0_run_manifest_sha256": inputs[str(a0_run / "manifest.json")],
          "claude_codes": str(f_claude), "user_codes": str(f_user),
          "rules": "M -> dominant class; user code replaces Claude code on the subset; verdict on DDAD failure group"}
    dump_yaml(rc, run_dir / "config.yaml")
    manifest = build_manifest(run_name=args.name, argv=sys.argv, config=rc, repo_root=REPO)
    status = "failed"
    try:
        # The groups are read only after both code sets have been loaded and checked.
        sealed = {r["hash"]: r for r in read_csv(a0_run / "sealed_groups.csv")}
        if set(sealed) != set(sheet):
            raise RuntimeError("sealed groups do not match the coding sheet")
        cl = {h: a0.effective_class(r["primary"], r["dominant"]) for h, r in claude.items()}
        us = {h: a0.effective_class(r["primary"], r["dominant"]) for h, r in user.items()}
        final = {h: us.get(h, cl[h]) for h in cl}

        sub = sorted(subset)
        agreement = {
            "items": len(sub),
            "primary_exact": sum(claude[h]["primary"].strip().upper() == user[h]["primary"].strip().upper()
                                 for h in sub) / len(sub),
            "effective": sum(cl[h] == us[h] for h in sub) / len(sub),
            "kappa_effective": a0.cohen_kappa([cl[h] for h in sub], [us[h] for h in sub]),
            "confusion_claude_user": {f"{a}->{b}": n for (a, b), n in
                                      sorted(Counter((cl[h], us[h]) for h in sub).items())},
            "effective_by_dataset": {d: {"items": len(hs), "agree": sum(cl[h] == us[h] for h in hs)}
                                     for d in ("ddad", "kitti")
                                     for hs in [[h for h in sub if sheet[h] == d]]},
            "effective_by_group": {g: {"items": len(hs), "agree": sum(cl[h] == us[h] for h in hs)}
                                   for g in GROUPS
                                   for hs in [[h for h in sub if sealed[h]["group"] == g]] if hs},
        }
        tables = {}
        for label, cls, pool in (("final", final, sorted(final)), ("claude_only", cl, sorted(cl)),
                                 ("user_only", us, sub)):
            tables[label] = {d: {g: shares([h for h in pool if sheet[h] == d and sealed[h]["group"] == g], cls)
                                 for g in GROUPS
                                 if any(sheet[h] == d and sealed[h]["group"] == g for h in pool)}
                             for d in ("ddad", "kitti")}
        ddad_fail = tables["final"]["ddad"]["failure"]["share"]
        verdict = a0.a0_1_verdict(ddad_fail["R"], ddad_fail["G"], i4_b)
        with open(run_dir / "merged_codes.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["hash", "dataset", "group", "scene", "frame", "claude_class", "user_class", "final_class",
                        "claude_primary", "claude_dominant", "claude_sub", "user_primary", "user_dominant",
                        "user_sub"])
            for h in sorted(final):
                c, u, s = claude[h], user.get(h, {}), sealed[h]
                w.writerow([h, sheet[h], s["group"], s["scene"], s["frame"], cl[h], us.get(h, ""), final[h],
                            c["primary"], c["dominant"], c["sub"], u.get("primary", ""), u.get("dominant", ""),
                            u.get("sub", "")])
        summary = {"a0_run": str(a0_run), "agreement": agreement, "tables": tables,
                   "a0_1_verdict": {"ddad_failure_share_R": ddad_fail["R"], "ddad_failure_share_G": ddad_fail["G"],
                                    "kitti_group_b_I4_median": i4_b, "verdict": verdict}}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        status = "completed"
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
    print(run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

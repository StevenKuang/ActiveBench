"""Merge the campaign reports of one external method, keeping every scheduled slot."""
import csv
import json
from math import isfinite
from statistics import mean, stdev

from activebench.configuration import write_json

SCORES = ("coverage_percent", "psnr", "ssim", "lpips")


def group_rows(folder, identity, scene, levels, method):
    """Match by identity and key. Never zip an arbitrary report to the schedule."""
    output = folder / "report/results.json"
    if not output.is_file():
        return {}
    data = json.loads(output.read_text())
    rows = data.get("rows", [])
    if (data.get("schema") != "activebench_campaign_results_v1"
            or data.get("recipe_identity") != identity or data.get("offline_backend") != "gsplat"
            or not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows)
            or data.get("denominator") != len(levels) or len(rows) != len(levels)
            or {r.get("condition") for r in rows} != set(levels)
            or any((r.get("scene"), r.get("method"), r.get("seed")) != (scene, method, 0) for r in rows)):
        raise ValueError(f"Report does not match the frozen campaign: {output}")
    return {r["condition"]: r for r in rows}


def _row(slot, name, path, raw):
    row = dict(slot, method=name, campaign=str(path),
               acquisition=raw.get("acquisition", "pending"),
               offline_reconstruction=raw.get("offline_reconstruction", "pending"),
               evaluation_error=(raw.get("regional_eval_error") or raw.get("native_eval_error")
                                 or raw.get("native_evaluation_failure")),
               failure=next((raw[k] for k in ("failure", "block_reason", "unsupported_reason",
                                              "status_error", "eval_error", "metrics_error") if raw.get(k)), None))
    cov = raw.get("coverage_observed_frac")
    values = (cov, raw.get("psnr"), raw.get("ssim"), raw.get("lpips"))
    row["valid"] = (row["acquisition"] == row["offline_reconstruction"] == "completed"
                    and raw.get("qualification") == "qualified" and raw.get("comparable") is True
                    and not row["failure"] and raw.get("coverage_status") == "completed"
                    and all(type(v) in (float, int) and isfinite(v) for v in values) and 0 <= cov <= 1)
    if row["valid"]:
        row.update(zip(SCORES, (100 * cov, *values[1:])))
    else:
        row.update(dict.fromkeys(SCORES))
        if raw and not row["failure"]:
            row["failure"] = "unqualified or missing scores"
    return row


def summarize(rows, passes):
    """Equal weight for each pass with valid scores, as in the released table."""
    valid = [r for r in rows if r["valid"]]
    result = dict(total=len(rows), valid=len(valid), passes=[], metrics={},
                  evaluation_errors=sum(bool(r.get("evaluation_error")) for r in rows))
    for p in range(1, passes + 1):
        block = [r for r in valid if r["pass_number"] == p]
        means = {k: mean(r[k] for r in block) if block else None for k in SCORES}
        result["passes"].append(dict(pass_number=p, valid=len(block),
                                     total=sum(r["pass_number"] == p for r in rows), means=means))
    for k in SCORES:
        scores = [p["means"][k] for p in result["passes"] if p["valid"]]
        result["metrics"][k] = dict(mean=mean(scores) if scores else None,
                                    sd=stdev(scores) if len(scores) >= 2 else None,
                                    valid_passes=len(scores))
    return result


def report(root, plan, frozen):
    name = next(iter(plan["methods"]))
    outputs = {}
    for (p, scene), (path, identity) in frozen.items():
        rows = group_rows(root / path, identity, scene, plan["levels"], name)
        outputs[p, scene] = path, rows
    records = []
    for slot in plan["slots"]:
        path, rows = outputs[slot["pass_number"], slot["scene"]]
        raw = rows.get(slot["level"], {})
        row = _row(slot, name, path, raw)
        if not raw:
            # A stopped group can have acquisition receipts before it has scores.
            key = f"{slot['scene']}__{slot['level']}__s0__{name}"
            status = root / path / "cells" / key / "status.json"
            if status.is_file():
                state = json.loads(status.read_text())
                row.update(acquisition=state.get("acquisition", "pending"),
                           offline_reconstruction=state.get("offline_reconstruction", "pending"),
                           failure=state.get("failure") or state.get("offline_failure") or state.get("block_reason"))
        records.append(row)
    summary = summarize(records, plan["passes"])
    summary.update(method=name, scenes=plan["scenes"], levels=plan["levels"])
    temporary = root / "results.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(root / "results.csv")
    write_json(root / "summary.json", summary)
    return summary

#!/usr/bin/env python3
"""Recompute the aggregate columns of Table 1 from the released per-flight scores."""

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

SCORES = Path(__file__).resolve().parents[1] / "results" / "paper.csv"
METHODS = {
    "random": "Random walk", "fisherrf": "FisherRF", "activegs": "ActiveGS",
    "activegamer": "ActiveGAMER", "magician": "MAGICIAN", "gavis": "GAVIS",
    "trace": "TRACE", "r3con": "R3CON", "raum": "RAUM",
}
SCENES = ("apartment_1", "mp3d_17DRP5sb8fy", "skokloster-castle",
          "interior_0007", "interior_0044", "interior_0637")
LEVELS = ("d0", "d1", "d2", "d3")
PASSES = ("1", "2", "3")
METRICS = ("psnr", "ssim", "lpips", "coverage", "native_psnr", "native_refined_psnr")
SECONDS = ("moving_s", "thinking_s", "refused_s")


def read_scores(path=SCORES):
    """Check all 648 slots, including flights without scores, before filtering."""
    expected = set(product(METHODS, SCENES, LEVELS, PASSES))
    rows = []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["method", "scene", "level", "rep", "valid", *METRICS, *SECONDS]:
            raise ValueError("unexpected paper.csv columns")
        for row in reader:
            slot = tuple(row[key] for key in ("method", "scene", "level", "rep"))
            if slot not in expected:
                raise ValueError(f"duplicate or unknown slot {slot}")
            expected.remove(slot)
            if None in row or None in row.values() or row["valid"] not in ("0", "1"):
                raise ValueError(f"invalid record for {slot}")
            row["valid"] = row["valid"] == "1"
            for key in METRICS + SECONDS:
                required = row["valid"]
                if key == "native_psnr":
                    required &= row["method"] not in ("random", "magician", "r3con")
                if key == "native_refined_psnr":
                    required &= row["method"] == "raum"
                if bool(row[key]) != required:
                    raise ValueError(f"unexpected availability of {key} for {slot}")
                value = float(row[key]) if required else None
                if required and (not isfinite(value) or (key in SECONDS and value < 0)):
                    raise ValueError(f"invalid {key} for {slot}")
                row[key] = value
            rows.append(row)
    if expected:
        raise ValueError(f"missing {len(expected)} paper slots")
    return rows


def summarize(rows):
    valid = [row for row in rows if row["valid"]]
    result = {"total": len(rows), "valid": len(valid)}
    for metric in METRICS:
        passes = []
        for rep in PASSES:
            scores = [row[metric] for row in valid if row["rep"] == rep and row[metric] is not None]
            if scores:
                passes.append(mean(scores))
        result[metric] = mean(passes) if passes else None
        result[metric + "_sd"] = stdev(passes) if len(passes) >= 2 else None
    moving = sum(row["moving_s"] for row in valid)
    overhead = sum(row["thinking_s"] + row["refused_s"] for row in valid)
    result["W"] = overhead / moving if moving else None
    result["moving_s"] = moving / len(valid) if valid else None
    return result


def rounded(value, digits):
    """Match the leaderboard's half-up rounding after removing floating point noise."""
    unit = Decimal(1).scaleb(-digits)
    return Decimal(str(round(value, 9))).quantize(unit, rounding=ROUND_HALF_UP)


def display(s, key, digits, spread=False):
    if s[key] is None:
        return "-"
    text = str(rounded(s[key], digits))
    if spread and s[key + "_sd"] is not None:
        text += f" ± {rounded(s[key + '_sd'], digits)}"
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(prog="activebench results" if argv is not None else None, description=__doc__)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--level", choices=LEVELS)
    args = parser.parse_args(argv)
    rows = read_scores()
    selected = [r for r in rows if (not args.scene or args.scene == r["scene"])
                and (not args.level or args.level == r["level"])]
    print("ActiveBench  |  saved flight scores  |  " + (args.scene or "all scenes")
          + "  |  " + (args.level or "all levels"))
    print("Method       Valid    Common PSNR    SSIM   LPIPS   Coverage %   Native  Refined     W   Move s")
    for key, label in METHODS.items():
        if args.method and args.method != key:
            continue
        s = summarize([r for r in selected if r["method"] == key])
        count = f"{s['valid']}/{s['total']}"
        print(f"{label:12} {count:5} {display(s, 'psnr', 2, True):>14} "
              f"{display(s, 'ssim', 3):>7} {display(s, 'lpips', 3):>7} "
              f"{display(s, 'coverage', 1, True):>12} {display(s, 'native_psnr', 2):>8} "
              f"{display(s, 'native_refined_psnr', 2):>8} {display(s, 'W', 2):>6} "
              f"{display(s, 'moving_s', 0):>7}")
    print("PSNR in dB. ± is the sample SD across passes. Native is the map at 300 s.")


if __name__ == "__main__":
    main()

"""CPU checks for the reader's first command."""

import csv
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "paper_results.py"
spec = importlib.util.spec_from_file_location("paper_results", SCRIPT)
paper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)


def test_paper_table_and_missing_flights():
    text = subprocess.check_output([sys.executable, "-IS", str(SCRIPT)], cwd=ROOT.parent, text=True)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    assert "RAUM 72/72 21.09 ± 0.16 0.709 0.368 59.1 ± 1.5 15.96 17.84 0.12 266" in lines
    assert "GAVIS 66/72 13.55 ± 0.25 0.445 0.610 25.8 ± 0.9 10.64 - 11.72 23" in lines
    rows = paper.read_scores()
    assert len(rows) == 648
    missing = [row for row in rows if not row["valid"]]
    assert len(missing) == 6 and all(row["method"] == "gavis" for row in missing)
    assert paper.summarize(missing)["psnr"] is None
    assert paper.summarize(missing)["W"] is None


def test_equal_pass_weight_and_pooled_seconds():
    def flight(rep, score, moving):
        return dict.fromkeys(paper.METRICS, score) | dict(
            rep=rep, valid=True, moving_s=moving, thinking_s=1, refused_s=2)
    result = paper.summarize([flight("1", 0, 0), flight("1", 4, 2), flight("2", 6, 8)])
    assert result["psnr"] == 4
    assert result["psnr_sd"] == pytest.approx(8 ** 0.5)
    assert result["W"] == pytest.approx(0.9)


@pytest.mark.parametrize("error", ["duplicate", "omission", "nonfinite", "missing", "invented"])
def test_corrupt_table_rejected(error, tmp_path):
    with paper.SCORES.open() as stream:
        header, *rows = list(csv.reader(stream))
    if error == "duplicate":
        rows[-1] = rows[0]
    elif error == "omission":
        rows.pop()
    elif error == "invented":
        next(row for row in rows if row[4] == "0")[5] = "0"
    else:
        rows[0][5] = "nan" if error == "nonfinite" else ""
    target = tmp_path / "table.csv"
    with target.open("w") as stream:
        csv.writer(stream).writerows([header, *rows])
    with pytest.raises(ValueError):
        paper.read_scores(target)

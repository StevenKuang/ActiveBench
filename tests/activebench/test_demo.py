"""The offline recording must open without setting up a benchmark machine."""

import base64
import json
from pathlib import Path
import subprocess
import sys

import pytest

from activebench import demo

ROOT = Path(__file__).resolve().parents[2]


def test_demo_from_a_checkout_needs_only_python(tmp_path):
    output = tmp_path / "Apartment D3.html"
    # Isolated Python, no site packages and no working-directory imports.
    subprocess.run([sys.executable, "-BIS", ROOT / "scripts/demo.py",
                    "--no-browser", "--output", output], cwd=tmp_path, check=True)
    html = output.read_text(encoding="utf-8")
    assert html == demo.page()
    assert "import * as Playback from \"data:text/javascript;base64," in html
    assert "script src=" not in html and "https://" not in html
    assert "/* recording */" not in html
    payload = html.split('<script type="application/json" id="recording">', 1)[1].split("</script>", 1)[0]
    run = json.loads(payload)["runs"][0]
    assert run["episode"] == "apartment_1/d3" and run["method"] == "RAUM"
    assert run["t_end"] == 300 and len(run["frames"]) == 3000
    assert base64.b64decode(run["rgb"])[4:8] == b"ftyp"
    assert len(run["moments"]) == 6
    for i, _, preview in run["moments"]:
        assert run["frames"][i]["index"] == i
        assert base64.b64decode(preview)[8:12] == b"WEBP"
    for pair in run["results"]["renders"].values():
        assert len(pair) == 2 and pair[0] != pair[1]
    assert {"native_at_deadline", "common_offline", "coverage_percent"} <= run["results"].keys()


def test_replay_chunks_and_poses_share_the_capture_index():
    data = demo.viewer_root() / "apartment"
    run = json.loads((data / "manifest.json").read_text())["runs"][0]
    chunks = run["points"]["chunks"]
    assert len(chunks) == len(run["frames"])
    offset = 0
    previous = -1
    for i, (frame, chunk) in enumerate(zip(run["frames"], chunks)):
        assert previous < frame["time"] < run["t_end"]
        assert abs(frame["time"] - i / 10) < 0.1
        assert len(frame["c2w"]) == 16
        assert chunk["offset"] == offset
        offset += (15 * chunk["count"] + 3) // 4 * 4
        previous = frame["time"]
    assert offset == (data / run["points"]["bin"]).stat().st_size
    assert sum(bool(track.get("person")) for track in run["distractors"]) == 4
    assert run["goals"] and all(0 <= g["start"] < g["end"] <= run["t_end"] for g in run["goals"])


def test_open_and_refresh_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    opened = []
    monkeypatch.setattr(demo.webbrowser, "open", opened.append)
    demo.main([])
    target = tmp_path / "activebench/Apartment-D3.html"
    assert target.is_file() and opened == [target.as_uri()]
    demo.main(["--no-browser"])
    assert len(opened) == 1


def test_explicit_export_is_non_destructive(tmp_path):
    target = tmp_path / "flight.html"
    target.write_text("already here")
    with pytest.raises(SystemExit) as exc:
        demo.main(["--no-browser", "--output", str(target)])
    assert exc.value.code == 2
    assert target.read_text() == "already here"

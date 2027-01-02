"""Read the benchmark's small status files. No frames, model loads or GPU queries."""
import csv
import json
from pathlib import Path
import shutil
import sys
import threading
import time

import yaml

from activebench.configuration import safe_name

PAUSE = ".pause"
ACTIVE = ("Flying", "Scoring", "Native")


def _phase(state):
    acquisition = state.get("acquisition")
    offline = state.get("offline_reconstruction")
    native = state.get("native_final_evaluation")
    if acquisition == "running":
        return "Flying"
    if acquisition in (None, "pending", "planned"):
        return "Pending"
    if acquisition != "completed" or state.get("comparable") is False:
        return "Failed"
    if offline == "running":
        return "Scoring"
    if offline in ("failed", "blocked_acquisition") or native == "failed":
        return "Failed"
    if native == "running":
        return "Native"
    return "Evaluated" if offline == "completed" else "Captured"


class Progress:
    """Share one view of the roster between the terminal and the optional browser."""

    def __init__(self, root, plan):
        self.root = Path(root)
        self.name = safe_name(next(iter(plan["methods"])))
        self.passes = plan["passes"]
        self.rows = []
        self.files = {}
        self.stamps = {}
        self.scores = {}
        for slot in plan["slots"]:
            p, scene, level = slot["pass_number"], safe_name(slot["scene"]), safe_name(slot["level"])
            group = f"{scene}__{'all' if len(plan['levels']) > 1 else level}"
            cell = f"{scene}__{level}__s0__{self.name}"
            status = self.root / f"pass-{int(p)}" / group / "cells" / cell / "status.json"
            row = dict(pass_number=p, scene=scene, level=level, phase="Pending", captured=False)
            self.rows.append(row)
            self.files.setdefault((p, scene), []).append((status, row))

    @classmethod
    def open(cls, root):
        """Validate an on-disk roster without importing the method or reading its code."""
        from activebench.bench import LEVELS, SCENES, schedule
        try:
            plan = yaml.safe_load((root / "plan.yaml").read_text())
            scenes, levels, passes = plan["scenes"], plan["levels"], plan["passes"]
            if (plan["schema_version"] != 1 or len(plan["methods"]) != 1
                    or type(passes) is not int or not 1 <= passes <= len(plan["slots"])
                    or not scenes or not levels or not set(scenes) <= set(SCENES)
                    or not set(levels) <= set(LEVELS)
                    or len(plan["slots"]) != len(scenes) * len(levels) * passes
                    or schedule(scenes, levels, passes) != plan["slots"]):
                raise ValueError("Invalid benchmark schedule")
            return cls(root, plan)
        except (KeyError, TypeError, yaml.YAMLError) as exc:
            raise ValueError(f"Invalid benchmark plan in {root}") from exc

    def changed(self, path):
        try:
            stat = path.stat()
        except FileNotFoundError:
            return False
        stamp = stat.st_ino, stat.st_mtime_ns, stat.st_size
        if self.stamps.get(path) == stamp:
            return False
        self.stamps[path] = stamp
        return True

    def read(self, group=None):
        # The CLI polls only the four cells of the current group, once a second.
        # The CSV is replaced atomically by the validated group report reader.
        csv_path = self.root / "results.csv"
        if self.changed(csv_path):
            with csv_path.open(newline="", encoding="utf-8") as file:
                self.scores = {(int(r["pass_number"]), r["scene"], r["level"]): r
                               for r in csv.DictReader(file) if r["valid"] == "True" or r["failure"]}
            group = None
        for key in (self.files if group is None else [group]):
            for path, row in self.files[key]:
                score = self.scores.get((*key, row["level"]))
                if score:
                    valid = score["valid"] == "True"
                    row.update(phase="Scored" if valid else "Failed", captured=score["acquisition"] == "completed",
                               coverage=float(score["coverage_percent"]) if valid else None,
                               psnr=float(score["psnr"]) if valid else None,
                               warning=bool(score["evaluation_error"]))
                elif self.changed(path):
                    state = json.loads(path.read_text())
                    row.update(phase=_phase(state), captured=state.get("acquisition") == "completed")
        return dict(method=self.name, passes=self.passes, rows=self.rows, total=len(self.rows),
                    captured=sum(r["captured"] for r in self.rows),
                    valid=sum(r["phase"] == "Scored" for r in self.rows),
                    failed=sum(r["phase"] == "Failed" for r in self.rows),
                    evaluated=sum(r["phase"] == "Evaluated" for r in self.rows),
                    pause=(self.root / PAUSE).is_file())

    def page(self, *, live=False):
        from activebench.demo import viewer_root
        assets = viewer_root()
        template = (assets / "benchmark.html").read_text(encoding="utf-8")
        style = (assets / "flight.css").read_text(encoding="utf-8")
        data = json.dumps(self.read(), allow_nan=False).replace("<", "\\u003c")
        return (template.replace("/* viewer.css */", style)
                .replace("/* live */false", json.dumps(live)).replace("/* data */null", data))


class Terminal:
    """Track flights separately from evaluation, which runs after each scene."""

    def __init__(self, root, plan):
        self.progress = Progress(root, plan)
        self.display = sys.stderr.isatty()
        self.stage = None
        self.started = None
        self.group = None

    def __enter__(self):
        if self.display:
            from tqdm import tqdm
            data = self.progress.read()
            self.latest = data
            options = dict(total=data["total"], dynamic_ncols=True, smoothing=0, leave=False,
                           bar_format="{desc} {n_fmt}/{total_fmt} |{bar}| {percentage:3.0f}% [{elapsed}]")
            self.flights = tqdm(desc="Flown    ", initial=data["captured"], **options)
            self.scores = tqdm(desc="Evaluated", initial=data["valid"] + data["evaluated"], **options)
            self.line = tqdm(total=0, bar_format="{desc}", dynamic_ncols=True, leave=False)
        return self

    def __exit__(self, *exc):
        if self.display:
            self.line.close()
            self.scores.close()
            self.flights.close()
            print(self.counts(self.latest), flush=True)

    @staticmethod
    def counts(data):
        return (f"Flown {data['captured']}/{data['total']} · "
                f"Evaluated {data['valid'] + data['evaluated']}/{data['total']} · "
                f"Valid {data['valid']} · Failed {data['failed']}")

    def refresh(self):
        data = self.progress.read(self.group)
        active = next((r for r in data["rows"] if r["phase"] in ACTIVE), None)
        p, scene = self.group
        stage = f"P{p}/{data['passes']} · {scene}"
        if active:
            stage += f" {active['level'].upper()} · {active['phase']}"
        if stage != self.stage:
            self.stage, self.started = stage, time.monotonic()
        if active:
            minutes, seconds = divmod(int(time.monotonic() - self.started), 60)
            stage += f" {minutes:02d}:{seconds:02d}"
        if data["pause"]:
            stage = "Pausing · " + stage
        if self.display:
            self.latest = data
            self.flights.n = data["captured"]
            self.flights.refresh()
            self.scores.n = data["valid"] + data["evaluated"]
            self.scores.refresh()
            width = max(1, shutil.get_terminal_size().columns - 1)
            message = f"{stage} · Valid {data['valid']} · Failed {data['failed']}"
            self.line.set_description_str((message if len(message) <= width else stage)[:width])
        else:
            print(f"{stage} · {self.counts(data)}", flush=True)

    def follow(self, group, task):
        self.group = group
        self.refresh()
        if not self.display:
            return task()
        stop = threading.Event()

        def watch():
            while not stop.wait(1):
                try:
                    self.refresh()
                except (OSError, ValueError, csv.Error):
                    # Reading progress never owns or interrupts a flight.
                    continue

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        try:
            return task()
        finally:
            stop.set()
            thread.join()

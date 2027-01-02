"""Replay the recorded Apartment D3 flight in a browser. Works offline."""

import argparse
import base64
import json
import os
from pathlib import Path
import tempfile
import webbrowser


def viewer_root():
    checkout = Path(__file__).resolve().parents[2] / "webdemo"
    if (checkout / "flight.html.in").is_file():
        return checkout

    from importlib.metadata import PackageNotFoundError, distribution
    try:
        package = distribution("activebench")
    except PackageNotFoundError:
        raise FileNotFoundError("The offline replay needs the webdemo folder from the checkout.") from None
    for item in package.files or ():
        if item.match("share/activebench/webdemo/flight.html.in"):
            return package.locate_file(item).parent
    raise FileNotFoundError("The installed ActiveBench package is missing the Web Viewer.")


def page(data=None):
    """Inline the same player for a saved flight or the bundled example."""
    root = viewer_root()
    data = data or root / "apartment"

    def encoded(path):
        return base64.b64encode(path.read_bytes()).decode("ascii")

    doc = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    run = doc["runs"][0]
    run["points"]["bin"] = encoded(data / "points.bin")
    run["rgb"] = encoded(data / "rgb.mp4")
    run["moments"] = [[i, name, encoded(data / f"at_{i}.webp")] for i, name in run["moments"]]
    run.pop("distractors", None)
    if "results" in run:
        run["results"]["renders"] = {
            view: [encoded(data / f"{name}_{view}.webp") for name in ("native", "common")]
            for view in run["results"]["views"]
        }
    return render(doc)


def render(doc):
    """Use one player layout. Only the local live page can fetch updates."""
    root = viewer_root()
    run = doc["runs"][0]
    script = (root / "flight.js").read_text(encoding="utf-8")
    shared = "data:text/javascript;base64," + base64.b64encode((root / "playback.js").read_bytes()).decode()
    script = script.replace('"./playback.js"', json.dumps(shared))
    html = (root / "flight.html.in").read_text(encoding="utf-8")
    if run.get("live"):
        html = html.replace("base-uri 'none'", "connect-src 'self'; base-uri 'none'")
        html = html.replace("Opening the recorded flight…", "Waiting for a published frame…")
    if "results" not in run:
        start = html.index('<dialog id="scores"')
        html = html[:start] + html[html.index("</dialog>", start) + len("</dialog>"):]
    return (html.replace("/* viewer.css */", (root / "flight.css").read_text(encoding="utf-8"))
            .replace("/* viewer.js */", script)
            .replace("/* recording */", json.dumps(doc, separators=(",", ":")).replace("<", r"\u003c")))


def view(argv=None):
    return main(argv, prog="activebench view", recording=True)


def main(argv=None, *, prog="activebench demo", recording=False):
    parser = argparse.ArgumentParser(prog=prog, description=(
        "Open the latest recording or use --live in a separate terminal during a flight."
        if recording else __doc__))
    if recording:
        parser.add_argument("flight", nargs="?", type=Path, help="Episode, benchmark directory or RAUM output folder")
        choice = parser.add_mutually_exclusive_group()
        choice.add_argument("--last", action="store_true", help="Latest completed flight (default)")
        choice.add_argument("--live", action="store_true", help="Watch a flight or a benchmark on localhost until Ctrl+C")
        parser.add_argument("--port", type=int, help="Local port for --live (default: choose an unused port)")
        parser.add_argument("--scores", type=Path, help="RAUM score directory if stored separately from this run")
    parser.add_argument("--no-browser", action="store_true", help="Print the HTML path without opening it")
    parser.add_argument("--output", type=Path, metavar="FILE.html",
                        help="Save a portable copy to a new file instead of the local cache")
    args = parser.parse_args(argv)
    try:
        if recording:
            benchmark = args.flight and (args.flight.expanduser() / "plan.yaml").is_file()
            if benchmark and args.scores:
                parser.error("A benchmark directory already contains its scores")
            if args.last and args.flight:
                parser.error("Choose either --last or a flight path")
            if args.port is not None and (not args.live or not 1 <= args.port <= 65535):
                parser.error("--port requires --live and a port between 1 and 65535")
            if args.live:
                if args.output or args.scores:
                    parser.error("Use --output and --scores with a completed flight")
                from activebench.live_view import serve
                return serve(args.flight, port=args.port or 0, browser=not args.no_browser)
        output = args.output.expanduser().absolute() if args.output else None
        if output:
            if output.suffix.lower() != ".html":
                parser.error("--output must end in .html")
            if output.exists():
                parser.error(f"{output} already exists. Choose a new file with --output.")
        name = "Apartment-D3"
        if recording and benchmark:
            from activebench.bench_progress import Progress
            root = args.flight.expanduser().absolute()
            name = "benchmark-" + root.name
            html = Progress.open(root).page()
        elif recording:
            from activebench.flight_view import episode_path, latest_flight, prepare
            from activebench.methods import checkout, directory
            flight = (episode_path(args.flight) if args.flight
                      else latest_flight(directory("OUT", checkout() / "runs")))
            name = "flight-" + (flight.parent.name if flight.name == "episode" else flight.name)
            print(f"Preparing replay from {flight}", flush=True)
            with tempfile.TemporaryDirectory() as work:
                prepare(flight, Path(work), scores=args.scores)
                html = page(Path(work))
        else:
            html = page()
        if output:
            with output.open("x", encoding="utf-8") as file:
                file.write(html)
        else:
            cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "activebench"
            cache.mkdir(parents=True, exist_ok=True)
            output = cache.resolve() / (name + ".html")
            # A second launch cannot leave a half-written page in the browser.
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                pending = Path(temp) / output.name
                pending.write_text(html, encoding="utf-8")
                os.replace(pending, output)
    except ModuleNotFoundError as error:
        if error.name != "PIL":
            raise
        parser.error("Viewing a new flight requires Pillow. Install with python -m pip install -e '.[viewer]'")
    except FileExistsError as error:
        parser.error(f"{error.filename} already exists. Choose a new file with --output.")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Open in your browser: {output}", flush=True)
    if not args.no_browser:
        webbrowser.open(output.as_uri())

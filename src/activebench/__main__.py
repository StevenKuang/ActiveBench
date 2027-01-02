"""Dispatch host tools before importing the simulator and acquisition stack."""
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    action = args[0] if args else None
    flags = args[1:]
    if action == "bench":
        from activebench.bench import main as bench
        return bench(flags)
    if action == "demo":
        from activebench.demo import main as demo
        return demo(flags)
    if action == "view":
        if any(arg.startswith(("--rviz", "--ros", "--diagnostic-images")) for arg in flags):
            from activebench.visualization.__main__ import main as ros_view
            return ros_view([arg for arg in flags if arg != "--ros"])
        from activebench.demo import view
        return view(flags)
    packaged = action == "run" and (flags in (["-h"], ["--help"]) or
                                    any(arg.split("=", 1)[0] == "--method" for arg in flags))
    if action == "results":
        from activebench.methods import checkout
        import runpy
        report = runpy.run_path(str(checkout() / "scripts/paper_results.py"))
        return report["main"](flags)
    if action in ("install", "methods", "check", "scenes", "doctor") or packaged:
        from activebench.methods import main as methods
        return methods(args)

    from activebench.cli import platform_main
    return platform_main(args)


if __name__ == '__main__':
    main()

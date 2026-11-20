"""One-command entry point (works on Windows without `make`).

    python run.py data      # download + cache ACS 2018 for all states
    python run.py pilot     # TabPFN timing pilot
    python run.py tune      # freeze LightGBM params on CA src_val
    python run.py sanity    # S1-S6 gate (writes results/sanity_passed.json)
    python run.py grid      # main experiment grid (resumable)
    python run.py analyze   # stats, tables, figures, demo cache
    python run.py stretch   # exploratory: full-source / categorical LightGBM, H4 sensitivity
    python run.py app       # launch the Streamlit demo
    python run.py all       # data -> sanity -> grid -> analyze
"""
import subprocess
import sys


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd = argv[0]
    if cmd == "data":
        from src.data import download_all
        print(download_all().to_string())
    elif cmd == "pilot":
        from src.pilot import run_pilot
        run_pilot()
    elif cmd == "tune":
        from src.arms_lgb import freeze_lgb_params
        freeze_lgb_params()
    elif cmd == "sanity":
        rc = subprocess.call([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                              "src/sanity.py", "tests"])
        if rc == 0:
            import json
            import time
            from src.config import RESULTS_DIR, config_hash, load_config
            (RESULTS_DIR / "sanity_passed.json").write_text(json.dumps({
                "config_hash": config_hash(load_config()),
                "passed_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
            print("sanity gate PASSED; stamp written")
        return rc
    elif cmd == "grid":
        from src.grid import run_grid
        run_grid(only=argv[1:] or None)
    elif cmd == "analyze":
        from analysis.make_tables import main as tables
        from analysis.make_figs import main as figs
        from analysis.export_demo_cache import main as export
        tables(); figs(); export()
    elif cmd == "stretch":
        from src.stretch import run_stretch
        from analysis.stretch_analysis import main as stretch_tables
        run_stretch(); stretch_tables()
    elif cmd == "app":
        return subprocess.call([sys.executable, "-m", "streamlit", "run", "app/Story.py"])
    elif cmd == "all":
        for step in (["data"], ["sanity"], ["grid"], ["analyze"]):
            rc = main(step)
            if rc:
                return rc
    else:
        print(f"unknown command {cmd!r}\n{__doc__}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)

"""Build the Windows InvestmentAI one-file executable from the existing project."""
import argparse
from pathlib import Path
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile


BOOTSTRAP = '''import sys
BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
ROOT = (Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        / "InvestmentAI") if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
def config_file(name):
    if getattr(sys, "frozen", False):
        beside_exe = Path(sys.executable).resolve().parent / name
        if beside_exe.is_file():
            return beside_exe
    return ROOT / name
if getattr(sys, "frozen", False):
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "stocks.json"):
        if not (ROOT / name).exists():
            shutil.copyfile(BUNDLE_ROOT / name, ROOT / name)
    seed = BUNDLE_ROOT / "seed_data" / "learning.sqlite3"
    db = ROOT / "data" / "learning.sqlite3"
    if seed.exists() and not db.exists():
        db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(seed, db)
    for name in ("config.json", "stocks.json"):
        print(f"Reading {name}: {config_file(name)}", flush=True)
'''


def prepare(project, stage, include_history):
    stage.mkdir(parents=True, exist_ok=True)
    required = ("app.py", "ml_research.py", "historical_validation.py", "dashboard.html", "config.json", "stocks.json")
    for name in required:
        if not (project / name).is_file():
            raise FileNotFoundError(project / name)
    source = (project / "app.py").read_text(encoding="utf-8-sig")
    root_line = "ROOT = Path(__file__).resolve().parent"
    dashboard_path = 'ROOT / "dashboard.html"'
    if source.count(root_line) != 1 or source.count(dashboard_path) != 1:
        raise ValueError("app.py has changed. Check its ROOT and dashboard paths before building.")
    source = source.replace(root_line, BOOTSTRAP, 1)
    source = source.replace(dashboard_path, 'BUNDLE_ROOT / "dashboard.html"', 1)
    for name in ("config.json", "stocks.json"):
        anchor = f"ROOT / '{name}'"
        if source.count(anchor) != 1:
            raise ValueError(f"Cannot locate the {name} settings path in app.py.")
        source = source.replace(anchor, f"config_file('{name}')", 1)
    browser_anchor = "    try:\n        server.serve_forever()"
    if source.count(browser_anchor) != 1:
        raise ValueError("Cannot find the dashboard server startup in app.py.")
    source = source.replace(browser_anchor, '''    if getattr(sys, "frozen", False):
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(
            f"http://127.0.0.1:{options['port']}/dashboard")).start()
    try:
        server.serve_forever()''', 1)
    compile(source, "app.py", "exec")
    (stage / "app.py").write_text(source, encoding="utf-8")
    for name in required[1:]:
        shutil.copy2(project / name, stage / name)
    seed = stage / "seed_data" / "learning.sqlite3"
    original = project / "data" / "learning.sqlite3"
    if include_history and original.is_file():
        seed.parent.mkdir(parents=True, exist_ok=True)
        # SQLite backup includes committed WAL data in a consistent snapshot.
        src = sqlite3.connect(original.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            dst = sqlite3.connect(seed)
            try:
                src.backup(dst)
            finally:
                dst.close()
        finally:
            src.close()
    return seed.exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, help="Output directory, defaults to PROJECT/dist-exe")
    parser.add_argument("--without-history", action="store_true", help="Omit the database snapshot")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Run this build on Windows.")
    project = args.project.resolve()
    output = (args.output or project / "dist-exe").resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="investmentai-build-") as temp:
        temp = Path(temp)
        stage = temp / "stage"
        has_seed = prepare(project, stage, not args.without_history)
        cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
               "--onefile", "--console", "--name", "InvestmentAI",
               "--paths", str(stage), "--distpath", str(output),
               "--workpath", str(temp / "work"), "--specpath", str(temp / "spec")]
        for name in ("dashboard.html", "config.json", "stocks.json"):
            cmd += ["--add-data", f"{stage / name}:." ]
        if has_seed:
            cmd += ["--add-data", f"{stage / 'seed_data' / 'learning.sqlite3'}:seed_data"]
        for package in ("yfinance", "curl_cffi", "tzdata", "certifi"):
            cmd += ["--collect-all", package]
        cmd += ["--copy-metadata", "yfinance", str(stage / "app.py")]
        subprocess.run(cmd, check=True, cwd=stage)
    for name in ("config.json", "stocks.json"):
        destination = output / name
        if not destination.exists():
            shutil.copy2(project / name, destination)
        print(f"Editable settings: {destination}")
    print(f"Built {output / 'InvestmentAI.exe'}")
    print("Runtime files are stored in %LOCALAPPDATA%\\InvestmentAI.")


if __name__ == "__main__":
    main()

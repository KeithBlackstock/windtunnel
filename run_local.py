"""
One command for the full local chain: case → mesh → solve → results → viewer.

    python run_local.py                    # re-run the placed model.stl in case/
    python run_local.py --stl my_fin.stl   # new STL, placed per model_transformations.json
    python run_local.py --no-solve         # mesh only
    python run_local.py --view             # skip the run, just open the viewer

OpenFOAM runs in WSL (tools/run_case.sh); this script only needs the standard
library. Afterwards it serves docs/ locally and opens docs/flow.html. Commit and
push docs/results.json and docs/flow.json to publish the run to the site.
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import json
import subprocess
import sys
import webbrowser

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
DISTRO = "Ubuntu-24.04"


def wsl_path(path):
    """C:\\Users\\x\\file → /mnt/c/Users/x/file."""
    p = Path(path).resolve()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def run_case(stl, solve):
    cmd = ["wsl", "-d", DISTRO, "--exec", "bash", wsl_path(ROOT / "tools" / "run_case.sh")]
    if stl:
        cmd += ["--stl", wsl_path(stl)]
    if not solve:
        cmd.append("--no-solve")
    return subprocess.run(cmd).returncode


def stamp_commit():
    """The run happens in a copy without .git, so record the commit here."""
    results = DOCS / "results.json"
    try:
        data = json.loads(results.read_text())
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip()
    except (OSError, ValueError):
        return
    if sha:
        data["commit"] = sha
        results.write_text(json.dumps(data, indent=2) + "\n")


def serve(port):
    handler = partial(SimpleHTTPRequestHandler, directory=str(DOCS))
    handler.log_message = lambda *a: None
    for p in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"No free port in {port}–{port + 19}.")
    url = f"http://127.0.0.1:{server.server_port}/flow.html"
    print(f"Viewer: {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--stl", help="new STL to place and run (else the placed case/.../model.stl)")
    ap.add_argument("--no-solve", action="store_true", help="mesh only, skip the solver")
    ap.add_argument("--view", action="store_true", help="skip the run, just open the viewer")
    ap.add_argument("--no-open", action="store_true", help="don't serve or open the viewer")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    if args.stl and not Path(args.stl).is_file():
        raise SystemExit(f"STL not found: {args.stl}")

    if not args.view:
        code = run_case(args.stl, not args.no_solve)
        if code != 0:
            sys.exit(code)
        stamp_commit()
    if not args.no_open and not args.no_solve:
        serve(args.port)


if __name__ == "__main__":
    main()

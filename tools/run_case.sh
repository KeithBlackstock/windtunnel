#!/bin/bash
# Full local chain inside WSL: case dicts -> mesh -> solve -> summary -> flow export.
# Normally started by run_local.py; usable directly too:
#
#   bash tools/run_case.sh [--stl /mnt/c/path/model.stl] [--no-solve]
#
# The case runs in a copy on the Linux filesystem ($WORK), which is much faster
# than /mnt/c; docs/results.json and docs/flow.json are copied back to the repo.

REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${WT_VENV:-$HOME/wt-venv}"
WORK="${WT_WORK:-$HOME/wt-run}"

STL=""
SOLVE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --stl) STL="$2"; shift 2 ;;
    --no-solve) SOLVE=0; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

# OpenFOAM's bashrc returns non-zero internally, so source it before set -e.
source /opt/openfoam11/etc/bashrc || true
set -eo pipefail

step() { echo "==> $*"; }

if [ ! -x "$VENV/bin/python" ]; then
  step "Creating Python venv at $VENV"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q numpy trimesh rtree scipy
fi

step "Copying repo to $WORK"
rm -rf "$WORK"
mkdir -p "$WORK"
cp -r "$REPO"/*.py "$REPO"/model_transformations.json "$REPO"/case "$REPO"/tools "$REPO"/docs "$WORK"/
cd "$WORK"

step "Writing case dictionaries"
if [ -n "$STL" ]; then
  # Applies the saved placement in model_transformations.json (no gizmo).
  "$VENV/bin/python" openfoam_case.py --stl "$STL" --dicts-only
  cp case/constant/triSurface/model.stl "$REPO/case/constant/triSurface/model.stl"
else
  "$VENV/bin/python" openfoam_case.py --placed-stl --dicts-only
fi

cd case
step "blockMesh"
blockMesh > log.blockMesh 2>&1
step "snappyHexMesh"
snappyHexMesh -overwrite > log.snappyHexMesh 2>&1
step "checkMesh"
checkMesh > log.checkMesh 2>&1 || true
grep -E "^\s*cells:|Mesh OK|Failed [0-9]+ mesh checks" log.checkMesh | sed 's/^ */    /'
grep -q "Mesh OK" log.checkMesh || { echo "Mesh checks failed; see $WORK/case/log.checkMesh"; exit 1; }

if [ "$SOLVE" = 1 ]; then
  step "Solving (foamRun -solver incompressibleFluid)"
  foamRun -solver incompressibleFluid 2>&1 | tee log.simpleFoam \
    | awk '/^Time = /{ t = $3 + 0; if (t % 100 == 0) { print "    iteration " t; fflush() } }'
  grep -m1 "SIMPLE solution converged" log.simpleFoam | sed 's/^/    /' || true
fi
cd ..

if [ "$SOLVE" = 1 ]; then
  step "Tracing streamlines"
  # Seed a 16 x 8 grid just upstream of the model, covering its y-z extent plus
  # a margin, and track forward on the solved field (tools/export_flow.py reads
  # postProcessing/streamlines/*/tracks.vtk).
  "$VENV/bin/python" - <<'PY'
import numpy as np, trimesh
from openfoam_case import DOMAIN
lo, hi = trimesh.load("case/constant/triSurface/model.stl").bounds
inset = 0.001
ys = np.linspace(max(lo[1] - 0.004, inset), min(hi[1] + 0.004, DOMAIN[1] - inset), 16)
zs = np.linspace(max(lo[2] - 0.006, inset), min(hi[2] + 0.006, DOMAIN[2] - inset), 8)
x0 = max(lo[0] - 0.008, inset)
pts = " ".join(f"({x0:.5f} {y:.5f} {z:.5f})" for y in ys for z in zs)
open("case/system/streamlines", "w").write(f"""
type            streamlines;
libs            ("libfieldFunctionObjects.so");
setFormat       vtk;
lifeTime        10000;
nSubCycle       5;
cloudName       particleTracks;
direction       forward;
fields          (U p);
seedSampleSet
{{
    type    points;
    points  ({pts});
    ordered yes;
}}
""")
PY
  foamPostProcess -case case -solver incompressibleFluid -latestTime -func streamlines \
    > case/log.streamlines 2>&1
fi

step "Summarising"
"$VENV/bin/python" tools/summarize_run.py > /dev/null
if [ "$SOLVE" = 1 ]; then
  "$VENV/bin/python" tools/export_flow.py
  cp docs/flow.json "$REPO/docs/flow.json"
fi
cp docs/results.json "$REPO/docs/results.json"
step "Done. Case files: $WORK/case"

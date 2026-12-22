"""Condense the sampled surfaces in case/postProcessing/surfaces into docs/flow.json.

Reads the latest model / section / planform VTK files written by the "surfaces"
function object (see openfoam_case.py) and stores, per surface, the vertex
positions, triangle indices and dimensionless point fields:

    Cp    = (p - p_inlet) / (0.5 U^2)     p is kinematic, so no density needed
    Cf    = |tau_w| / (0.5 U^2)           model surface only
    speed = |U| / U_inf                    slices only

If postProcessing/streamlines exists (traced by tools/run_case.sh), the lines are
stored too, with speed and particle age per point; the viewer animates comets
along them by age.

p_inlet is the mean pressure on the section slice within one background cell of
the inlet, so Cp is relative to upstream static pressure, not the outlet.
"""

from pathlib import Path
import json
import math
import re

ROOT = Path(__file__).resolve().parent.parent
CASE = ROOT / "case"
SURFACES = CASE / "postProcessing" / "surfaces"
OUT = ROOT / "docs" / "flow.json"


def read_vtk(path):
    """Legacy ASCII POLYDATA → (points, polygons or polylines, point fields)."""
    tok = path.read_text().split()
    i, pts, polys, fields = 0, [], [], {}
    while i < len(tok):
        t = tok[i]
        if t == "POINTS":
            n = int(tok[i + 1])
            pts = [float(v) for v in tok[i + 3:i + 3 + 3 * n]]
            i += 3 + 3 * n
        elif t in ("POLYGONS", "LINES"):
            n = int(tok[i + 1])
            i += 3
            for _ in range(n):
                k = int(tok[i])
                polys.append([int(v) for v in tok[i + 1:i + 1 + k]])
                i += 1 + k
        elif t == "POINT_DATA":
            npts = int(tok[i + 1])
            i += 2
            if tok[i] == "FIELD":
                nf = int(tok[i + 2])
                i += 3
                for _ in range(nf):
                    name, ncomp = tok[i], int(tok[i + 1])
                    count = ncomp * npts
                    vals = [float(v) for v in tok[i + 4:i + 4 + count]]
                    fields[name] = [vals[j:j + ncomp] for j in range(0, count, ncomp)]
                    i += 4 + count
            break   # cell data, if any, follows; the viewer uses point data only
        else:
            i += 1
    return pts, polys, fields


def triangulate(polys):
    """Fan-triangulate polygons (snapped faces are mostly quads)."""
    tris = []
    for p in polys:
        for j in range(1, len(p) - 1):
            tris += [p[0], p[j], p[j + 1]]
    return tris


def latest_dir():
    times = [d for d in SURFACES.iterdir() if d.is_dir()] if SURFACES.exists() else []
    if not times:
        raise SystemExit(f"No sampled surfaces in {SURFACES} — run the solver first.")
    return max(times, key=lambda d: float(d.name))


def case_value(pattern, text, default):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else default


def rounded(vals, sig=5):
    return [float(f"{v:.{sig}g}") for v in vals]


def mag(v):
    return math.sqrt(sum(c * c for c in v))


def main():
    folder = latest_dir()
    control = (CASE / "system" / "controlDict").read_text()
    u_inf = case_value(r"magUInf\s+([-\d.eE+]+);", control, 10.0)
    q = 0.5 * u_inf ** 2

    block = (CASE / "system" / "blockMeshDict").read_text()
    vert_block = re.search(r"vertices\s*\((.*?)\n\s*\);", block, re.S).group(1)
    verts = re.findall(r"\(\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\)", vert_block)
    domain = [max(float(v[k]) for v in verts) for k in range(3)]
    nx = case_value(r"\((\d+) \d+ \d+\) simpleGrading", block, 20)
    inlet_band = domain[0] / nx   # one background cell

    surfaces = {name: read_vtk(folder / f"{name}.vtk")
                for name in ("model", "section", "planform")
                if (folder / f"{name}.vtk").exists()}
    if "model" not in surfaces:
        raise SystemExit(f"No model.vtk in {folder}.")

    p_inlet = 0.0
    if "section" in surfaces:
        pts, _, f = surfaces["section"]
        near = [f["p"][j][0] for j in range(len(f["p"])) if pts[3 * j] < inlet_band]
        if near:
            p_inlet = sum(near) / len(near)

    out = {
        "time": float(folder.name),
        "u_inf": u_inf,
        "p_inlet": p_inlet,
        "domain": domain,
        "surfaces": {},
    }
    for name, (pts, polys, f) in surfaces.items():
        fields = {"Cp": rounded([(p[0] - p_inlet) / q for p in f["p"]], 4)}
        if name == "model" and "wallShearStress" in f:
            fields["Cf"] = rounded([mag(t) / q for t in f["wallShearStress"]], 4)
        if name != "model" and "U" in f:
            fields["speed"] = rounded([mag(u) / u_inf for u in f["U"]], 4)
        out["surfaces"][name] = {
            "points": rounded(pts, 6),
            "triangles": triangulate(polys),
            "fields": fields,
        }

    tracks = sorted(CASE.glob("postProcessing/streamlines/*/tracks.vtk"),
                    key=lambda p: float(p.parent.name))
    if tracks:
        pts, lines, f = read_vtk(tracks[-1])
        keep = [ln for ln in lines if len(ln) > 1]
        order = [i for ln in keep for i in ln]
        out["streamlines"] = {
            "points": rounded([pts[3 * i + k] for i in order for k in range(3)], 6),
            "counts": [len(ln) for ln in keep],
            "speed": rounded([mag(f["U"][i]) / u_inf for i in order], 4),
            "age": rounded([f["age"][i][0] for i in order], 5),
        }

    OUT.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    sizes = ", ".join(f"{n}: {len(s['triangles']) // 3} tris"
                      for n, s in out["surfaces"].items())
    if tracks:
        sizes += f", {len(out['streamlines']['counts'])} streamlines"
    print(f"Wrote {OUT}  (t = {out['time']:g}, p_inlet = {p_inlet:.4g} m²/s², {sizes})")


if __name__ == "__main__":
    main()

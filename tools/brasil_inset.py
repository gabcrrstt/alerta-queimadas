"""Compact Brazil state outlines for the locator inset: python tools/brasil_inset.py <ibge_ufs.geojson>
Rounds to 0.2° and drops repeated points; writes docs/brasil_ufs.json as {code: [[[lon, lat], ...], ...]}."""
import json
import sys
from pathlib import Path

STEP = 0.2
g = json.load(open(sys.argv[1], encoding="utf-8"))
out = {}
for f in g["features"]:
    geom = f["geometry"]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    rings = []
    for poly in polys:
        ring, last = [], None
        for lon, lat in poly[0]:
            p = [round(round(lon / STEP) * STEP, 1), round(round(lat / STEP) * STEP, 1)]
            if p != last:
                ring.append(p)
                last = p
        if len(ring) >= 4:
            rings.append(ring)
    out[f["properties"]["codarea"]] = rings
path = Path(__file__).resolve().parents[1] / "docs" / "brasil_ufs.json"
path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
print("wrote", path, path.stat().st_size, "bytes")

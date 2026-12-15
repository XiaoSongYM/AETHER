#!/usr/bin/env python3
"""Download AlphaEarth Satellite Embedding (64-band) tiles from the public GCS bucket.

The dataset lives in ``gs://alphaearth_foundations`` and is served over plain HTTP at
``https://storage.googleapis.com/alphaearth_foundations/...`` (no account / GEE needed).

The script:
  1. downloads a small spatial index (aef_index.parquet if pyarrow is available, else the
     ~800 MB aef_index.csv) and caches it locally;
  2. selects the 8192x8192 x 64-band tiles whose WGS84 bounding box intersects the target
     area (a named city or an explicit ``--bbox west,south,east,north``);
  3. downloads the selected tiles in parallel with resume support into ``<outdir>/tiles/``;
  4. optionally (``--merge``) reprojects and stitches them into a single 64-band GeoTIFF
     that AETHER's ``aef_tif`` expects.

Examples
--------
    # see what would be downloaded (no data transfer beyond the index)
    python tools/download_aef.py --city london --year 2024 --outdir data/AE --dry-run

    # download only
    python tools/download_aef.py --city london --year 2024 --outdir data/AE

    # download + merge into data/AE/London_Embedding_2024AEF.tif
    python tools/download_aef.py --city london --year 2024 --outdir data/AE --merge

    # arbitrary area
    python tools/download_aef.py --bbox=-0.55,51.25,0.35,51.70 --year 2024 --outdir data/AE --merge

The merge requires ``rasterio`` and ``pyproj`` (already in AETHER's requirements).  Installing
``pyarrow`` (``pip install pyarrow``) lets the script use the 69 MB parquet index instead of
the 800 MB CSV index.
"""

from __future__ import annotations

import argparse
import csv
import sys
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "alphaearth_foundations"
BASE = f"https://storage.googleapis.com/{BUCKET}/satellite_embedding/v1/annual"
INDEX_PARQUET_URL = f"{BASE}/aef_index.parquet"
INDEX_CSV_URL = f"{BASE}/aef_index.csv"

# City presets: (west, south, east, north) in WGS84 and a metre-based output CRS for --merge.
CITIES = {
    "london": dict(bbox=(-0.55, 51.25, 0.35, 51.70), out_crs="EPSG:27700"),
    "singapore": dict(bbox=(103.55, 1.15, 104.10, 1.50), out_crs="EPSG:3414"),
}

INDEX_COLUMNS = [
    "path",
    "year",
    "utm_zone",
    "wgs84_west",
    "wgs84_south",
    "wgs84_east",
    "wgs84_north",
]


# --------------------------------------------------------------------------- HTTP helpers
def _urlopen(url: str, headers: dict | None = None, timeout: int = 60, method: str | None = None):
    req = urllib.request.Request(url, headers=headers or {}, method=method)
    return urllib.request.urlopen(req, timeout=timeout)


def head_size(url: str) -> int:
    """Content-Length of a URL via HEAD, or -1 if unavailable."""
    try:
        with _urlopen(url, method="HEAD") as r:
            return int(r.headers.get("Content-Length") or -1)
    except Exception:
        return -1


def download_file(url: str, dest: Path, resume: bool = True) -> Path:
    """Download ``url`` to ``dest`` with resumable ``.part`` files. Returns ``dest``."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    start = 0
    if resume and part.exists():
        start = part.stat().st_size

    headers = {}
    if start > 0:
        headers["Range"] = f"bytes={start}-"

    with _urlopen(url, headers=headers, timeout=120) as r:
        append = r.status == 206 and start > 0
        mode = "ab" if append else "wb"
        with open(part, mode) as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    part.rename(dest)
    return dest


def gs_to_http(gs_path: str) -> str:
    """'gs://alphaearth_foundations/...' -> 'https://storage.googleapis.com/alphaearth_foundations/...'"""
    return "https://storage.googleapis.com/" + gs_path[len("gs://"):]


# ----------------------------------------------------------------------- index / selection
def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def ensure_index(cache_dir: Path) -> Path:
    """Download and cache the spatial index. Prefers parquet (69 MB) when pyarrow is present."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if _has_pyarrow():
        idx = cache_dir / "aef_index.parquet"
        url = INDEX_PARQUET_URL
    else:
        idx = cache_dir / "aef_index.csv"
        url = INDEX_CSV_URL

    if idx.exists() and idx.stat().st_size > 0:
        return idx

    print(f"[index] downloading {url} (one-time, cached at {idx}) ...", file=sys.stderr)
    download_file(url, idx)
    print(f"[index] cached -> {idx}", file=sys.stderr)
    return idx


def _overlaps(tw, ts, te, tn, w, s, e, n) -> bool:
    return not (te < w or tw > e or tn < s or ts > n)


def _parse_bbox(text: str) -> tuple[float, float, float, float]:
    parts = [float(x) for x in text.split(",")]
    if len(parts) != 4:
        raise SystemExit("--bbox must be 'west,south,east,north'")
    return parts[0], parts[1], parts[2], parts[3]


def iter_index_rows(index_path: Path, year: int, bbox: tuple[float, float, float, float]):
    """Yield selected rows (dicts) from the index file, already filtered by year + bbox."""
    w, s, e, n = bbox

    if index_path.suffix == ".parquet":
        import pyarrow.parquet as pq
        table = pq.read_table(str(index_path), columns=INDEX_COLUMNS)
        for row in table.to_pylist():
            if int(row["year"]) != year:
                continue
            tw, ts_, te, tn = (float(row[k]) for k in ("wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"))
            if _overlaps(tw, ts_, te, tn, w, s, e, n):
                yield row
    else:
        with open(index_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if int(row["year"]) != year:
                    continue
                tw, ts_, te, tn = (float(row[k]) for k in ("wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"))
                if _overlaps(tw, ts_, te, tn, w, s, e, n):
                    yield {k: row[k] for k in INDEX_COLUMNS}


def select_tiles(index_path: Path, year: int, bbox) -> list[dict]:
    tiles = list(iter_index_rows(index_path, year, bbox))
    tiles.sort(key=lambda r: (r["utm_zone"], r["path"]))
    # de-duplicate by path (defensive; the index should already be unique)
    seen, uniq = set(), []
    for t in tiles:
        if t["path"] not in seen:
            seen.add(t["path"])
            uniq.append(t)
    return uniq


# -------------------------------------------------------------------------------- merging
def merge_tiles(tile_paths: list[Path], out_path: Path, bbox, out_crs: str,
                res: float = 10.0, buffer_m: float = 1000.0) -> None:
    """Reproject + stitch tiles into a single 64-band GeoTIFF (nearest-neighbour, nodata=0)."""
    import numpy as np
    import rasterio
    from rasterio.warp import reproject, Resampling
    from pyproj import Transformer

    w, s, e, n = bbox
    transformer = Transformer.from_crs("EPSG:4326", out_crs, always_xy=True)
    xs, ys = [], []
    for lon in (w, e):
        for lat in (s, n):
            x, y = transformer.transform(lon, lat)
            xs.append(x)
            ys.append(y)
    minx, maxx = min(xs) - buffer_m, max(xs) + buffer_m
    miny, maxy = min(ys) - buffer_m, max(ys) + buffer_m
    width = int(np.ceil((maxx - minx) / res))
    height = int(np.ceil((maxy - miny) / res))
    dst_transform = rasterio.transform.from_origin(minx, maxy, res, res)

    with rasterio.open(tile_paths[0]) as first:
        count = first.count
        dtype = first.dtypes[0]
    if count != 64:
        raise SystemExit(f"Expected 64 bands, got {count} in {tile_paths[0]}")

    profile = dict(driver="GTiff", width=width, height=height, count=count, dtype=dtype,
                   crs=out_crs, transform=dst_transform, nodata=0,
                   compress="deflate", tiled=True, blockxsize=512, blockysize=512)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[merge] -> {out_path} ({width}x{height}, {count} bands, {out_crs})")

    with rasterio.open(out_path, "w", **profile) as dst:
        for b in range(1, count + 1):
            dst_band = np.full((height, width), 0, dtype=dtype)
            for tp in tile_paths:
                with rasterio.open(tp) as src:
                    if b > src.count:
                        continue
                    reproject(
                        source=src.read(b),
                        destination=dst_band,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=0,
                        dst_transform=dst_transform,
                        dst_crs=out_crs,
                        dst_nodata=0,
                        resampling=Resampling.nearest,
                        init_dest_nodata=False,
                    )
            dst.write(dst_band, b)
    print(f"[merge] done: {out_path}")


# ----------------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--city", choices=sorted(CITIES), help="named city preset (bbox + merge CRS)")
    p.add_argument("--bbox", help="'west,south,east,north' in WGS84 (overrides --city)")
    p.add_argument("--year", type=int, default=2024, help="dataset year (default 2024)")
    p.add_argument("--outdir", default="data/AE", help="target directory (default: data/AE)")
    p.add_argument("--index-cache", default="~/.cache/aether_aef",
                   help="where to cache the spatial index (default: ~/.cache/aether_aef)")
    p.add_argument("--workers", type=int, default=4, help="parallel download workers (default 4)")
    p.add_argument("--merge", action="store_true", help="reproject+stitch tiles into one 64-band GeoTIFF")
    p.add_argument("--out-crs", help="CRS for --merge (default from city preset, EPSG:27700 otherwise)")
    p.add_argument("--res", type=float, default=10.0, help="merge pixel size in CRS units (default 10 m)")
    p.add_argument("--dry-run", action="store_true", help="list tiles and sizes, download nothing")
    args = p.parse_args()

    if args.city:
        preset = CITIES[args.city]
        bbox = preset["bbox"]
        out_crs = args.out_crs or preset["out_crs"]
    elif args.bbox:
        bbox = _parse_bbox(args.bbox)
        out_crs = args.out_crs or "EPSG:27700"
    else:
        raise SystemExit("provide --city or --bbox")

    outdir = Path(args.outdir).expanduser()
    cache_dir = Path(args.index_cache).expanduser()

    index_path = ensure_index(cache_dir)
    tiles = select_tiles(index_path, args.year, bbox)

    if not tiles:
        raise SystemExit(f"no {args.year} tiles intersect bbox {bbox}")

    print(f"[select] {len(tiles)} tile(s) for year {args.year}, bbox {bbox}:")
    total_bytes = 0
    for t in tiles:
        url = gs_to_http(t["path"])
        size = head_size(url)
        total_bytes += max(size, 0)
        print(f"  {t['utm_zone']:>4}  {Path(t['path']).name}  {size / 1e6:8.1f} MB")

    if total_bytes > 0:
        print(f"[total] ~{total_bytes / 1e9:.2f} GB")

    if args.dry_run:
        print("[dry-run] nothing downloaded.")
        return

    tile_dir = outdir / "tiles"
    tile_paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {}
        for t in tiles:
            url = gs_to_http(t["path"])
            dest = tile_dir / t["utm_zone"] / Path(t["path"]).name
            if dest.exists() and dest.stat().st_size > 0:
                print(f"[skip] {dest.name} (already present)")
                tile_paths.append(dest)
                continue
            futs[ex.submit(download_file, url, dest)] = dest
        for fut in as_completed(futs):
            dest = futs[fut]
            try:
                fut.result()
                print(f"[done] {dest}")
                tile_paths.append(dest)
            except Exception as exc:  # noqa: BLE001
                print(f"[fail] {dest}: {exc}", file=sys.stderr)

    tile_paths = sorted(set(tile_paths))
    print(f"[download] {len(tile_paths)} tile(s) under {tile_dir}")

    city_name = args.city.capitalize() if args.city else "Area"
    merged_name = f"{city_name}_Embedding_{args.year}AEF.tif"

    if args.merge:
        merge_tiles(tile_paths, outdir / merged_name, bbox, out_crs, res=args.res)

    print("[next] point your config at the merged raster, e.g.:")
    if args.merge:
        print(f"       data.aef_tif={outdir / merged_name}")
    else:
        print("       (run with --merge to produce a single 64-band GeoTIFF)")


if __name__ == "__main__":
    main()

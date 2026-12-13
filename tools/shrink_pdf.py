#!/usr/bin/env python3
"""Shrink AETHER_Docu.pdf under 20 MB by re-encoding figure images.

Strategy: images are massively oversampled (some are placed at >3000 dpi).
Cap the effective resolution at --dpi (default 1200 dpi at the displayed size,
still far above the 300-600 dpi print standard) and re-encode as baseline JPEG
at --quality with 4:4:4 chroma (no subsampling) so figure labels stay crisp.
Text, vectors and fonts are untouched. /SMask (alpha) data is preserved.
"""
import argparse
import io
import os
import sys

import pymupdf
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--dpi", type=float, default=1200)
    ap.add_argument("--quality", type=int, default=88)
    ap.add_argument("--min-px", type=int, default=400,
                    help="never downscale below this longest edge")
    args = ap.parse_args()

    doc = pymupdf.open(args.src)
    src_size = os.path.getsize(args.src)

    # largest display size (pt) for every image xref
    disp = {}
    for page in doc:
        for info in page.get_image_info(xrefs=True):
            x = info["xref"]
            if not x:
                continue
            w = info["bbox"][2] - info["bbox"][0]
            h = info["bbox"][3] - info["bbox"][1]
            if w > 0 and h > 0:
                pw, ph = disp.get(x, (0, 0))
                disp[x] = (max(pw, w), max(ph, h))

    rows = []
    for xref in sorted(disp):
        if not doc.xref_is_stream(xref):
            continue
        try:
            info = doc.extract_image(xref)
        except Exception as exc:  # pragma: no cover
            print(f"  xref {xref}: skip ({exc})")
            continue
        if not info or "image" not in info:
            continue

        old_raw = len(doc.xref_stream_raw(xref))
        w_pt, h_pt = disp[xref]
        native_dpi = info["width"] / (w_pt / 72.0)
        target_w = int(round(w_pt / 72.0 * args.dpi))
        scale = min(1.0, target_w / info["width"]) if target_w else 1.0
        new_w = max(args.min_px, int(round(info["width"] * scale)))
        new_w = min(new_w, info["width"])
        new_h = max(1, int(round(info["height"] * new_w / info["width"])))

        try:
            im = Image.open(io.BytesIO(info["image"]))
            if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
                # alpha lives in a separate /SMask stream; flatten onto white
                im = im.convert("RGBA")
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.split()[-1])
                im = bg
            else:
                im = im.convert("RGB")
            if new_w < im.width:
                im = im.resize((new_w, new_h), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=args.quality, optimize=True, subsampling=0,
                    progressive=False)
            jpeg = buf.getvalue()
        except Exception as exc:
            print(f"  xref {xref}: keep original ({exc})")
            continue

        if len(jpeg) >= old_raw * 0.98:
            rows.append((xref, info["width"], info["height"], im.width, im.height,
                         native_dpi, old_raw, old_raw, "kept"))
            continue

        doc.update_stream(xref, jpeg, compress=False)
        doc.xref_set_key(xref, "Filter", "/DCTDecode")
        doc.xref_set_key(xref, "Width", str(im.width))
        doc.xref_set_key(xref, "Height", str(im.height))
        doc.xref_set_key(xref, "BitsPerComponent", "8")
        # keep the original ColorSpace (indirect ICCBased profile) so colours are
        # interpreted exactly as before; only drop the now-meaningless filter params
        for key in ("DecodeParms",):
            doc.xref_set_key(xref, key, "null")
        rows.append((xref, info["width"], info["height"], im.width, im.height,
                     native_dpi, old_raw, len(jpeg), "jpeg"))

    doc.save(args.dst, garbage=4, deflate=True, deflate_images=False,
             deflate_fonts=True, clean=True, pretty=False)
    doc.close()

    dst_size = os.path.getsize(args.dst)
    print(f"{'xref':>5} {'orig px':>11} {'new px':>11} {'dpi':>6} {'before':>9} {'after':>9}  action")
    for r in sorted(rows, key=lambda r: -(r[6] - r[7])):
        print(f"{r[0]:>5} {r[1]:>5}x{r[2]:<5} {r[3]:>5}x{r[4]:<5} {r[5]:6.0f} "
              f"{r[6]/1e3:8.0f}K {r[7]/1e3:8.0f}K  {r[8]}")
    print(f"\nfile: {src_size/1e6:.2f} MB -> {dst_size/1e6:.2f} MB "
          f"({100*(1-dst_size/src_size):.1f}% smaller)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

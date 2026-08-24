#!/usr/bin/env python3
"""Isolate clean, transparent assets out of the labelled contact-sheet crops.

For every source PNG:
  1. Flood-fill the near-white background starting from the image border
     (so the true silhouette is kept, including any white parts *inside*
     the artwork, e.g. jasmine petals).
  2. Label the remaining connected components.
  3. Drop low-saturation components (the grey caption labels) and any
     leftover bleed fragments from the neighbouring grid cell.
  4. Crop tightly to whatever is left and save as a standalone RGBA PNG.
"""
from PIL import Image
from collections import deque
import sys

SRC = "."

def load(path):
    im = Image.open(path).convert("RGBA")
    w, h = im.size
    px = im.load()
    return im, px, w, h

def near_white(r, g, b, thresh=232, sat_thresh=14):
    mx, mn = max(r, g, b), min(r, g, b)
    return r >= thresh and g >= thresh and b >= thresh and (mx - mn) <= sat_thresh

def flood_background(px, w, h):
    """BFS from every border pixel across near-white pixels -> background mask."""
    bg = bytearray(w * h)
    q = deque()
    def maybe_push(x, y):
        i = y * w + x
        if bg[i]:
            return
        r, g, b, a = px[x, y]
        if a < 10 or near_white(r, g, b):
            bg[i] = 1
            q.append((x, y))
    for x in range(w):
        maybe_push(x, 0)
        maybe_push(x, h - 1)
    for y in range(h):
        maybe_push(0, y)
        maybe_push(w - 1, y)
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h:
                maybe_push(nx, ny)
    return bg

def label_components(fg, w, h):
    """4-connected labelling of the foreground (non-background) mask."""
    labels = [0] * (w * h)
    comps = {}  # id -> list of (x,y)
    next_id = 1
    for y in range(h):
        for x in range(w):
            i = y * w + x
            if fg[i] and not labels[i]:
                cid = next_id
                next_id += 1
                stack = [(x, y)]
                labels[i] = cid
                pts = []
                while stack:
                    cx, cy = stack.pop()
                    pts.append((cx, cy))
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h:
                            ni = ny * w + nx
                            if fg[ni] and not labels[ni]:
                                labels[ni] = cid
                                stack.append((nx, ny))
                comps[cid] = pts
    return comps

def component_stats(px, pts):
    sat_sum = 0
    for (x, y) in pts:
        r, g, b, a = px[x, y]
        sat_sum += max(r, g, b) - min(r, g, b)
    avg_sat = sat_sum / len(pts)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bbox = (min(xs), min(ys), max(xs), max(ys))
    return avg_sat, bbox

def isolate(path_in, keep="largest", min_sat=16, pre_crop=None, pad=3, min_area=40,
            drop_border_touching=False, exclude_regions=None):
    im, px, w, h = load(path_in)
    if pre_crop:
        im = im.crop(pre_crop)
        w, h = im.size
        px = im.load()
    bg = flood_background(px, w, h)
    fg = bytearray(1 - b for b in bg)
    comps = label_components(fg, w, h)
    kept = []
    for cid, pts in comps.items():
        if len(pts) < min_area:
            continue
        avg_sat, bbox = component_stats(px, pts)
        if avg_sat < min_sat:
            continue  # greyscale caption text
        x0, y0, x1, y1 = bbox
        if drop_border_touching and (x0 <= 0 or x1 >= w - 1):
            continue  # partial content bleeding in from the neighbouring cell
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if exclude_regions and any(ex0 <= cx <= ex1 and ey0 <= cy <= ey1 for ex0, ey0, ex1, ey1 in exclude_regions):
            continue  # bleed fragment from an adjacent grid cell
        kept.append((len(pts), pts, bbox))
    kept.sort(key=lambda t: -t[0])
    if not kept:
        raise RuntimeError(f"No artwork found in {path_in}")
    if keep == "largest":
        chosen = [kept[0]]
    elif isinstance(keep, int):
        chosen = kept[:keep]
    else:
        chosen = kept
    keep_pixels = set()
    for _, pts, _ in chosen:
        keep_pixels.update(pts)
    xs = [p[0] for p in keep_pixels]
    ys = [p[1] for p in keep_pixels]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(w - 1, x1 + pad); y1 = min(h - 1, y1 + pad)
    out = Image.new("RGBA", (x1 - x0 + 1, y1 - y0 + 1), (0, 0, 0, 0))
    outpx = out.load()
    for (x, y) in keep_pixels:
        if x0 <= x <= x1 and y0 <= y <= y1:
            outpx[x - x0, y - y0] = px[x, y]
    return out

def isolate_multi(path_in, pre_crop=None, min_sat=16, min_area=60):
    """Return every kept component as its own tightly-cropped image."""
    im, px, w, h = load(path_in)
    if pre_crop:
        im = im.crop(pre_crop)
        w, h = im.size
        px = im.load()
    bg = flood_background(px, w, h)
    fg = bytearray(1 - b for b in bg)
    comps = label_components(fg, w, h)
    results = []
    for cid, pts in comps.items():
        if len(pts) < min_area:
            continue
        avg_sat, bbox = component_stats(px, pts)
        if avg_sat < min_sat:
            continue
        x0, y0, x1, y1 = bbox
        pad = 2
        x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
        x1 = min(w - 1, x1 + pad); y1 = min(h - 1, y1 + pad)
        out = Image.new("RGBA", (x1 - x0 + 1, y1 - y0 + 1), (0, 0, 0, 0))
        outpx = out.load()
        for (x, y) in pts:
            if x0 <= x <= x1 and y0 <= y <= y1:
                outpx[x - x0, y - y0] = px[x, y]
        results.append((bbox, out))
    results.sort(key=lambda t: t[0][0])  # left to right
    return results

if __name__ == "__main__":
    jobs_single = {
        "top-left-floral-cluster.png": dict(keep="largest"),
        "top-right-floral-cluster.png": dict(keep="largest"),
        "gold-arch-toran.png": dict(keep=4, min_area=15, pre_crop=(0, 32, 468, 160),
                                     exclude_regions=[(0, 0, 100, 60), (368, 0, 468, 70),
                                                       (0, 95, 60, 128), (400, 95, 468, 128),
                                                       (210, 100, 320, 128)]),
        "bottom-left-kalash-lotus-diya.png": dict(keep="largest"),
        "bottom-right-kalash-lotus-diya.png": dict(keep="largest"),
    }
    for name, kw in jobs_single.items():
        out = isolate(name, **kw)
        outname = "clean-" + name
        out.save(outname)
        print(outname, out.size)

    # leaf-springs.png holds two separate vine sprigs side by side, above a
    # caption band and bleed from the falling-petals cell below — crop that
    # off first, then split left/right and isolate each sprig on its own.
    left = isolate("leaf-springs.png", keep="largest", pre_crop=(0, 0, 234, 165))
    left.save("clean-leaf-sprig-left.png")
    print("clean-leaf-sprig-left.png", left.size)
    right = isolate("leaf-springs.png", keep="largest", pre_crop=(234, 0, 469, 165))
    right.save("clean-leaf-sprig-right.png")
    print("clean-leaf-sprig-right.png", right.size)

    # scattered-petals.png holds several individual falling petals — crop off
    # the caption bands top and bottom, then split into one PNG per petal.
    petals = isolate_multi("scattered-petals.png", pre_crop=(0, 28, 473, 100), min_area=60)
    for i, (bbox, im) in enumerate(petals, start=1):
        name = f"clean-petal-{i}.png"
        im.save(name)
        print(name, im.size)

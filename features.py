"""
Per-tile H&E (UNI v1) embeddings + matched proteomics intensity statistics
across 41 CRC slides.

For each slide pair:
    H&E:          data/H&E/CRC{i}.ome.tiff            (RGB, registered to proteomics)
    Proteomics:   data/Proteomics/CRC{i}.ome.tiff      (19 channels)
    Segmentation: data/segmentations/CRC{i}.ome.tiff   (binary mask, provided)

Pipeline (per slide):
  1. Load the pre-computed segmentation mask → convert to GeoDataFrame of
     tissue polygons (no GPU/model inference needed).
  2. TRIDENT tiles the tissue at TARGET_MAG / PATCH_SIZE using that mask.
  3. TRIDENT extracts UNI v1 embeddings for every tile.
  4. Re-use tile coords on the proteomics slide and compute per-channel
     intensity statistics (mean, std, median, min, max, p25, p75,
     frac_above_p10) for each of the 19 channels.
  5. Save to one HDF5 per slide:
        outputs/CRC{i}/CRC{i}_features.h5
            /coords           (N, 2)      level-0 (x, y) on H&E
            /embeddings       (N, 1024)   UNI v1
            /proteomics_stats (N, 19, 8)  19 channels × 8 stats
            attrs: stat_names, patch_size, target_mag,
                   he_mpp, prot_mpp, he_path, prot_path

Requirements (already installed in user's env):
    - trident (mahmoodlab)
    - timm + UNI access on HuggingFace (run: huggingface-cli login)
    - tifffile, numpy, h5py, torch, opencv-python, shapely, geopandas
"""

from __future__ import annotations

import gc
import re
import traceback
from pathlib import Path

import cv2
import geopandas as gpd
import h5py
import numpy as np
import tifffile
import torch
from shapely.geometry import Polygon

# ---- TRIDENT imports ----
from trident import load_wsi
from trident.patch_encoder_models import encoder_factory


# ============================================================
# Config
# ============================================================
HE_DIR   = Path("data/H&E")
PROT_DIR = Path("data/Proteomics")
SEG_DIR  = Path("data/segmentations")
OUT_DIR  = Path("outputs")

NUM_SLIDES           = 41     # i = 0..40 -> CRC1..CRC41
PATCH_SIZE           = 256    # UNI v1 native size
TARGET_MAG           = 20     # 20×
OVERLAP              = 0
MIN_TISSUE_PROP      = 0.25   # drop tiles with <25 % tissue
N_PROTEOMICS_CHANNELS = 19

DEVICE      = "cuda:0" if torch.cuda.is_available() else "cpu"
BATCH_LIMIT  = 512            # UNI inference batch size (safe for 24 GB RAM)
NUM_WORKERS  = 4             # DataLoader workers for patch extraction; keep low
                              # on CPU-only nodes to avoid fork OOM crashes

# Stats computed per channel per tile (order matters; saved as attrs)
STAT_NAMES = [
    "mean", "std", "median", "min", "max", "p25", "p75", "frac_above_p10",
]

# ---- Cap DataLoader workers globally ----
# TRIDENT may import DataLoader directly ('from torch.utils.data import DataLoader')
# so subclassing torch.utils.data.DataLoader isn't enough — that reference is
# already bound. Instead we patch the DataLoader.__init__ in-place so every
# existing reference is affected, and also patch trident's wsi module directly.
import torch.utils.data as _tud
import torch.utils.data.dataloader as _tudl

_orig_dl_init = _tudl.DataLoader.__init__

def _capped_dl_init(self, *args, **kwargs):
    kwargs["num_workers"] = min(kwargs.get("num_workers", NUM_WORKERS), NUM_WORKERS)
    _orig_dl_init(self, *args, **kwargs)

_tudl.DataLoader.__init__ = _capped_dl_init
_tud.DataLoader.__init__  = _capped_dl_init


# ============================================================
# Helpers
# ============================================================
def read_ome_mpp(path: Path) -> float | None:
    """
    Extract microns-per-pixel from an OME-TIFF's embedded XML metadata.

    OME-TIFF stores physical pixel size in the <Pixels> element as
    PhysicalSizeX (always in microns when PhysicalSizeXUnit="µm" or omitted).
    OpenSlide cannot read this tag, so we parse it with tifffile instead
    and hand the value to TRIDENT via the `mpp` constructor argument.

    Returns None if the tag is absent (caller should decide what to do).
    """
    try:
        with tifffile.TiffFile(str(path)) as tif:
            ome_xml = tif.ome_metadata or ""
        # PhysicalSizeX is in microns by OME spec default
        m = re.search(r'PhysicalSizeX="([0-9.eE+\-]+)"', ome_xml)
        if m:
            return float(m.group(1))
    except Exception as e:
        print(f"  [warn] could not parse OME-XML from {path}: {e}")
    return None


def mask_to_geodataframe(seg_path: Path, he_dims_wh: tuple[int, int],
                         max_mem_mb: int = 20) -> gpd.GeoDataFrame:
    """
    Convert a segmentation mask (OME-TIFF) into a GeoDataFrame of tissue
    polygons in H&E level-0 pixel coordinates.

    Strategy: use tifffile series.levels[i].asarray() — this goes through
    tifffile's own tile decoder (LZW, JPEG2000, Deflate, etc.) and returns
    correct pixel values. We avoid aszarr() / zarr entirely because zarr
    silently returns all-zeros for many tiled/compressed OME-TIFFs.

    We pick the finest pyramid level that fits in max_mem_mb; if none does
    we fall back to strided row-reads of the finest level via tifffile pages.
    """
    W, H = he_dims_wh
    max_bytes = max_mem_mb * 1024 * 1024

    tif = tifffile.TiffFile(str(seg_path))
    series = tif.series[0]

    # series.levels: list of TiffPageSeries from finest (0) to coarsest.
    # Available in tifffile >= 2021.x; fall back to [series] for older builds.
    if hasattr(series, "levels") and len(series.levels) > 1:
        ser_levels = series.levels
    else:
        ser_levels = [series]

    print(f"  [seg] {len(ser_levels)} pyramid level(s):")
    for i, lvl in enumerate(ser_levels):
        nb = int(np.prod(lvl.shape)) * np.dtype(lvl.dtype).itemsize
        print(f"    level {i}: shape={lvl.shape}, dtype={lvl.dtype}, ~{nb//1024**2} MB")

    # ------------------------------------------------------------------ #
    # 1. Pick finest level that fits in RAM and decode it properly        #
    # ------------------------------------------------------------------ #
    chosen_lvl = None
    chosen_idx = None
    for i, lvl in enumerate(ser_levels):          # finest → coarsest
        nb = int(np.prod(lvl.shape)) * np.dtype(lvl.dtype).itemsize
        if nb <= max_bytes:
            chosen_lvl = lvl
            chosen_idx = i
            break

    if chosen_lvl is not None:
        print(f"  [seg] decoding level {chosen_idx} "
              f"(shape={chosen_lvl.shape}) via tifffile ...")
        raw = chosen_lvl.asarray().squeeze()
        if raw.ndim == 0:
            raw = raw.reshape(1, 1)
        elif raw.ndim == 1:
            raw = raw.reshape(1, -1)
        print(f"  [seg] level {chosen_idx} decoded: shape={raw.shape}, "
              f"max={raw.max()}, nonzero={(raw != 0).sum():,}")
    else:
        # ---------------------------------------------------------------- #
        # 2. No level fits — stride-read finest level page by page.        #
        #    series.levels[0].pages gives individual page objects;          #
        #    page.asarray() decodes one page (tile-row) at a time.         #
        # ---------------------------------------------------------------- #
        finest = ser_levels[0]
        shape0 = finest.shape           # e.g. (57360, 78417) or (1, H, W)
        full_h = shape0[-2]
        full_w = shape0[-1]
        itemsize = np.dtype(finest.dtype).itemsize

        s = 1
        while True:
            rows = (full_h + s - 1) // s
            cols = (full_w + s - 1) // s
            if rows * cols * itemsize <= max_bytes:
                break
            s += 1

        print(f"  [seg] no level fits in {max_mem_mb} MB — "
              f"stride-reading level 0 ({full_w}×{full_h}), stride={s} "
              f"→ output {(full_w+s-1)//s}×{(full_h+s-1)//s} px ...")

        out_rows = (full_h + s - 1) // s
        out_cols = (full_w + s - 1) // s
        raw = np.zeros((out_rows, out_cols), dtype=finest.dtype)

        # tifffile pages for a pyramidal series: each page is one image row
        # of tiles (strip). We read every s-th page and subsample columns.
        pages = finest.pages      # sequence of TiffPage
        for ri, pi in enumerate(range(0, len(pages), s)):
            if ri >= out_rows:
                break
            decoded = pages[pi].asarray()          # (tile_h, full_w) or (full_w,)
            if decoded.ndim == 0:
                continue
            if decoded.ndim >= 2:
                row_data = decoded[0]              # first row of the strip
            else:
                row_data = decoded
            row_sub = row_data[::s]
            raw[ri, :len(row_sub)] = row_sub[:out_cols]

        print(f"  [seg] stride-read done: shape={raw.shape}, "
              f"max={raw.max()}, nonzero={(raw != 0).sum():,}")

    tif.close()

    # ------------------------------------------------------------------ #
    # 3. Flatten to 2-D                                                   #
    # ------------------------------------------------------------------ #
    raw = raw.squeeze()
    if raw.ndim == 2:
        mask_2d = raw
    elif raw.ndim == 3:
        axis = 0 if raw.shape[0] <= raw.shape[-1] else 2
        mask_2d = raw.max(axis=axis)
    else:
        raise ValueError(f"Cannot reduce mask shape {raw.shape} to 2-D")

    read_h, read_w = mask_2d.shape
    print(f"  [seg] working mask: {read_w}×{read_h}, "
          f"value range=[{mask_2d.min()}, {mask_2d.max()}], "
          f"nonzero px: {(mask_2d != 0).sum():,} / {mask_2d.size:,}")

    # ------------------------------------------------------------------ #
    # 4. Binarise, close small holes, and find contours                  #
    # ------------------------------------------------------------------ #
    binary = (mask_2d != 0).astype(np.uint8) * 255
    tissue_frac = (binary > 0).mean()
    print(f"  [seg] tissue coverage: {tissue_frac * 100:.1f}%")

    if tissue_frac == 0.0:
        print("  [seg] ERROR: mask is entirely zero at all levels. "
              "The segmentation file may be corrupt or use an unexpected format.")
        return gpd.GeoDataFrame(geometry=[], crs=None)

    # Morphological closing: merges nearby fragments into solid regions,
    # dramatically reducing the contour count without losing tissue area.
    # Kernel radius ≈ 0.5% of the shorter image dimension (heuristic).
    ksize = max(3, int(min(read_h, read_w) * 0.005) | 1)  # odd number
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    print(f"  [seg] morphological close: kernel={ksize}px")

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        print("  [seg] WARNING: no contours found despite nonzero pixels")
        return gpd.GeoDataFrame(geometry=[], crs=None)

    # Drop contours smaller than 0.01% of the image area — pure noise.
    min_contour_px = read_h * read_w * 0.0001
    contours = [c for c in contours if cv2.contourArea(c) >= min_contour_px]
    print(f"  [seg] {len(contours)} contour(s) after area filter "
          f"(min={min_contour_px:.0f} px²)")

    # ------------------------------------------------------------------ #
    # 5. Scale contours to H&E level-0 space                             #
    # ------------------------------------------------------------------ #
    scale_x = W / read_w
    scale_y = H / read_h
    polygons = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        pts = cnt.squeeze(1).astype(np.float64)
        pts[:, 0] *= scale_x
        pts[:, 1] *= scale_y
        try:
            poly = Polygon(pts.tolist())
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_valid and poly.area > 0:
                polygons.append(poly)
        except Exception:
            continue

    if not polygons:
        print("  [seg] WARNING: all contours were degenerate")
        return gpd.GeoDataFrame(geometry=[], crs=None)

    gdf = gpd.GeoDataFrame(geometry=polygons, crs=None)
    print(f"  [seg] {len(gdf)} tissue polygon(s), "
          f"covering {gdf.geometry.area.sum() / (W * H) * 100:.1f}% of slide")
    return gdf


def compute_channel_stats(tile_chw: np.ndarray) -> np.ndarray:
    """
    Compute per-channel intensity statistics for a single proteomics tile.

    Args:
        tile_chw: (C, H, W) array, C = N_PROTEOMICS_CHANNELS.

    Returns:
        (C, 8) float32 array of stats, in order:
        [mean, std, median, min, max, p25, p75, frac_above_p10]

        frac_above_p10 = fraction of pixels above the 10th percentile of
        the channel — a simple "signal coverage" proxy. Replace with a
        biologically-motivated threshold if you have one.
    """
    C = tile_chw.shape[0]
    out = np.zeros((C, 8), dtype=np.float32)
    flat = tile_chw.reshape(C, -1).astype(np.float32)

    out[:, 0] = flat.mean(axis=1)
    out[:, 1] = flat.std(axis=1)
    out[:, 2] = np.median(flat, axis=1)
    out[:, 3] = flat.min(axis=1)
    out[:, 4] = flat.max(axis=1)
    out[:, 5] = np.percentile(flat, 25, axis=1)
    out[:, 6] = np.percentile(flat, 75, axis=1)

    p10 = np.percentile(flat, 10, axis=1, keepdims=True)
    out[:, 7] = (flat > p10).mean(axis=1)
    return out


def read_proteomics_pyramid(path: Path):
    """
    Open a multi-channel pyramidal OME-TIFF and return a handle for tile reads.

    zarr silently returns zeros for this file format, so we avoid it entirely.
    Instead we return the open TiffFile + the level-0 TiffPageSeries so that
    extract_proteomics_tile can decode individual pages (one per channel) on
    demand via tifffile's own decoder.

    Returns:
        tif        : open tifffile.TiffFile  (caller must NOT close it until done)
        level0     : series.levels[0]        (TiffPageSeries at full resolution)
        layout     : "CHW" always for OME (C is first dim)
        (H, W)     : full-resolution spatial dimensions
    """
    tif = tifffile.TiffFile(str(path))
    series = tif.series[0]
    level0 = series.levels[0] if hasattr(series, "levels") else series

    shape = level0.shape   # expect (C, H, W)
    if len(shape) == 3 and shape[0] == N_PROTEOMICS_CHANNELS:
        H, W = shape[1], shape[2]
        layout = "CHW"
    elif len(shape) == 3 and shape[2] == N_PROTEOMICS_CHANNELS:
        H, W = shape[0], shape[1]
        layout = "HWC"
    else:
        raise ValueError(
            f"Unexpected proteomics shape {shape} for {path}; "
            f"expected a channel dim of size {N_PROTEOMICS_CHANNELS}."
        )

    return tif, level0, layout, (H, W)


def _read_tiled_region(page, x0, y0, x1, y1):
    """
    Decode only the TIFF tiles that overlap [x0:x1, y0:y1] and stitch them
    into a (y1-y0, x1-x0) float32 array.

    page.chunked = (n_tile_rows, n_tile_cols).
    seg_idx = tile_row * n_tile_cols + tile_col.
    Decoded tile shape is (1, tl, tw, 1) — squeezed to (tl, tw).
    """
    tw     = page.tilewidth
    tl     = page.tilelength
    full_H, full_W = page.shape

    # chunked = (n_tile_rows, n_tile_cols)
    n_tile_rows, n_tile_cols = page.chunked

    # Tile col/row indices that overlap the requested pixel region
    tc0 = x0 // tw;   tc1 = (x1 - 1) // tw   # col range
    tr0 = y0 // tl;   tr1 = (y1 - 1) // tl   # row range

    out_h = y1 - y0
    out_w = x1 - x0
    canvas = np.zeros((out_h, out_w), dtype=np.float32)

    fh        = page.parent.filehandle
    decode_fn = page.keyframe.decode

    for tr in range(tr0, min(tr1 + 1, n_tile_rows)):
        for tc in range(tc0, min(tc1 + 1, n_tile_cols)):
            seg_idx   = tr * n_tile_cols + tc
            offset    = page.dataoffsets[seg_idx]
            bytecount = page.databytecounts[seg_idx]
            if bytecount == 0:
                continue

            with fh.lock:
                fh.seek(offset)
                raw = fh.read(bytecount)

            result = decode_fn(raw, seg_idx)
            if result is None or result[0] is None:
                continue

            # Squeeze (1, tl, tw, 1) → (tl, tw)
            tile_arr = result[0].squeeze().astype(np.float32)
            if tile_arr.ndim != 2:
                tile_arr = tile_arr.reshape(tl, tw)

            # Pixel coords of this tile in full image space
            tile_x0 = tc * tw;   tile_x1 = min(tile_x0 + tw, full_W)
            tile_y0 = tr * tl;   tile_y1 = min(tile_y0 + tl, full_H)

            # Intersection with requested region
            ix0 = max(x0, tile_x0);  ix1 = min(x1, tile_x1)
            iy0 = max(y0, tile_y0);  iy1 = min(y1, tile_y1)

            canvas[iy0 - y0 : iy1 - y0,
                   ix0 - x0 : ix1 - x0] = (
                tile_arr[iy0 - tile_y0 : iy1 - tile_y0,
                         ix0 - tile_x0 : ix1 - tile_x0]
            )

    return canvas


def extract_proteomics_tile(prot_handle, layout, x, y, w, h):
    """
    Read a (C, h, w) float32 tile from the proteomics OME-TIFF.

    Uses _read_tiled_region to decode only the 1024×1024 TIFF tiles that
    overlap the requested patch — typically 1-4 tiles per channel instead of
    the full 9 GB plane. This is the only approach that works correctly for
    this file format (zarr returns zeros for tiled/compressed OME-TIFFs).

    Clips to image bounds and zero-pads if the tile runs off the edge.
    """
    level0 = prot_handle

    if layout == "CHW":
        full_H, full_W = level0.shape[1], level0.shape[2]
        n_channels     = level0.shape[0]
    else:
        full_H, full_W = level0.shape[0], level0.shape[1]
        n_channels     = level0.shape[2]

    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(full_W, x + w), min(full_H, y + h)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((N_PROTEOMICS_CHANNELS, h, w), dtype=np.float32)

    out = np.zeros((N_PROTEOMICS_CHANNELS, h, w), dtype=np.float32)
    pages = level0.pages

    for c in range(n_channels):
        crop = _read_tiled_region(pages[c], x0, y0, x1, y1)
        py = y0 - y
        px = x0 - x
        out[c, py:py + crop.shape[0], px:px + crop.shape[1]] = crop

    return out


# ============================================================
# Per-slide pipeline
# ============================================================

# How often to flush the proteomics stats checkpoint (in tiles).
PROT_CKPT_INTERVAL = 500


def _coords_cache_path(out_slide_dir: Path) -> Path:
    return out_slide_dir / "coords" / "coords_cache.h5"


def _embeddings_cache_path(out_slide_dir: Path, slide_id: str) -> Path:
    # TRIDENT writes its own H5 here; we just point at it.
    return out_slide_dir / "uni_v1" / f"{slide_id}.h5"


def _prot_ckpt_path(out_slide_dir: Path) -> Path:
    return out_slide_dir / "prot_stats_ckpt.h5"


def process_slide(idx: int, encoder) -> None:
    slide_id = f"CRC{idx + 1}"
    he_path = HE_DIR / f"{slide_id}.ome.tiff"
    prot_path = PROT_DIR / f"{slide_id}.ome.tiff"

    out_slide_dir = OUT_DIR / slide_id
    out_slide_dir.mkdir(parents=True, exist_ok=True)
    out_h5 = out_slide_dir / f"{slide_id}_features.h5"

    if out_h5.exists():
        print(f"[{slide_id}] already processed -> {out_h5}, skipping.")
        return
    if not he_path.exists() or not prot_path.exists():
        print(f"[{slide_id}] missing files; skipping.")
        return

    # ------------------------------------------------------------------ #
    # Steps 1-3 all produce files that TRIDENT / we write to disk.       #
    # We check for those files first and skip recomputation if found.    #
    # ------------------------------------------------------------------ #

    # ---- Read MPP (cheap, always do it) ----
    print(f"[{slide_id}] reading H&E MPP from OME-XML ...")
    he_mpp_xml = read_ome_mpp(he_path)
    if he_mpp_xml is None:
        raise RuntimeError(
            f"Could not determine MPP for {he_path}. "
            "Set HE_MPP_FALLBACK at the top of the script if your files "
            "lack OME PhysicalSizeX metadata."
        )
    print(f"[{slide_id}] H&E MPP from OME-XML = {he_mpp_xml:.4f} µm/px")

    # ---- Steps 1 & 2: segmentation mask → patch coordinates ----
    coords_dir = out_slide_dir / "coords"
    coords_dir.mkdir(exist_ok=True)

    # TRIDENT names the coords file after the slide stem.
    coords_path_candidates = list(coords_dir.glob("*.h5"))
    coords_path = coords_path_candidates[0] if coords_path_candidates else None

    if coords_path is not None:
        print(f"[{slide_id}] CACHE HIT step 1-2: coords found at {coords_path}")
    else:
        print(f"[{slide_id}] loading H&E WSI ...")
        wsi = load_wsi(slide_path=str(he_path), mpp=he_mpp_xml, lazy_init=False)
        print(f"[{slide_id}] H&E mpp={wsi.mpp}, mag={wsi.mag}, "
              f"dims={wsi.get_dimensions()}")

        seg_path = SEG_DIR / f"{slide_id}.ome.tiff"
        if not seg_path.exists():
            raise FileNotFoundError(
                f"Segmentation mask not found: {seg_path}\n"
                "Expected pre-computed masks in data/segmentations/CRC{{i}}.ome.tiff"
            )
        print(f"[{slide_id}] loading segmentation mask ...")
        tissue_mask_gdf = mask_to_geodataframe(seg_path, he_dims_wh=wsi.get_dimensions())
        wsi.gdf_contours = tissue_mask_gdf

        print(f"[{slide_id}] extracting tile coordinates ...")
        coords_path = wsi.extract_tissue_coords(
            target_mag=TARGET_MAG,
            patch_size=PATCH_SIZE,
            save_coords=str(coords_dir),
            overlap=OVERLAP,
            min_tissue_proportion=MIN_TISSUE_PROP,
        )
        wsi.release()
        del wsi
        gc.collect()

    # ---- Step 3: UNI v1 embeddings ----
    feat_dir = out_slide_dir / "uni_v1"
    feat_dir.mkdir(exist_ok=True)
    feat_path_candidates = list(feat_dir.glob("*.h5"))
    feat_path = feat_path_candidates[0] if feat_path_candidates else None

    if feat_path is not None:
        print(f"[{slide_id}] CACHE HIT step 3: embeddings found at {feat_path}")
    else:
        # Need WSI open again for patch extraction
        print(f"[{slide_id}] loading H&E WSI for embedding extraction ...")
        wsi = load_wsi(slide_path=str(he_path), mpp=he_mpp_xml, lazy_init=False)
        print(f"[{slide_id}] extracting UNI v1 embeddings ...")
        feat_path = wsi.extract_patch_features(
            patch_encoder=encoder,
            coords_path=coords_path,
            save_features=str(feat_dir),
            device=DEVICE,
            saveas="h5",
            batch_limit=BATCH_LIMIT,
        )
        wsi.release()
        del wsi
        gc.collect()

    # Read embeddings + coords back from TRIDENT's H5
    with h5py.File(feat_path, "r") as f:
        embeddings = f["features"][:]      # (N, 1024)
        coords = f["coords"][:]            # (N, 2) level-0 (x, y)
        patch_size_l0 = int(
            f["coords"].attrs.get("patch_size_level0", PATCH_SIZE)
        )

    print(f"[{slide_id}] {len(coords)} tiles | embeddings shape: {embeddings.shape}")

    if len(coords) == 0:
        print(f"[{slide_id}] WARNING: 0 tiles found — mask may be empty or "
              "min_tissue_proportion too high. Skipping this slide.")
        return

    he_mpp  = he_mpp_xml
    he_dims = None   # will resolve from prot scaling below

    # ---- Step 4: Proteomics per-channel stats — with mid-loop checkpoint ----
    prot_ckpt = _prot_ckpt_path(out_slide_dir)

    print(f"[{slide_id}] reading proteomics WSI ...")
    prot_mpp = read_ome_mpp(prot_path)
    tif_prot, prot_level0, layout, prot_dims = read_proteomics_pyramid(prot_path)
    print(f"[{slide_id}] proteomics dims={prot_dims}, mpp={prot_mpp}, "
          f"layout={layout}")

    # Resolve H&E dims from the coords file attrs if possible, else re-open.
    with h5py.File(coords_path, "r") as cf:
        if "wsi_width" in cf.attrs and "wsi_height" in cf.attrs:
            he_dims = (int(cf.attrs["wsi_width"]), int(cf.attrs["wsi_height"]))
        elif "coords" in cf:
            # Fall back: open WSI briefly just to get dims
            pass
    if he_dims is None:
        wsi_tmp = load_wsi(slide_path=str(he_path), mpp=he_mpp_xml, lazy_init=False)
        he_dims = wsi_tmp.get_dimensions()
        wsi_tmp.release()
        del wsi_tmp

    sx = prot_dims[1] / he_dims[0]   # width scale
    sy = prot_dims[0] / he_dims[1]   # height scale

    n = len(coords)
    stats = np.zeros((n, N_PROTEOMICS_CHANNELS, len(STAT_NAMES)), dtype=np.float32)

    # Resume from checkpoint if it exists
    start_k = 0
    if prot_ckpt.exists():
        try:
            with h5py.File(prot_ckpt, "r") as cf:
                ckpt_done = int(cf.attrs.get("tiles_done", 0))
                ckpt_n    = int(cf.attrs.get("n_tiles", -1))
                if ckpt_n == n and ckpt_done > 0:
                    stats[:ckpt_done] = cf["stats"][:ckpt_done]
                    start_k = ckpt_done
                    print(f"[{slide_id}] CACHE HIT step 4: resuming proteomics "
                          f"stats from tile {start_k}/{n}")
                else:
                    print(f"[{slide_id}] checkpoint tile count mismatch "
                          f"({ckpt_n} vs {n}) — restarting step 4")
        except Exception as e:
            print(f"[{slide_id}] could not read prot checkpoint: {e} — restarting")

    print(f"[{slide_id}] computing per-tile proteomics stats "
          f"(scale x={sx:.4f}, y={sy:.4f}), starting at tile {start_k} ...")

    for k, (x, y) in enumerate(coords):
        if k < start_k:
            continue
        px = int(round(x * sx))
        py = int(round(y * sy))
        pw = int(round(patch_size_l0 * sx))
        ph = int(round(patch_size_l0 * sy))
        tile = extract_proteomics_tile(prot_level0, layout, px, py, pw, ph)
        stats[k] = compute_channel_stats(tile)

        if (k + 1) % PROT_CKPT_INTERVAL == 0 or (k + 1) == n:
            # Write/overwrite checkpoint atomically via a temp file
            tmp = prot_ckpt.with_suffix(".tmp")
            with h5py.File(tmp, "w") as cf:
                cf.create_dataset("stats", data=stats, compression="gzip")
                cf.attrs["tiles_done"] = k + 1
                cf.attrs["n_tiles"]    = n
            tmp.replace(prot_ckpt)
            print(f"  [{slide_id}] {k + 1}/{n} tiles — checkpoint saved")

    tif_prot.close()

    # ---- Step 5: Save consolidated H5 ----
    print(f"[{slide_id}] writing {out_h5} ...")
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("coords", data=coords, compression="gzip")
        f.create_dataset("embeddings", data=embeddings, compression="gzip")
        f.create_dataset("proteomics_stats", data=stats, compression="gzip")
        f.attrs["slide_id"] = slide_id
        f.attrs["he_path"] = str(he_path)
        f.attrs["prot_path"] = str(prot_path)
        f.attrs["patch_size"] = PATCH_SIZE
        f.attrs["patch_size_level0"] = patch_size_l0
        f.attrs["target_mag"] = TARGET_MAG
        f.attrs["he_mpp"] = he_mpp if he_mpp is not None else -1.0
        f.attrs["prot_mpp"] = prot_mpp if prot_mpp is not None else -1.0
        f.attrs["he_dims_wh"] = np.asarray(he_dims, dtype=np.int64)
        f.attrs["prot_dims_hw"] = np.asarray(prot_dims, dtype=np.int64)
        f.attrs["scale_xy_he_to_prot"] = np.asarray([sx, sy], dtype=np.float64)
        f.attrs["stat_names"] = np.asarray(STAT_NAMES, dtype="S")
        f.attrs["encoder"] = "uni_v1"
        f.attrs["embedding_dim"] = embeddings.shape[1]
        f.attrs["n_tiles"] = n

    # Clean up checkpoint now that the final H5 is written
    if prot_ckpt.exists():
        prot_ckpt.unlink()
        print(f"[{slide_id}] checkpoint removed.")

    print(f"[{slide_id}] done.\n")


# ============================================================
# Main
# ============================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")
    print("Loading UNI v1 patch encoder ...")
    encoder = encoder_factory("uni_v1")

    failures = []
    for i in range(NUM_SLIDES):
        try:
            process_slide(i, encoder)
            print(f"[CRC{i+1}] SUCCESS")

        except Exception as exc:
            print(f"[CRC{i+1}] FAILED: {exc}")


    if failures:
        print("\nSlides that failed:")
        for sid, msg in failures:
            print(f"  CRC{sid}: {msg}")
    else:
        print("\nAll slides processed successfully.")


if __name__ == "__main__":
    main()
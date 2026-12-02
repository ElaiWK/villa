"""Lazy ZYX inputs and TIFFXYZ reference coordinates for prize diagnostics."""

from __future__ import annotations

import gzip
import json
import zlib
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BoundsZYX = tuple[int, int, int, int, int, int]
ShapeZYX = tuple[int, int, int]


def read_tiff(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.float32)


@dataclass(frozen=True)
class VolumeInfo:
    path: str
    shape_zyx: ShapeZYX
    dtype: str
    backend: str


def _shape3(shape: Any) -> ShapeZYX:
    if len(shape) != 3:
        raise ValueError(f"expected a 3D ZYX volume, got shape {shape}")
    return int(shape[0]), int(shape[1]), int(shape[2])


class _LocalZarrV2:
    """Read intersecting chunks of raw, gzip or zlib local Zarr v2 arrays."""

    def __init__(self, path: Path, level: str) -> None:
        if (path / ".zarray").is_file() and level in {"", "0"}:
            self.path = path
        else:
            self.path = path / level
        metadata = self.path / ".zarray"
        if not metadata.is_file():
            raise FileNotFoundError(f"no local Zarr v2 metadata at {metadata}. Install vc_reader for other stores.")
        meta = json.loads(metadata.read_text(encoding="utf-8"))
        if meta.get("zarr_format") != 2 or meta.get("filters") or meta["order"] not in {"C", "F"}:
            raise ValueError(f"unsupported local Zarr v2 layout at {metadata}. Use vc_reader.")
        self.shape = _shape3(meta["shape"])
        self.chunks = _shape3(meta["chunks"])
        if min(self.chunks) <= 0 or min(self.shape) < 0:
            raise ValueError(f"invalid shape or chunks in {metadata}")
        self.dtype = np.dtype(meta["dtype"])
        self.fill = meta.get("fill_value")
        self.fill = 0 if self.fill is None else self.fill
        self.order = meta["order"]
        self.separator = meta.get("dimension_separator", ".")
        if self.separator not in {".", "/"}:
            raise ValueError(f"invalid chunk separator in {metadata}")
        self.codec = (meta.get("compressor") or {}).get("id")
        if self.codec not in {None, "gzip", "zlib"}:
            raise ValueError(f"Zarr v2 compressor {self.codec!r} requires vc_reader")

    def __getitem__(self, region: tuple[slice, slice, slice]) -> np.ndarray:
        starts = tuple(axis.start for axis in region)
        stops = tuple(axis.stop for axis in region)
        shape = tuple(high - low for low, high in zip(starts, stops))
        result = np.full(shape, self.fill, dtype=self.dtype)
        block_ranges = [range(low // step, (high - 1) // step + 1)
                        for low, high, step in zip(starts, stops, self.chunks)]
        for key in product(*block_ranges):
            path = self.path / self.separator.join(map(str, key))
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                continue
            if self.codec == "gzip":
                data = gzip.decompress(data)
            elif self.codec == "zlib":
                data = zlib.decompress(data)
            chunk = np.frombuffer(data, dtype=self.dtype).reshape(self.chunks, order=self.order)
            destination, source = [], []
            for i, step, low, high in zip(key, self.chunks, starts, stops):
                start = i * step
                common_start, common_end = max(low, start), min(high, start + step)
                destination.append(slice(common_start - low, common_end - low))
                source.append(slice(common_start - start, common_end - start))
            result[tuple(destination)] = chunk[tuple(source)]
        return result


class LazyVolume3D:
    """Read a bounded crop through volume_io, mmap, or the local v2 reader."""

    def __init__(self, path: str | Path, level: str = "0") -> None:
        self.path = str(path)
        if not level or not level.isdecimal():
            raise ValueError("level must be a nonnegative pyramid level")
        self._shared_bbox = None
        if Path(path).suffix.lower() == ".npy":
            if level != "0":
                raise ValueError("NumPy volumes have only level 0")
            self._array = np.load(path, mmap_mode="r", allow_pickle=False)
            self.backend = "numpy_mmap"
        else:
            try:
                from ..volume_io import open_volume, read_bbox_with_padding
            except ImportError as exc:
                if not (exc.name or "").startswith("vc_reader"):
                    raise
                if "://" in self.path:
                    raise ValueError("remote Zarr requires vc_reader") from exc
                self._array = _LocalZarrV2(Path(path), level)
                self.backend = "pure_zarr_v2"
            else:
                self._array = open_volume(self.path, level)
                self._shared_bbox = read_bbox_with_padding
                self.backend = "vc_reader"
        self.shape = _shape3(self._array.shape)
        self.dtype = np.dtype(self._array.dtype)
        if self.dtype.kind not in "buif":
            raise ValueError(f"expected a numeric volume, got {self.dtype}")

    @property
    def info(self) -> VolumeInfo:
        return VolumeInfo(self.path, self.shape, str(self.dtype), self.backend)

    def read_roi(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Read a half-open ZYX crop, padding outside the source with zeros."""
        starts = z0, y0, x0
        stops = z1, y1, x1
        shape = tuple(b - a for a, b in zip(starts, stops))
        if min(shape) <= 0:
            raise ValueError("bbox must have positive extents")
        if self._shared_bbox is not None:
            return self._shared_bbox(self._array, (*starts, *stops))[0]
        low = tuple(max(0, start) for start in starts)
        high = tuple(min(size, stop) for size, stop in zip(self.shape, stops))
        out = np.zeros(shape, dtype=self.dtype)
        if all(a < b for a, b in zip(low, high)):
            destination = tuple(slice(a - start, b - start) for a, b, start in zip(low, high, starts))
            out[destination] = self._array[tuple(slice(a, b) for a, b in zip(low, high))]
        return out


def load_tifxyz_surface(
    seg_dir: str | Path, target_shape_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a reference grid and preserve invalid vertices when resampling."""
    folder = Path(seg_dir)
    try:
        from vc_reader import tifxyz
    except ImportError as exc:
        if not (exc.name or "").startswith("vc_reader"):
            raise
        x, y, z = (read_tiff(folder / f"{axis}.tif") for axis in "xyz")
        xyz = np.stack((x, y, z), axis=-1)
        valid = np.isfinite(xyz).all(axis=-1) & (xyz >= 0).all(axis=-1) & (xyz != 0).any(axis=-1)
    else:
        surface = tifxyz.read(folder, mask=False)
        xyz = np.asarray(surface.xyz, dtype=np.float32)
        valid = np.asarray(surface.valid, dtype=bool)
    if target_shape_hw is not None and valid.shape != target_shape_hw:
        height, width = target_shape_hw
        size = width, height
        support = np.asarray(Image.fromarray(valid.astype(np.float32)).resize(size, Image.Resampling.BILINEAR))
        xyz = np.stack([
            np.asarray(Image.fromarray(np.where(valid, axis, 0)).resize(size, Image.Resampling.BILINEAR))
            for axis in np.moveaxis(xyz, -1, 0)
        ], axis=-1)
        valid = support >= 1 - 1e-6
    x, y, z = np.moveaxis(xyz, -1, 0)
    return x, y, z, valid


def normalize_pred_array(arr: np.ndarray) -> np.ndarray:
    """Convert uint8 or uint16 scores to [0, 1] and preserve float scores."""
    result = arr.astype(np.float32, copy=False)
    if arr.dtype.kind == "u" and arr.dtype.itemsize in {1, 2}:
        return result / np.iinfo(arr.dtype).max
    return result

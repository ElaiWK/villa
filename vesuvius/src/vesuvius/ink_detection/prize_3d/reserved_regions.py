"""Audit authored training regions against the 3D Ink Detection Prize rules."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence, TypedDict

import numpy as np

from .volumes import load_tifxyz_surface, read_tiff

MAX_CROP_UM = 2500.0

Severity = Literal["PASS", "WARN", "FAIL"]


class Finding(TypedDict):
    severity: Severity
    code: str
    entry_label: str
    message: str
    details: dict[str, Any]


class AuditResult(TypedDict):
    compliant: bool
    summary: dict[str, int]
    findings: list[Finding]


@dataclass(frozen=True)
class ReservedRegion:
    scroll: str
    volume_id: str
    zarr_name: str
    z_total: int
    voxel_size_um: float
    other_volumes: tuple[str, ...]

    @property
    def reserved_z_start(self) -> int:
        return 2 * self.z_total // 3


@dataclass(frozen=True)
class TrainingRegionEntry:
    label: str
    scroll: str
    volume: str
    z_min: float | None
    z_max: float | None
    voxel_size_um: float | None = None
    crop_voxels_zyx: Sequence[int] | None = None
    z_is_crop_center: bool = False
    split: str = "train"
    volume_level: int = 0


def _finding(severity: Severity, code: str, label: str, message: str, **details: Any) -> Finding:
    return Finding(severity=severity, code=code, entry_label=label, message=message, details=details)


def normalize_scroll_name(name: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    match = re.fullmatch(r"(?:pherc)?(\d+)([a-z]?)", key)
    if match:
        return f"pherc{int(match[1]):04d}{match[2]}"
    return key


def parse_voxel_um_from_name(name: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)um", name, re.IGNORECASE)
    return float(match[1]) if match else None


def build_reserved_index(catalog_path: str | Path | None = None) -> dict[str, ReservedRegion]:
    """Read the packaged catalog or an explicit catalog in the same schema."""
    source = Path(catalog_path) if catalog_path is not None else files(__package__).joinpath(
        "reserved_regions_catalog.json"
    )
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("reserved-region catalog must contain at least one volume")
    entries: dict[str, ReservedRegion] = {}
    for row in rows:
        name = str(row["zarr_name"])
        raw_um = row.get("voxel_size_um")
        # Fast Zarr headers can have unit scale. Prefer the published voxel size in that case.
        filename_um = parse_voxel_um_from_name(name)
        voxel_um = filename_um if raw_um in (None, 1.0) and filename_um is not None else float(raw_um)
        reg = ReservedRegion(
            scroll=str(row["scroll"]), volume_id=str(row["volume_id"]), zarr_name=name,
            z_total=int(row["z_total"] if "z_total" in row else row["shape_zyx"][0]),
            voxel_size_um=voxel_um,
            other_volumes=tuple(row.get("other_zarr_volumes", row.get("other_volumes", ()))),
        )
        key = normalize_scroll_name(reg.scroll)
        if key in entries or reg.z_total < 1 or not math.isfinite(voxel_um) or voxel_um <= 0:
            raise ValueError(f"invalid or duplicate reserved volume for {reg.scroll}")
        entries[key] = reg
    return entries


def extract_tifxyz_z_bounds(seg_dir: str | Path) -> tuple[float, float]:
    """Use stored Z values when available, otherwise use the XYZ metadata box."""
    path = Path(seg_dir)
    z_path = path / "z.tif"
    if z_path.is_file():
        if (path / "x.tif").is_file() and (path / "y.tif").is_file():
            _, _, z, valid = load_tifxyz_surface(path)
        else:
            z = read_tiff(z_path)
            valid = np.isfinite(z) & (z >= 0)
        if not valid.any():
            raise ValueError(f"no valid vertices in {z_path}")
        return float(z[valid].min()), float(z[valid].max())
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    box = meta.get("bbox")
    if isinstance(box, list) and len(box) == 2 and all(
        isinstance(point, list) and len(point) == 3 for point in box
    ):
        return float(box[0][2]), float(box[1][2])
    raise ValueError(f"no XYZ bounds in {path}")


def _crop_shape(values: Sequence[int]) -> tuple[int, int, int]:
    if len(values) != 3 or any(isinstance(v, bool) or int(v) != v or v <= 0 for v in values):
        raise ValueError("crop shape must contain three positive integer dimensions in ZYX order")
    return int(values[0]), int(values[1]), int(values[2])


def audit_crop_size(label: str, crop_voxels_zyx: Sequence[int], voxel_size_um: float) -> Finding:
    """Check the limit independently along each axis of one isotropic crop."""
    shape = _crop_shape(crop_voxels_zyx)
    if not math.isfinite(voxel_size_um) or voxel_size_um <= 0:
        raise ValueError("voxel size must be positive and finite")
    dims_mm = [n * voxel_size_um / 1000 for n in shape]
    over = max(dims_mm) > MAX_CROP_UM / 1000 + 1e-9
    return _finding(
        "FAIL" if over else "PASS", "CROP_EXCEEDS_2_5MM" if over else "CROP_SIZE_OK", label,
        f"Crop extent ZYX is {', '.join(f'{dim:.6f}' for dim in dims_mm)} mm (limit 2.5 mm per axis).",
        crop_voxels_zyx=list(shape), dims_mm=dims_mm,
    )


def _volume_matches(path: str, volume_id: str) -> bool:
    return bool(re.search(rf"(?<!\d){re.escape(volume_id)}(?!\d)", path))


def _reserved_for(entry: TrainingRegionEntry, index: Mapping[str, ReservedRegion]) -> ReservedRegion | None:
    for reg in index.values():
        if _volume_matches(entry.volume, reg.volume_id) or any(
            _volume_matches(entry.volume, alias.split("-", 1)[0]) for alias in reg.other_volumes
        ):
            return reg
    return index.get(normalize_scroll_name(entry.scroll))


def _official_dinovol(checkpoint: str) -> bool:
    # Require an explicit Hugging Face owner/model reference. A local basename
    # cannot establish that the stored weights are an official release.
    return bool(re.fullmatch(
        r"(?:https://huggingface\.co/)?scrollprize/dinovol[_-][a-z0-9._-]+/?",
        checkpoint.strip(), re.IGNORECASE,
    ))


def audit_training_entries(
    entries: Sequence[TrainingRegionEntry],
    reserved_index: Mapping[str, ReservedRegion] | None = None,
    pretrained_backbones: Sequence[str] = (),
) -> AuditResult:
    """Audit declared inputs. Warnings that require evidence prevent a compliant verdict."""
    index = build_reserved_index() if reserved_index is None else reserved_index
    findings: list[Finding] = []
    for checkpoint in dict.fromkeys(pretrained_backbones):
        if _official_dinovol(checkpoint):
            findings.append(_finding("PASS", "DINOVOL_EXCEPTION_OK", checkpoint,
                                     "Declared official ScrollPrize DINOVOL checkpoint."))
        else:
            findings.append(_finding("WARN", "NON_DINOVOL_BACKBONE", checkpoint,
                                     "Check the training and distillation data for this checkpoint.",
                                     requires_review=True))
    for entry in entries:
        if entry.split.lower() in {"validation", "val", "eval", "test"}:
            findings.append(_finding("PASS", "NON_TRAIN_SPLIT_ALLOWED", entry.label,
                                     "Declared evaluation-only split."))
            continue
        reg = _reserved_for(entry, index)
        same_scan = reg is not None and _volume_matches(entry.volume, reg.volume_id)
        um = entry.voxel_size_um
        if um is None and entry.volume_level == 0:
            um = parse_voxel_um_from_name(entry.volume)
            if um is None and same_scan and reg is not None:
                um = reg.voxel_size_um
        if entry.crop_voxels_zyx is not None and um is not None:
            findings.append(audit_crop_size(entry.label, entry.crop_voxels_zyx, um))
        else:
            findings.append(_finding("WARN", "CROP_SIZE_UNVERIFIED", entry.label,
                                     "Supply the crop shape and voxel size at the selected level.",
                                     requires_review=True))
        if reg is None:
            identified = bool(entry.scroll.strip())
            findings.append(_finding(
                "PASS" if identified else "WARN",
                "UNRESERVED_SCROLL" if identified else "SCROLL_UNIDENTIFIED", entry.label,
                "Declared scroll is outside the reserved catalog." if identified else "Identify the training scroll.",
                scroll=entry.scroll, requires_review=not identified,
            ))
            continue
        if not same_scan or entry.volume_level != 0:
            findings.append(_finding(
                "WARN", "ALTERNATE_SCAN_ON_RESERVED_SCROLL" if not same_scan else "COORDINATE_LEVEL_UNVERIFIED",
                entry.label, f"Register the input bounds to level 0 of {reg.volume_id} before comparing Z.",
                listed_volume_id=reg.volume_id, reserved_z_start=reg.reserved_z_start,
                z_total=reg.z_total, requires_review=True,
            ))
            continue
        z_min, z_max = entry.z_min, entry.z_max
        if z_min is None or z_max is None or (entry.z_is_crop_center and entry.crop_voxels_zyx is None):
            findings.append(_finding("WARN", "TRAINING_BOUNDS_UNVERIFIED", entry.label,
                                     "No auditable training Z bounds or crop overhang are available.",
                                     requires_review=True))
            continue
        if not math.isfinite(z_min) or not math.isfinite(z_max) or z_min > z_max:
            raise ValueError(f"{entry.label}: invalid Z bounds")
        overhang = 0
        if entry.z_is_crop_center and entry.crop_voxels_zyx is not None:
            overhang = _crop_shape(entry.crop_voxels_zyx)[0] // 2
        effective_z = z_max + overhang
        leak = effective_z >= reg.reserved_z_start
        findings.append(_finding(
            "FAIL" if leak else "PASS", "RESERVED_Z_THIRD_LEAKAGE" if leak else "RESERVED_Z_THIRD_CLEAN",
            entry.label,
            f"Effective Z max {effective_z:g} {'reaches' if leak else 'is below'} "
            f"the reserved interval [{reg.reserved_z_start}, {reg.z_total}).",
            scroll=reg.scroll, raw_z_range=[z_min, z_max], crop_overhang_vx=overhang,
            effective_z_max=effective_z, reserved_z_start=reg.reserved_z_start,
        ))
    if not entries:
        findings.append(_finding("WARN", "NO_TRAINING_REGIONS", "config", "No training regions declared.",
                                 requires_review=True))
    fail = sum(f["severity"] == "FAIL" for f in findings)
    warn = sum(f["severity"] == "WARN" for f in findings)
    return AuditResult(
        compliant=not fail and not any(f["details"].get("requires_review") for f in findings),
        summary={"pass": len(findings) - fail - warn, "warn": warn, "fail": fail},
        findings=findings,
    )


def _dataset_scroll(source: Mapping[str, Any]) -> str:
    if source.get("sampling_scroll"):
        return str(source["sampling_scroll"])
    for name in ("volume_path", "segments_path"):
        match = re.search(r"pherc[._\- ]?(?:paris[._\- ]?\d+|\d+[a-z]?)",
                          str(source.get(name) or ""), re.IGNORECASE)
        if match:
            return match[0]
    return ""


def audit_vesuvius_config(
    config_path: str | Path, reserved_index: Mapping[str, ReservedRegion] | None = None
) -> AuditResult:
    """Audit local segment bounds and extra patch centers, mirroring the first-source loader."""
    path = Path(config_path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    patch = _crop_shape(cfg["patch_size"]) if cfg.get("patch_size") is not None else None
    datasets = cfg.get("datasets") or []
    entries: list[TrainingRegionEntry] = []
    for i, ds in enumerate(datasets):
        root = Path(str(ds.get("segments_path") or "")).expanduser()
        kwargs = dict(scroll=_dataset_scroll(ds), volume=str(ds.get("volume_path") or ""),
                      voxel_size_um=ds.get("voxel_size_um"), crop_voxels_zyx=patch,
                      z_is_crop_center=True, split=str(ds.get("split", "train")),
                      volume_level=int(ds.get("volume_scale", 0)))
        if not ds.get("segments_path") or not root.is_dir():
            entries.append(TrainingRegionEntry(f"dataset[{i}]", z_min=None, z_max=None, **kwargs))
            continue
        if (root / "z.tif").is_file() or root.suffix == ".tifxyz":
            segments = [root]
        else:
            segments = sorted({z.parent for z in root.rglob("z.tif")} |
                              {p for p in root.rglob("*.tifxyz") if p.is_dir()})
        if not segments:
            segments = [root]
        selected = ds.get("segments") or ds.get("segment_names") or ()
        for seg in segments:
            if selected and seg.name not in selected and seg.stem not in selected:
                continue
            try:
                z_min, z_max = extract_tifxyz_z_bounds(seg)
            except (OSError, ValueError, TypeError):
                z_min = z_max = None
            entries.append(TrainingRegionEntry(f"dataset[{i}]:{seg.name}", z_min=z_min, z_max=z_max, **kwargs))
        if not any(e.label.startswith(f"dataset[{i}]:") for e in entries):
            entries.append(TrainingRegionEntry(f"dataset[{i}]", z_min=None, z_max=None, **kwargs))

    extra = cfg.get("extra_patches") or {}
    if extra.get("enabled"):
        coordinates = extra.get("coords_xyz") or []
        jitter = int(extra.get("jitter", 1024))
        if not datasets or not coordinates or jitter < 0 or any(
            len(row) != 3 or not all(math.isfinite(float(v)) for v in row) for row in coordinates
        ):
            raise ValueError("extra_patches requires a source, finite XYZ triples and nonnegative jitter")
        ds = datasets[0]
        zs = [int(row[2]) for row in coordinates]
        entries.append(TrainingRegionEntry(
            "extra_patches.coords_xyz", _dataset_scroll(ds), str(ds.get("volume_path") or ""),
            min(zs) - jitter, max(zs) + jitter, ds.get("voxel_size_um"), patch,
            z_is_crop_center=True, volume_level=int(ds.get("volume_scale", 0)),
        ))

    dynamic = cfg.get("dynamic_label") or {}
    checkpoints = [cfg.get("checkpoint")]
    if dynamic.get("enabled", True):
        checkpoints.extend(dynamic.get(key) for key in (
            "primary_ckpt", "ensemble_ckpt", "dinovol_checkpoint", "teacher_ckpt", "dino_ckpt", "unet_ckpt",
        ))
    return audit_training_entries(entries, reserved_index, [str(value) for value in checkpoints if value])


def format_reserved_table_md(index: Mapping[str, ReservedRegion]) -> str:
    lines = [
        "| Scroll | Volume ID | Voxel (µm) | Total Z | Reserved Z |",
        "|---|---|---:|---:|---|",
    ]
    for reg in sorted(index.values(), key=lambda reg: reg.scroll):
        lines.append(f"| {reg.scroll} | `{reg.volume_id}` | {reg.voxel_size_um:.3f} | {reg.z_total} "
                     f"| `[{reg.reserved_z_start}, {reg.z_total})` |")
    return "\n".join(lines)


def format_submission_disclosure_md(result: AuditResult, source_label: str,
                                    index: Mapping[str, ReservedRegion]) -> str:
    status = "COMPLIANT" if result["compliant"] else "NON-COMPLIANT OR UNVERIFIED"
    lines = ["# 3D Ink Prize training-region audit", "", f"- Config: `{source_label}`",
             f"- Status: **{status}**", "", "| Severity | Code | Entry | Details |", "|---|---|---|---|"]
    for row in result["findings"]:
        message = row["message"].replace("|", r"\|")
        lines.append(f"| {row['severity']} | `{row['code']}` | `{row['entry_label']}` | {message} |")
    return "\n".join(lines + ["", "## Reserved regions", "", format_reserved_table_md(index), ""])

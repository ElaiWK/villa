"""Regression coverage for the 3D prize audit and localization CLI."""

from __future__ import annotations

from dataclasses import asdict, replace
import builtins
import json
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np
from PIL import Image
import pytest

from vesuvius.ink_detection.prize_3d.antibleed import (
    average_precision,
    evaluate_3d_ink_volume,
    evaluate_unsupervised_3d_localization,
)
from vesuvius.ink_detection.prize_3d.reserved_regions import (
    TrainingRegionEntry,
    audit_crop_size,
    audit_training_entries,
    build_reserved_index,
)
from vesuvius.ink_detection.prize_3d.volumes import LazyVolume3D

MODULE = "vesuvius.ink_detection.prize_3d"
CUTOFF = 2 * 18977 // 3
VOLUME = "20250820131727-9.362um.zarr"
CONFIGS = Path(__file__).resolve().parents[2] / "src/vesuvius/ink_detection/configs"


def _entry(z: int, *, center: bool = False) -> TrainingRegionEntry:
    return TrainingRegionEntry("case", "PHerc1203", VOLUME, 0, z,
                               crop_voxels_zyx=(256, 256, 256), z_is_crop_center=center)


def _run_cli(*args: str | Path, expected: int = 0) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-m", MODULE, *map(str, args)], capture_output=True, text=True, check=False,
    )
    assert proc.returncode == expected, f"exit {proc.returncode}, expected {expected}\n{proc.stdout}\n{proc.stderr}"
    return proc


@pytest.mark.parametrize("overhang", [0, 128])
@pytest.mark.parametrize("shift", [-1, 0])
def test_reserved_boundary(overhang, shift):
    reg = build_reserved_index()["pherc1203"]
    assert reg.z_total == 18977 and reg.reserved_z_start == CUTOFF == 12651
    report = audit_training_entries([_entry(CUTOFF + shift - overhang, center=bool(overhang))])
    finding = report["findings"][-1]
    assert finding["severity"] == ("PASS" if shift == -1 else "FAIL")
    assert finding["details"]["effective_z_max"] == CUTOFF + shift
    assert finding["details"]["crop_overhang_vx"] == overhang
    assert report["compliant"] == (shift == -1)


@pytest.mark.parametrize("shift", [-1, 0])
def test_extra_patch_boundary_and_cli_codes(tmp_path, shift):
    # Metadata would incorrectly flag the first crop. The stored coordinates take precedence.
    surface = tmp_path / "segment.tifxyz"
    surface.mkdir()
    Image.fromarray(np.array([[0, 16], [32, 64]], dtype=np.float32)).save(surface / "z.tif")
    (surface / "meta.json").write_text(json.dumps({"bbox": [[0, 0, 20000], [4, 4, 21000]]}))
    config = {
        "patch_size": [256, 256, 256],
        "datasets": [{"sampling_scroll": "1203", "volume_path": VOLUME, "segments_path": str(surface)}],
        "extra_patches": {"enabled": True, "jitter": 11, "coords_xyz": [
            [11, 22, CUTOFF + shift - 11 - 128], [30000, 40000, 11000],
        ]},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    report = json.loads(_run_cli("audit-config", path, "--json", expected=int(shift == 0)).stdout)
    evidence = {f["entry_label"]: f for f in report["findings"] if "effective_z_max" in f["details"]}
    assert evidence["dataset[0]:segment.tifxyz"]["details"]["effective_z_max"] == 192
    assert evidence["extra_patches.coords_xyz"]["details"]["effective_z_max"] == CUTOFF + shift
    assert report["compliant"] == (shift == -1)

    output = tmp_path / "report.md"
    _run_cli("submission-report", path, "--out", output, expected=int(shift == 0))
    assert "extra_patches.coords_xyz" in output.read_text()


@pytest.mark.parametrize(("shape", "um", "severity"), [
    ((250, 250, 250), 10.0, "PASS"),
    ((250, 251, 250), 10.0, "FAIL"),
    ((250, 250, 251), 10.0, "FAIL"),
    ((267, 256, 256), 9.362, "PASS"),
    ((268, 256, 256), 9.362, "FAIL"),
])
def test_physical_crop_limit(shape, um, severity):
    assert audit_crop_size("crop", shape, um)["severity"] == severity


def test_alt_resolution_requires_registration():
    alternate = replace(
        _entry(9000), scroll="", volume="20260319130212-2.403um-0.2m-77keV-masked.zarr",
        crop_voxels_zyx=(1000, 256, 256),
    )
    report = audit_training_entries([alternate])
    size, alternate_warning = report["findings"]
    assert size["code"] == "CROP_SIZE_OK"
    assert size["details"]["dims_mm"][0] == pytest.approx(2.403)
    assert alternate_warning["severity"] == "WARN"
    assert alternate_warning["code"] == "ALTERNATE_SCAN_ON_RESERVED_SCROLL"
    assert alternate_warning["details"]["listed_volume_id"] == "20250820131727"
    assert not report["compliant"]


def test_official_dinovol_exception_does_not_cover_local_or_third_party_weights():
    clean = _entry(CUTOFF - 1)
    official = "scrollprize/dinovol_v2_ps8_with_paris4_352500"
    report = audit_training_entries([clean], pretrained_backbones=[official])
    assert report["compliant"]
    assert report["findings"][0]["code"] == "DINOVOL_EXCEPTION_OK"
    report = audit_training_entries([clean], pretrained_backbones=[
        official, "other-user/dinovol_v2", "/tmp/dinovol_v2.pth",
    ])
    assert not report["compliant"]
    assert [(f["code"], f["severity"]) for f in report["findings"][:3]] == [
        ("DINOVOL_EXCEPTION_OK", "PASS"), ("NON_DINOVOL_BACKBONE", "WARN"),
        ("NON_DINOVOL_BACKBONE", "WARN"),
    ]
    assert not audit_training_entries([_entry(CUTOFF)], pretrained_backbones=[official])["compliant"]


def test_shipped_dino_guided_v3_config_is_audited_without_opening_its_inputs():
    path = CONFIGS / "dino_guided_v3.json"
    report = json.loads(_run_cli("audit-config", path, "--json", expected=1).stdout)
    assert report["summary"] == {"pass": 2, "warn": 4, "fail": 0}
    assert {f["entry_label"] for f in report["findings"] if f["code"] == "CROP_SIZE_UNVERIFIED"} == {
        "dataset[0]", "extra_patches.coords_xyz",
    }
    assert sum(f["code"] == "NON_DINOVOL_BACKBONE" for f in report["findings"]) == 2
    assert len(build_reserved_index()) == 13


@pytest.fixture
def sheets():
    depth, height, width = 64, 64, 64
    y = np.arange(height, dtype=np.float32)[None, :, None]

    def profile(center, sigma):
        return np.exp(-0.5 * ((y - center) / sigma) ** 2)

    shape = (depth, height, width)
    ct = np.broadcast_to(20 + 180 * sum(profile(c, 1.8) for c in (18, 32, 46)), shape).copy()
    coords = np.arange(8, 56, dtype=np.float32)
    z, x = np.meshgrid(coords, coords, indexing="ij")
    surface = x, np.full_like(x, 32), z
    recto_all = np.zeros((depth, 1, width), dtype=bool)
    recto_all[24:41, 0, 24:41] = True
    return ct, surface, recto_all, recto_all[8:56, 0, 8:56], profile


@pytest.mark.parametrize("scenario", ["sharp", "symmetric", "asymmetric", "independent"])
def test_supervised_antibleed(sheets, scenario):
    ct, surface, recto, ink, profile = sheets
    prediction = 0.05 + 0.90 * profile(32, 1.5) * recto
    unrelated = np.random.default_rng(42).random(recto.shape) > 0.75
    if scenario == "symmetric":
        prediction = 0.05 + 0.85 * np.minimum(sum(profile(c, 3) for c in (18, 32, 46)), 1) * recto
    elif scenario == "asymmetric":
        prediction += 0.40 * profile(18, 2) * recto + 0.95 * profile(46, 1.5) * unrelated
    elif scenario == "independent":
        prediction += 0.85 * (profile(18, 1.5) + profile(46, 1.5)) * unrelated
    report, geom, _ = evaluate_3d_ink_volume(prediction, ct, *surface, ink, ~ink, max_offset_vx=20)
    assert report.recto_slab_auc == pytest.approx(1.0)
    assert (geom.d_nbr_neg, geom.d_recto, geom.d_nbr_pos) == (-14, 0, 14)
    sides = (report.nbr_neg_bleed_auc, report.nbr_pos_bleed_auc)
    if scenario == "sharp":
        assert sides == pytest.approx((0.5, 0.5), abs=0.05)
        assert report.bleed_leakage_index < 0.1
        assert report.sheet_specificity_auc > 0.99
        assert 2.5 < report.normal_fwhm_voxels < 4.5
    elif scenario == "symmetric":
        assert min(sides) > 0.99
        assert report.bleed_leakage_index > 0.95
        assert report.sheet_specificity_auc < 0.55
    elif scenario == "asymmetric":
        assert max(sides) > 0.99
        assert min(sides) == pytest.approx(0.50, abs=0.08)
        assert report.bleed_leakage_index > 0.95
    else:
        assert sides == pytest.approx((0.5, 0.5), abs=0.08)


def test_unsupervised_without_mesh_or_labels(sheets):
    ct, _, recto, _, profile = sheets
    sharp = 0.05 + 0.9 * profile(32, 1.5) * recto
    fog = np.full(ct.shape, 0.05, dtype=np.float32)
    fog[20:44, 14:50, 20:44] = 0.85
    clear, sheetness, _ = evaluate_unsupervised_3d_localization(sharp, ct)
    smeared, _, _ = evaluate_unsupervised_3d_localization(fog, ct)
    assert clear.sheet_energy_concentration > 0.9 and clear.air_gap_spill_ratio < 0.05
    assert smeared.sheet_energy_concentration < 0.55 and smeared.air_gap_spill_ratio > 0.60
    assert sheetness[32, 32, 32] > sheetness[32, 25, 32]


@pytest.mark.parametrize(("shape", "constant"), [((0, 5, 5), 0), ((6, 5, 5), 0), ((6, 5, 5), 8)])
def test_empty_and_constant_inputs_are_finite(shape, constant):
    image = np.full(shape, constant, dtype=np.float32)
    report, sheetness, gate = evaluate_unsupervised_3d_localization(image, image)
    assert report.sheet_energy_concentration == report.air_gap_spill_ratio == 0.0
    assert sheetness.shape == gate.shape == shape and not np.any(sheetness) and not np.any(gate)
    json.dumps(asdict(report), allow_nan=False)


def test_constant_supervised_volume_and_missing_labels(sheets):
    ct, surface, _, ink, _ = sheets
    const = np.zeros_like(ct)
    report, geom, _ = evaluate_3d_ink_volume(const, const, *surface, ink, ~ink)
    assert report.recto_slab_auc == 0.5
    assert geom.d_nbr_neg is None and geom.d_nbr_pos is None
    assert report.bleed_leakage_index is None
    missing, _, _ = evaluate_3d_ink_volume(const, const, *surface, ink & False, ink & False)
    assert missing.recto_slab_auc is None and missing.recto_slab_ap is None
    for result in (report, missing):
        json.dumps(asdict(result), allow_nan=False)


def test_average_precision_is_invariant_to_ties():
    values = np.ones(4)
    assert average_precision(np.array([1, 0, 1, 0]), values) == 0.5
    assert average_precision(np.array([0, 0, 1, 1]), values) == 0.5


def _write_ome(root, values, *, codec=None, fill=0):
    level = root / "0"
    level.mkdir(parents=True)
    (root / ".zgroup").write_text('{"zarr_format":2}')
    (root / ".zattrs").write_text(json.dumps({
        "multiscales": [{"version": "0.4", "axes": [{"name": a, "type": "space"} for a in "zyx"],
                         "datasets": [{"path": "0", "coordinateTransformations": [
                             {"type": "scale", "scale": [1, 1, 1]},
                         ]}]}],
    }))
    chunk_shape = (4, 4, 4)
    (level / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": values.shape, "chunks": chunk_shape, "dtype": values.dtype.str,
        "fill_value": fill, "order": "C", "filters": None, "dimension_separator": "/",
        "compressor": {"id": "zlib", "level": 1} if codec else None,
    }))
    for key in np.ndindex(*(n // 4 for n in values.shape)):
        sub = values[tuple(slice(i * 4, i * 4 + 4) for i in key)]
        if np.all(sub == fill):
            continue
        path = level.joinpath(*map(str, key))
        path.parent.mkdir(parents=True, exist_ok=True)
        data = sub.tobytes()
        path.write_bytes(zlib.compress(data, level=1) if codec else data)


@pytest.fixture
def standalone(monkeypatch):
    real_import = builtins.__import__

    def import_without_native(name, globals=None, locals=None, fromlist=(), level=0):
        if name in {"volume_io", "vc_reader"} or name.startswith("vc_reader."):
            raise ModuleNotFoundError("native reader disabled for this test", name="vc_reader")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_native)


def test_lazy_fallback_crosses_chunks_and_pads_with_zero(tmp_path, standalone):
    source = tmp_path / "scan.ome.zarr"
    volume = np.arange(8**3, dtype=np.uint16).reshape((8, 8, 8))
    volume[:4, :4, :4] = 9
    _write_ome(source, volume, codec="zlib", fill=9)
    # A deliberately corrupt, nonintersecting chunk must not be opened.
    (source / "0/1/1/1").write_bytes(b"unused chunk")
    reader = LazyVolume3D(source)
    assert reader.info.backend == "pure_zarr_v2"
    crop = reader.read_roi(-1, 6, 1, 4, 1, 6)
    assert not np.any(crop[0])
    np.testing.assert_array_equal(crop[1:], volume[:6, 1:4, 1:6])
    with pytest.raises(ValueError, match="positive extents"):
        reader.read_roi(3, 3, 0, 1, 0, 1)


def test_lazy_vc_reader_round_trip(tmp_path):
    pytest.importorskip("vc_reader")
    source = tmp_path / "native.ome.zarr"
    volume = np.arange(8**3, dtype=np.uint16).reshape((8, 8, 8))
    _write_ome(source, volume)
    reader = LazyVolume3D(source)
    assert reader.info.backend == "vc_reader"
    np.testing.assert_array_equal(reader.read_roi(2, 6, 1, 7, 1, 6), volume[2:6, 1:7, 1:6])


def test_label_free_zarr_and_npy_cli_round_trip(tmp_path):
    ct = np.zeros((16, 16, 16), dtype=np.uint8)
    ct[:, 7:10] = 220
    prediction = np.zeros_like(ct)
    prediction[4:12, 8, 4:12] = 220
    for name, image in (("ct", ct), ("prediction", prediction)):
        _write_ome(tmp_path / f"{name}.zarr", image)
        np.save(tmp_path / f"{name}.npy", image)
    common = ["--bbox", "2", "14", "3", "13", "1", "15", "--voxel_um", "8.640"]
    json_path, png_path = tmp_path / "evaluation.json", tmp_path / "evaluation.png"
    zarr = json.loads(_run_cli(
        "eval-antibleed", "--pred", tmp_path / "prediction.zarr", "--ct", tmp_path / "ct.zarr",
        "--out_json", json_path, "--out-png", png_path, "--json", *common,
    ).stdout)
    npy = json.loads(_run_cli(
        "eval-antibleed", "--pred", tmp_path / "prediction.npy", "--ct", tmp_path / "ct.npy", "--json", *common,
    ).stdout)
    assert zarr["evaluated_roi_zyx"] == [2, 14, 3, 13, 1, 15]
    assert zarr["unsupervised_3d_localization"] == npy["unsupervised_3d_localization"]
    assert "supervised_normal_antibleed" not in zarr
    assert json.loads(json_path.read_text()) == zarr
    with Image.open(png_path) as image:
        image.verify()


def test_neighbor_window_truncated_is_not_reported_clean(sheets):
    ct, surface, recto, ink, profile = sheets
    scores = 0.05 + 0.9 * profile(32, 1.5) * recto
    measured, _, _ = evaluate_3d_ink_volume(
        scores, ct, *surface, ink, ~ink, max_offset_vx=14, explicit_neighbor_offsets=(-14, 10),
    )
    assert measured.neighbor_offsets == [10]
    assert measured.unmeasured_neighbor_offsets == [-14]
    assert measured.nbr_neg_bleed_auc is None
    assert measured.bleed_leakage_index is None


def test_supervised_cli_round_trip(tmp_path, sheets):
    ct, surface, recto, ink, profile = sheets
    pred = 0.05 + 0.9 * profile(32, 1.5) * recto
    np.save(tmp_path / "ct.npy", ct)
    np.save(tmp_path / "pred.npy", pred)
    mesh = tmp_path / "surface.tifxyz"
    mesh.mkdir()
    (mesh / "meta.json").write_text('{"format":"tifxyz","uuid":"surface","scale":[1,1]}')
    for axis, positions in zip("xyz", surface):
        Image.fromarray(positions).save(mesh / f"{axis}.tif")
    labels = tmp_path / "labels.png"
    Image.fromarray(np.where(ink, 255, 0).astype(np.uint8)).save(labels)
    report = json.loads(_run_cli(
        "eval-antibleed", "--pred", tmp_path / "pred.npy", "--ct", tmp_path / "ct.npy",
        "--tifxyz", mesh, "--ink-label", labels, "--max-offset", "20", "--json",
    ).stdout)
    scores = report["supervised_normal_antibleed"]["metrics"]
    assert scores["recto_slab_auc"] == 1.0 and scores["worst_neighbor_bleed_auc"] == 0.5
    assert scores["unmeasured_neighbor_offsets"] == []


def test_empty_npy_cli(tmp_path):
    path = tmp_path / "empty.npy"
    np.save(path, np.empty((0, 5, 5), dtype=np.float32))
    report = json.loads(_run_cli("eval-antibleed", "--pred", path, "--ct", path, "--json").stdout)
    assert report["unsupervised_3d_localization"]["sheet_energy_concentration"] == 0

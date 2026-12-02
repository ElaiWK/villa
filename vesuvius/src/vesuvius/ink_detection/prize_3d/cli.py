"""Command line for the 3D Ink Detection Prize diagnostics."""
from __future__ import annotations

from argparse import Namespace
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from vesuvius.utils.cli import HyphenUnderscoreParser

from .reserved_regions import (
    TrainingRegionEntry,
    audit_training_entries,
    audit_vesuvius_config,
    build_reserved_index,
    extract_tifxyz_z_bounds,
    format_reserved_table_md,
    format_submission_disclosure_md,
)
from .volumes import (
    LazyVolume3D,
    load_tifxyz_surface,
    normalize_pred_array,
)

def _run_eval_antibleed(args: Namespace) -> int:
    from .antibleed import (
        evaluate_3d_ink_volume,
        evaluate_unsupervised_3d_localization,
        render_antibleed_diagnostic_png,
        report_to_dict,
    )

    prediction = LazyVolume3D(args.pred, level=args.level)
    ct = LazyVolume3D(args.ct, level=args.level)
    if prediction.shape != ct.shape:
        raise ValueError(f"prediction shape {prediction.shape} differs from CT shape {ct.shape}")
    if args.ink_label and not args.tifxyz:
        raise ValueError("--ink-label requires --tifxyz")
    if not 0 <= args.ink_lo < args.ink_hi <= 1:
        raise ValueError("ink thresholds must satisfy 0 <= ink-lo < ink-hi <= 1")
    if not 0 <= args.slab_half_width <= args.max_offset or args.max_offset < 1:
        raise ValueError("normal offsets must cover the requested recto slab")

    dimensions = ct.shape
    bbox = args.bbox
    surface = label = None
    if args.ink_label:
        with Image.open(args.ink_label) as image:
            label = np.asarray(image.convert("L"), dtype=np.float32) / 255
    if args.tifxyz:
        surface = load_tifxyz_surface(args.tifxyz, target_shape_hw=None if label is None else label.shape)
        valid = surface[3]
        if bbox is None:
            if not valid.any():
                raise ValueError("no valid TIFFXYZ vertices to derive a bounding box")
            pad = args.max_offset + 4
            bbox = []
            for axis, length in zip(surface[2::-1], dimensions):
                observed = axis[valid]
                bbox.extend((max(0, int(np.floor(observed.min())) - pad),
                             min(length, int(np.ceil(observed.max())) + pad + 1)))

    if bbox is None:
        bbox = [0, dimensions[0], 0, dimensions[1], 0, dimensions[2]]
    z0, z1, y0, y1, x0, x1 = bbox
    if min(dimensions) == 0 and args.bbox is None and surface is None:
        ct_roi = np.empty(dimensions, dtype=np.float32)
        pred_roi = np.empty_like(ct_roi)
    else:
        if any(not 0 <= low < high <= length for low, high, length in
               zip((z0, y0, x0), (z1, y1, x1), dimensions)):
            raise ValueError("--bbox must be a nonempty half-open crop within the input arrays")
        ct_roi = ct.read_roi(z0, z1, y0, y1, x0, x1).astype(np.float32, copy=False)
        pred_roi = normalize_pred_array(prediction.read_roi(z0, z1, y0, y1, x0, x1))

    ink_mask = bg_mask = None
    if surface is not None and label is not None:
        sx, sy, sz, surface_valid = surface
        sx, sy, sz = sx - x0, sy - y0, sz - z0
        in_roi = (surface_valid & (sz >= 0) & (sz <= z1 - z0 - 1)
                  & (sy >= 0) & (sy <= y1 - y0 - 1) & (sx >= 0) & (sx <= x1 - x0 - 1))
        ink_mask = in_roi & (label >= args.ink_hi)
        bg_mask = in_roi & (label <= args.ink_lo)

    out_bundle: dict[str, Any] = {
        "pred_volume": asdict(prediction.info),
        "ct_volume": asdict(ct.info),
        "level": args.level,
        "evaluated_roi_zyx": bbox,
    }

    # Always compute label-free, mesh-free unsupervised 3D wrap localization!
    unsup_rep, sheetness, _ = evaluate_unsupervised_3d_localization(
        pred_roi, ct_roi, voxel_size_um=args.voxel_um, hessian_sigma_vx=args.hessian_sigma
    )
    out_bundle["unsupervised_3d_localization"] = asdict(unsup_rep)

    sup_rep = geom = arrays = None
    if ink_mask is not None and bg_mask is not None:
        sup_rep, geom, arrays = evaluate_3d_ink_volume(
            pred_vol_zyx=pred_roi,
            ct_vol_zyx=ct_roi,
            sx=sx,
            sy=sy,
            sz=sz,
            ink_mask=ink_mask,
            bg_mask=bg_mask,
            voxel_size_um=args.voxel_um,
            max_offset_vx=args.max_offset,
            thin_slab_half_width_vx=args.slab_half_width,
            surface_valid=surface_valid,
        )
        out_bundle["supervised_normal_antibleed"] = report_to_dict(sup_rep, geom)

    if args.out_png:
        render_antibleed_diagnostic_png(
            args.out_png,
            ct_vol_zyx=ct_roi,
            pred_vol_zyx=pred_roi,
            report=sup_rep,
            geom=geom,
            arrays=arrays,
            sheetness_zyx=sheetness,
            unsup_report=unsup_rep,
        )
        out_bundle["diagnostic_png"] = args.out_png

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out_bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(out_bundle, indent=2, allow_nan=False))
    else:
        print(f"Evaluated ROI Z=[{z0},{z1}) Y=[{y0},{y1}) X=[{x0},{x1}) | backends=({prediction.backend}, {ct.backend})")
        print(
            f"  [Unsupervised 3D] sheet_energy_conc={unsup_rep.sheet_energy_concentration:.3f} | "
            f"sheet_ridge_conc={unsup_rep.sheet_ridge_concentration:.3f} | "
            f"air_gap_spill={unsup_rep.air_gap_spill_ratio:.3f}"
        )
        if sup_rep is not None:
            print(
                f"  [Supervised Slab] recto_AUC={sup_rep.recto_slab_auc} | AP={sup_rep.recto_slab_ap} | "
                f"nbr-={sup_rep.nbr_neg_bleed_auc} | nbr+={sup_rep.nbr_pos_bleed_auc} | "
                f"leakage={sup_rep.bleed_leakage_index} | air_gap_spill={sup_rep.air_gap_spill_ratio} | "
                f"FWHM={sup_rep.normal_fwhm_um} um"
            )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = HyphenUnderscoreParser(
        prog="python -m vesuvius.ink_detection.prize_3d",
        description="Audit reserved 3D ink regions and measure cross-sheet leakage",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tab = sub.add_parser("table", help="Print official 13-scroll reserved evaluation z-ranges")
    p_tab.add_argument("--catalog", type=Path, help="Alternate reserved volume catalog JSON")

    p_cfg = sub.add_parser("audit-config", help="Audit a vesuvius ink_detection JSON config")
    p_cfg.add_argument("config_json", type=Path, help="Path to vesuvius ink_detection config JSON")
    p_cfg.add_argument("--catalog", type=Path, help="Alternate reserved volume catalog JSON")
    p_cfg.add_argument("--json", action="store_true", help="Output raw JSON")

    p_rep = sub.add_parser("submission-report", help="Generate Markdown compliance disclosure for submission form")
    p_rep.add_argument("config_json", type=Path, help="Path to vesuvius ink_detection config JSON")
    p_rep.add_argument("--catalog", type=Path, help="Alternate reserved volume catalog JSON")
    p_rep.add_argument("--out", default=None, help="Optional output .md file path")

    p_seg = sub.add_parser("audit-tifxyz", help="Audit local .tifxyz folder(s) against reserved z-third")
    p_seg.add_argument("--scroll", required=True, help="Scroll name (e.g. PHerc1203)")
    p_seg.add_argument("--volume", default="", help="Volume ID or zarr filename")
    p_seg.add_argument("--voxel-um", type=float, default=None, help="Physical voxel size in um")
    p_seg.add_argument("--crop-voxels", type=int, nargs=3, default=[256, 256, 256], metavar=("Z", "Y", "X"))
    p_seg.add_argument("--split", default="train", choices=["train", "validation", "eval"])
    p_seg.add_argument("--catalog", type=Path, help="Alternate reserved volume catalog JSON")
    p_seg.add_argument("--json", action="store_true")
    p_seg.add_argument("tifxyz_dirs", nargs="+", help="One or more .tifxyz segment directories")

    p_ev = sub.add_parser("eval-antibleed", help="Evaluate 3D ink predictions (.zarr/.npy) for cross-sheet bleed")
    p_ev.add_argument("--pred", required=True, help="3D ink prediction volume (.zarr or .npy, ZYX)")
    p_ev.add_argument("--ct", required=True, help="3D CT volume (.zarr or .npy, ZYX)")
    p_ev.add_argument("--level", default="0", help="OME-Zarr pyramid level (default: 0)")
    p_ev.add_argument("--tifxyz", default=None, help="Optional .tifxyz directory for normal-slab evaluation")
    p_ev.add_argument("--ink-label", default=None, help="Optional reference ink label PNG aligned to tifxyz")
    p_ev.add_argument("--ink-hi", type=float, default=0.62, help="Ink positive threshold in [0,1]")
    p_ev.add_argument("--ink-lo", type=float, default=0.38, help="Background negative threshold in [0,1]")
    p_ev.add_argument("--bbox", type=int, nargs=6, default=None, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    p_ev.add_argument("--voxel-um", type=float, default=8.640)
    p_ev.add_argument("--max-offset", type=int, default=24)
    p_ev.add_argument("--slab-half-width", type=int, default=2)
    p_ev.add_argument("--hessian-sigma", type=float, default=1.6)
    p_ev.add_argument("--out-json", default=None)
    p_ev.add_argument("--out-png", default=None)
    p_ev.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "eval-antibleed":
        try:
            return _run_eval_antibleed(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    idx = build_reserved_index(args.catalog)

    if args.cmd == "table":
        print(format_reserved_table_md(idx))
        return 0

    if args.cmd == "submission-report":
        res = audit_vesuvius_config(args.config_json, reserved_index=idx)
        md = format_submission_disclosure_md(res, source_label=str(args.config_json), index=idx)
        if args.out:
            Path(args.out).write_text(md, encoding="utf-8")
            print(f"Wrote submission disclosure report: {args.out}")
        else:
            print(md)
        return 0 if res["compliant"] else 1

    if args.cmd == "audit-config":
        res = audit_vesuvius_config(args.config_json, reserved_index=idx)
    elif args.cmd == "audit-tifxyz":
        entries = []
        for sdir in args.tifxyz_dirs:
            zmin, zmax = extract_tifxyz_z_bounds(sdir)
            entries.append(TrainingRegionEntry(
                label=Path(sdir).name,
                scroll=args.scroll,
                volume=args.volume,
                z_min=zmin,
                z_max=zmax,
                voxel_size_um=args.voxel_um,
                crop_voxels_zyx=args.crop_voxels,
                z_is_crop_center=True,
                split=args.split,
            ))
        res = audit_training_entries(entries, reserved_index=idx)
    else:
        return 2

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        status = "COMPLIANT" if res["compliant"] else "NON-COMPLIANT OR UNVERIFIED"
        s = res["summary"]
        print(f"Status: {status} (pass={s['pass']}, warn={s['warn']}, fail={s['fail']})")
        for f in res["findings"]:
            print(f"  [{f['severity']:4s}] {f['code']} ({f['entry_label']}): {f['message']}")
    return 0 if res["compliant"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Build a 2D, 5-channel nnU-Net raw dataset from Webknossos HDF5 angiogram/annotation files.

Each training case is a 5-frame window (center frame +/- 2) written as five single-channel
PNGs (channels _0000.._0004); the label is the center frame's annotation.

Labels:  0 = background, 1 = catheter, 2 = vessel
Bitfield source (per voxel, uint8):  bit1=catheter, bit2=vessel, bit3=stenosis, bit4=unknown.
Stenosis suppresses vessel; catheter+vessel overlap resolves to vessel.

Example:
    python prepare_data_for_nnunetv2.py \
        --images /Volumes/X10Pro/AWIBuffer/Angiostore/WebknossosAngiogramsRevisedUInt8List.h5 \
        --annotations /Volumes/X10Pro/AWIBuffer/Angiostore/WebknossosAnnotationsRevisedUnitized-5-Bitfield.h5 \
        --out-root /Volumes/X10Pro/AWIBuffer/Angiostore/nnUNet_raw \
        --dataset-id 440 --dataset-name AngiographyRevised
"""
import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import cv2
import h5py
import numpy as np


def validate_bitfield(annotation_file: str) -> None:
    """Sanity-check that the annotation file uses the expected 5-bit bitfield encoding."""
    with h5py.File(annotation_file, "r") as f:
        sample = f[sorted(f.keys())[0]][:]
    assert sample.ndim == 3, f"Expected (frames, H, W) bitfield data, got ndim={sample.ndim}"
    assert sample.dtype == np.uint8, f"Expected uint8 bitfield data, got {sample.dtype}"
    max_val = int(sample.max())
    assert max_val <= 31, f"Bitfield values > 31 found (max={max_val}); unexpected annotation layers"
    bit4_fraction = float((sample & 0x10).astype(bool).mean())
    assert bit4_fraction > 0.5, f"Bit 4 (unknown) covers only {bit4_fraction:.1%}; encoding may have changed"
    print(f"Bitfield validation passed (max={max_val}, unknown fraction={bit4_fraction:.1%})")


def bitfield_to_labels(bitfield: np.ndarray) -> np.ndarray:
    """(frames, H, W) uint8 bitfield -> (frames, H, W) uint8 labels {0,1,2}."""
    catheter = (bitfield >> 1) & 1
    vessel = (bitfield >> 2) & 1
    stenosis = (bitfield >> 3) & 1
    vessel_masked = vessel * (1 - stenosis)
    return (catheter + 2 * vessel_masked - catheter * vessel_masked).astype(np.uint8)


def to_uint8(frame: np.ndarray) -> np.ndarray:
    if frame.dtype == np.uint8:
        return frame
    if frame.max() > 1:
        return (frame / frame.max() * 255).astype(np.uint8)
    return (frame * 255).astype(np.uint8)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="Angiogram HDF5 (series -> (F,H,W) uint8)")
    p.add_argument("--annotations", required=True, help="Bitfield annotation HDF5 (series -> (F,H,W) uint8)")
    p.add_argument("--out-root", required=True, help="nnUNet_raw folder; dataset folder is created inside")
    p.add_argument("--dataset-id", type=int, required=True)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--overwrite", action="store_true", help="Allow writing into an existing dataset folder")
    args = p.parse_args()

    out_dir = Path(args.out_root) / f"Dataset{args.dataset_id:03d}_{args.dataset_name}"
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        print(f"ERROR: {out_dir} exists and is not empty (use --overwrite)", file=sys.stderr)
        return 1
    images_dir, labels_dir = out_dir / "imagesTr", out_dir / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    validate_bitfield(args.annotations)

    case_index = []  # [case_id, series, center_idx]
    skipped = {}
    with h5py.File(args.images, "r") as f_img, h5py.File(args.annotations, "r") as f_ann:
        img_keys, ann_keys = set(f_img.keys()), set(f_ann.keys())
        common = sorted(img_keys & ann_keys)
        for k in sorted(img_keys - ann_keys):
            skipped[k] = "no annotation"
        for k in sorted(ann_keys - img_keys):
            skipped[k] = "no images"
        print(f"Image series: {len(img_keys)}  annotation series: {len(ann_keys)}  common: {len(common)}")

        case = 0
        for series in common:
            img = f_img[series][:]
            ann = f_ann[series][:]
            if img.shape != ann.shape:
                skipped[series] = f"shape mismatch images {img.shape} vs annotations {ann.shape}"
                continue
            if img.shape[0] < 5:
                skipped[series] = f"too few frames ({img.shape[0]})"
                continue
            labels = bitfield_to_labels(ann)
            n_frames = img.shape[0]
            for center in range(2, n_frames - 2):
                for ch, fi in enumerate(range(center - 2, center + 3)):
                    cv2.imwrite(str(images_dir / f"Angios_{case:05d}_{ch:04d}.png"), to_uint8(img[fi]))
                cv2.imwrite(str(labels_dir / f"Angios_{case:05d}.png"), labels[center])
                case_index.append([case, series, center])
                case += 1
            print(f"  {series}: {n_frames} frames -> {n_frames - 4} cases (total {case})")

    if skipped:
        print(f"\nSkipped {len(skipped)} series:")
        for k, why in skipped.items():
            print(f"  {k}: {why}")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dataset_json = {
        "_comment": (
            "2D 5-channel angiography: each case is a 5-frame window (all frames, no skipping) "
            "centered on the labelled frame. Labels: background 0, catheter 1, vessel 2 "
            "(stenosis suppressed to background). "
            f"Images: {Path(args.images).name}; annotations: {Path(args.annotations).name}. "
            f"Generated {timestamp}. Case->series map in case_index.json."
        ),
        "channel_names": {str(i): str(i) for i in range(5)},
        "labels": {"background": 0, "catheter": 1, "vessel": 2},
        "numTraining": len(case_index),
        "file_ending": ".png",
    }
    (out_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=4))
    (out_dir / "case_index.json").write_text(json.dumps(
        {"columns": ["case", "series", "center_frame"], "rows": case_index, "skipped": skipped}, indent=1))

    # ── Sanity checks ────────────────────────────────────────────────────
    n_img = len(list(images_dir.glob("*.png")))
    n_lab = len(list(labels_dir.glob("*.png")))
    assert n_img == 5 * len(case_index), f"{n_img} image PNGs for {len(case_index)} cases"
    assert n_lab == len(case_index), f"{n_lab} label PNGs for {len(case_index)} cases"
    # Every PNG must be complete (PNG signature + IEND trailer). An empty label file written
    # to the external drive once slipped through a sampled check and broke preprocessing.
    bad = []
    for png in list(images_dir.glob("*.png")) + list(labels_dir.glob("*.png")):
        with open(png, "rb") as fh:
            head = fh.read(8)
            try:
                fh.seek(-12, 2)
                tail = fh.read()
            except OSError:
                tail = b""
        if head != b"\x89PNG\r\n\x1a\n" or tail[4:8] != b"IEND":
            bad.append(png.name)
    assert not bad, f"{len(bad)} incomplete PNG(s), e.g. {bad[:5]} - re-run with --overwrite"
    rng = random.Random(0)
    for case, _, _ in rng.sample(case_index, min(200, len(case_index))):
        lab = cv2.imread(str(labels_dir / f"Angios_{case:05d}.png"), cv2.IMREAD_UNCHANGED)
        assert lab is not None, f"case {case}: label unreadable"
        assert set(np.unique(lab).tolist()) <= {0, 1, 2}, f"case {case}: labels {np.unique(lab)}"
    print(f"\nWrote {len(case_index)} cases to {out_dir} ({n_img} image PNGs, {n_lab} label PNGs). Checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

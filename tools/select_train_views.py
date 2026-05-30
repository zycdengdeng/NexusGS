#!/usr/bin/env python3
"""
Reproduce NexusGS's deterministic training-view selection so we know exactly
which images (and in what order / index) the optical flow must be generated for.

The logic mirrors scene/dataset_readers.py::readColmapSceneInfo for the default
(llff-style) branch with eval=True, plus the n_views linspace subsampling.
Scene is built with shuffle=False in train.py, so this order is stable.

Output: prints the selected training views with their flow index (0..n_views-1)
and writes <source_path>/<n_views>_views/train_views.txt for the flow generator.

Usage:
    python tools/select_train_views.py --source_path dataset/<scene> --n_views 6 \
        [--images images_8] [--dataset_type llff] [--llffhold 8]
"""
import os
import sys
import glob
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scene.colmap_loader import read_extrinsics_binary, read_extrinsics_text

import numpy as np


def load_image_names(source_path):
    sparse = os.path.join(source_path, "sparse", "0")
    try:
        extr = read_extrinsics_binary(os.path.join(sparse, "images.bin"))
    except Exception:
        extr = read_extrinsics_text(os.path.join(sparse, "images.txt"))
    # dataset_readers keys cameras by .name then sorts cam_infos by image_name
    names = sorted(os.path.basename(extr[k].name) for k in extr)
    return names


def select(names, n_views, dataset_type="llff", llffhold=8):
    # name without extension is what readColmapCameras uses as image_name / rgb_name
    stems = [os.path.splitext(n)[0] for n in names]
    cam_infos = sorted(zip(stems, names), key=lambda x: x[0])  # sort by image_name

    if dataset_type in ("dtu", "blender"):
        raise SystemExit(f"This helper covers the llff-style branch; got {dataset_type}")

    # eval=True branch
    train = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
    if n_views > 0:
        idx_sub = np.linspace(0, len(train) - 1, n_views)
        idx_sub = [round(i) for i in idx_sub]
        train_sel = [c for idx, c in enumerate(train) if idx in idx_sub]
        assert len(train_sel) == n_views, (
            f"got {len(train_sel)} != n_views {n_views}; "
            f"need at least ~{n_views} distinct indices in {len(train)} train imgs"
        )
    else:
        train_sel = train
    return train_sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_path", required=True)
    ap.add_argument("--n_views", type=int, default=6)
    ap.add_argument("--images", default="images_8",
                    help="image folder the flow should be computed on (must match training --images)")
    ap.add_argument("--dataset_type", default="llff")
    ap.add_argument("--llffhold", type=int, default=8)
    args = ap.parse_args()

    names = load_image_names(args.source_path)
    print(f"[info] {len(names)} images in sparse/0")
    sel = select(names, args.n_views, args.dataset_type, args.llffhold)

    img_dir = os.path.join(args.source_path, args.images)
    out_dir = os.path.join(args.source_path, f"{args.n_views}_views")
    os.makedirs(out_dir, exist_ok=True)
    out_txt = os.path.join(out_dir, "train_views.txt")

    print(f"\n[selected {args.n_views} training views] (flow index : stem : file)")
    lines = []
    for idx, (stem, fname) in enumerate(sel):
        # resolve the actual file used for flow (under --images folder)
        candidates = glob.glob(os.path.join(img_dir, stem + ".*"))
        resolved = os.path.basename(candidates[0]) if candidates else fname
        print(f"  {idx} : {stem} : {args.images}/{resolved}")
        lines.append(f"{idx}\t{stem}\t{resolved}")

    with open(out_txt, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[written] {out_txt}")
    print(f"[next] flow files expected at {out_dir}/flow/<stem>_<i>_<j>.flo for all i!=j in 0..{args.n_views-1}")


if __name__ == "__main__":
    main()

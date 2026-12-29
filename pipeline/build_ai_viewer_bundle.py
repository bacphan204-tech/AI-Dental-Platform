"""Adapter: convert 3 separate AI CBCT masks (TAPSeg teeth + pulp, DentalSegmentator jaw/canal)
into a viewer-ready 3D bundle (anatomy.glb, volume.i16.gz, labels.u8.gz, meta.json).

Important design rules (per WORKLOG.md & PRETRAINED_MODEL_REVIEW.md):
- Never mutates or pretends to be ToothFairy3 expert ground truth.
- Keeps teeth, pulp, and jaw/canal as separate input NIfTI files.
- Explicitly maps DentalSegmentator classes to viewer anatomy slots:
    DentalSegmentator 1 (Maxilla & Upper Skull) -> viewer jaw_2 (Upper Jawbone)
    DentalSegmentator 2 (Mandible)              -> viewer jaw_1 (Lower Jawbone)
    DentalSegmentator 5 (Mandibular canal)      -> viewer canal_3 (Left) / canal_4 (Right) by canonical X split
    DentalSegmentator 3/4 (merged teeth)        -> NOT merged over TAPSeg individual teeth.
- Explicitly distinguishes TAPSeg FDI heuristic labels vs raw fallback instance IDs.
- Uses the exact same source-voxel -> render-mm transform convention as tools/build_real_cbct.py.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fast_simplification
import nibabel as nib
import numpy as np
import trimesh
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from anatomy_geometry import align_mask_to_reference, classify_tooth_labels

FDI_NAMES = {
    11: "Upper Right Central Incisor", 12: "Upper Right Lateral Incisor", 13: "Upper Right Canine",
    14: "Upper Right First Premolar", 15: "Upper Right Second Premolar", 16: "Upper Right First Molar",
    17: "Upper Right Second Molar", 18: "Upper Right Third Molar (Wisdom Tooth)",
    21: "Upper Left Central Incisor", 22: "Upper Left Lateral Incisor", 23: "Upper Left Canine",
    24: "Upper Left First Premolar", 25: "Upper Left Second Premolar", 26: "Upper Left First Molar",
    27: "Upper Left Second Molar", 28: "Upper Left Third Molar (Wisdom Tooth)",
    31: "Lower Left Central Incisor", 32: "Lower Left Lateral Incisor", 33: "Lower Left Canine",
    34: "Lower Left First Premolar", 35: "Lower Left Second Premolar", 36: "Lower Left First Molar",
    37: "Lower Left Second Molar", 38: "Lower Left Third Molar (Wisdom Tooth)",
    41: "Lower Right Central Incisor", 42: "Lower Right Lateral Incisor", 43: "Lower Right Canine",
    44: "Lower Right First Premolar", 45: "Lower Right Second Premolar", 46: "Lower Right First Molar",
    47: "Lower Right Second Molar", 48: "Lower Right Third Molar (Wisdom Tooth)",
}

# Same canonical RAS -> Three.js render orientation matrix used in tools/build_real_cbct.py
RAS_TO_RENDER = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
    dtype=np.float64,
)


def _remove_small_islands(binary_mask: np.ndarray, min_voxels: int) -> np.ndarray:
    """Drop tiny floating speckle islands while keeping all valid anatomical components."""
    if min_voxels <= 1 or not np.any(binary_mask):
        return binary_mask
    cc, n = ndi.label(binary_mask)
    if n <= 1:
        return binary_mask
    sizes = np.bincount(cc.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    cleaned = keep[cc]
    return cleaned if np.any(cleaned) else binary_mask


def _extract_mesh(
    binary_block: np.ndarray,
    bbox_start: np.ndarray,
    M: np.ndarray,
    target_faces: int,
    sigma: float = 1.05,
    taubin_iters: int = 20,
) -> Optional[Tuple[trimesh.Trimesh, np.ndarray]]:
    """Extract smooth 3D surface using continuous Signed Distance Field (SDF)
    isosurface marching cubes + non-shrinking Taubin smoothing + welded smooth vertex normals.

    Eliminates 0.3 mm CBCT Z-slice stair-stepping while preserving real cusp, incisal, and root geometry.
    """
    pad = 4
    padded = np.pad(binary_block.astype(bool), pad, mode="constant", constant_values=False)
    if not np.any(padded):
        return None
    # Continuous Signed Distance Field: positive inside structure, negative outside
    sdf = ndi.distance_transform_edt(padded).astype(np.float32) - ndi.distance_transform_edt(~padded).astype(np.float32)
    field = ndi.gaussian_filter(sdf, sigma=sigma)
    if float(field.max()) <= 0.0 or float(field.min()) >= 0.0:
        return None
    verts, faces, _, _ = marching_cubes(field, level=0.0, allow_degenerate=False)
    verts = verts + bbox_start - float(pad)
    verts = (np.c_[verts, np.ones(len(verts))] @ M.T)[:, :3]
    if len(faces) > target_faces:
        verts, faces = fast_simplification.simplify(
            np.ascontiguousarray(verts, dtype=np.float64),
            np.ascontiguousarray(faces, dtype=np.int32),
            target_count=int(target_faces),
            agg=5,
        )
    # process=True welds shared vertices and fixes winding so smooth Phong normals are continuous
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if len(mesh.faces) == 0:
        return None
    if taubin_iters > 0:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=taubin_iters)
    # Trigger fresh smooth vertex normals after Taubin before GLB export
    _ = mesh.vertex_normals
    return mesh, np.asarray(mesh.vertices, dtype=np.float64)


def _mask_bounds(mask: np.ndarray):
    """Find the occupied interval on each axis without allocating coordinates per voxel."""
    bounds = []
    for axis in range(mask.ndim):
        others = tuple(i for i in range(mask.ndim) if i != axis)
        indices = np.flatnonzero(mask.any(axis=others))
        if not indices.size:
            return None
        bounds.append((int(indices[0]), int(indices[-1]) + 1))
    return bounds


def _add_structure(
    scene: trimesh.Scene,
    structures: List[Dict[str, Any]],
    *,
    binary_mask: np.ndarray,
    label_id: int,
    name: str,
    kind: str,
    mesh_name: str,
    M: np.ndarray,
    target_faces: int,
    min_island_voxels: int = 40,
    sigma: float = 1.05,
    taubin_iters: int = 20,
    extra_meta: Optional[Dict[str, Any]] = None,
    voxel_offset=(0, 0, 0),
) -> bool:
    bounds = _mask_bounds(binary_mask)
    if bounds is None:
        return False
    first_crop = tuple(slice(lo, hi) for lo, hi in bounds)
    cleaned = _remove_small_islands(binary_mask[first_crop], min_island_voxels)
    voxels = int(np.count_nonzero(cleaned))
    if voxels < 10:
        return False
    trimmed = _mask_bounds(cleaned)
    origin = np.array([lo + inner_lo for (lo, _), (inner_lo, _) in zip(bounds, trimmed)], dtype=np.float64)
    origin += np.asarray(voxel_offset, dtype=np.float64)
    extracted = _extract_mesh(
        cleaned[tuple(slice(lo, hi) for lo, hi in trimmed)],
        origin,
        M,
        target_faces=target_faces,
        sigma=sigma,
        taubin_iters=taubin_iters,
    )
    if extracted is None:
        return False
    mesh, verts = extracted
    mesh.metadata = {"label_id": int(label_id), "kind": kind, "source_label": name}
    if extra_meta:
        mesh.metadata.update(extra_meta)
    scene.add_geometry(mesh, geom_name=mesh_name, node_name=mesh_name)
    entry = {
        "label": int(label_id),
        "name": name,
        "kind": kind,
        "mesh_name": mesh_name,
        "voxels": voxels,
        "vertices": int(len(verts)),
        "faces": int(len(mesh.faces)),
        "bounds_render_mm": [verts.min(axis=0).tolist(), verts.max(axis=0).tolist()],
    }
    if extra_meta:
        entry.update(extra_meta)
    structures.append(entry)
    return True


def build_ai_viewer_bundle(
    *,
    case_id: str,
    volume_path: Path,
    teeth_mask_path: Path,
    pulp_mask_path: Path,
    jaw_canal_mask_path: Path,
    output_dir: Path,
    provenance: Optional[Dict[str, Any]] = None,
    include_illustrative_gingiva: bool = True,
) -> Dict[str, Any]:
    """Build anatomy.glb + meta.json + preview volume/labels from 3 separate AI masks."""
    started = time.time()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    im_orig = nib.load(str(volume_path))
    original_affine = np.asarray(im_orig.affine, dtype=np.float64)
    original_shape = [int(x) for x in im_orig.shape]

    im_can = nib.as_closest_canonical(im_orig)
    data = np.asarray(im_can.dataobj, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Input CBCT volume contains NaN/Inf values.")

    teeth_arr, teeth_align = align_mask_to_reference(nib.load(str(teeth_mask_path)), im_can)
    pulp_arr, pulp_align = align_mask_to_reference(nib.load(str(pulp_mask_path)), im_can)
    jaw_arr, jaw_align = align_mask_to_reference(nib.load(str(jaw_canal_mask_path)), im_can)

    tooth_class = classify_tooth_labels(teeth_arr)
    is_fdi_mode = tooth_class["mode"] in ("tapseg_fdi_heuristic", "tapseg_fdi_heuristic_with_extras")

    # Shared source-voxel -> rendering-mm matrix (identical convention to tools/build_real_cbct.py)
    M = RAS_TO_RENDER @ np.asarray(im_can.affine, dtype=np.float64)
    corners = np.array(
        [
            [x, y, z, 1.0]
            for x in (0, data.shape[0] - 1)
            for y in (0, data.shape[1] - 1)
            for z in (0, data.shape[2] - 1)
        ],
        dtype=np.float64,
    )
    xyz = (corners @ M.T)[:, :3]
    origin = (xyz.min(axis=0) + xyz.max(axis=0)) / 2.0
    M[:3, 3] -= origin

    scene = trimesh.Scene()
    structures: List[Dict[str, Any]] = []
    # Preview uint8 composite mask (for 2D MPR overlay only; raw 3 masks remain untouched separate files).
    preview_composite = np.zeros(data.shape, dtype=np.uint8)

    # 1. DentalSegmentator anatomy: 2 -> Mandible (viewer jaw_1), 1 -> Maxilla (viewer jaw_2), 5 -> Canal
    mandible_bin = jaw_arr == 2
    maxilla_bin = jaw_arr == 1
    canal_bin = jaw_arr == 5

    if _add_structure(
        scene, structures,
        binary_mask=mandible_bin, label_id=1, name="Lower Jawbone (Mandible · AI)",
        kind="jaw", mesh_name="jaw_1", M=M, target_faces=34000, min_island_voxels=300, sigma=1.15, taubin_iters=22,
        extra_meta={"source_model": "DentalSegmentator", "source_class_id": 2},
    ):
        preview_composite[mandible_bin] = 1

    if _add_structure(
        scene, structures,
        binary_mask=maxilla_bin, label_id=2, name="Upper Jawbone (Maxilla · AI)",
        kind="jaw", mesh_name="jaw_2", M=M, target_faces=34000, min_island_voxels=300, sigma=1.15, taubin_iters=22,
        extra_meta={"source_model": "DentalSegmentator", "source_class_id": 1},
    ):
        preview_composite[maxilla_bin] = 2

    if np.any(canal_bin):
        # Canonical RAS: X increases Left -> Right, so X < mid is Left (canal_3), X >= mid is Right (canal_4)
        mid_x = data.shape[0] // 2
        x_idx = np.arange(data.shape[0])[:, None, None]
        left_canal = canal_bin & (x_idx < mid_x)
        right_canal = canal_bin & (x_idx >= mid_x)
        if _add_structure(
            scene, structures,
            binary_mask=left_canal, label_id=3, name="Left Inferior Alveolar Canal (AI)",
            kind="canal", mesh_name="canal_3", M=M, target_faces=5000, min_island_voxels=80, sigma=0.85, taubin_iters=14,
            extra_meta={"source_model": "DentalSegmentator", "source_class_id": 5},
        ):
            preview_composite[left_canal] = 3
        if _add_structure(
            scene, structures,
            binary_mask=right_canal, label_id=4, name="Right Inferior Alveolar Canal (AI)",
            kind="canal", mesh_name="canal_4", M=M, target_faces=5000, min_island_voxels=80, sigma=0.85, taubin_iters=14,
            extra_meta={"source_model": "DentalSegmentator", "source_class_id": 5},
        ):
            preview_composite[right_canal] = 4

    # 2. TAPSeg teeth (individual instances)
    # Note: real-cbct.js uses 1..4 for jaw/canal and 11..48 for FDI teeth in labels.u8.gz.
    # If TAPSeg falls back to raw instance IDs (e.g. 1..32), map display slot to 51..99 so teeth
    # NEVER collide with jaw_1/jaw_2/canal_3/canal_4 in labels.u8.gz while preserving raw_instance_id in meta.json.
    boxes = ndi.find_objects(teeth_arr)
    pulp_boxes = ndi.find_objects(pulp_arr)
    pulp_vals = {label for label, box in enumerate(pulp_boxes, start=1) if box is not None}
    has_assigned_pulp = any(v >= 100 for v in pulp_vals)
    raw_to_display_tid: Dict[int, int] = {}
    next_extra_slot = 60  # Matches ToothFairy3 Supernumerary slot 60..99 (non-colliding with jaw/canal 1..4 & FDI 11..48)

    for seq_idx, tid in enumerate(tooth_class["label_ids"], start=1):
        region = boxes[tid - 1]
        pulp_id = tid + 100
        has_pulp = has_assigned_pulp and pulp_id in pulp_vals
        if has_pulp:
            region = tuple(slice(min(t.start, p.start), max(t.stop, p.stop))
                           for t, p in zip(region, pulp_boxes[pulp_id - 1]))
        tooth_bin = teeth_arr[region] == tid
        tooth_outer = tooth_bin | (pulp_arr[region] == pulp_id) if has_pulp else tooth_bin

        if is_fdi_mode and tid in FDI_NAMES:
            tname = f"{FDI_NAMES[tid]} (AI heuristic FDI)"
            viewer_tid = int(tid)
            mesh_name = f"tooth_{viewer_tid}"
            fdi_flag = True
        elif is_fdi_mode and tid >= 1000:
            viewer_tid = min(next_extra_slot, 99)
            next_extra_slot += 1
            tname = f"Extra/Supernumerary Tooth #{tid} (AI · Not FDI)"
            mesh_name = f"tooth_extra_{tid}"
            fdi_flag = False
        else:
            viewer_tid = 50 + seq_idx  # 51..99: safe non-colliding display slot (NOT FDI)
            tname = f"Tooth Instance #{tid} (Raw ID · Not FDI)"
            mesh_name = f"tooth_inst_{tid}"
            fdi_flag = False
        raw_to_display_tid[int(tid)] = viewer_tid

        if _add_structure(
            scene, structures,
            binary_mask=tooth_outer, label_id=viewer_tid, name=tname,
            voxel_offset=tuple(axis.start for axis in region),
            kind="tooth", mesh_name=mesh_name, M=M, target_faces=9000, min_island_voxels=60, sigma=1.05, taubin_iters=22,
            extra_meta={
                "source_model": "TAPSeg",
                "fdi_heuristic": fdi_flag,
                "raw_instance_id": int(tid),
            },
        ):
            if viewer_tid <= 255:
                preview_composite[region][tooth_bin] = np.uint8(viewer_tid)

    # 3. TAPSeg pulp (per-tooth if assigned, else unified semantic pulp_200)
    if has_assigned_pulp:
        for pid in sorted(v for v in pulp_vals if v >= 100):
            base_tid = pid - 100
            region = pulp_boxes[pid - 1]
            pulp_bin = pulp_arr[region] == pid
            disp_base = raw_to_display_tid.get(base_tid, base_tid)
            disp_pid = disp_base + 100 if (disp_base + 100) <= 255 else int(pid)
            pname = (
                f"{FDI_NAMES.get(base_tid, f'Tooth {base_tid}')} Pulp (AI)"
                if is_fdi_mode
                else f"Pulp Instance #{base_tid} (AI)"
            )
            if _add_structure(
                scene, structures,
                binary_mask=pulp_bin, label_id=int(disp_pid), name=pname,
                voxel_offset=tuple(axis.start for axis in region),
                kind="pulp", mesh_name=f"pulp_{disp_pid}", M=M, target_faces=2600, min_island_voxels=20, sigma=0.80, taubin_iters=14,
                extra_meta={
                    "source_model": "TAPSeg_pulp",
                    "parent_tooth_id": int(disp_base),
                    "raw_parent_tooth_id": int(base_tid),
                },
            ):
                if disp_pid <= 255:
                    preview_composite[region][pulp_bin] = np.uint8(disp_pid)
    elif np.any(pulp_arr > 0):
        pulp_bin = pulp_arr > 0
        if _add_structure(
            scene, structures,
            binary_mask=pulp_bin, label_id=200, name="Semantic Pulp (Unassigned · AI)",
            kind="pulp", mesh_name="pulp_200", M=M, target_faces=3500,
            extra_meta={"source_model": "TAPSeg_pulp", "assigned_to_teeth": False},
        ):
            preview_composite[pulp_bin] = 200

    # 4. Optional illustrative gingiva (volumetric SDF; illustrative_only=True, NOT CBCT soft-tissue labels).
    #    Per-tooth gingival margin (~40% of tooth height from the occlusal edge, i.e. an estimated
    #    cemento-enamel junction) -> crowns stay fully exposed, gum starts at a scalloped margin that
    #    follows every tooth neck and stops ~11 mm apically (vestibular fold), within ~9 mm of the arch.
    spacing_arr = np.array([float(x) for x in im_can.header.get_zooms()[:3]], dtype=np.float64)
    sx, sy, sz = [float(v) for v in spacing_arr]
    jaw_z_all = {}
    gingiva_layers = (
        (False, mandible_bin, 211, "Lower Gingiva (Illustrative \u00b7 Not CBCT label)"),
        (True, maxilla_bin, 212, "Upper Gingiva (Illustrative \u00b7 Not CBCT label)"),
    )
    for is_upper, jaw_bin, g_id, g_name in gingiva_layers if include_illustrative_gingiva else ():
        if not np.any(jaw_bin):
            continue
        jaw_z_mean = float(np.nonzero(jaw_bin.any(axis=(0, 1)))[0].mean())
        dir_z = 1.0 if is_upper else -1.0  # apical (root) direction along +Z for upper, -Z for lower
        per_tooth = []  # (count, xs, ys, margin_z_vox)
        valid_tids = set()
        all_z = []
        for tid in tooth_class["label_ids"]:
            if tid - 1 >= len(boxes) or boxes[tid - 1] is None:
                continue
            bsl = boxes[tid - 1]
            local = np.argwhere(teeth_arr[bsl] == tid)
            if len(local) < 200:
                continue
            coords = local + np.array([bsl[0].start, bsl[1].start, bsl[2].start])
            # Prefer DentalSegmentator upper/lower arch prior when available so a mis-labeled tooth never gets opposite-arch gums
            ds_sub = jaw_arr[bsl][teeth_arr[bsl] == tid]
            ds_u = int(np.count_nonzero(ds_sub == 3))
            ds_l = int(np.count_nonzero(ds_sub == 4))
            if (ds_u + ds_l) >= 100 and max(ds_u, ds_l) / (ds_u + ds_l) >= 0.70:
                belongs_upper = ds_u > ds_l
            elif is_fdi_mode and tid in FDI_NAMES:
                belongs_upper = 11 <= tid <= 28
            else:
                belongs_upper = float(coords[:, 2].mean()) >= jaw_z_mean
            if belongs_upper != is_upper:
                continue
            zc = coords[:, 2].astype(np.float64)
            occ = np.percentile(zc, 1.0) if is_upper else np.percentile(zc, 99.0)
            apex = np.percentile(zc, 99.0) if is_upper else np.percentile(zc, 1.0)
            span = abs(apex - occ)
            # Skip crown-only tips clipped by the scan's FOV edge (no roots/alveolar ridge present in the volume)
            touches_fov_edge = (zc.max() >= data.shape[2] - 2) if is_upper else (zc.min() <= 1)
            if touches_fov_edge and (span * sz) < 12.5:
                continue
            # Place scalloped gingival margin at anatomical CEJ (~46% from occlusal tip toward root apex)
            # so clinical crowns stay cleanly exposed above the gumline.
            margin = occ + dir_z * 0.46 * span
            per_tooth.append((len(coords), coords[:, 0], coords[:, 1], margin))
            valid_tids.add(tid)
            all_z.append((float(zc.min()), float(zc.max())))
        if not per_tooth:
            continue

        all_x = np.concatenate([p[1] for p in per_tooth])
        all_y = np.concatenate([p[2] for p in per_tooth])
        pad_x = int(np.ceil(9.0 / sx))
        pad_y = int(np.ceil(9.0 / sy))
        pad_z = int(np.ceil(12.0 / sz))
        x0 = max(0, int(all_x.min()) - pad_x)
        x1 = min(data.shape[0], int(all_x.max()) + 1 + pad_x)
        y0 = max(0, int(all_y.min()) - pad_y)
        y1 = min(data.shape[1], int(all_y.max()) + 1 + pad_y)
        z0 = max(0, int(min(a for a, _ in all_z)) - pad_z)
        z1 = min(data.shape[2], int(max(b for _, b in all_z)) + 1 + pad_z)
        if z1 - z0 < 8:
            continue
        shp = (x1 - x0, y1 - y0, z1 - z0)

        # Nearest-tooth gingival margin map over the XY plane (smoothed -> scalloped, continuous margin line)
        lab2d = np.zeros(shp[:2], dtype=np.int32)
        margins = np.zeros(len(per_tooth) + 1, dtype=np.float64)
        order = sorted(range(len(per_tooth)), key=lambda i: per_tooth[i][0])
        for rank, i in enumerate(order, start=1):
            cnt, xs, ys, mg = per_tooth[i]
            lab2d[xs - x0, ys - y0] = rank
            margins[rank] = mg
        dist2d, inds = ndi.distance_transform_edt(lab2d == 0, sampling=(sx, sy), return_indices=True)
        nearest = lab2d[inds[0], inds[1]]
        margin_map = margins[nearest]
        margin_map = ndi.gaussian_filter(margin_map, sigma=(1.2 / sx, 1.2 / sy))

        # Signed distance apical from scalloped gingival margin (>0 on root side, <0 on crown side)
        zz = (np.arange(z0, z1, dtype=np.float32))[None, None, :]
        mm = margin_map.astype(np.float32)[:, :, None]
        depth_mm = (dir_z * (zz - mm) * sz).astype(np.float32)

        sl = (slice(x0, x1), slice(y0, y1), slice(z0, z1))
        core = jaw_bin[sl].copy()
        for tid in valid_tids:
            tsub = teeth_arr[sl] == tid
            if tsub.any():
                core |= tsub
        if int(np.count_nonzero(core)) < 300:
            continue
        pad = 8
        core_p = np.pad(core, pad, mode="constant", constant_values=False)
        d_out = ndi.distance_transform_edt(~core_p, sampling=spacing_arr)
        d_in = ndi.distance_transform_edt(core_p, sampling=spacing_arr)
        sdf_core = (d_in - d_out).astype(np.float32)
        sdf_core = ndi.gaussian_filter(sdf_core, sigma=1.4)[pad:-pad, pad:-pad, pad:-pad]

        # Smooth organic taper instead of flat cut planes:
        # - Attached gingiva hugs roots + alveolar crest (~1.35 mm thick over bone/roots)
        # - Smoothly tapers apically (6.5..11.5 mm) and laterally (2.8..6.8 mm from arch) into bone
        # - Polynomial smooth minimum at gingival margin forms a natural rolled collar with clean crowns
        t_z = np.clip((depth_mm - 6.5) / 5.0, 0.0, 1.0)
        taper_z = 4.5 * (t_z * t_z)
        t_xy = np.clip((dist2d.astype(np.float32)[:, :, None] - 2.8) / 4.0, 0.0, 1.0)
        taper_xy = 4.5 * (t_xy * t_xy)
        sdf_tapered = sdf_core + 1.35 - taper_z - taper_xy

        k_smooth = 1.2
        h = np.clip(0.5 + 0.5 * (depth_mm - sdf_tapered) / k_smooth, 0.0, 1.0)
        field = depth_mm * (1.0 - h) + sdf_tapered * h - k_smooth * h * (1.0 - h)
        # Hard guard so gum never creeps onto clinical crowns above the gingival margin
        field = np.minimum(field, depth_mm)
        field = ndi.gaussian_filter(field.astype(np.float32), sigma=0.85)
        gum_bin_sub = field > 0.0
        gum_bin_sub = _remove_small_islands(gum_bin_sub, 500)
        if int(np.count_nonzero(gum_bin_sub)) < 500:
            continue

        extracted = _extract_mesh(
            gum_bin_sub,
            np.array([x0, y0, z0], dtype=np.float64),
            M,
            target_faces=14000,
            sigma=1.1,
            taubin_iters=24,
        )
        if extracted is not None:
            g_mesh, g_verts = extracted
            g_mesh_name = f"gum_illustrative_{2 if is_upper else 1}"
            g_mesh.metadata = {
                "label_id": g_id,
                "kind": "gum_illustrative",
                "source_label": g_name,
                "illustrative_only": True,
            }
            scene.add_geometry(g_mesh, geom_name=g_mesh_name, node_name=g_mesh_name)
            structures.append(
                {
                    "label": g_id,
                    "name": g_name,
                    "kind": "gum_illustrative",
                    "mesh_name": g_mesh_name,
                    "voxels": int(np.count_nonzero(gum_bin_sub)),
                    "vertices": int(len(g_verts)),
                    "faces": int(len(g_mesh.faces)),
                    "bounds_render_mm": [g_verts.min(axis=0).tolist(), g_verts.max(axis=0).tolist()],
                    "illustrative_only": True,
                }
            )

    glb_path = output_dir / "anatomy.glb"
    scene.export(str(glb_path), include_normals=True)

    # Preview downsampled volume & composite label for MPR overlay
    step = max(1, int(np.ceil(max(data.shape) / 256)))
    preview_vol = data[::step, ::step, ::step]
    preview_lab = preview_composite[::step, ::step, ::step]
    clipped = int(np.count_nonzero((preview_vol < -32768) | (preview_vol > 32767)))
    vol_i16 = np.clip(np.rint(preview_vol), -32768, 32767).astype("<i2")
    lab_u8 = preview_lab.astype("uint8")
    shape_preview = [int(x) for x in vol_i16.shape]

    for fname, arr in (("volume.i16.gz", vol_i16), ("labels.u8.gz", lab_u8)):
        with gzip.open(output_dir / fname, "wb", compresslevel=6) as f:
            f.write(arr.tobytes(order="C"))

    T = M @ np.diag([step, step, step, 1.0])
    T_inv = np.linalg.inv(T)

    teeth_list = [s["label"] for s in structures if s["kind"] == "tooth"]
    tooth_bounds = [s["bounds_render_mm"] for s in structures if s["kind"] == "tooth"]
    tooth_center = (
        np.mean([np.mean(b, axis=0) for b in tooth_bounds], axis=0).tolist()
        if tooth_bounds
        else [0.0, 0.0, 0.0]
    )

    meta: Dict[str, Any] = {
        "case_id": case_id,
        "source": "AI CBCT 3D Pretrained Inference (TAPSeg + DentalSegmentator)",
        "label_source": "AI inference (TAPSeg v0.1.0 + DentalSegmentator v1.0.0-alpha); NOT expert ground truth",
        "ai_inference": True,
        "expert_ground_truth": False,
        "pathology_ground_truth": False,
        "clinical_use": False,
        "fdi_verified": False,
        "tooth_labeling_mode": tooth_class["mode"],
        "tooth_labeling_note": tooth_class["note"],
        "provenance": provenance or {},
        "mask_alignment": {
            "teeth": teeth_align,
            "pulp": pulp_align,
            "jaw_canal": jaw_align,
        },
        "original_shape": original_shape,
        "original_affine": original_affine.tolist(),
        "canonical_shape": [int(x) for x in data.shape],
        "canonical_axes": ["R", "A", "S"],
        "canonical_affine": np.asarray(im_can.affine, dtype=np.float64).tolist(),
        "voxel_to_render": M.tolist(),
        "preview_voxel_to_render": T.tolist(),
        "render_to_preview_voxel": T_inv.tolist(),
        "shape": shape_preview,
        "preview_step": int(step),
        "spacing_mm": [float(x) for x in im_can.header.get_zooms()[:3]],
        "preview_spacing_mm": [float(x) * step for x in im_can.header.get_zooms()[:3]],
        "volume_dtype": "int16-le",
        "label_dtype": "uint8",
        "center": [int(s // 2) for s in shape_preview],
        "intensity_range": [float(data.min()), float(data.max())],
        "preview_clipped_voxels": clipped,
        "teeth": teeth_list,
        "tooth_count": len(teeth_list),
        "tooth_center_render": tooth_center,
        "structures": structures,
        "illustrative_gingiva_requested": include_illustrative_gingiva,
        "mesh_note": (
            "SDF-smoothed (sigma 1.05 voxels; Taubin 22 iterations) and decimated from AI-inferred masks; "
            "display only, not for clinical measurement. Raw separate masks remain authoritative. "
            "Illustrative gingiva meshes (gum_illustrative_*) are estimated from tooth-root/alveolar geometry, not CBCT soft-tissue segmentation."
        ),
        "build_seconds": round(time.time() - started, 2),
    }

    meta_path = output_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    del data, preview_vol, preview_lab, vol_i16, lab_u8, scene
    gc.collect()
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Build viewer-ready 3D GLB + meta from 3 separate AI masks.")
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--volume", required=True)
    ap.add_argument("--teeth-mask", required=True)
    ap.add_argument("--pulp-mask", required=True)
    ap.add_argument("--jaw-canal-mask", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--provenance", default=None, help="Optional provenance.json path")
    args = ap.parse_args()

    prov = json.loads(Path(args.provenance).read_text(encoding="utf-8")) if args.provenance else {}
    meta = build_ai_viewer_bundle(
        case_id=args.case_id,
        volume_path=Path(args.volume),
        teeth_mask_path=Path(args.teeth_mask),
        pulp_mask_path=Path(args.pulp_mask),
        jaw_canal_mask_path=Path(args.jaw_canal_mask),
        output_dir=Path(args.output),
        provenance=prov,
    )
    print(json.dumps({
        "ok": True,
        "case_id": meta["case_id"],
        "teeth": meta["tooth_count"],
        "tooth_labeling_mode": meta["tooth_labeling_mode"],
        "structures": len(meta["structures"]),
        "build_seconds": meta["build_seconds"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Inference-only depth tie-breaks; never change RGB dependency edges or layers.

OBBs are not instance masks. Only eroded, non-overlapping pixels contribute
evidence. Unknown evidence preserves the RGB order, rather than making an
object appear safe. Heights are measured against a quality-checked table.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from surface_grasp import CameraIntrinsics, fit_table_plane


def load_depth_input(
    image_path: str | Path,
    image_shape: Sequence[int],
    *,
    depth_path: str | Path | None = None,
    intrinsics: CameraIntrinsics | None = None,
) -> tuple[np.ndarray | None, CameraIntrinsics | None, dict]:
    """Load raw uint16 millimetres and calibration; never interpret JET as depth."""
    image_path = Path(image_path)
    stem = image_path.stem.removesuffix('_color')
    parent = image_path.parent
    candidates = ([Path(depth_path)] if depth_path is not None else [
        parent / f'{stem}_depth.npy',
        parent.parent / 'depth' / f'{stem}.npy',
    ])
    path = next((p for p in candidates if p.is_file()), None)
    report = {'status': 'missing_depth', 'depth_path': str(path) if path else None,
              'intrinsics_source': 'explicit' if intrinsics is not None else None}
    if path is None:
        return None, intrinsics, report
    try:
        depth = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        report.update(status='invalid_depth_file', detail=str(exc))
        return None, intrinsics, report
    if not isinstance(depth, np.ndarray):
        depth.close()
        report['status'] = 'invalid_depth_shape_or_units'
        return None, intrinsics, report
    if depth.dtype != np.uint16 or depth.shape != tuple(image_shape[:2]):
        report['status'] = 'invalid_depth_shape_or_units'
        return None, intrinsics, report

    metadata_paths = [parent / f'{stem}_info.json', parent / f'{stem}.capture.json',
                      parent.parent / 'metadata' / f'{stem}.capture.json',
                      parent.parent / 'metadata' / f'{stem}.json']
    meta_path = next((p for p in metadata_paths if p.is_file()), None)
    if meta_path is not None:
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if not isinstance(meta, dict):
                raise ValueError('metadata must be a JSON object')
            report['metadata_path'] = str(meta_path)
            stamps = (meta.get('stamp_color'), meta.get('stamp_depth'))
            if all(v is not None for v in stamps):
                delta = abs(float(stamps[0]) - float(stamps[1]))
                report['timestamp_delta_sec'] = delta
                if not np.isfinite(delta) or delta > 0.05:
                    report['status'] = 'unsynchronized_rgb_depth'
                    return None, intrinsics, report
            camera = meta.get('camera_info') or meta
            width, height = camera.get('width'), camera.get('height')
            if ((width is not None and int(width) != image_shape[1]) or
                    (height is not None and int(height) != image_shape[0])):
                report['status'] = 'calibration_resolution_mismatch'
                return None, intrinsics, report
            if intrinsics is None:
                values = meta.get('intrinsics')
                if values is not None:
                    intrinsics = CameraIntrinsics(*(float(values[k]) for k in ('fx', 'fy', 'cx', 'cy')))
                elif camera.get('k') is not None:
                    k = camera['k']
                    intrinsics = CameraIntrinsics(float(k[0]), float(k[4]), float(k[2]), float(k[5]))
                if intrinsics is not None:
                    report['intrinsics_source'] = 'metadata'
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            report.update(status='invalid_metadata', detail=str(exc))
            return None, intrinsics, report
    report['status'] = 'ready' if intrinsics is not None else 'missing_intrinsics'
    return depth, intrinsics, report


def depth_evidence(
    objects: Sequence,
    depth_mm: np.ndarray | None,
    intrinsics: CameraIntrinsics | None,
    image_shape: Sequence[int],
) -> dict:
    """Conservative object heights from exclusive visible regions, in mm.

    Defaults are initial engineering thresholds, not measured camera accuracy.
    They intentionally abstain on small visible fragments and curved/noisy
    surfaces; a failed table fit disables all depth reordering for the frame.
    """
    report = {'status': 'missing_depth', 'objects': {}, 'reordered': False,
              'policy': 'same_layer_same_rgb_risk_only', 'height_margin_mm': 12.0}
    if depth_mm is None:
        return report
    if intrinsics is None:
        report['status'] = 'missing_intrinsics'
        return report
    calibration = np.array([intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy])
    if not np.isfinite(calibration).all() or min(intrinsics.fx, intrinsics.fy) <= 0:
        report['status'] = 'invalid_intrinsics'
        return report
    depth = np.asarray(depth_mm, dtype=np.float64)
    if depth.shape != tuple(image_shape[:2]):
        report['status'] = 'depth_shape_mismatch'
        return report
    valid = np.isfinite(depth) & (depth >= 100) & (depth <= 3000)
    clean_depth = np.where(valid, depth, 0)
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    points = np.dstack(((u - intrinsics.cx) * clean_depth / intrinsics.fx,
                        (v - intrinsics.cy) * clean_depth / intrinsics.fy, clean_depth))
    masks = []
    for obj in objects:
        mask = np.zeros((h, w), np.uint8)
        corners = np.asarray(obj.points)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            report['status'] = 'invalid_obb'
            return report
        cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 1)
        masks.append(mask.astype(bool))
    coverage = np.zeros((h, w), np.int32)
    for mask in masks:
        coverage += mask
    kernel = np.ones((5, 5), np.uint8)
    occupied = cv2.dilate((coverage > 0).astype(np.uint8), kernel).astype(bool)
    background = valid & ~occupied
    if np.count_nonzero(background) < 3000:
        report['status'] = 'insufficient_table_pixels'
        return report
    plane = fit_table_plane(points, background)
    if plane is None:
        report['status'] = 'table_fit_failed'
        return report
    normal, offset = plane
    heights = points @ normal + offset
    residual = heights[background]
    # Measure the frame's table noise instead of assuming every sensor/cloth
    # achieves 6 mm. Bound it so unrelated planes cannot inflate tolerance.
    table_noise = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
    tolerance = max(6.0, 3.0 * table_noise)
    support = float(np.mean(np.abs(residual) <= min(tolerance, 25.0)))
    report['table_support_ratio'] = support
    report['table_noise_mm'] = table_noise
    # Large non-table planes and poorly supported fits must not drive NEXT.
    if table_noise > 25.0 or support < 0.60 or -normal[2] < 0.50:
        report['status'] = 'unreliable_table'
        return report

    report['status'] = 'ready'
    for obj, mask in zip(objects, masks):
        # Shared pixels belong to the visible surface, not to every OBB.
        exclusive = cv2.erode((mask & (coverage == 1)).astype(np.uint8), kernel).astype(bool)
        count = int(np.count_nonzero(exclusive))
        total = int(np.count_nonzero(mask))
        evidence = {'status': 'insufficient_exclusive_region', 'height_mm': None,
                    'exclusive_ratio': count / max(total, 1), 'valid_ratio': 0.0}
        report['objects'][str(obj.id)] = evidence
        if count < 80 or count / max(total, 1) < 0.20:
            continue
        samples = heights[exclusive & valid]
        evidence['valid_ratio'] = len(samples) / count
        if len(samples) < 80 or evidence['valid_ratio'] < 0.70:
            evidence['status'] = 'insufficient_valid_depth'
            continue
        median = float(np.median(samples))
        mad = float(np.median(np.abs(samples - median)))
        low, high = np.percentile(samples, [10, 90])
        # Multimodal regions commonly mix table, lower object and side walls.
        if mad > 8.0 or high - low > 25.0:
            evidence['status'] = 'mixed_or_noisy_surface'
            continue
        if median < 8.0 or median > 600.0:
            evidence['status'] = 'unreliable_object_height'
            continue
        evidence.update(status='reliable', height_mm=median,
                        uncertainty_mm=max(3.0, table_noise, 1.4826 * mad), points=int(len(samples)))
    return report


def refine_depth_order(ranked: Sequence, report: dict) -> list:
    """Prefer unambiguously higher surfaces only among independent RGB peers.

    Preserve every layer and RGB soft-risk priority. If any peer is unknown,
    keep that entire peer group in its original order. This is a tie-break,
    not a new stacking relation, collision check, or robot execution permit.
    """
    from dataclasses import replace

    result = list(ranked)
    if report['status'] != 'ready':
        return result
    start = 0
    while start < len(result):
        first = result[start]
        end = start + 1
        while end < len(result) and (result[end].layer, result[end].uncertainty_risk) == (
                first.layer, first.uncertainty_risk):
            end += 1
        group = result[start:end]
        evidence = report['objects']
        if len(group) > 1 and all(evidence[str(item.object_id)]['status'] == 'reliable' for item in group):
            remaining = list(group)
            ordered = []
            while remaining:
                # Stable ordering: retain RGB priority among indistinguishable
                # surfaces, while both high peers can precede a clearly lower one.
                for item in remaining:
                    current = evidence[str(item.object_id)]
                    ceiling = current['height_mm'] + current['uncertainty_mm']
                    blocked = any(
                        evidence[str(other.object_id)]['height_mm'] -
                        evidence[str(other.object_id)]['uncertainty_mm'] >
                        ceiling + report['height_margin_mm'] for other in remaining)
                    if not blocked:
                        ordered.append(item)
                        remaining.remove(item)
                        break
            result[start:end] = ordered
        start = end
    report['reordered'] = [r.object_id for r in result] != [r.object_id for r in ranked]
    return [replace(item, rank=i + 1) for i, item in enumerate(result)]

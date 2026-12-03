import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from depth_order import depth_evidence, load_depth_input, refine_depth_order
from grasp_sequence import SceneObject, complete_sequence
from order_pair_model import RelationDecision, predict_grasp_plan
from surface_grasp import CameraIntrinsics


SHAPE = (240, 320, 3)
INTR = CameraIntrinsics(300, 300, 160, 120)


def rectangle(index, x1, y1, x2, y2, confidence=0.9):
    return SceneObject(index, index % 4, np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32), confidence)


def scene(high_height=150):
    objects = [rectangle(0, 30, 60, 120, 140, 0.99), rectangle(1, 180, 60, 270, 140, 0.6)]
    depth = np.full(SHAPE[:2], 1000, np.uint16)
    depth[60:141, 30:121] = 900
    depth[60:141, 180:271] = 1000 - high_height
    return objects, depth


class DepthOrderTests(unittest.TestCase):
    def test_reliable_height_breaks_an_independent_rgb_tie(self):
        objects, depth = scene()
        baseline, _ = complete_sequence(objects, [], SHAPE)
        evidence = depth_evidence(objects, depth, INTR, SHAPE)
        ranked = refine_depth_order(baseline, evidence)
        self.assertEqual(evidence['status'], 'ready')
        self.assertEqual([r.object_id for r in baseline], [0, 1])
        self.assertEqual([r.object_id for r in ranked], [1, 0])
        self.assertEqual([r.rank for r in ranked], [1, 2])
        self.assertTrue(evidence['reordered'])

    def test_near_equal_height_keeps_original_order(self):
        objects, depth = scene(108)
        baseline, _ = complete_sequence(objects, [], SHAPE)
        evidence = depth_evidence(objects, depth, INTR, SHAPE)
        self.assertEqual(refine_depth_order(baseline, evidence), baseline)
        self.assertFalse(evidence['reordered'])

    def test_two_similar_high_peers_keep_rgb_order_but_precede_lower_peer(self):
        objects, depth = scene()
        objects.append(rectangle(2, 150, 175, 260, 220, 0.5))
        depth[175:221, 150:261] = 853
        baseline, _ = complete_sequence(objects, [], SHAPE)
        evidence = depth_evidence(objects, depth, INTR, SHAPE)
        ranked = refine_depth_order(baseline, evidence)
        self.assertEqual([r.object_id for r in ranked], [1, 2, 0])

    def test_rgb_dependency_always_wins_even_if_depth_disagrees(self):
        objects, depth = scene()
        baseline, _ = complete_sequence(objects, [(0, 1)], SHAPE)
        ranked = refine_depth_order(baseline, depth_evidence(objects, depth, INTR, SHAPE))
        self.assertEqual([r.object_id for r in ranked], [0, 1])
        self.assertEqual([r.layer for r in ranked], [1, 2])

    def test_rgb_uncertainty_risk_priority_is_preserved(self):
        objects, depth = scene()
        baseline, _ = complete_sequence(objects, [], SHAPE, {1: 0.55})
        ranked = refine_depth_order(baseline, depth_evidence(objects, depth, INTR, SHAPE))
        self.assertEqual([r.object_id for r in ranked], [0, 1])

    def test_overlap_never_assigns_the_upper_surface_to_both_objects(self):
        objects = [rectangle(0, 60, 65, 230, 175), rectangle(1, 100, 80, 190, 160)]
        depth = np.full(SHAPE[:2], 1000, np.uint16)
        depth[65:176, 60:231] = 900
        depth[80:161, 100:191] = 850
        evidence = depth_evidence(objects, depth, INTR, SHAPE)
        self.assertAlmostEqual(evidence['objects']['0']['height_mm'], 100, places=3)
        self.assertEqual(evidence['objects']['1']['status'], 'insufficient_exclusive_region')
        self.assertIsNone(evidence['objects']['1']['height_mm'])
        baseline, _ = complete_sequence(objects, [], SHAPE)
        self.assertEqual(refine_depth_order(baseline, evidence), baseline)

    def test_invalid_and_mixed_regions_do_not_get_promoted(self):
        objects, depth = scene()
        depth[60:141, 180:271] = 0
        evidence = depth_evidence(objects, depth, INTR, SHAPE)
        self.assertEqual(evidence['objects']['1']['status'], 'insufficient_valid_depth')
        baseline, _ = complete_sequence(objects, [], SHAPE)
        self.assertEqual(refine_depth_order(baseline, evidence), baseline)
        depth[60:141, 180:225] = 850
        depth[60:141, 225:271] = 950
        evidence = depth_evidence(objects, depth, INTR, SHAPE)
        self.assertEqual(evidence['objects']['1']['status'], 'mixed_or_noisy_surface')

    def test_no_depth_or_bad_calibration_is_exact_rgb_fallback(self):
        objects, depth = scene()
        baseline, _ = complete_sequence(objects, [], SHAPE)
        for data, intr, status in (
            (None, INTR, 'missing_depth'), (depth, None, 'missing_intrinsics'),
            (depth[:20], INTR, 'depth_shape_mismatch'),
            (depth, CameraIntrinsics(0, 300, 160, 120), 'invalid_intrinsics'),
        ):
            with self.subTest(status=status):
                evidence = depth_evidence(objects, data, intr, SHAPE)
                self.assertEqual(evidence['status'], status)
                self.assertEqual(refine_depth_order(baseline, evidence), baseline)

    def test_table_must_be_visible(self):
        objects = [rectangle(0, 0, 0, 319, 239)]
        evidence = depth_evidence(objects, np.full(SHAPE[:2], 900, np.uint16), INTR, SHAPE)
        self.assertEqual(evidence['status'], 'insufficient_table_pixels')

    def test_nonfinite_depth_is_not_table_evidence(self):
        objects, depth = scene()
        data = depth.astype(float)
        data[:180] = np.nan
        data[180:231] = np.inf
        evidence = depth_evidence(objects, data, INTR, SHAPE)
        self.assertNotEqual(evidence['status'], 'ready')

    def test_public_plan_uses_depth_and_preserves_backward_compatibility(self):
        objects, depth = scene()
        boxes = [(o.class_id, o.points, o.confidence) for o in objects]
        image = np.zeros(SHAPE, np.uint8)
        no_relation = RelationDecision('no_relation', None, 2, 0.99, 'test')
        with patch('order_pair_model.predict_bidirectional_decision', return_value=no_relation):
            old = predict_grasp_plan(None, image, boxes, 160, torch.device('cpu'))
            report = {'stale': True}
            layers, ranks = predict_grasp_plan(None, image, boxes, 160, torch.device('cpu'),
                                               depth_mm=depth, intrinsics=INTR, depth_diagnostics=report)
            self.assertEqual(old, ([1, 1], [1, 2]))
            self.assertEqual((layers, ranks), ([1, 1], [2, 1]))
            self.assertNotIn('stale', report)
            self.assertEqual(predict_grasp_plan(None, image, boxes, 160, torch.device('cpu'),
                                              depth_diagnostics=report), old)
            self.assertEqual(report['status'], 'missing_depth')

    def test_empty_detections_remain_empty(self):
        report = {}
        layers, ranks = predict_grasp_plan(None, np.zeros(SHAPE, np.uint8), [], 160,
                                          torch.device('cpu'), depth_diagnostics=report)
        self.assertEqual((layers, ranks), ([], []))


class DepthInputTests(unittest.TestCase):
    def test_dataset_layout_and_metadata_intrinsics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('images', 'depth', 'metadata'):
                (root / name).mkdir()
            np.save(root / 'depth/a.npy', np.full(SHAPE[:2], 900, np.uint16))
            (root / 'metadata/a.capture.json').write_text(json.dumps({
                'width': 320, 'height': 240,
                'intrinsics': {'fx': 300, 'fy': 300, 'cx': 160, 'cy': 120}}))
            depth, intr, report = load_depth_input(root / 'images/a.png', SHAPE)
            self.assertEqual(depth.shape, SHAPE[:2])
            self.assertEqual(intr, INTR)
            self.assertEqual(report['status'], 'ready')

    def test_capture_camera_info_and_timestamps(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.save(root / '0001_depth.npy', np.full(SHAPE[:2], 900, np.uint16))
            meta = {'stamp_color': 1.0, 'stamp_depth': 1.01,
                    'camera_info': {'width': 320, 'height': 240,
                                    'k': [300, 0, 160, 0, 300, 120, 0, 0, 1]}}
            path = root / '0001_info.json'
            path.write_text(json.dumps(meta))
            self.assertEqual(load_depth_input(root / '0001_color.png', SHAPE)[1], INTR)
            meta['stamp_depth'] = 2.0
            path.write_text(json.dumps(meta))
            depth, _, report = load_depth_input(root / '0001_color.png', SHAPE)
            self.assertIsNone(depth)
            self.assertEqual(report['status'], 'unsynchronized_rgb_depth')

    def test_bad_shape_units_and_resolution_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for data in (np.ones((20, 30), np.uint16), np.ones(SHAPE[:2], np.float32)):
                np.save(root / 'a_depth.npy', data)
                depth, _, report = load_depth_input(root / 'a.png', SHAPE, intrinsics=INTR)
                self.assertIsNone(depth)
                self.assertEqual(report['status'], 'invalid_depth_shape_or_units')
            np.save(root / 'a_depth.npy', np.full(SHAPE[:2], 900, np.uint16))
            (root / 'a_info.json').write_text(json.dumps({'width': 640, 'height': 480}))
            self.assertEqual(load_depth_input(root / 'a.png', SHAPE)[2]['status'],
                             'calibration_resolution_mismatch')

    def test_missing_calibration_does_not_invent_intrinsics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.save(root / 'a_depth.npy', np.full(SHAPE[:2], 900, np.uint16))
            depth, intr, report = load_depth_input(root / 'a.png', SHAPE)
            self.assertIsNotNone(depth)
            self.assertIsNone(intr)
            self.assertEqual(report['status'], 'missing_intrinsics')
            self.assertEqual(load_depth_input(root / 'a.png', SHAPE, intrinsics=INTR)[2]['status'], 'ready')

    def test_jet_images_are_never_used_as_measurements(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'a_depth_jet.png').write_bytes(b'preview only')
            self.assertEqual(load_depth_input(root / 'a.png', SHAPE)[2]['status'], 'missing_depth')

    def test_malformed_metadata_and_numpy_archives_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.save(root / 'a_depth.npy', np.full(SHAPE[:2], 900, np.uint16))
            (root / 'a_info.json').write_text('[]')
            self.assertEqual(load_depth_input(root / 'a.png', SHAPE)[2]['status'], 'invalid_metadata')
            with (root / 'a_depth.npy').open('wb') as stream:
                np.savez(stream, depth=np.ones(SHAPE[:2], np.uint16))
            self.assertEqual(load_depth_input(root / 'a.png', SHAPE)[2]['status'],
                             'invalid_depth_shape_or_units')


if __name__ == '__main__':
    unittest.main()

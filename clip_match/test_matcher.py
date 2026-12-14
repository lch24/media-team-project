import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .__main__ import read_packet
from .matcher import ClipMatcher, decide
from .prompts import load_config, normalize, prompts


class MatcherTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.rows = [dict(id=i, center_px=(i, 3), camera_id='A', frame_id=2,
                          crop=Image.new('RGB', (48, 48))) for i in (7, 0)]

    def test_normalization(self):
        for text, label in [('请抓取黄色的猫。', 'yellow cat'), ('白色的钟表', 'white clock'),
                            ('a photo of an orange cat', 'orange cat'), ('Pick up the burger!', 'hamburger'),
                            ('a photo of a sailboat', 'sailboat'), ('运动鞋', 'sneaker'),
                            ('请抓取黄色的哈士奇', 'yellow husky'), ('黄色柯基犬', 'yellow corgi'),
                            ('Siberian Husky', 'husky'), ('yellow huski', 'yellow husky'),
                            ('pick up a welsh corgi', 'corgi'), ('pembroke welsh corgi', 'corgi')]:
            self.assertEqual(normalize(text, self.cfg), (label, None))
        self.assertIn('a photo of an orange cat.', prompts('yellow cat', self.cfg))
        self.assertIn('a photo of a husky printed on a cube.', prompts('husky', self.cfg))

    def test_prompt_guard_before_model(self):
        matcher = ClipMatcher()
        for q in ['a person', 'HUMAN', 'two people', '抓取一个人', 'human_face', '请拿起手']:
            self.assertEqual(matcher.match(self.rows, q)['reason'], 'unsafe_prompt')
        for q in ['', '请抓取未知类别', 'do not pick up the cat', 'cat or dog']:
            self.assertFalse(matcher.match(self.rows, q)['matched'])
        self.assertEqual(matcher.match([], 'cat')['reason'], 'no_candidates')
        self.assertIsNone(matcher.encoder)

    def test_ids_and_ranking(self):
        result = decide(self.rows, [.2, .32], self.cfg, 'dog')
        self.assertTrue(result['matched'])
        self.assertEqual(result['target_id'], 0)
        self.assertEqual(result['center_px'], (0, 3))
        self.assertEqual([r['id'] for r in result['ranking']], [0, 7])

    def test_rejection_never_exposes_target(self):
        for scores, reason in [([.25], 'low_score'), ([.32, .32], 'ambiguous'), ([.32, .30], 'ambiguous')]:
            result = decide(self.rows[:len(scores)], scores, self.cfg, 'shoe')
            self.assertEqual(result['reason'], reason)
            self.assertIsNone(result['target_id'])
            self.assertIsNone(result['center_px'])
        self.assertTrue(decide(self.rows[:1], [.31], self.cfg, 'shoe')['matched'])

    def test_invalid_batch(self):
        for change in [dict(camera_id='B'), dict(id=7), dict(frame_id=5), dict(center_px=(-2, 0))]:
            with self.assertRaises(ValueError):
                ClipMatcher().match([self.rows[0], {**self.rows[1], **change}], 'dog')
        with self.assertRaises(ValueError):
            decide(self.rows, [float('nan'), .32], self.cfg, 'dog')

    def test_packet_unicode_path(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='测试') as tmp:
            root = Path(tmp)
            self.rows[0]['crop'].save(root / 'crop_7.png')
            row = dict(id=7, center_px=[7, 3], crop_file='crop_7.png')
            packet = dict(camera_id='A', frame_id=2, candidates=[row])
            (root / 'candidates.json').write_text(json.dumps(packet), encoding='utf-8')
            self.assertEqual(read_packet(root)[0]['frame_id'], 2)

    def test_vision_export_round_trip(self):
        from vision.demo import export
        with tempfile.TemporaryDirectory() as tmp:
            export(Path(tmp), np.zeros((16, 16, 3), np.uint8), self.rows, 'A', 2)
            rows = read_packet(next(Path(tmp).iterdir()))
            self.assertEqual([r['id'] for r in rows], [7, 0])
            self.assertEqual(rows[0]['crop'].mode, 'RGB')
            self.assertEqual(rows[0]['center_px'], [7, 3])

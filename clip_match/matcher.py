import math
from functools import lru_cache

from .prompts import load_config, normalize, prompts


def decide(candidates, scores, cfg, label):
    if len(scores) != len(candidates) or not all(math.isfinite(s) for s in scores):
        raise ValueError('Expected one finite cosine similarity per crop')
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    best = order[0]
    top = scores[best]
    gap = top - scores[order[1]] if len(order) > 1 else None
    margin = cfg['generic_margin'] if label in cfg['generic_labels'] else cfg['min_margin']
    reason = 'matched'
    if top < cfg['min_score']:
        reason = 'low_score'
    elif gap is not None and gap <= margin:
        reason = 'ambiguous'
    target = candidates[best] if reason == 'matched' else None
    return dict(matched=target is not None, target_id=target['id'] if target else None,
                center_px=target['center_px'] if target else None, score=top, margin=gap,
                reason=reason, ranking=[dict(id=candidates[i]['id'], score=scores[i]) for i in order])


class ClipMatcher:
    """One reusable matcher per process. Never combine candidates from different frames."""

    def __init__(self, config=None, *, weights=None, device=None):
        self.cfg = load_config(config)
        if not (-1 <= self.cfg['min_score'] <= 1 and 0 <= self.cfg['min_margin'] <= self.cfg['generic_margin'] <= 2):
            raise ValueError('Invalid score or margin threshold')
        if not self.cfg['templates'] or not self.cfg['rotations'] or not set(self.cfg['rotations']) <= {0, 90, 180, 270}:
            raise ValueError('Expected templates and right-angle rotations')
        self.weights, self.device = weights, device
        self.encoder = None
        self._text = lru_cache(maxsize=128)(self._encode_text)

    def warmup(self):
        if self.encoder is None:
            from .model import Encoder
            self.encoder = Encoder(self.weights, self.device)

    def _encode_text(self, label):
        return self.encoder.text(prompts(label, self.cfg))

    def _check_color(self, label, image, result):
        color, _, noun = label.partition(' ')
        groups = self.cfg['color_groups']
        if not noun or not any(color in group for group in groups):
            return
        alternatives = [c for group in groups if color not in group for c in group]
        if not alternatives:
            return
        import torch
        features = torch.stack([self._text(f'{c} {noun}') for c in alternatives])
        score, index = (features @ image).max(dim=0)
        result.update(alternative_color=alternatives[index.item()], alternative_score=score.item())
        if score.item() > result['score'] + self.cfg['color_tolerance']:
            result.update(matched=False, target_id=None, center_px=None, reason='color_conflict')

    def match(self, candidates, instruction):
        return self.match_many(candidates, [instruction])[0]

    def match_many(self, candidates, instructions):
        """Share the image batch across queries for one snapshot, never across frames."""
        if len({(c.get('camera_id'), c.get('frame_id')) for c in candidates}) > 1:
            raise ValueError('Mixed cameras or frame IDs')
        if len({c['id'] for c in candidates}) != len(candidates) or any(c['id'] is None for c in candidates):
            raise ValueError('Candidate IDs must be unique and non-null')
        if any(len(c['center_px']) != 2 or not all(math.isfinite(v) and v >= 0 for v in c['center_px']) for c in candidates):
            raise ValueError('Invalid center_px')
        first = candidates[0] if candidates else {}
        images = None
        results = []
        for query in instructions:
            label, reason = normalize(query, self.cfg)
            if reason or not candidates:
                result = dict(matched=False, target_id=None, center_px=None, score=None,
                              reason=reason or 'no_candidates', ranking=[], margin=None)
            else:
                if images is None:
                    self.warmup()
                    images = self.encoder.images([c['crop'] for c in candidates], self.cfg['rotations'])
                scores = (images @ self._text(label)).tolist()
                result = decide(candidates, scores, self.cfg, label)
                if result['matched']:
                    self._check_color(label, images[scores.index(result['score'])], result)
            result.update(label=label, camera_id=first.get('camera_id'), frame_id=first.get('frame_id'))
            results.append(result)
        return results

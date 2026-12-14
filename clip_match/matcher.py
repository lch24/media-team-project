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

    def _color_alternatives(self, color):
        return [candidate for group in self.cfg['color_groups'] if color not in group
                for candidate in group]

    def _check_color(self, label, image, result):
        color, separator, noun = label.partition(' ')
        if not separator or color not in {c for group in self.cfg['color_groups'] for c in group}:
            return
        alternatives = self._color_alternatives(color)
        if not alternatives:
            return
        import torch
        features = torch.stack([self._text(f'{candidate} {noun}') for candidate in alternatives])
        score, index = (features @ image).max(dim=0)
        result.update(alternative_color=alternatives[index.item()], alternative_score=score.item())
        if score.item() > result['score'] + self.cfg['color_tolerance']:
            result.update(matched=False, target_id=None, center_px=None, reason='color_conflict')

    def _breed_scores(self, image_views):
        breeds = self.cfg.get('breed_labels', [])
        scores = {}
        for breed in breeds:
            scores[breed] = (image_views @ self._text(breed)).max(dim=0).values.tolist()
        return scores

    def _breed_eligible(self, candidates, image_views, breed):
        scores = self._breed_scores(image_views)
        target_scores = scores[breed]
        competitors = [max(scores[other][i] for other in scores if other != breed)
                       for i in range(len(candidates))]
        eligible = [i for i, score in enumerate(target_scores)
                    if score >= self.cfg['min_score'] and
                    score - competitors[i] >= self.cfg['breed_competition_margin']]
        order = sorted(range(len(candidates)), key=target_scores.__getitem__, reverse=True)
        ranking = [dict(id=candidates[i]['id'], score=target_scores[i],
                        competing_breed_score=competitors[i]) for i in order]
        return eligible, target_scores, ranking

    def _decide_attribute_color(self, candidates, image_views, label, color, noun):
        breed_labels = set(self.cfg.get('breed_labels', []))
        import torch
        candidate_indices = torch.arange(len(candidates), device=image_views.device)
        if noun in breed_labels:
            pool, class_scores, class_ranking = self._breed_eligible(candidates, image_views, noun)
            if not pool:
                top = max(class_scores)
                result = decide(candidates, class_scores, self.cfg, noun)
                result.update(score=top,
                              reason='low_score' if top < self.cfg['min_score'] else 'breed_ambiguous',
                              matched=False, target_id=None, center_px=None,
                              class_score=top, class_ranking=class_ranking)
                return result, None
            target_text = self._text(noun)
            best_angles = (image_views @ target_text).argmax(dim=0)
            class_images = image_views[best_angles, candidate_indices]
            candidate_labels = [noun] * len(candidates)
            class_top = max(class_scores)
        elif noun in self.cfg.get('animal_subclasses', {}):
            subclasses = self.cfg['animal_subclasses'][noun]
            per_breed = torch.stack([image_views @ self._text(breed) for breed in subclasses])
            breed_scores, breed_indices = per_breed.max(dim=0)
            class_scores_tensor, best_angles = breed_scores.max(dim=0)
            class_scores = class_scores_tensor.tolist()
            class_top = max(class_scores)
            if class_top < self.cfg['min_score']:
                result = decide(candidates, class_scores, self.cfg, noun)
                result.update(score=class_top, reason='low_score', matched=False, target_id=None,
                              center_px=None, class_score=class_top,
                              class_ranking=result['ranking'])
                return result, None
            pool = [i for i, score in enumerate(class_scores)
                    if score >= class_top - self.cfg['attribute_pool_tolerance']]
            class_images = image_views[best_angles, candidate_indices]
            chosen_breeds = breed_indices[best_angles, candidate_indices].tolist()
            candidate_labels = [subclasses[index] for index in chosen_breeds]
            order = sorted(range(len(class_scores)), key=class_scores.__getitem__, reverse=True)
            class_ranking = [dict(id=candidates[i]['id'], score=class_scores[i],
                                  breed=candidate_labels[i]) for i in order]
        else:
            angle_scores = image_views @ self._text(noun)
            class_scores_tensor, best_angles = angle_scores.max(dim=0)
            class_scores = class_scores_tensor.tolist()
            class_top = max(class_scores)
            if class_top < self.cfg['min_score']:
                result = decide(candidates, class_scores, self.cfg, noun)
                result.update(score=class_top, reason='low_score', matched=False, target_id=None,
                              center_px=None, class_score=class_top,
                              class_ranking=result['ranking'])
                return result, None
            pool = [i for i, score in enumerate(class_scores)
                    if score >= class_top - self.cfg['attribute_pool_tolerance']]
            class_images = image_views[best_angles, candidate_indices]
            candidate_labels = [noun] * len(candidates)
            order = sorted(range(len(class_scores)), key=class_scores.__getitem__, reverse=True)
            class_ranking = [dict(id=candidates[i]['id'], score=class_scores[i]) for i in order]

        color_scores = []
        for i, candidate_label in enumerate(candidate_labels):
            color_scores.append((class_images[i] @ self._text(f'{color} {candidate_label}')).item())
        pool_candidates = [candidates[i] for i in pool]
        attribute_cfg = {**self.cfg, 'min_score': self.cfg['attribute_min_score']}
        result = decide(pool_candidates, [color_scores[i] for i in pool], attribute_cfg, label)
        result['class_score'] = class_top
        result['class_ranking'] = class_ranking
        if result['matched']:
            selected_index = next(i for i in pool if candidates[i]['id'] == result['target_id'])
            self._check_color(f'{color} {candidate_labels[selected_index]}',
                              class_images[selected_index], result)
        return result, next((i for i in pool if candidates[i]['id'] == result['target_id']), None)

    def _decide_breed(self, candidates, image_views, breed):
        eligible, scores, ranking = self._breed_eligible(candidates, image_views, breed)
        top = max(scores)
        if not eligible:
            result = decide(candidates, scores, self.cfg, breed)
            result.update(score=top,
                          reason='low_score' if top < self.cfg['min_score'] else 'breed_ambiguous',
                          matched=False, target_id=None, center_px=None,
                          class_score=top, class_ranking=ranking)
            return result
        result = decide([candidates[i] for i in eligible], [scores[i] for i in eligible], self.cfg, breed)
        result['class_score'] = top
        result['class_ranking'] = ranking
        return result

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
        image_views = None
        results = []
        for query in instructions:
            label, reason = normalize(query, self.cfg)
            if reason or not candidates:
                result = dict(matched=False, target_id=None, center_px=None, score=None,
                              reason=reason or 'no_candidates', ranking=[], margin=None)
            else:
                if images is None:
                    self.warmup()
                    images, image_views = self.encoder.images(
                        [c['crop'] for c in candidates], self.cfg['rotations'], return_views=True)
                color, separator, noun = label.partition(' ')
                color_labels = {c for group in self.cfg['color_groups'] for c in group}
                animals = set(self.cfg.get('animals', []))
                breeds = set(self.cfg.get('breed_labels', []))
                if separator and color in color_labels and noun in animals:
                    result, _ = self._decide_attribute_color(candidates, image_views, label, color, noun)
                elif not separator and label in breeds:
                    result = self._decide_breed(candidates, image_views, label)
                else:
                    scores = (images @ self._text(label)).tolist()
                    result = decide(candidates, scores, self.cfg, label)
                    if result['matched']:
                        best = max(range(len(scores)), key=scores.__getitem__)
                        self._check_color(label, images[best], result)
            result.update(label=label, camera_id=first.get('camera_id'), frame_id=first.get('frame_id'))
            results.append(result)
        return results

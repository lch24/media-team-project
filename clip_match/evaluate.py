"""Offline regression on repository photos and optional course slide examples."""
import argparse
import io
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image

from .__main__ import detect_file
from .matcher import ClipMatcher

ROOT = Path(__file__).resolve().parents[1]
WRONG_ATTRIBUTES = {1: ['black cat', 'green apple'], 2: ['green apple', 'red sneaker'],
                    3: ['red sneaker'], 4: ['blue flower'], 5: ['purple flower']}


def photos():
    cases = json.loads(Path(__file__).with_name('cases.json').read_text(encoding='utf-8'))
    for case in cases:
        n = case['scene']
        for i, view in enumerate('AB'):
            name = f'pic{n}_{view}'
            rows = detect_file(ROOT / 'pictures' / (name + '.jpg'), view)
            queries = []
            for label, centers in case['targets'].items():
                hits = [c['id'] for c in rows if math.dist(c['center_px'], centers[i]) <= 55]
                if len(hits) > 1:
                    raise ValueError(f'Check annotation: {name} {label}')
                queries.append((label, 'positive' if hits else 'missing', hits[0] if hits else None))
            for kind in ['absent', 'ambiguous']:
                queries.extend((label, kind, None) for label in case.get(kind, []))
            queries.extend((label, 'attribute', None) for label in WRONG_ATTRIBUTES.get(n, []))
            yield 'dev' if n <= 3 else 'occlusion', name, rows, queries


def examples(pdf):
    import fitz
    with fitz.open(pdf) as doc:
        ref = doc[4].get_images()[0][0]
        page = Image.open(io.BytesIO(doc.extract_image(ref)['image'])).convert('RGB')
    if page.size != (1259, 713):
        raise ValueError('Expected the supplied page 5 image')
    for name, blocks, ambiguous in [
        ('clocks-cats', [('white clock', (93,162,205,272)), ('white cat', (269,120,378,227)),
                         ('black clock', (199,314,309,423)), ('yellow cat', (374,333,484,442))], ['cat','clock']),
        ('breeds', [('corgi', (794,268,896,371)), ('husky', (1041,125,1143,228)),
                    ('labrador', (1020,306,1126,410))], ['dog'])]:
        rows = [dict(id=i, crop=page.crop(box), center_px=((box[0]+box[2])//2, (box[1]+box[3])//2))
                for i, (_, box) in enumerate(blocks)]
        queries = [('a photo of a ' + label, 'positive', i) for i, (label, _) in enumerate(blocks)]
        if name == 'breeds':
            queries.extend([('yellow labrador', 'positive', 2), ('yellow dog', 'positive', 2),
                            ('orange corgi', 'attribute', None), ('yellow husky', 'attribute', None)])
        yield 'slide', name, rows, queries + [(label, 'ambiguous', None) for label in ambiguous]


def run(matcher, batches):
    records = []
    for group, name, rows, queries in batches:
        results = matcher.match_many(rows, [q[0] for q in queries])
        for (text, kind, expected), result in zip(queries, results):
            top = result['ranking'][0]['id'] if result['ranking'] else None
            records.append(dict(group=group, scene=name, query=text, kind=kind, expected=expected,
                                correct=result['target_id'] == expected, first=top, **result))
    return records


def summarize(records):
    summary = {}
    for r in records:
        counts = summary.setdefault(r['group'] + '/' + r['kind'], Counter())
        counts['n'] += 1
        counts['correct'] += int(r['correct'])
        if r['kind'] == 'positive':
            counts['top1'] += int(r['first'] == r['expected'])
            counts['rejected'] += int(not r['matched'])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--baseline', action='store_true', help='Single prompt, no synonyms or rotation averaging')
    args = parser.parse_args()
    matcher = ClipMatcher(args.config)
    if args.baseline:
        matcher.cfg.update(templates=['a photo of {article} {label}.'], synonyms={}, rotations=[0], color_groups=[])
    batches = list(photos()) if (ROOT / 'pictures').is_dir() else []
    if args.pdf:
        batches.extend(examples(args.pdf))
    if not batches:
        parser.error('No evaluation images found; provide --pdf or restore the pictures folder')
    records = run(matcher, batches)
    summary = summarize(records)
    print(json.dumps(summary))
    for r in records:
        if not r['correct']:
            print(r['scene'], r['query'], r['reason'], r['first'], r['score'], r['margin'])
    if args.out:
        report = dict(baseline=args.baseline, device=matcher.encoder.device, summary=summary, records=records)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

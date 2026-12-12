import argparse
import json
from pathlib import Path

from PIL import Image

from .matcher import ClipMatcher


def read_packet(path):
    if path.is_dir():
        path = path / 'candidates.json'
    packet = json.loads(path.read_text(encoding='utf-8'))
    for row in packet['candidates']:
        for key in ('camera_id', 'frame_id'):
            if row.setdefault(key, packet[key]) != packet[key]:
                raise ValueError(f'Inconsistent {key} in {path}')
        crop = (path.parent / row['crop_file']).resolve()
        if crop.parent != path.parent.resolve():
            raise ValueError('Expected a crop in the packet directory')
        with Image.open(crop) as im:
            row['crop'] = im.convert('RGB')
    return packet['candidates']


def detect_file(path, view):
    import cv2
    import numpy as np
    from vision.blocks import detect, load_profile

    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f'Cannot decode {path}')
    return detect(frame, load_profile(view), camera_id=view, frame_id=0)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path)
    source.add_argument('--packet', type=Path)
    parser.add_argument('--view', choices=['A', 'B'])
    parser.add_argument('--text', required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    if args.image and not args.view:
        parser.error('--image requires --view A or B')
    candidates = detect_file(args.image, args.view) if args.image else read_packet(args.packet)
    matcher = ClipMatcher(args.config, weights=args.weights, device=args.device)
    print(json.dumps(matcher.match(candidates, args.text), indent=2))


if __name__ == '__main__':
    main()

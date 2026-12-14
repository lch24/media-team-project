import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import torch
import torch.nn.functional as F


SHA256 = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
URL = f'https://openaipublic.azureedge.net/clip/models/{SHA256}/ViT-B-32.pt'
DEFAULT = Path(__file__).resolve().parents[2] / '.runtime' / 'ViT-B-32.pt'


def verify(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(data)
    if digest.hexdigest() != SHA256:
        raise ValueError(f'Failed SHA256 verification: {path}')


def checkpoint(path):
    if path is not None or os.getenv('CLIP_WEIGHTS'):
        path = Path(path or os.environ['CLIP_WEIGHTS'])
        verify(path)
        return path
    if DEFAULT.exists():
        verify(DEFAULT)
        return DEFAULT
    DEFAULT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEFAULT.parent) as tmp:
        part = Path(tmp) / 'weights.part'
        with urlopen(URL, timeout=60) as response, part.open('wb') as dest:
            shutil.copyfileobj(response, dest)
        verify(part)
        part.replace(DEFAULT)
    return DEFAULT


class Encoder:
    def __init__(self, weights, device):
        import open_clip

        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        # TorchScript's native Windows file reader can fail on non-ASCII paths.
        from open_clip.model import build_model_from_openai_state_dict
        with checkpoint(weights).open('rb') as stream:
            state = torch.jit.load(stream, map_location='cpu').state_dict()
        self.model = build_model_from_openai_state_dict(state).float().to(self.device).eval()
        self.preprocess = open_clip.image_transform(self.model.visual.image_size, is_train=False)
        self.tokenize = open_clip.get_tokenizer('ViT-B-32')

    @torch.inference_mode()
    def images(self, crops, rotations, *, return_views=False):
        batch = torch.stack([self.preprocess(crop.convert('RGB')) for crop in crops]).to(self.device)
        views = torch.cat([torch.rot90(batch, angle // 90, (-2, -1)) for angle in rotations])
        vectors = torch.cat([self.model.encode_image(b, normalize=True) for b in views.split(32)])
        vectors = vectors.view(len(rotations), len(crops), -1)
        average = F.normalize(vectors.mean(0))
        return (average, vectors) if return_views else average

    @torch.inference_mode()
    def text(self, strings):
        tokens = self.tokenize(strings).to(self.device)
        features = self.model.encode_text(tokens, normalize=True)
        return F.normalize(features.mean(0), dim=0)

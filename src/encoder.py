"""Frozen CLIP ViT-B/16 for the fixed R5 prompts and image transforms."""
import hashlib
import json
import math
import re

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

EXPECTED = 'ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0'
REPS = 20
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def load_state(root):
    path = root / 'pytorch_model.bin'
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    if h.hexdigest() != EXPECTED:
        raise ValueError("Expected the pinned OpenAI CLIP ViT-B/16 checkpoint")
    return torch.load(path, weights_only=True, map_location='cpu')


class Vision(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.weights = torch.nn.ParameterDict({
            k.replace('.', '_'): torch.nn.Parameter(v, requires_grad=False)
            for k, v in state.items() if k.startswith(('vision_model.', 'visual_projection.'))
        })

    def forward(self, pixels):
        def w(key):
            return self.weights[('vision_model.' + key).replace('.', '_')]

        def linear(x, name):
            return F.linear(x, w(name + '.weight'), w(name + '.bias'))

        def norm(x, name):
            return F.layer_norm(x, (768,), w(name + '.weight'), w(name + '.bias'))

        x = F.conv2d(pixels, w('embeddings.patch_embedding.weight'), stride=16)
        x = x.flatten(2).transpose(1, 2)
        cls = w('embeddings.class_embedding').expand(len(x), 1, -1)
        x = torch.cat([cls, x], 1) + w('embeddings.position_embedding.weight')
        x = norm(x, 'pre_layrnorm')
        for i in range(12):
            p = f'encoder.layers.{i}.'
            h = norm(x, p + 'layer_norm1')
            q, k, v = [linear(h, p + 'self_attn.' + key + '_proj').reshape(
                len(h), h.size(1), 12, 64).transpose(1, 2) for key in ('q','k','v')]
            h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
            x = x + linear(h, p + 'self_attn.out_proj')
            h = linear(norm(x, p + 'layer_norm2'), p + 'mlp.fc1')
            x = x + linear(h * torch.sigmoid(1.702 * h), p + 'mlp.fc2')
        return F.linear(norm(x[:, 0], 'post_layernorm'), self.weights['visual_projection_weight'])


@torch.no_grad()
def text_vectors(root, state, prompts):
    """CLIP BPE for the ASCII word-only prompts and original text transformer."""

    vocab = json.loads((root / "vocab.json").read_text(encoding="utf8"))
    ranks = {tuple(line.split()): i for i, line in enumerate(
        (root / "merges.txt").read_text(encoding="utf8").splitlines()[1:])}
    tokens = []
    for prompt in prompts:
        ids = [vocab["<|startoftext|>"]]
        for word in re.findall(r"[a-z]+|[()]", prompt):
            assert word.isascii() and (word.isalpha() or word in "()")
            pieces = list(word[:-1]) + [word[-1] + "</w>"]
            while len(pieces) > 1:
                pair = min(zip(pieces, pieces[1:]), key=lambda p: ranks.get(p, math.inf))
                if pair not in ranks:
                    break
                merged = []
                j = 0
                while j < len(pieces):
                    if tuple(pieces[j:j+2]) == pair:
                        merged.append("".join(pair))
                        j += 2
                    else:
                        merged.append(pieces[j])
                        j += 1
                pieces = merged
            ids.extend(vocab[p] for p in pieces)
        tokens.append(ids + [vocab["<|endoftext|>"]])
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(t) for t in tokens], batch_first=True)

    prefix = "text_model."
    x = state[prefix+"embeddings.token_embedding.weight"][ids] + state[prefix+"embeddings.position_embedding.weight"][:ids.shape[1]]
    def linear(v, name):
        return F.linear(v, state[name+".weight"], state.get(name+".bias"))
    def norm(v, name):
        return F.layer_norm(v, (512,), state[name+".weight"], state[name+".bias"])
    for i in range(12):
        p = prefix+f"encoder.layers.{i}."
        h = norm(x, p+"layer_norm1")
        q,k,v = [linear(h,p+"self_attn."+key+"_proj").reshape(*ids.shape,8,64).transpose(1,2)
                 for key in ("q","k","v")]
        h = F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape_as(x)
        x = x + linear(h,p+"self_attn.out_proj")
        h = linear(norm(x,p+"layer_norm2"),p+"mlp.fc1")
        x = x + linear(h * torch.sigmoid(1.702*h),p+"mlp.fc2")
    return linear(norm(x,prefix+"final_layer_norm")[torch.arange(len(ids)),ids.argmax(1)],"text_projection")


def augment(img, rng):
    width,height=img.size
    area=width*height
    for _ in range(10):
        target=area*rng.uniform(.08,1.)
        ratio=np.exp(rng.uniform(math.log(.75),math.log(4/3)))
        w=round(math.sqrt(target*ratio));h=round(math.sqrt(target/ratio))
        if 0<w<=width and 0<h<=height:
            left=int(rng.integers(width-w+1));top=int(rng.integers(height-h+1))
            break
    else:
        if width/height<.75:
            w,h=width,round(width/.75)
        elif width/height>4/3:
            w,h=round(height*4/3),height
        else:
            w,h=width,height
        left=(width-w)//2;top=(height-h)//2
    crop=img.crop((left,top,left+w,top+h)).resize((224,224),Image.Resampling.BICUBIC)
    if rng.random()<.5:crop=ImageOps.mirror(crop)
    return np.asarray(crop)

def pixels(file, ident):
    h=hashlib.sha256(f'plantwild-101-aug20-v1/{ident}'.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(h[:8],'big'))
    with Image.open(file) as img:
        rgb=ImageOps.exif_transpose(img).convert('RGB')
        return np.stack([augment(rgb,rng) for _ in range(REPS)])

@torch.inference_mode()
def encode_one(model,path,ident,device,batch):
    views=torch.from_numpy(pixels(path,ident)).permute(0,3,1,2).to(device).float()/255.
    views=(views-torch.tensor(MEAN,device=device)[None,:,None,None])/torch.tensor(STD,device=device)[None,:,None,None]
    out=torch.cat([model(x).float().cpu() for x in views.split(batch)]).numpy()
    assert out.shape==(REPS,512) and np.isfinite(out).all() and (np.linalg.norm(out,axis=1)>0).all()
    return out

def whole(path, ds):
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src).convert('RGB')
    w, h = img.size
    size = (224*w//min(w,h), 224*h//min(w,h))
    if ds == 'wild':
        arr = np.asarray(img.resize(size, Image.Resampling.BICUBIC))
        pixels = torch.from_numpy(arr.copy()).permute(2,0,1)
    else:
        rgb = torch.from_numpy(np.array(img)).permute(2,0,1)[None]
        pixels = F.interpolate(rgb, size=size[::-1], mode='bicubic',
                               align_corners=False, antialias=True)[0]
    left, top = [(n-224)//2 for n in size]
    pixels = pixels[:,top:top+224,left:left+224].float()/255
    return (pixels-torch.from_numpy(MEAN[:,None,None]))/torch.from_numpy(STD[:,None,None])

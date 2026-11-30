"""Text embeddings for STAR (OpenCLIP ViT-H/14 text encoder, penultimate layer + ln_final), computed once.

Equivalent to STAR's FrozenOpenCLIPEmbedder; only the text tower is used, so the GPU server does not need the 4 GB
CLIP checkpoint.
"""
import argparse

import numpy as np
import open_clip
import torch
from safetensors.torch import load_file

# Copied from STAR video_to_video/utils/config.py (line continuations keep the runs of spaces; CLIP's tokenizer
# collapses whitespace).
NEGATIVE = ('painting, oil painting, illustration, drawing, art, sketch, oil painting, cartoon, CG Style, 3D render, '
            'unreal engine, blurring, dirty, messy, worst quality, low quality, frames, watermark, signature, '
            'jpeg artifacts, deformed, lowres, over-smooth')
POSITIVE = ('Cinematic, High Contrast, highly detailed, taken using a Canon EOS R camera, hyper detailed photo - '
            'realistic maximum detail, 32k, Color Grading, ultra HD, extreme meticulous detailing, skin pore detailing, '
            'hyper sharpness, perfect without deformations.')


@torch.no_grad()
def encode(model, text, layers_off=1):
    """Penultimate-layer tokens after ln_final (open_clip >= 3 runs its blocks batch-first)."""
    x = model.token_embedding(open_clip.tokenize([text])) + model.positional_embedding
    blocks = list(model.transformer.resblocks)
    for block in blocks[:len(blocks) - layers_off]:
        x = block(x, attn_mask=model.attn_mask)
    return model.ln_final(x)


@torch.no_grad()
def self_check(model, text):
    """The same loop without dropping the last block must reproduce open_clip's own text feature."""
    tokens = open_clip.tokenize([text])
    pooled = encode(model, text, 0)[0, tokens[0].argmax()] @ model.text_projection
    error = (pooled - model.encode_text(tokens)[0]).abs().max().item()
    if error > 1e-3:
        raise RuntimeError(f'text encoder check failed: {error}')
    print(f'self-check max difference {error:.1e}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip', required=True, help='open_clip_model.safetensors (laion2b_s32b_b79k)')
    p.add_argument('--caption', action='append', default=[], help='KEY=caption (the positive prompt is appended)')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    model = open_clip.create_model('ViT-H-14', pretrained=None)
    missing, unexpected = model.load_state_dict(load_file(args.clip), strict=False)
    if unexpected or any('attn_mask' not in m for m in missing):
        raise RuntimeError((missing, unexpected))
    model.eval()
    self_check(model, POSITIVE)
    texts = {'negative': NEGATIVE, 'positive': 'a good video' + POSITIVE, 'empty': ''}
    for item in args.caption:
        key, caption = item.split('=', 1)
        texts[key] = caption + POSITIVE
    out = {k: encode(model, v).float().numpy() for k, v in texts.items()}
    np.savez(args.out, **out)
    for k, v in texts.items():
        print(k, out[k].shape, f'std {out[k].std():.3f}', repr(v[:70]))


if __name__ == '__main__':
    main()

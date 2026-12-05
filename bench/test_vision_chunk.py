"""Check that `vision_images_per_pass` (bench/models.py, _chunk_vision) is as accurate as the single vision pass every
earlier run used. Chunking changes matmul shapes, so bf16 rounding differs and the two are not bit-identical (job
14182825: embeddings max |diff| 1.09, answer logits 0.24, same argmax). The question is whether chunking is any *less*
accurate, so both are measured against the vision tower run once in fp32:

  - embeddings: relative error ||E - E_fp32|| / ||E_fp32|| over all images
  - the bench's answer: the "1"-vs-"2" logit difference (logsumexp over each choice's token ids)

PASS if chunked is within 1.5x of single-pass on both, with a floor of one bf16 logit step (0.125) for the logit
difference so a lucky exact single pass cannot fail it. Images come in three sizes (two distinct patch counts), and
7 per pass does not divide 40, so the last chunk is ragged. Needs one GPU:

    sbatch --gres=gpu:1 --time=00:30:00 --job-name=test_vision_chunk scripts/interp.sbatch bench.test_vision_chunk

CPU smoke test of the code path (small model, few images; not a valid accuracy check):

    python -m bench.test_vision_chunk --model Qwen/Qwen3.5-0.8B --n-images 8 --device cpu
"""
import argparse
import random
import sys

import torch
from PIL import Image

from bench.models import CHOICE_PREFILL, build_evaluator

SEED, PER_PASS = 0, 7
SIZES = [(512, 512), (300, 200), (128, 384)]
RATIO, LD_FLOOR = 1.5, 0.125


def noise_image(rng, size):
    return Image.frombytes("RGB", size, bytes(rng.getrandbits(8) for _ in range(size[0] * size[1] * 3)))


def choice_ld(ev, logits):
    def mass(c):
        return torch.logsumexp(logits[list(ev._choice_token_ids(c))], dim=0)
    return float(mass("1") - mass("2"))


def run(ev, inputs):
    """Per-image embeddings (fp32, concatenated) and the answer logit difference under the current vision setup."""
    inner = ev.model.model
    with torch.no_grad():
        emb = inner.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True).pooler_output
        logits = ev.model(**inputs, logits_to_keep=1).logits[0, -1].float()
    return torch.cat([e.float() for e in emb]), len(emb), choice_ld(ev, logits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--n-images", type=int, default=40)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    rng = random.Random(SEED)
    content = [{"type": "image", "image": noise_image(rng, SIZES[i % len(SIZES)])} for i in range(a.n_images)]
    content.append({"type": "text", "text": "Was the first image mostly red? Answer 1 for yes, 2 for no."})
    ev = build_evaluator({"name": "test", "model_id": a.model, "max_image_size": 512, "device_map": a.device,
                          "vision_images_per_pass": PER_PASS})
    inputs = ev._prepare_inputs([{"role": "user", "content": content}], prefill=CHOICE_PREFILL)
    grid = inputs["image_grid_thw"]
    # 300x200 and 128x384 both give 280 patches (14x20, 28x10); two distinct counts are enough to test the split.
    assert len(set(grid.prod(-1).tolist())) >= 2, grid

    inner = ev.model.model
    e_chunk, n_chunk, ld_chunk = run(ev, inputs)
    del inner.get_image_features                          # back to the class method: one pass
    e_single, n_single, ld_single = run(ev, inputs)
    inner.visual.float()                                  # reference: one pass in fp32 (get_image_features casts pixels)
    e_ref, _, ld_ref = run(ev, inputs)
    inner.visual.to(ev.dtype)

    assert n_chunk == n_single == a.n_images, (n_chunk, n_single)
    assert e_chunk.shape == e_single.shape == e_ref.shape
    rel = lambda e: float((e - e_ref).norm() / e_ref.norm())
    rel_single, rel_chunk = rel(e_single), rel(e_chunk)
    d_single, d_chunk = abs(ld_single - ld_ref), abs(ld_chunk - ld_ref)
    print(f"{a.model}, {a.n_images} images, {int(grid.prod(-1).sum())} patches, {PER_PASS} per pass, {a.device}")
    print(f"embedding rel. error vs fp32: single {rel_single:.2e}, chunked {rel_chunk:.2e}")
    print(f"answer LD: fp32 {ld_ref:+.4f}, single {ld_single:+.4f} (off {d_single:.4f}), chunked {ld_chunk:+.4f} (off {d_chunk:.4f})")
    ok = rel_chunk <= RATIO * rel_single and d_chunk <= max(RATIO * d_single, LD_FLOOR)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

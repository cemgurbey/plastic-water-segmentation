"""Run the real diffusers inpaint pipeline and CLIP through the project code.

Tiny randomly initialised components are built locally (no downloads), so
this checks the API contract with diffusers/transformers — call signature,
output fields, processor inputs — not image quality. Skipped unless torch,
diffusers and transformers are installed.
"""

import json
import random

import numpy as np
import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")

from plastic_water_seg.config import CATEGORIES  # noqa: E402
from plastic_water_seg.data.painters import DiffusionInpainter  # noqa: E402
from plastic_water_seg.data.verify import ClipVerifier  # noqa: E402

pytestmark = pytest.mark.integration


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    """A byte-level CLIP tokenizer with no merges (every char is a token)."""
    d = tmp_path_factory.mktemp("tok")
    chars = _bytes_to_unicode()
    vocab = {t: i for i, t in enumerate(chars + [c + "</w>" for c in chars])}
    vocab["<|startoftext|>"] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)
    (d / "vocab.json").write_text(json.dumps(vocab))
    (d / "merges.txt").write_text("#version: 0.2\n")
    return transformers.CLIPTokenizer(
        str(d / "vocab.json"), str(d / "merges.txt"), model_max_length=77
    )


def _text_config(tokenizer):
    return dict(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=37,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=77,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )


def test_diffusion_inpainter_runs_real_pipeline(tokenizer):
    torch.manual_seed(0)
    unet = diffusers.UNet2DConditionModel(
        block_out_channels=(32, 64),
        layers_per_block=1,
        sample_size=16,
        in_channels=9,  # inpainting UNet: latents + mask + masked-image latents
        out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32,
    )
    vae = diffusers.AutoencoderKL(
        block_out_channels=[32, 64],
        in_channels=3,
        out_channels=3,
        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"],
        up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
        latent_channels=4,
    )
    text_encoder = transformers.CLIPTextModel(
        transformers.CLIPTextConfig(**_text_config(tokenizer))
    )
    pipe = diffusers.StableDiffusionInpaintPipeline(
        unet=unet,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        scheduler=diffusers.PNDMScheduler(skip_prk_steps=True, steps_offset=1),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.set_progress_bar_config(disable=True)

    painter = DiffusionInpainter(device="cpu", resolution=64, num_inference_steps=2)
    painter._pipe = pipe  # skip the hub download; everything else is the real path
    bg = Image.new("RGB", (128, 128), (20, 80, 120))
    region = Image.new("L", (128, 128), 0)
    ImageDraw.Draw(region).ellipse((50, 50, 70, 64), fill=255)
    out = painter.paint(bg, region, CATEGORIES[0], random.Random(0))
    assert out.size == bg.size and out.mode == "RGB"
    far = np.ones((128, 128), dtype=bool)
    far[40:75, 40:80] = False
    assert np.array_equal(np.array(out)[far], np.array(bg)[far])  # only the region changes


def test_clip_verifier_runs_real_model(tokenizer):
    torch.manual_seed(0)
    config = transformers.CLIPConfig(
        text_config=_text_config(tokenizer),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=37,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=32,
            patch_size=8,
        ),
        projection_dim=16,
    )
    verifier = ClipVerifier(device="cpu", min_prob=0.0)
    verifier._model = transformers.CLIPModel(config).eval()
    verifier._processor = transformers.CLIPProcessor(
        image_processor=transformers.CLIPImageProcessor(size={"shortest_edge": 32}, crop_size=32),
        tokenizer=tokenizer,
    )
    p = verifier.probability(Image.new("RGB", (40, 40), (200, 200, 200)), CATEGORIES[1])
    assert 0.0 <= p <= 1.0
    assert verifier.accepts(Image.new("RGB", (40, 40)), CATEGORIES[1])

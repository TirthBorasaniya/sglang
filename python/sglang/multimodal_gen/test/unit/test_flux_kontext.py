# SPDX-License-Identifier: Apache-2.0
"""FLUX.1 Kontext config, checked against diffusers' FluxKontextPipeline on CPU."""

import inspect
import sys
import unittest
from types import SimpleNamespace

import pytest
import torch
from diffusers.pipelines.flux import pipeline_flux_kontext
from PIL import Image

from sglang.multimodal_gen import registry
from sglang.multimodal_gen.configs.pipeline_configs.flux import (
    PREFERRED_KONTEXT_RESOLUTIONS,
    FluxKontextPipelineConfig,
    FluxPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.flux import (
    FluxKontextSamplingParams,
    FluxSamplingParams,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.layers.rotary_embedding.mrope import (
    FluxPosEmbed,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.input_validation import (
    InputValidationStage,
)

DiffusersKontext = pipeline_flux_kontext.FluxKontextPipeline
KONTEXT_ID = "black-forest-labs/FLUX.1-Kontext-dev"


def _config(cls=FluxKontextPipelineConfig):
    config = cls()
    # FLUX.1 VAE: 8x spatial compression
    config.vae_config.update_model_arch({"block_out_channels": [128, 256, 512, 512]})
    config.vae_config.post_init()
    return config


def _diffusers_reference_ids(latent_height, latent_width):
    ids = DiffusersKontext._prepare_latent_image_ids(
        1, latent_height // 2, latent_width // 2, "cpu", torch.float32
    )
    ids[..., 0] = 1
    return ids


class TestKontextMatchesDiffusers(unittest.TestCase):
    def test_resolution_table_and_defaults_match_diffusers(self):
        self.assertEqual(
            PREFERRED_KONTEXT_RESOLUTIONS,
            pipeline_flux_kontext.PREFERRED_KONTEXT_RESOLUTIONS,
        )
        defaults = inspect.signature(DiffusersKontext.__call__).parameters
        self.assertEqual(
            FluxKontextSamplingParams().num_inference_steps,
            defaults["num_inference_steps"].default,
        )
        # diffusers' guidance_scale feeds the guidance embedding, which SGLang
        # takes from the pipeline config's embedded_cfg_scale.
        self.assertEqual(
            FluxKontextPipelineConfig().embedded_cfg_scale,
            defaults["guidance_scale"].default,
        )

    def test_reference_latents_pack_on_their_own_grid_like_diffusers(self):
        # A non-square reference whose grid differs from the requested output.
        latent = torch.randn(1, 16, 6, 10)
        batch = SimpleNamespace(batch_size=2, height=1024, width=1024)
        packed = _config().postprocess_image_latent(latent, batch)
        expected = DiffusersKontext._pack_latents(
            latent.repeat(2, 1, 1, 1), 2, 16, 6, 10
        )
        torch.testing.assert_close(packed, expected, rtol=0, atol=0)

    def test_reference_position_ids_match_diffusers(self):
        batch = SimpleNamespace()
        _config().prepare_condition_image_latent_ids([torch.randn(1, 16, 6, 10)], batch)
        torch.testing.assert_close(
            batch.condition_image_latent_ids,
            _diffusers_reference_ids(6, 10),
            rtol=0,
            atol=0,
        )


class TestKontextSequenceLayout(unittest.TestCase):
    """The DiT sees [text | target | reference] tokens in both CFG branches."""

    def _batch(self, *, with_reference):
        text_len, ref_latent_h, ref_latent_w = 7, 6, 10
        batch = SimpleNamespace(
            width=128,
            height=64,
            prompt_embeds=[torch.randn(1, 77, 8), torch.randn(1, text_len, 8)],
            negative_prompt_embeds=[
                torch.randn(1, 77, 8),
                torch.randn(1, text_len, 8),
            ],
            prompt_seq_lens=[[77], [text_len]],
            negative_prompt_seq_lens=[[77], [text_len]],
            pooled_embeds=[torch.randn(1, 8)],
            neg_pooled_embeds=[torch.randn(1, 8)],
            extra={},
            image_latent=None,
        )
        if with_reference:
            batch.image_latent = torch.randn(
                1, (ref_latent_h // 2) * (ref_latent_w // 2), 64
            )
            _config().prepare_condition_image_latent_ids(
                [torch.randn(1, 16, ref_latent_h, ref_latent_w)], batch
            )
        return batch

    def test_reference_tokens_follow_target_tokens(self):
        rotary_emb = FluxPosEmbed(theta=10000, axes_dim=[16, 56, 56])
        config, flux1 = _config(), _config(FluxPipelineConfig)
        batch = self._batch(with_reference=True)
        ref_cos, ref_sin = rotary_emb.forward(_diffusers_reference_ids(6, 10))
        for name in ("prepare_pos_cond_kwargs", "prepare_neg_cond_kwargs"):
            with self.subTest(branch=name):
                cos, sin = getattr(config, name)(
                    batch, "cpu", rotary_emb, torch.float32
                )["freqs_cis"]
                base_cos, base_sin = getattr(flux1, name)(
                    batch, "cpu", rotary_emb, torch.float32
                )["freqs_cis"]
                prefix = base_cos.shape[0]
                self.assertEqual(cos.shape[0], prefix + ref_cos.shape[0])
                torch.testing.assert_close(cos[:prefix], base_cos)
                torch.testing.assert_close(sin[:prefix], base_sin)
                torch.testing.assert_close(cos[prefix:], ref_cos)
                torch.testing.assert_close(sin[prefix:], ref_sin)

        target_tokens = (64 // 16) * (128 // 16)
        latents = torch.randn(1, target_tokens, 64)
        noise = torch.randn(1, target_tokens + batch.image_latent.shape[1], 64)
        torch.testing.assert_close(
            config.slice_noise_pred(noise, latents), noise[:, :target_tokens]
        )

    def test_text_only_request_matches_flux1(self):
        rotary_emb = FluxPosEmbed(theta=10000, axes_dim=[16, 56, 56])
        batch = self._batch(with_reference=False)
        cos, _ = _config().prepare_pos_cond_kwargs(
            batch, "cpu", rotary_emb, torch.float32
        )["freqs_cis"]
        base_cos, _ = _config(FluxPipelineConfig).prepare_pos_cond_kwargs(
            batch, "cpu", rotary_emb, torch.float32
        )["freqs_cis"]
        torch.testing.assert_close(cos, base_cos)


class TestKontextOutputSize(unittest.TestCase):
    """Runs the shared InputValidationStage with the Kontext config."""

    def _validate(self, images, *, explicit_size=None):
        width, height = explicit_size or (1024, 1024)
        batch = Req(
            sampling_params=SamplingParams(
                seed=42, num_outputs_per_prompt=1, width=width, height=height
            ),
            condition_image=images,
        )
        batch.extra = {"explicit_fields": ["width", "height"] if explicit_size else []}
        # Only the field the stage reads; any other attribute access raises.
        server_args = SimpleNamespace(pipeline_config=_config())
        first = images[0] if isinstance(images, list) else images
        InputValidationStage().preprocess_condition_image(
            batch, server_args, first.width, first.height
        )
        return batch

    def test_reference_snaps_to_its_bucket_and_sets_the_default_output_size(self):
        for w, h in PREFERRED_KONTEXT_RESOLUTIONS:
            # Larger and unaligned; rounded to 16, its aspect ratio is the bucket's.
            for size in ((w, h), (2 * w + 7, 2 * h + 5)):
                with self.subTest(bucket=(w, h), size=size):
                    batch = self._validate(Image.new("RGB", size))
                    self.assertEqual(batch.condition_image[0].size, (w, h))
                    self.assertEqual((batch.width, batch.height), (w, h))

    def test_aspect_ratio_is_taken_after_rounding_to_16_like_diffusers(self):
        # 400/510 is closest to 880x1184; diffusers rounds to 400x496 first,
        # which is closest to 944x1104.
        batch = self._validate(Image.new("RGB", (400, 510)))
        self.assertEqual(batch.condition_image[0].size, (944, 1104))

    def test_explicit_output_size_wins_while_the_reference_keeps_its_bucket(self):
        batch = self._validate(Image.new("RGB", (1000, 667)), explicit_size=(768, 1360))
        self.assertEqual((batch.width, batch.height), (768, 1360))
        self.assertEqual(batch.condition_image[0].size, (1248, 832))

    def test_more_than_one_reference_image_is_rejected(self):
        images = [Image.new("RGB", (1024, 1024)), Image.new("RGB", (1024, 1024))]
        with self.assertRaisesRegex(ValueError, "one reference image"):
            self._validate(images)


class TestKontextRegistry(unittest.TestCase):
    def setUp(self):
        registry._get_config_info.cache_clear()

    def tearDown(self):
        registry._get_config_info.cache_clear()

    def test_kontext_resolves_by_id_and_folder_name_without_capturing_flux1(self):
        expected = {
            KONTEXT_ID: (FluxKontextPipelineConfig, FluxKontextSamplingParams),
            "/models/FLUX.1-Kontext-dev": (
                FluxKontextPipelineConfig,
                FluxKontextSamplingParams,
            ),
            "black-forest-labs/FLUX.1-dev": (FluxPipelineConfig, FluxSamplingParams),
            "/models/FLUX.1-dev": (FluxPipelineConfig, FluxSamplingParams),
        }
        for path, (config_cls, sampling_cls) in expected.items():
            with self.subTest(path=path):
                info = registry._get_config_info(path)
                self.assertIs(info.pipeline_config_cls, config_cls)
                self.assertIs(info.sampling_param_cls, sampling_cls)

    def test_pipeline_class_name_maps_to_the_kontext_config(self):
        # Used for single-file checkpoints and warmup defaults; a missing override
        # would register FluxPipeline's T2I config under this name.
        self.assertEqual(
            registry.get_pipeline_config_classes("FluxKontextPipeline"),
            (FluxKontextPipelineConfig, FluxKontextSamplingParams),
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

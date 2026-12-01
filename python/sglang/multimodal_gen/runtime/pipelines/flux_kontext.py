# SPDX-License-Identifier: Apache-2.0

from sglang.multimodal_gen.configs.pipeline_configs.flux import (
    FluxKontextPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.flux import FluxKontextSamplingParams
from sglang.multimodal_gen.runtime.pipelines.flux import FluxPipeline, prepare_mu
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class FluxKontextPipeline(FluxPipeline):
    pipeline_name = "FluxKontextPipeline"

    # Otherwise inherited from FluxPipeline, which would register the T2I config
    # under this pipeline name.
    pipeline_config_cls = FluxKontextPipelineConfig
    sampling_params_cls = FluxKontextSamplingParams

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_standard_ti2i_stages(
            text_encoder_key=["text_encoder", "text_encoder_2"],
            tokenizer_key=["tokenizer", "tokenizer_2"],
            prepare_extra_timestep_kwargs=[prepare_mu],
        )


EntryClass = FluxKontextPipeline

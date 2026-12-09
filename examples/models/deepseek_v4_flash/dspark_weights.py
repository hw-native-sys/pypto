# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Load the DSpark checkpoint's symmetric per-channel W8A8 backbone in vLLM Ascend."""

from collections.abc import Iterator
from dataclasses import replace

import torch
from transformers import PretrainedConfig
from vllm.config import LoadConfig, ModelConfig
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader


def native_backbone_config(config: PretrainedConfig) -> PretrainedConfig:
    """Resolve checkpoint ignore-list names before Ascend constructs quantized modules."""
    quant = getattr(config, "quantization_config", None)
    if quant is None:
        # vLLM also calls the override on an empty config to probe the model type.
        return config
    config.quantization_config = {
        **quant,
        "ignore": [
            "model." + name.replace(".attn.", ".self_attn.", 1) if name.startswith("layers.") else name
            for name in quant["ignore"]
        ],
    }
    return config


@register_model_loader("dspark_w8a8")
class DSparkNativeWeightLoader(DefaultModelLoader):
    def __init__(self, load_config: LoadConfig) -> None:
        super().__init__(replace(load_config, load_format="safetensors"))

    def get_all_weights(
        self, model_config: ModelConfig, model: torch.nn.Module
    ) -> Iterator[tuple[str, torch.Tensor]]:
        quant = model_config.hf_config.quantization_config
        groups = quant["config_groups"].values()
        if not groups or any(
            group["weights"]["num_bits"] != 8
            or not group["weights"]["symmetric"]
            or group["weights"]["strategy"] != "channel"
            for group in groups
        ):
            raise ValueError("The DSpark native loader requires symmetric per-channel W8A8 weights")
        for name, tensor in super().get_all_weights(model_config, model):
            if name.startswith("mtp."):
                # PyPTO owns the three drafter layers and the Markov head.
                continue
            if name.endswith(".scale"):
                if tensor.ndim != 1 or tensor.dtype != torch.float32:
                    raise ValueError(f"Expected a flat FP32 channel scale for {name}")
                prefix = name.removesuffix(".scale")
                scale = tensor.unsqueeze(-1)
                yield prefix + ".weight_scale", scale
                yield prefix + ".weight_offset", torch.zeros_like(scale)
            else:
                yield name, tensor

# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import argparse
import json
import os
import torch
import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed import comm

torch._dynamo.config.cache_size_limit = 100


def log_rank0(msg):
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print(msg, flush=True)


def test_model(model_name, ds_config):
    from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig

    if model_name == "qwen2_moe":
        config = AutoConfig.from_pretrained(
            "Qwen/Qwen1.5-MoE-A2.7B-Chat", trust_remote_code=True)
        config.num_hidden_layers = 2
        config.num_experts = 4
        config.num_experts_per_tok = 2
    elif model_name == "llama":
        config = LlamaConfig(
            hidden_size=256, intermediate_size=512, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2,
            vocab_size=1024, max_position_embeddings=128)
    elif model_name == "llama_tied":
        config = LlamaConfig(
            hidden_size=256, intermediate_size=512, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2,
            vocab_size=1024, max_position_embeddings=128,
            tie_word_embeddings=True)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    with deepspeed.zero.Init(config_dict_or_path=ds_config):
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, torch_dtype=torch.bfloat16)

    if model_name == "llama_tied":
        log_rank0(f"  Tied: {model.lm_head.weight is model.model.embed_tokens.weight}")

    engine, _, _, _ = deepspeed.initialize(
        config=ds_config, model=model, model_parameters=model.parameters())
    engine.compile()

    device = get_accelerator().current_device_name()
    vocab = config.vocab_size

    losses = []
    for step in range(3):
        ids = torch.randint(0, vocab, (1, 32), device=device)
        mask = torch.ones_like(ids)
        out = engine(
            input_ids=ids, attention_mask=mask,
            labels=ids, use_cache=False)
        engine.backward(out.loss)
        engine.step()
        losses.append(out.loss.item())
        log_rank0(f"  step={step} loss={out.loss.item():.4f}")

    fallback = getattr(engine, "_deepcompile_z3_eager_fallback", None)
    if fallback is not None:
        log_rank0(f"  fallback_stats={fallback.stats()}")

    has_nan = any(not torch.isfinite(torch.tensor(l)) for l in losses)
    log_rank0(f"  NaN={has_nan}")
    return not has_nan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument(
        "--deepspeed_config", type=str,
        default="ds_config_z3_deepcompile_no_persist.json")
    parser.add_argument("--model", type=str, default="qwen2_moe")
    args = parser.parse_args()
    ds_config = json.load(open(args.deepspeed_config))

    log_rank0(f"=== Testing {args.model} with DeepCompile ===")
    ok = test_model(args.model, ds_config)
    log_rank0(f"RESULT: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()

"""Day 5-6 Profiling: BF16 vs 4-bit NF4 (and QLoRA) TTFT, Decode Latency, Throughput, and Peak VRAM on RTX 5060 Ti."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from PIL import Image

from src.vlm_utils import build_benchmark_examples, build_multimodal_inputs, load_qwen35


def _profile_one_config(
    label: str,
    quantization: str,
    adapter_dir: Path | None,
    ex_1img: dict[str, Any],
    ex_2img: dict[str, Any],
    n_warmup: int = 2,
    n_runs: int = 8,
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    model, processor = load_qwen35(quantization=quantization)
    if adapter_dir is not None and adapter_dir.exists():
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    torch.cuda.synchronize()
    load_time_s = time.perf_counter() - t_load0
    static_vram_gb = torch.cuda.memory_allocated() / 1e9

    out: dict[str, Any] = {
        "config": label,
        "quantization": quantization,
        "adapter": str(adapter_dir) if adapter_dir else None,
        "gpu_name": torch.cuda.get_device_name(0),
        "load_time_s": round(load_time_s, 2),
        "static_vram_gb": round(static_vram_gb, 3),
        "workloads": {},
    }

    for wname, ex in [("1_image_dashboard", ex_1img), ("2_image_comparison", ex_2img)]:
        imgs = [Image.open(p).convert("RGB") for p in ex["image_paths"]]
        inputs = build_multimodal_inputs(processor, user_text=ex["prompt_multimodal"], images=imgs)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[1])

        # Warmup
        for _ in range(n_warmup):
            with torch.inference_mode():
                _ = model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=processor.tokenizer.pad_token_id)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # Measure TTFT (prefill + first generated token)
        ttft_ms = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                _ = model.generate(
                    **inputs,
                    max_new_tokens=1,
                    min_new_tokens=1,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
            ttft_ms.append((time.perf_counter() - t0) * 1000.0)

        # Measure full CoT generation (max_new_tokens=64)
        total_ms = []
        gen_toks = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            total_ms.append(dt)
            gen_toks.append(int(out_ids.shape[1] - prompt_tokens))

        peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
        mean_ttft = float(np.mean(ttft_ms))
        mean_total = float(np.mean(total_ms))
        mean_gen = float(np.mean(gen_toks))
        decode_ms = max(1.0, mean_total - mean_ttft)
        decode_tok_s = (mean_gen - 1.0) / (decode_ms / 1000.0)

        out["workloads"][wname] = {
            "prompt_tokens": prompt_tokens,
            "generated_tokens": round(mean_gen, 1),
            "ttft_ms_mean": round(mean_ttft, 1),
            "ttft_ms_std": round(float(np.std(ttft_ms)), 1),
            "total_latency_ms_mean": round(mean_total, 1),
            "total_latency_ms_std": round(float(np.std(total_ms)), 1),
            "decode_tok_per_s": round(decode_tok_s, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
        }
        print(
            f"  [{label:16s} | {wname:18s}] tokens={prompt_tokens:3d} -> +{mean_gen:.0f} | "
            f"TTFT={mean_ttft:6.1f} ms | Total={mean_total:7.1f} ms | "
            f"Decode={decode_tok_s:5.1f} tok/s | PeakVRAM={peak_vram_gb:.2f} GB",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_benchmark_examples(Path("data/processed"))
    ex_1img = tasks["T1A_peep_state"][0]
    ex_2img = tasks["T1B_dorsal_increase"][0]

    configs: list[tuple[str, str, Path | None]] = [
        ("BF16_base", "bf16", None),
        ("NF4_4bit_base", "4bit", None),
    ]
    fold0_adapter = Path("models/qlora_adapters/fold_0")
    if fold0_adapter.exists():
        configs.append(("NF4_4bit_QLoRA", "4bit", fold0_adapter))

    profile_results = []
    for label, quant, adapter in configs:
        print(f"\nProfiling {label} ...", flush=True)
        res = _profile_one_config(label, quant, adapter, ex_1img, ex_2img)
        profile_results.append(res)

    out_path = results_dir / "latency_profile.json"
    out_path.write_text(json.dumps(profile_results, indent=2), encoding="utf-8")
    print(f"\nSaved latency/VRAM profile to {out_path}", flush=True)


if __name__ == "__main__":
    main()

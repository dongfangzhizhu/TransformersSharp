# TransformersSharp

English | [中文](README-zh.md)

> **Native .NET 10 implementation of Qwen series large language models**, based on [TorchSharp](https://github.com/dotnet/TorchSharp). Load and run Qwen series models in .NET applications without a Python environment.

## Supported Models

| Model | Type | Status |
|------|------|------|
| Qwen2 | Base LLM (0.5B ~ 72B) | ✅ Supported |
| Qwen2-MoE | Mixture of Experts | ✅ Supported |
| Qwen3 | Base LLM | ✅ Supported |
| Qwen3-MoE | Mixture of Experts | ✅ Supported |
| Qwen3.5 | Base LLM | ✅ Supported |
| Qwen3.5-MoE | Mixture of Experts | ✅ Supported |
| Qwen2-VL | Vision-Language | ✅ Supported |
| Qwen2.5-VL | Vision-Language | ✅ Supported |
| Qwen3-VL | Vision-Language | ✅ Supported |
| Qwen2-Audio | Audio-Language | ✅ Supported |
| Qwen2.5-Omni | Multimodal (Thinker/Talker/Vocoder)| ✅ Supported |
| Classification | Sequence/Token Classification & QA Extraction| ✅ Supported |
| ColQwen2 | Dense Retrieval (ColBERT-style) | ✅ Supported |

## Tech Stack

- **.NET 10**
- **TorchSharp** — .NET bindings for PyTorch (LibTorch)
- **SafeTensorsLoader + Manual Weight Mapping** — Direct loading of `.safetensors` weights
- **TorchSharp.FlashAttention** — Efficient attention acceleration for long sequences (SDPA alternative)
- **System.Text.Json** — Reading `config.json`

## Quick Start

```bash
# Clone this repository (weights are excluded via .gitignore, download from HuggingFace yourself)
git clone <this-repo>

# Build
cd TransformersSharp
dotnet build

# Run CLI chat (requires downloading Qwen2-0.5B-Instruct weights first)
dotnet run --project src/TransformersSharp.Cli -- chat --model-path /path/to/Qwen2-0.5B-Instruct
```

## Project Structure

```
src/
  TransformersSharp/         # Core library
    Core/                    # SafeTensors loading, configuration, utilities
    Tokenizers/              # BPE Tokenizer (Qwen tiktoken compatible)
    Models/                  # Implementations for various Qwen models
      Common/                # Shared layers: RMSNorm, RoPE, GQA, SwiGLU, KVCache
      Qwen2/
      Qwen2MoE/
      Qwen3/
      Qwen3MoE/
      Qwen35/
      Qwen35MoE/
      Qwen2VL/
      Qwen25VL/
      Qwen3VL/
      Qwen2Audio/
      Qwen25Omni/
    Generation/              # GreedySearch, Sampling, BeamSearch
  TransformersSharp.Cli/     # Command line tool
tests/
  TransformersSharp.Tests/   # xUnit unit & integration tests
```

## Why develop this project?

The original intention of this project stems from a very practical issue: **the complexity and instability brought by multiple Python environments during deployment**. In practice, dependency conflicts between different versions, environment isolation, and deployment costs often consume a lot of energy. Therefore, I wanted to try a way to get rid of such problems.

It happened that I came across the Z-Image-Turbo project during this process, so I decided to take this opportunity to practice and explore the feasibility of implementing similar capabilities within the .NET ecosystem. On one hand, it's a "hands-on" attempt, and on the other hand, it's to evaluate the actual performance of non-Python tech stacks in this field.

During the practice, it is clear that **there is still a gap in the .NET ecosystem in related fields**: although the expected functions can eventually be implemented, there are many obstacles to overcome in the process, including toolchain maturity, community support, and the richness of ready-made solutions.

It should be noted that this project is currently somewhat "misnamed" and is still in a very early and limited implementation stage, mainly reflected in:

1. **Limited model support range**: Currently only Qwen2 to Qwen3.5 series models are supported. Other models are not yet covered and will be gradually expanded according to actual needs;
2. **Focus only on inference capability**: The project currently only implements inference-related functions and does not involve training, fine-tuning, or full workflows.

Therefore, this project is more like an **exploratory experiment** to verify the technical path and feasibility, rather than a complete and mature solution.

## References

- [K024/llm-sharp](https://github.com/K024/llm-sharp) — A predecessor reference for implementing Qwen with TorchSharp
- [HuggingFace transformers (Python)](https://github.com/huggingface/transformers) — Original Python implementation
- [dotnet/TorchSharp](https://github.com/dotnet/TorchSharp)

## License

Apache 2.0

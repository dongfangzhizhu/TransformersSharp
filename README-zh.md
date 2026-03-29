# TransformersSharp

[English](README.md) | 中文

> **Qwen 系列大模型的 .NET 10 原生实现**，基于 [TorchSharp](https://github.com/dotnet/TorchSharp)，无需 Python 环境即可在 .NET 应用中加载并运行 Qwen 系列模型。

## 支持的模型

| 模型 | 类型 | 状态 |
|------|------|------|
| Qwen2 | 基础 LLM (0.5B ~ 72B) | ✅ 已支持 |
| Qwen2-MoE | Mixture of Experts | ✅ 已支持 |
| Qwen3 | 基础 LLM | ✅ 已支持 |
| Qwen3-MoE | Mixture of Experts | ✅ 已支持 |
| Qwen3.5 | 基础 LLM | ✅ 已支持 |
| Qwen3.5-MoE | Mixture of Experts | ✅ 已支持 |
| Qwen2-VL | 视觉-语言 | ✅ 已支持 |
| Qwen2.5-VL | 视觉-语言 | ✅ 已支持 |
| Qwen3-VL | 视觉-语言 | ✅ 已支持 |
| Qwen2-Audio | 音频-语言 | ✅ 已支持 |
| Qwen2.5-Omni | 全模态 (Thinker/Talker/Vocoder)| ✅ 已支持 |
| Classification | 序列/Token分类头 & QA抽取| ✅ 已支持 |
| ColQwen2 | 密集检索 (ColBERT-style) | ✅ 已支持 |

## 技术栈

- **.NET 10**
- **TorchSharp** — PyTorch 的 .NET 绑定 (LibTorch)
- **SafeTensorsLoader + 手动权重映射** — 直接加载 `.safetensors` 权重
- **TorchSharp.FlashAttention** — 支持长序列下的高效注意力加速机制 (SDPA替代)
- **System.Text.Json** — 读取 `config.json`

## 快速开始

```bash
# 克隆本仓库（权重文件使用 .gitignore 排除，需自行从 HuggingFace 下载）
git clone <this-repo>

# 构建
cd TransformersSharp
dotnet build

# 运行 CLI 聊天（需要先下载 Qwen2-0.5B-Instruct 权重）
dotnet run --project src/TransformersSharp.Cli -- chat --model-path /path/to/Qwen2-0.5B-Instruct
```

## 项目结构

```
src/
  TransformersSharp/         # 核心库
    Core/                    # SafeTensors 加载、配置、工具
    Tokenizers/              # BPE 分词器 (Qwen tiktoken 兼容)
    Models/                  # 各 Qwen 模型实现
      Common/                # 共享层：RMSNorm, RoPE, GQA, SwiGLU, KVCache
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
  TransformersSharp.Cli/     # 命令行工具
tests/
  TransformersSharp.Tests/   # xUnit 单元测试 & 集成测试
```

## 为什么要开发这个项目？

这个项目的初衷，其实来源于一个很现实的问题：**Python 多版本环境在部署时带来的复杂性和不稳定性**。在实际使用过程中，不同版本之间的依赖冲突、环境隔离以及部署成本，往往会消耗大量精力，因此希望尝试一种方式来摆脱这类问题。

恰好在这个过程中接触到了 Z-Image-Turbo 项目，于是决定以此为契机动手实践，探索在 .NET 生态下实现类似能力的可行性。一方面是“试试手”，另一方面也是希望评估非 Python 技术栈在这一领域的实际表现。

在实践过程中可以明显感受到，**.NET 生态在相关领域仍然存在一定差距**：虽然最终可以实现预期功能，但过程中需要跨越不少障碍，包括工具链成熟度、社区支持以及现成解决方案的丰富程度等。

需要说明的是，目前这个项目其实有些“名不副实”，整体还处于非常早期和有限的实现阶段，主要体现在：

1. **模型支持范围有限**：当前仅实现了 Qwen2 至 Qwen3.5 系列模型的支持，其他模型暂未覆盖，后续将根据实际需求逐步扩展；
2. **仅关注推理能力**：项目目前只实现了推理相关功能，并未涉及训练、微调或完整工作流。

因此，这个项目更像是一个**探索性实验**，用于验证技术路径与可行性，而非一个完整、成熟的解决方案。

## 参考资料

- [K024/llm-sharp](https://github.com/K024/llm-sharp) — TorchSharp 实现 Qwen 的先行参考
- [HuggingFace transformers (Python)](https://github.com/huggingface/transformers) — 原 Python 实现
- [dotnet/TorchSharp](https://github.com/dotnet/TorchSharp)

## 许可证

Apache 2.0

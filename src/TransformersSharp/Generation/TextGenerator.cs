using System;
using System.Collections.Generic;
using TorchSharp;
using TransformersSharp.Core;
using TransformersSharp.Models;
using TransformersSharp.Models.Common;
using static TorchSharp.torch;

namespace TransformersSharp.Generation;

/// <summary>
/// Implementation of text generation strategies including Greedy Search and Top-P/Top-K Nucleus Sampling.
/// </summary>
public static class TextGenerator
{
    /// <summary>
    /// Generates tokens autoregressively from the input prompt.
    /// </summary>
    public static IEnumerable<int> Generate(
        ICausalLM model,
        Tensor inputIds,
        GenerationConfig config,
        params int[] eosTokenIds)
    {
        var kvCache = new KVCache();
        var currentInputIds = inputIds; // [1, seq_len]
        
        using var no_grad = torch.no_grad(); // Disable autograd to prevent OOM
        const int MaxCacheLen = 2048; // sliding window to prevent CUDA OOM
        try
        {
            for (int step = 0; step < config.MaxNewTokens; step++)
            {
                long nextTokenId;
                using (var scope = torch.NewDisposeScope())
                {
                    using var logits = model.forward(currentInputIds, kvCache: kvCache);
                    var nextTokenLogits = logits[0, -1, ..]; // [vocab_size]

                    if (config.DoSample)
                    {
                        // 1. Temperature scaling
                        if (config.Temperature != 1.0 && config.Temperature > 0)
                        {
                            nextTokenLogits = nextTokenLogits / config.Temperature;
                        }

                        // 2. Top-K sampling
                        if (config.TopK > 0)
                        {
                            var topK = Math.Min(config.TopK, (int)nextTokenLogits.shape[0]);
                            var (topKValues, _) = nextTokenLogits.topk(topK);
                            var minTopKLogit = topKValues[^1].item<float>();
                            
                            using var negInf = torch.tensor(float.NegativeInfinity, dtype: nextTokenLogits.dtype, device: nextTokenLogits.device);
                            nextTokenLogits = torch.where(nextTokenLogits < minTopKLogit, negInf, nextTokenLogits);
                        }

                        // 3. Top-P (Nucleus) sampling
                        if (config.TopP < 1.0)
                        {
                            var (sortedLogits, sortedIndices) = nextTokenLogits.sort(descending: true);
                            using var probs = torch.nn.functional.softmax(sortedLogits, dim: -1);
                            var cumulativeProbs = probs.cumsum(dim: -1);

                            var sortedIndicesToRemove = cumulativeProbs > config.TopP;
                            
                            // Shift indices right to keep the first token above the threshold
                            var shifted = torch.zeros_like(sortedIndicesToRemove);
                            shifted[1..] = sortedIndicesToRemove[..^1];
                            sortedIndicesToRemove = shifted;

                            // Scatter back to original order
                            var indicesToRemove = torch.zeros_like(nextTokenLogits, dtype: ScalarType.Bool);
                            indicesToRemove.scatter_(0, sortedIndices, sortedIndicesToRemove);
                            
                            using var negInf = torch.tensor(float.NegativeInfinity, dtype: nextTokenLogits.dtype, device: nextTokenLogits.device);
                            nextTokenLogits = torch.where(indicesToRemove, negInf, nextTokenLogits);
                        }

                        using var finalProbs = torch.nn.functional.softmax(nextTokenLogits, dim: -1);
                        using var multinomialOut = torch.multinomial(finalProbs, 1);
                        nextTokenId = multinomialOut.item<long>();
                    }
                    else
                    {
                        // Greedy Search
                        using var argmaxOut = nextTokenLogits.argmax(dim: -1);
                        nextTokenId = argmaxOut.item<long>();
                    }
                }

                if (Array.IndexOf(eosTokenIds, (int)nextTokenId) >= 0)
                {
                    yield break;
                }

                yield return (int)nextTokenId;

                if (step > 0) currentInputIds.Dispose();
                currentInputIds = torch.tensor(new long[] { nextTokenId }, dtype: ScalarType.Int64, device: inputIds.device).unsqueeze(0);

                // Trim KV cache to prevent unbounded VRAM growth
                if (kvCache.GetSeqLength() > MaxCacheLen)
                {
                    kvCache.Trim(MaxCacheLen);
                }

                // Force garbage collector to run periodically to reclaim TorchSharp managed wrappers.
                // GC.Collect + WaitForPendingFinalizers triggers TorchSharp tensor finalizers,
                // which release the underlying CUDA memory (equivalent to torch.cuda.empty_cache in Python).
                if ((step + 1) % 30 == 0)
                {
                    GC.Collect();
                    GC.WaitForPendingFinalizers();
                }
            }
        }
        finally
        {
            kvCache.Dispose();
        }
    }
}

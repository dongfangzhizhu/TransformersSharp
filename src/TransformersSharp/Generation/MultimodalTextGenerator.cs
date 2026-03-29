using System;
using System.Collections.Generic;
using TransformersSharp.Core;
using TransformersSharp.Models;
using TransformersSharp.Models.Common;
using static TorchSharp.torch;

namespace TransformersSharp.Generation;

public static class MultimodalTextGenerator
{
    public static IEnumerable<int> Generate(
        IMultimodalCausalLM model,
        Tensor inputIds,
        Tensor pixelValues,
        Tensor imageGridThw,
        GenerationConfig config,
        params int[] eosTokenIds)
    {
        var kvCache = new KVCache();
        var currentInputIds = inputIds;
        var isFirstStep = true;

        using var noGrad = no_grad();
        const int MaxCacheLen = 2048;

        try
        {
            for (int step = 0; step < config.MaxNewTokens; step++)
            {
                long nextTokenId;

                using (var scope = NewDisposeScope())
                {
                    using var logits = isFirstStep
                        ? model.forward(currentInputIds, kvCache: kvCache, pixelValues: pixelValues, imageGridThw: imageGridThw)
                        : model.forward(currentInputIds, kvCache: kvCache);

                    var nextTokenLogits = logits[0, -1, ..];

                    if (config.DoSample)
                    {
                        if (config.Temperature != 1.0 && config.Temperature > 0)
                        {
                            nextTokenLogits = nextTokenLogits / config.Temperature;
                        }

                        if (config.TopK > 0)
                        {
                            var topK = Math.Min(config.TopK, (int)nextTokenLogits.shape[0]);
                            var (topKValues, _) = nextTokenLogits.topk(topK);
                            var minTopKLogit = topKValues[^1].item<float>();
                            using var negInf = tensor(float.NegativeInfinity, dtype: nextTokenLogits.dtype, device: nextTokenLogits.device);
                            nextTokenLogits = where(nextTokenLogits < minTopKLogit, negInf, nextTokenLogits);
                        }

                        if (config.TopP < 1.0)
                        {
                            var (sortedLogits, sortedIndices) = nextTokenLogits.sort(descending: true);
                            using var probs = nn.functional.softmax(sortedLogits, dim: -1);
                            var cumulativeProbs = probs.cumsum(dim: -1);

                            var sortedIndicesToRemove = cumulativeProbs > config.TopP;
                            var shifted = zeros_like(sortedIndicesToRemove);
                            shifted[1..] = sortedIndicesToRemove[..^1];
                            sortedIndicesToRemove = shifted;

                            var indicesToRemove = zeros_like(nextTokenLogits, dtype: ScalarType.Bool);
                            indicesToRemove.scatter_(0, sortedIndices, sortedIndicesToRemove);

                            using var negInf = tensor(float.NegativeInfinity, dtype: nextTokenLogits.dtype, device: nextTokenLogits.device);
                            nextTokenLogits = where(indicesToRemove, negInf, nextTokenLogits);
                        }

                        using var finalProbs = nn.functional.softmax(nextTokenLogits, dim: -1);
                        using var multinomialOut = multinomial(finalProbs, 1);
                        nextTokenId = multinomialOut.item<long>();
                    }
                    else
                    {
                        using var argmaxOut = nextTokenLogits.argmax(dim: -1);
                        nextTokenId = argmaxOut.item<long>();
                    }
                }

                if (Array.IndexOf(eosTokenIds, (int)nextTokenId) >= 0)
                {
                    yield break;
                }

                yield return (int)nextTokenId;

                if (step > 0)
                {
                    currentInputIds.Dispose();
                }

                currentInputIds = tensor(new long[] { nextTokenId }, dtype: ScalarType.Int64, device: inputIds.device).unsqueeze(0);
                isFirstStep = false;

                if (kvCache.GetSeqLength() > MaxCacheLen)
                {
                    kvCache.Trim(MaxCacheLen);
                }
            }
        }
        finally
        {
            kvCache.Dispose();
        }
    }
}

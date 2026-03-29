using System;
using TransformersSharp.Models.Common;
using static TorchSharp.torch;

namespace TransformersSharp.Models.Vision;

internal static class QwenVLPositionHelper
{
    public static Tensor BuildPromptPositionIds(
        Tensor inputIds,
        int imageTokenId,
        int spatialMergeSize,
        Tensor? imageGridThw,
        out long ropeDelta)
    {
        using var scope = NewDisposeScope();
        var mmTokenTypeIds = zeros_like(inputIds, dtype: ScalarType.Int64);
        mmTokenTypeIds = where(inputIds == imageTokenId, ones_like(mmTokenTypeIds), mmTokenTypeIds);
        return scope.MoveToOuter(BuildPromptPositionIds(inputIds, mmTokenTypeIds, spatialMergeSize, imageGridThw, out ropeDelta));
    }

    public static Tensor BuildPromptPositionIds(
        Tensor inputIds,
        Tensor mmTokenTypeIds,
        int spatialMergeSize,
        Tensor? imageGridThw,
        out long ropeDelta,
        Tensor? attentionMask = null)
    {
        using var scope = NewDisposeScope();

        long batchSize = inputIds.shape[0];
        long seqLen = inputIds.shape[1];
        var positionIds = zeros(new long[] { 3, batchSize, seqLen }, dtype: ScalarType.Int64, device: inputIds.device);
        int imageIndex = 0;
        long maxPosition = 0;

        for (int batchIdx = 0; batchIdx < batchSize; batchIdx++)
        {
            var tokenTypes = mmTokenTypeIds[batchIdx].data<long>().ToArray();
            var attention = attentionMask is not null ? attentionMask[batchIdx].data<long>().ToArray() : null;
            long currentPos = 0;
            int tokenIdx = 0;

            while (tokenIdx < tokenTypes.Length)
            {
                if (attention is not null && attention[tokenIdx] == 0)
                {
                    tokenIdx++;
                    continue;
                }

                long modalityType = tokenTypes[tokenIdx];
                int segmentStart = tokenIdx;
                while (tokenIdx < tokenTypes.Length)
                {
                    if (attention is not null && attention[tokenIdx] == 0)
                    {
                        break;
                    }

                    if (tokenTypes[tokenIdx] != modalityType)
                    {
                        break;
                    }

                    tokenIdx++;
                }

                int segmentLength = tokenIdx - segmentStart;
                if (segmentLength == 0)
                {
                    continue;
                }

                if (modalityType == 0)
                {
                    for (int offset = 0; offset < segmentLength; offset++)
                    {
                        long pos = currentPos + offset;
                        positionIds[0, batchIdx, segmentStart + offset] = pos;
                        positionIds[1, batchIdx, segmentStart + offset] = pos;
                        positionIds[2, batchIdx, segmentStart + offset] = pos;
                        maxPosition = Math.Max(maxPosition, pos);
                    }

                    currentPos += segmentLength;
                    continue;
                }

                if (modalityType != 1)
                {
                    throw new InvalidOperationException($"Unsupported multimodal token type: {modalityType}.");
                }

                if (imageGridThw is null || imageIndex >= imageGridThw.shape[0])
                {
                    throw new InvalidOperationException("Image token segment does not match image_grid_thw.");
                }

                long gridT = imageGridThw[imageIndex, 0].item<long>();
                long gridH = imageGridThw[imageIndex, 1].item<long>() / spatialMergeSize;
                long gridW = imageGridThw[imageIndex, 2].item<long>() / spatialMergeSize;
                long expectedTokens = gridT * gridH * gridW;
                if (expectedTokens != segmentLength)
                {
                    throw new InvalidOperationException($"Image token count mismatch. tokens={segmentLength}, expected={expectedTokens}.");
                }

                int writeIdx = segmentStart;
                for (int t = 0; t < gridT; t++)
                {
                    for (int h = 0; h < gridH; h++)
                    {
                        for (int w = 0; w < gridW; w++)
                        {
                            positionIds[0, batchIdx, writeIdx] = currentPos;
                            positionIds[1, batchIdx, writeIdx] = currentPos + h;
                            positionIds[2, batchIdx, writeIdx] = currentPos + w;
                            maxPosition = Math.Max(maxPosition, Math.Max(currentPos, Math.Max(currentPos + h, currentPos + w)));
                            writeIdx++;
                        }
                    }
                }

                currentPos += Math.Max(gridH, gridW);
                imageIndex++;
            }
        }

        ropeDelta = maxPosition + 1 - seqLen;
        return scope.MoveToOuter(positionIds);
    }

    public static Tensor BuildDecodePositionIds(Tensor inputIds, KVCache? kvCache, long ropeDelta)
    {
        using var scope = NewDisposeScope();
        long batchSize = inputIds.shape[0];
        long seqLen = inputIds.shape[1];
        long pastLength = kvCache?.GetSeqLength() ?? 0;
        var basePositions = arange(pastLength, pastLength + seqLen, dtype: ScalarType.Int64, device: inputIds.device)
            .view(1, 1, seqLen)
            .expand(3, batchSize, seqLen);
        return scope.MoveToOuter(basePositions + ropeDelta);
    }
}

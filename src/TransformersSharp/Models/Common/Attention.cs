using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace TransformersSharp.Models.Common;

/// <summary>
/// Grouped Query Attention (GQA) with RoPE, KV Caching, and optional Flash Attention.
/// </summary>
public class Attention : nn.Module
{
    private readonly long _hiddenSize;
    private readonly long _numHeads;
    private readonly long _numKvHeads;
    private readonly long _headDim;
    private readonly long _numKeyValueGroups;
    private readonly long _attnOutputSize; // = _numHeads * _headDim (may differ from _hiddenSize when head_dim is set explicitly)

    private readonly Linear _qProj;
    private readonly Linear _kProj;
    private readonly Linear _vProj;
    private readonly Linear _oProj;
    private readonly RMSNorm? _qNorm;
    private readonly RMSNorm? _kNorm;

    /// <summary>
    /// Global switch to enable Flash Attention via TorchSharp.FlashAttention-windows.
    /// Requires CUDA sm80+ hardware (A100/H100). Defaults to false (SDPA fallback).
    /// </summary>
    public static bool UseFlashAttention { get; set; } = false;

    public Attention(long hiddenSize, long numHeads, long numKvHeads, long headDim = -1,
        bool qkvBias = true, bool oProjBias = false, bool useQkNorm = false,
        double rmsNormEps = 1e-6, string name = "Attention") : base(name)
    {
        _hiddenSize = hiddenSize;
        _numHeads = numHeads;
        _numKvHeads = numKvHeads;
        _headDim = headDim > 0 ? headDim : hiddenSize / numHeads;
        _numKeyValueGroups = numHeads / numKvHeads;
        _attnOutputSize = _numHeads * _headDim; // may differ from hiddenSize for models with explicit head_dim

        _qProj = Linear(hiddenSize, numHeads * _headDim, hasBias: qkvBias);
        _kProj = Linear(hiddenSize, numKvHeads * _headDim, hasBias: qkvBias);
        _vProj = Linear(hiddenSize, numKvHeads * _headDim, hasBias: qkvBias);
        _oProj = Linear(numHeads * _headDim, hiddenSize, hasBias: oProjBias);

        if (useQkNorm)
        {
            _qNorm = new RMSNorm(_headDim, rmsNormEps, name: "q_norm");
            _kNorm = new RMSNorm(_headDim, rmsNormEps, name: "k_norm");
            register_module("q_norm", _qNorm);
            register_module("k_norm", _kNorm);
        }

        register_module("q_proj", _qProj);
        register_module("k_proj", _kProj);
        register_module("v_proj", _vProj);
        register_module("o_proj", _oProj);
    }

    public Tensor forward(Tensor hiddenStates, Tensor positionIds, Tensor cos, Tensor sin,
        Tensor? attentionMask = null, KVCache? kvCache = null, int layerIdx = -1)
    {
        using var scope = torch.NewDisposeScope();

        long bsz = hiddenStates.shape[0];
        long qLen = hiddenStates.shape[1];

        var queryStates = _qProj.forward(hiddenStates);
        var keyStates = _kProj.forward(hiddenStates);
        var valueStates = _vProj.forward(hiddenStates);

        // Reshape to [bsz, seq_len, num_heads, head_dim]
        queryStates = queryStates.view(bsz, qLen, _numHeads, _headDim);
        keyStates = keyStates.view(bsz, qLen, _numKvHeads, _headDim);
        valueStates = valueStates.view(bsz, qLen, _numKvHeads, _headDim);

        if (_qNorm != null) queryStates = _qNorm.forward(queryStates);
        if (_kNorm != null) keyStates = _kNorm.forward(keyStates);

        // Transpose to [bsz, num_heads, seq_len, head_dim] for RoPE
        var queryT = queryStates.transpose(1, 2);
        var keyT = keyStates.transpose(1, 2);
        var valueT = valueStates.transpose(1, 2);

        // Apply Rotary Position Embeddings (RoPE)
        (queryT, keyT) = RotaryEmbedding.ApplyRotaryPosEmb(queryT, keyT, cos, sin);

        // Key-Value Cache update for autoregressive decoding
        if (kvCache != null)
        {
            scope.Detach(keyT);
            scope.Detach(valueT);
            (keyT, valueT) = kvCache.Update(keyT, valueT, layerIdx);
            scope.Detach(keyT);
            scope.Detach(valueT);
        }

        Tensor attnOutput;

        if (UseFlashAttention && attentionMask is null)
        {
            // Flash Attention path: expects [bsz, seq_len, heads, head_dim]
            // Convert back from transposed layout
            var qFA = queryT.transpose(1, 2).contiguous();
            var kFA = keyT.transpose(1, 2).contiguous();
            var vFA = valueT.transpose(1, 2).contiguous();

            // GQA: expand K/V heads to match Q head count for FlashAttention
            if (_numKeyValueGroups > 1)
            {
                kFA = kFA.repeat_interleave(_numKeyValueGroups, dim: 2);
                vFA = vFA.repeat_interleave(_numKeyValueGroups, dim: 2);
            }

            bool isCausal = qLen > 1;
            // flash_attn_func returns (output, softmax_lse, S_dmask) — take first element
            var (faOutput, _, _) = TorchSharp.FlashAttention.FlashAttentionInterface.flash_attn_func(
                qFA, kFA, vFA,
                dropout_p: 0.0f,
                softmax_scale: null,
                causal: isCausal
            );

            attnOutput = faOutput.contiguous().view(bsz, qLen, _attnOutputSize);
        }
        else
        {
            // SDPA path (default, works on any GPU/CPU)
            keyT = RepeatKV(keyT, _numKeyValueGroups);
            valueT = RepeatKV(valueT, _numKeyValueGroups);

            bool isCausal = attentionMask is null && qLen > 1;
            attnOutput = torch.nn.functional.scaled_dot_product_attention(
                queryT, keyT, valueT,
                attentionMask,
                0.0,
                isCausal
            );

            attnOutput = attnOutput.transpose(1, 2).contiguous().view(bsz, qLen, _attnOutputSize);
        }

        var output = _oProj.forward(attnOutput);
        return scope.MoveToOuter(output);
    }

    private static Tensor RepeatKV(Tensor hiddenStates, long nRep)
    {
        if (nRep == 1) return hiddenStates;

        long bsz = hiddenStates.shape[0];
        long numKvHeads = hiddenStates.shape[1];
        long seqLen = hiddenStates.shape[2];
        long headDim = hiddenStates.shape[3];

        var expanded = hiddenStates.unsqueeze(2).expand(bsz, numKvHeads, nRep, seqLen, headDim);
        return expanded.reshape(bsz, numKvHeads * nRep, seqLen, headDim);
    }
}

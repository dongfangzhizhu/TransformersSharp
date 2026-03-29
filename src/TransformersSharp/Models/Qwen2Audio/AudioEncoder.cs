using System.Collections.Generic;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Models.Common;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace TransformersSharp.Models.Qwen2Audio;

public class Qwen2AudioAttention : nn.Module
{
    private readonly int _embedDim;
    private readonly int _numHeads;
    private readonly int _headDim;
    private readonly Linear _qProj;
    private readonly Linear _kProj;
    private readonly Linear _vProj;
    private readonly Linear _outProj;
    private readonly double _scaling;

    public Qwen2AudioAttention(Qwen2AudioEncoderConfig config, string name = "self_attn") : base(name)
    {
        _embedDim = config.DModel;
        _numHeads = config.EncoderAttentionHeads;
        _headDim = _embedDim / _numHeads;
        _scaling = System.Math.Pow(_headDim, -0.5);

        _qProj = Linear(_embedDim, _embedDim, hasBias: true);
        _kProj = Linear(_embedDim, _embedDim, hasBias: false);
        _vProj = Linear(_embedDim, _embedDim, hasBias: true);
        _outProj = Linear(_embedDim, _embedDim, hasBias: true);

        register_module("q_proj", _qProj);
        register_module("k_proj", _kProj);
        register_module("v_proj", _vProj);
        register_module("out_proj", _outProj);
    }

    public Tensor forward(Tensor hiddenStates, Tensor? attentionMask = null)
    {
        using var scope = torch.NewDisposeScope();
        
        var bsz = hiddenStates.shape[0];
        var tgtLen = hiddenStates.shape[1];

        // TorchSharp nn.Linear automatically broadcasts over batch and sequence lengths
        var queryStates = _qProj.forward(hiddenStates) * _scaling;
        var keyStates = _kProj.forward(hiddenStates);
        var valueStates = _vProj.forward(hiddenStates);

        queryStates = queryStates.view(bsz, tgtLen, _numHeads, _headDim).transpose(1, 2);
        keyStates = keyStates.view(bsz, tgtLen, _numHeads, _headDim).transpose(1, 2);
        valueStates = valueStates.view(bsz, tgtLen, _numHeads, _headDim).transpose(1, 2);

        var attnOutput = torch.nn.functional.scaled_dot_product_attention(
            queryStates, keyStates, valueStates,
            attentionMask,
            0.0
        );

        attnOutput = attnOutput.transpose(1, 2).contiguous().view(bsz, tgtLen, _embedDim);
        var output = _outProj.forward(attnOutput);

        return scope.MoveToOuter(output);
    }
}

public class Qwen2AudioEncoderLayer : nn.Module
{
    private readonly Qwen2AudioAttention _selfAttn;
    private readonly LayerNorm _selfAttnLayerNorm;
    private readonly Linear _fc1;
    private readonly Linear _fc2;
    private readonly LayerNorm _finalLayerNorm;

    public Qwen2AudioEncoderLayer(Qwen2AudioEncoderConfig config, string name = "layer") : base(name)
    {
        _selfAttn = new Qwen2AudioAttention(config);
        _selfAttnLayerNorm = LayerNorm(new long[] { config.DModel });
        _fc1 = Linear(config.DModel, config.EncoderFfnDim);
        _fc2 = Linear(config.EncoderFfnDim, config.DModel);
        _finalLayerNorm = LayerNorm(new long[] { config.DModel });

        register_module("self_attn", _selfAttn);
        register_module("self_attn_layer_norm", _selfAttnLayerNorm);
        register_module("fc1", _fc1);
        register_module("fc2", _fc2);
        register_module("final_layer_norm", _finalLayerNorm);
    }

    public Tensor forward(Tensor hiddenStates, Tensor? attentionMask = null)
    {
        using var scope = torch.NewDisposeScope();

        var residual = hiddenStates;
        hiddenStates = _selfAttnLayerNorm.forward(hiddenStates);
        hiddenStates = _selfAttn.forward(hiddenStates, attentionMask);
        hiddenStates = residual + hiddenStates;

        residual = hiddenStates;
        hiddenStates = _finalLayerNorm.forward(hiddenStates);
        hiddenStates = torch.nn.functional.gelu(_fc1.forward(hiddenStates));
        hiddenStates = _fc2.forward(hiddenStates);
        hiddenStates = residual + hiddenStates;

        return scope.MoveToOuter(hiddenStates);
    }
}

public class Qwen2AudioEncoder : nn.Module
{
    private readonly Conv1d _conv1;
    private readonly Conv1d _conv2;
    private readonly Embedding _embedPositions;
    private readonly ModuleList<Qwen2AudioEncoderLayer> _layers;
    private readonly LayerNorm _layerNorm;
    private readonly AvgPool1d _avgPooler;

    public Qwen2AudioEncoder(Qwen2AudioEncoderConfig config, string name = "model") : base(name)
    {
        _conv1 = Conv1d(config.NumMelBins, config.DModel, kernel_size: 3, padding: 1);
        _conv2 = Conv1d(config.DModel, config.DModel, kernel_size: 3, stride: 2, padding: 1);
        
        _embedPositions = Embedding(config.MaxSourcePositions, config.DModel);
        // Requires grad is set on parameters, but wait, usually TorchSharp has requires_grad property:
        foreach (var p in _embedPositions.parameters()) p.requires_grad = false;

        _layers = new ModuleList<Qwen2AudioEncoderLayer>();
        for (int i = 0; i < config.EncoderLayers; i++)
        {
            _layers.append(new Qwen2AudioEncoderLayer(config, name: $"layers.{i}"));
        }

        _layerNorm = LayerNorm(new long[] { config.DModel });
        _avgPooler = AvgPool1d(kernel_size: 2L, stride: 2L);

        register_module("conv1", _conv1);
        register_module("conv2", _conv2);
        register_module("embed_positions", _embedPositions);
        register_module("layers", _layers);
        register_module("layer_norm", _layerNorm);
        register_module("avg_pooler", _avgPooler);
    }

    public Tensor forward(Tensor inputFeatures, Tensor? attentionMask = null)
    {
        using var scope = torch.NewDisposeScope();

        // inputFeatures: [batch_size, num_mel_bins, seq_length]
        var hiddenStates = torch.nn.functional.gelu(_conv1.forward(inputFeatures));
        hiddenStates = torch.nn.functional.gelu(_conv2.forward(hiddenStates));

        // After convs: [batch_size, d_model, new_seq_length]
        hiddenStates = hiddenStates.permute(0, 2, 1); // [batch_size, new_seq_length, d_model]
        
        Tensor embedPos = _embedPositions.weight!; // [max_source_positions, d_model]
        // Truncate/pad embedPos if necessary, usually hiddenStates seq size matches max_source_positions due to input size fixing or we slice
        var seqLen = hiddenStates.shape[1];
        var seqLenInt = (int)seqLen;
        if (seqLenInt > embedPos.shape[0])
        {
            System.Console.WriteLine("Warning: Audio sequence length is larger than max_source_positions.");
            embedPos = embedPos[..(int)embedPos.shape[0], ..];
        }
        else
        {
            embedPos = embedPos[..seqLenInt, ..];
        }

        hiddenStates = hiddenStates + embedPos.unsqueeze(0);

        foreach (var layer in _layers)
        {
            hiddenStates = layer.forward(hiddenStates, attentionMask); // [batch_size, new_seq_length, d_model]
        }

        hiddenStates = hiddenStates.permute(0, 2, 1); // [batch_size, d_model, new_seq_length]
        hiddenStates = _avgPooler.forward(hiddenStates);
        hiddenStates = hiddenStates.permute(0, 2, 1); // [batch_size, pooled_seq_length, d_model]

        hiddenStates = _layerNorm.forward(hiddenStates);

        return scope.MoveToOuter(hiddenStates);
    }
}

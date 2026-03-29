using System;
using TorchSharp;
using TorchSharp.Modules;
using TransformersSharp.Core;
using TransformersSharp.Models.Common;
using TransformersSharp.Models.Qwen2;
using TransformersSharp.Models.Qwen2Audio;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace TransformersSharp.Models.Qwen25Omni;

/// <summary>
/// Adapter that converts a Qwen25OmniAudioEncoderConfig into the Qwen2AudioEncoderConfig
/// format used by the existing Qwen2AudioEncoder implementation.
/// </summary>
internal static class Qwen25OmniAudioConfigAdapter
{
    public static Qwen2AudioEncoderConfig ToQwen2AudioEncoderConfig(Qwen25OmniAudioEncoderConfig src)
    {
        return new Qwen2AudioEncoderConfig
        {
            NumMelBins = src.NumMelBins,
            DModel = src.DModel,
            EncoderLayers = src.EncoderLayers,
            EncoderAttentionHeads = src.EncoderAttentionHeads,
            EncoderFfnDim = src.EncoderFfnDim,
            ActivationFunction = src.ActivationFunction,
            MaxSourcePositions = src.MaxSourcePositions,
        };
    }

    public static Qwen2Config ToQwen2TextConfig(Qwen25OmniTextConfig src)
    {
        return new Qwen2Config
        {
            VocabSize = src.VocabSize,
            HiddenSize = (long)src.HiddenSize,
            IntermediateSize = (long)src.IntermediateSize,
            NumHiddenLayers = src.NumHiddenLayers,
            NumAttentionHeads = src.NumAttentionHeads,
            NumKeyValueHeads = src.NumKeyValueHeads ?? src.NumAttentionHeads,
            RmsNormEps = src.RmsNormEps,
            MaxPositionEmbeddings = src.MaxPositionEmbeddings,
            UseSlidingWindow = src.UseSlidingWindow,
            SlidingWindow = src.SlidingWindow,
            MaxWindowLayers = src.MaxWindowLayers,
        };
    }
}

/// <summary>
/// Multimodal projector from audio encoder output dimension to text hidden size.
/// </summary>
public class Qwen25OmniAudioProjector : nn.Module
{
    private readonly Linear _linear;

    public Qwen25OmniAudioProjector(int audioDim, int textHiddenSize, string name = "audio_projection") : base(name)
    {
        _linear = Linear(audioDim, textHiddenSize, hasBias: true);
        register_module("linear", _linear);
    }

    public Tensor forward(Tensor audioFeatures)
    {
        using var scope = torch.NewDisposeScope();
        return scope.MoveToOuter(_linear.forward(audioFeatures));
    }
}

/// <summary>
/// The unified Qwen2.5-Omni Thinker model for multimodal conditional generation.
/// Integrates:
/// - Audio Encoder (Qwen2Audio-style Whisper encoder)
/// - Audio-to-LLM projectior
/// - Text Decoder (Qwen2-style causal LLM)
///
/// Vision support is mapped from Qwen2.5-VL but is left as future work pending
/// the full TransformersSharp Qwen2.5-VL vision encoder integration.
/// </summary>
public class Qwen25OmniThinkerForConditionalGeneration : nn.Module, ICausalLM
{
    private readonly Qwen25OmniThinkerConfig _config;
    private readonly Qwen2AudioEncoder _audioTower;
    private readonly Qwen25OmniAudioProjector _audioProjector;
    private readonly Qwen2Model _languageModel;
    private readonly Linear _lmHead;

    public Qwen25OmniThinkerForConditionalGeneration(
        Qwen25OmniThinkerConfig config,
        string name = "thinker") : base(name)
    {
        _config = config;

        // Build audio encoder using existing Qwen2Audio infrastructure
        var audioEncoderConfig = Qwen25OmniAudioConfigAdapter.ToQwen2AudioEncoderConfig(config.AudioConfig);
        _audioTower = new Qwen2AudioEncoder(audioEncoderConfig, name: "audio_tower");

        // Linear projection: audio_d_model -> text_hidden_size
        _audioProjector = new Qwen25OmniAudioProjector(
            audioDim: config.AudioConfig.DModel,
            textHiddenSize: config.TextConfig.HiddenSize,
            name: "audio_projection");

        // Build text decoder using existing Qwen2 infrastructure
        var textConfig = Qwen25OmniAudioConfigAdapter.ToQwen2TextConfig(config.TextConfig);
        _languageModel = new Qwen2Model(textConfig, name: "language_model.model");

        // LM head
        _lmHead = Linear(config.TextConfig.HiddenSize, config.TextConfig.VocabSize, hasBias: false);

        register_module("audio_tower", _audioTower);
        register_module("audio_projection", _audioProjector);
        register_module("language_model", _languageModel);
        register_module("lm_head", _lmHead);
    }

    /// <summary>
    /// Text-only forward pass implementing ICausalLM interface.
    /// </summary>
    public Tensor forward(Tensor inputIds, Tensor? positionIds = null, KVCache? kvCache = null)
    {
        using var scope = torch.NewDisposeScope();
        var hiddenStates = _languageModel.forward(inputIds, positionIds, kvCache);
        var logits = _lmHead.forward(hiddenStates);
        return scope.MoveToOuter(logits);
    }

    /// <summary>
    /// Multimodal forward: merges audio features into text embeddings before decoding.
    /// </summary>
    public Tensor forward(
        Tensor inputIds,
        Tensor inputFeatures,
        Tensor? positionIds = null,
        KVCache? kvCache = null)
    {
        using var scope = torch.NewDisposeScope();

        // 1. Get text token embeddings
        var inputsEmbeds = _languageModel.GetInputEmbeddings().forward(inputIds);

        // 2. Extract audio features from mel-spectrogram
        //    audioOutputs: [batch, audio_seq_len, d_model]
        var audioOutputs = _audioTower.forward(inputFeatures);

        // 3. Project audio to text hidden dimension
        var audioFeaturesProjected = _audioProjector.forward(audioOutputs);

        // 4. Replace audio placeholder tokens with projected audio embeddings
        var audioTokenMask = inputIds == _config.AudioTokenIndex;
        var audioTokenCount = audioTokenMask.sum().item<long>();
        var expectedCount = audioFeaturesProjected.shape[0] * audioFeaturesProjected.shape[1];

        if (audioTokenCount > 0 && audioTokenCount == expectedCount)
        {
            inputsEmbeds[audioTokenMask] = audioFeaturesProjected
                .view(-1, audioFeaturesProjected.shape[^1])
                .to_type(inputsEmbeds.dtype);
        }
        else if (audioTokenCount > 0)
        {
            Console.WriteLine(
                $"Warning: Audio token count in input ({audioTokenCount}) " +
                $"doesn't match expected ({expectedCount}). Skipping audio injection.");
        }

        // 5. Forward through decoder with merged embeddings
        var hiddenStates = _languageModel.forward(
            inputIds: null,
            positionIds: positionIds,
            kvCache: kvCache,
            inputsEmbeds: inputsEmbeds);

        var logits = _lmHead.forward(hiddenStates);
        return scope.MoveToOuter(logits);
    }

    public Embedding GetInputEmbeddings() => _languageModel.GetInputEmbeddings();
}

/// <summary>
/// Top-level Qwen2.5-Omni model container wrapping the Thinker sub-model.
/// Supports loading from a pretrained directory.
/// </summary>
public class Qwen25OmniForConditionalGeneration : nn.Module, ICausalLM
{
    private readonly Qwen25OmniConfig _config;
    public readonly Qwen25OmniThinkerForConditionalGeneration Thinker;

    public Qwen25OmniForConditionalGeneration(Qwen25OmniConfig config, string name = "model") : base(name)
    {
        _config = config;
        Thinker = new Qwen25OmniThinkerForConditionalGeneration(config.ThinkerConfig, name: "thinker");
        register_module("thinker", Thinker);
    }

    /// <summary>
    /// Text-only forward (implements ICausalLM).
    /// </summary>
    public Tensor forward(Tensor inputIds, Tensor? positionIds = null, KVCache? kvCache = null)
        => Thinker.forward(inputIds, positionIds, kvCache);

    /// <summary>
    /// Multimodal forward with audio features.
    /// </summary>
    public Tensor forward(
        Tensor inputIds,
        Tensor inputFeatures,
        Tensor? positionIds = null,
        KVCache? kvCache = null)
        => Thinker.forward(inputIds, inputFeatures, positionIds, kvCache);

    /// <summary>
    /// Loads model from a pretrained directory containing config.json and safetensors weights.
    /// </summary>
    public static Qwen25OmniForConditionalGeneration FromPretrained(string modelDirectory)
    {
        var config = ModelConfig.FromDirectory<Qwen25OmniConfig>(modelDirectory);
        var model = new Qwen25OmniForConditionalGeneration(config);

        var stateDict = Core.SafeTensorsLoader.LoadFromDirectory(modelDirectory);
        model.load_state_dict(stateDict, strict: false);

        foreach (var tensor in stateDict.Values)
            tensor.Dispose();

        return model;
    }
}

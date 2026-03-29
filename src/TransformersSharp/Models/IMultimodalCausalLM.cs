using TransformersSharp.Models.Common;
using static TorchSharp.torch;

namespace TransformersSharp.Models;

public interface IMultimodalCausalLM : ICausalLM
{
    Tensor forward(
        Tensor inputIds,
        Tensor? positionIds = null,
        KVCache? kvCache = null,
        Tensor? pixelValues = null,
        Tensor? imageGridThw = null);
}

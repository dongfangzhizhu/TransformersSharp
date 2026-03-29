using System;
using System.Collections.Generic;
using TorchSharp;
using static TorchSharp.torch;

namespace TransformersSharp.Core;

/// <summary>
/// Utility helpers for working with TorchSharp tensors.
/// </summary>
public static class TorchHelper
{
    /// <summary>
    /// Maps HuggingFace torch_dtype strings to TorchSharp ScalarType.
    /// </summary>
    public static ScalarType ParseDtype(string? torchDtype) => torchDtype switch
    {
        "float16" or "fp16" => ScalarType.Float16,
        "bfloat16" or "bf16" => ScalarType.BFloat16,
        "float32" or "fp32" or "float" => ScalarType.Float32,
        "float64" or "fp64" or "double" => ScalarType.Float64,
        "int8" => ScalarType.Int8,
        "int16" => ScalarType.Int16,
        "int32" or "int" => ScalarType.Int32,
        "int64" or "long" => ScalarType.Int64,
        _ => ScalarType.Float32, // default
    };

    /// <summary>
    /// Parses a device string like "cpu", "cuda", "cuda:0", "cuda:1".
    /// </summary>
    public static Device ParseDevice(string? deviceStr)
    {
        if (string.IsNullOrEmpty(deviceStr) || deviceStr == "cpu")
            return new Device(DeviceType.CPU);

        if (deviceStr.StartsWith("cuda", StringComparison.OrdinalIgnoreCase))
        {
            if (deviceStr.Contains(':'))
            {
                var parts = deviceStr.Split(':');
                if (int.TryParse(parts[1], out var index))
                    return new Device(DeviceType.CUDA, index);
            }
            return new Device(DeviceType.CUDA);
        }

        throw new ArgumentException($"Unsupported device: '{deviceStr}'. Use 'cpu' or 'cuda[:<index>]'.");
    }

    /// <summary>
    /// Loads a named parameter tensor from a weight dictionary into a module parameter.
    /// Handles dtype casting and device placement.
    /// </summary>
    public static void LoadParameter(
        nn.Module module,
        string paramName,
        Dictionary<string, Tensor> weights,
        ScalarType targetDtype,
        Device targetDevice)
    {
        if (!weights.TryGetValue(paramName, out var srcTensor))
        {
            Console.Error.WriteLine($"[WARN] Weight '{paramName}' not found in checkpoint.");
            return;
        }

        var param = module.get_parameter(paramName.Split('.')[^1]);
        if (param is null) return;

        using var castTensor = srcTensor.to(targetDtype, targetDevice);
        param.copy_(castTensor);
    }

    /// <summary>
    /// Returns a human-readable string describing a tensor's shape and dtype.
    /// </summary>
    public static string DescribeTensor(Tensor t)
        => $"[{string.Join(", ", t.shape)}] {t.dtype} on {t.device}";

    /// <summary>
    /// Computes the product of all elements in an array (total element count).
    /// </summary>
    public static long ElementCount(long[] shape)
    {
        if (shape.Length == 0) return 1;
        var count = 1L;
        foreach (var d in shape) count *= d;
        return count;
    }

    /// <summary>
    /// Returns true if CUDA is available on this machine.
    /// </summary>
    public static bool IsCudaAvailable() => torch.cuda.is_available();

    /// <summary>
    /// Returns the best available device (CUDA if available, else CPU).
    /// </summary>
    public static Device GetDefaultDevice()
        => IsCudaAvailable() ? new Device(DeviceType.CUDA) : new Device(DeviceType.CPU);

    /// <summary>
    /// Prints a brief diagnostic of the TorchSharp environment.
    /// </summary>
    public static void PrintEnvironmentInfo()
    {
        Console.WriteLine($"TorchSharp version: {typeof(torch).Assembly.GetName().Version}");
        Console.WriteLine($"CUDA available: {IsCudaAvailable()}");
        if (IsCudaAvailable())
        {
            Console.WriteLine($"CUDA device count: {torch.cuda.device_count()}");
        }
    }
}

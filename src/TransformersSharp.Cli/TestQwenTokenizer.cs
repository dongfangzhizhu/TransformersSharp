using System;
using TransformersSharp.Tokenizers;
namespace TransformersSharp.Cli;
internal static class TestQwenTokenizer {
    internal static void PrintDebugSample(string modelPath) {
        var tok = Qwen2Tokenizer.FromDirectory(modelPath);
        var idsTrue = tok.Encode("用python语言怎么抓取百度的信息", true);
        Console.WriteLine($"Length True: {idsTrue.Length}");
        var idsFalse = tok.Encode("用python语言怎么抓取百度的信息", false);
        Console.WriteLine($"Length False: {idsFalse.Length}");
    }
}

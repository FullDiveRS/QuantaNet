namespace QuantaNet.Tests;

/// <summary>Console entry point that runs the shared QuantaNet self-test suite.</summary>
public static class Program
{
    public static int Main(string[] args) => QuantaNet.SelfTests.RunAll();
}

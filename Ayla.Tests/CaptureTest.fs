namespace Ayla.Tests

open Ayla
open FlashCap
open NUnit.Framework
open FSharp.Control
open ILGPU
open ILGPU.Runtime

[<TestFixture>]
type CaptureTest() =
    
    [<Test>]
    member x.TestSlidingWindowMode() =
        let width, height = 64, 64
        let windowSize = 5
        use gpu = Ayla.GPU.GPU.gpu
        use slidingWindow = new Ayla.GPU.SlidingWindowMode(gpu, width, height, windowSize)
        
        let frames = [
            for i in 1 .. 10 do
                let data = Array.init (width * height) (fun _ -> byte (if i <= 5 then 10 else 20))
                yield data
        ]
        
        for i, frameData in List.indexed frames do
            use frameBuffer = gpu.Allocate1D<byte>(int64 (width * height))
            frameBuffer.CopyFromCPU(frameData)
            let frameView = ArrayView2D<byte, Stride2D.DenseX>(frameBuffer.View, LongIndex2D(int64 width, int64 height), Stride2D.DenseX())
            let result = slidingWindow.ProcessFrame(frameView)
            
            // Just verify result view is not null and has correct size
            Assert.AreEqual(int64 width, result.Extent.X)
            Assert.AreEqual(int64 height, result.Extent.Y)
        ()

    [<Test>]
    member x.TestMockStream() =
        let width, height = 64, 64
        let mockStream = 
            AsyncSeq.replicateInfinite (Array.init (width * height) (fun _ -> 128uy))
            |> AsyncSeq.take 10
        
        let frames = 
            mockStream 
            |> AsyncSeq.toBlockingSeq 
            |> Seq.toList
        Assert.AreEqual(10, frames.Length)
        Assert.AreEqual(width * height, frames.[0].Length)
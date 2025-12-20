module Ayla.GPU

open ILGPU
open ILGPU.Runtime
open ILGPU.Runtime.Cuda
open ILGPU.Algorithms

type SlidingWindowMode(gpu: Accelerator, width: int, height: int, windowSize: int) =
    let totalPixels = int64 width * int64 height
    // Optimized layout: [ringIndex][totalPixels] to ensure coalesced access
    let ringBuffer1D = gpu.Allocate1D<byte>(int64 windowSize * totalPixels)
    let resultFrame1D = gpu.Allocate1D<byte>(totalPixels)

    let mutable currentFrameIndex = 0
    let mutable windowFilled = false
    
    let ringView = ringBuffer1D.View
    let resultView = resultFrame1D.View
    
    // Kernel to update ring buffer
    static let updateRingBufferKernel (index: Index1D) 
                                     (newFrame: ArrayView1D<byte, Stride1D.Dense>)
                                     (ringBuffer: ArrayView1D<byte, Stride1D.Dense>)
                                     (totalPixels: int64)
                                     (windowSize: int)
                                     (frameIndex: int) =
        let pixelIdx = index.X |> int64
        if pixelIdx < totalPixels then
            let newValue = newFrame.[pixelIdx]
            let ringIndex = int64 (frameIndex % windowSize)
            ringBuffer.[ringIndex * totalPixels + pixelIdx] <- newValue

    // Kernel to find the mode for each pixel by comparing values in the sliding window directly
    // This avoids the massive histogram buffer and is very efficient for small window sizes.
    static let computeModeKernel (index: Index1D)
                                (ringBuffer: ArrayView1D<byte, Stride1D.Dense>)
                                (result: ArrayView1D<byte, Stride1D.Dense>)
                                (totalPixels: int64)
                                (windowSize: int)
                                (currentWindowSize: int) =
        let pixelIdx = index.X |> int64
        if pixelIdx < totalPixels then
            let mutable maxCount = 0
            let mutable modeValue = 0uy
            
            // For each value in the current window, count its occurrences
            for i in 0 .. currentWindowSize - 1 do
                let valI = ringBuffer.[int64 i * totalPixels + pixelIdx]
                let mutable count = 0
                for j in 0 .. currentWindowSize - 1 do
                    if ringBuffer.[int64 j * totalPixels + pixelIdx] = valI then
                        count <- count + 1
                
                // If this value appears more often than the current mode, update it.
                // In case of a tie, the first one encountered (oldest in time) wins.
                if count > maxCount then
                    maxCount <- count
                    modeValue <- valI
            
            result.[pixelIdx] <- modeValue

    let updateRingBuffer = gpu.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int, int>(System.Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int, int>(updateRingBufferKernel))
    let computeMode = gpu.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int, int>(System.Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int, int>(computeModeKernel))

    do 
        // Zero out buffers
        ringBuffer1D.MemSetToZero()
        resultFrame1D.MemSetToZero()

    member _.ProcessFrame(newFrameView: ArrayView2D<byte, Stride2D.DenseX>) =
        let baseView = newFrameView.BaseView
        updateRingBuffer.Invoke(int totalPixels, baseView, ringView, totalPixels, windowSize, currentFrameIndex)
        
        let currentWindowSize = if currentFrameIndex + 1 < windowSize then currentFrameIndex + 1 else windowSize
        computeMode.Invoke(int totalPixels, ringView, resultView, totalPixels, windowSize, currentWindowSize)
        
        gpu.Synchronize()
        currentFrameIndex <- currentFrameIndex + 1
        if currentFrameIndex >= windowSize then windowFilled <- true
        ArrayView2D<byte, Stride2D.DenseX>(resultView, LongIndex2D(int64 width, int64 height), Stride2D.DenseX())

    member _.IsWindowFilled = windowFilled
    member _.CurrentFrameIndex = currentFrameIndex

    member _.ResultView = ArrayView2D<byte, Stride2D.DenseX>(resultView, LongIndex2D(int64 width, int64 height), Stride2D.DenseX())

    interface System.IDisposable with
        member _.Dispose() =
            ringBuffer1D.Dispose()
            resultFrame1D.Dispose()

module GPU =
    let context = Context.Create(fun builder -> builder.Cuda().Optimize(OptimizationLevel.O2) |> ignore)
    let gpu = 
        let device = context.GetCudaDevice(0)
        device.CreateAccelerator(context)
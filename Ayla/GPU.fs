module Ayla.GPU

open ILGPU
open ILGPU.Runtime
open ILGPU.Runtime.Cuda
open ILGPU.Runtime.CPU
open ILGPU.Algorithms

type SlidingWindowMode(gpu: Accelerator, width: int, height: int, maxWindowSize: int) =
    let totalPixels = int64 width * int64 height
    // Ring buffer stores sampled frames: [maxWindowSize][totalPixels]
    let ringBuffer1D = gpu.Allocate1D<byte>(int64 maxWindowSize * totalPixels)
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
            let ringIdx = int64 (frameIndex % windowSize)
            let offset = ringIdx * totalPixels + pixelIdx
            ringBuffer.[offset] <- newFrame.[pixelIdx]

    // Kernel to find the mode for each pixel by scanning a subset of the ring buffer
    static let computeModeKernel (index: Index1D)
                                (ringBuffer: ArrayView1D<byte, Stride1D.Dense>)
                                (result: ArrayView1D<byte, Stride1D.Dense>)
                                (totalPixels: int64)
                                (maxWindowSize: int)
                                (currentFrameIndex: int)
                                (requestedSize: int) =
        let pixelIdx = index.X |> int64
        if pixelIdx < totalPixels then
            let count = if currentFrameIndex < requestedSize then currentFrameIndex else requestedSize
            if count = 0 then
                result.[pixelIdx] <- 0uy
            else
                let mutable maxCount = 0
                let mutable modeValue = 0uy
                
                // We want the most recent 'count' frames.
                // Frames are stored at (currentFrameIndex - 1 - i) % maxWindowSize
                for i in 0 .. count - 1 do
                    let frameIdx = (currentFrameIndex - 1 - i + maxWindowSize) % maxWindowSize
                    let valI = ringBuffer.[int64 frameIdx * totalPixels + pixelIdx]
                    
                    let mutable currentCount = 1
                    for j in i + 1 .. count - 1 do
                        let otherFrameIdx = (currentFrameIndex - 1 - j + maxWindowSize) % maxWindowSize
                        if ringBuffer.[int64 otherFrameIdx * totalPixels + pixelIdx] = valI then
                            currentCount <- currentCount + 1
                    
                    if currentCount > maxCount then
                        maxCount <- currentCount
                        modeValue <- valI
                    elif currentCount = maxCount && valI < modeValue then
                        modeValue <- valI
                
                result.[pixelIdx] <- modeValue

    let updateRingBuffer = gpu.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int, int>(System.Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int, int>(updateRingBufferKernel))
    let computeMode = gpu.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int, int, int>(System.Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int, int, int>(computeModeKernel))

    do 
        ringBuffer1D.MemSetToZero()
        resultFrame1D.MemSetToZero()

    member _.ProcessFrame(newFrameView: ArrayView1D<byte, Stride1D.Dense>) =
        updateRingBuffer.Invoke(int totalPixels, newFrameView, ringView, totalPixels, maxWindowSize, currentFrameIndex)
        currentFrameIndex <- currentFrameIndex + 1
        // We don't strictly need windowFilled anymore as we use currentFrameIndex
        if currentFrameIndex >= maxWindowSize * 1000 then // Prevent overflow, though unlikely
             currentFrameIndex <- (currentFrameIndex % maxWindowSize) + maxWindowSize

    member _.ComputeMode(size: int, targetResult: ArrayView1D<byte, Stride1D.Dense>) =
        computeMode.Invoke(int totalPixels, ringView, targetResult, totalPixels, maxWindowSize, currentFrameIndex, size)
        gpu.Synchronize()

    member _.IsWindowFilled(size: int) =
        currentFrameIndex >= size

    member _.CurrentFrameIndex = currentFrameIndex

    member _.ResultView = ArrayView2D<byte, Stride2D.DenseX>(resultView, LongIndex2D(int64 width, int64 height), Stride2D.DenseX())

    member _.CopyResultTo(target: ArrayView1D<byte, Stride1D.Dense>) =
        resultView.CopyTo(target)

    interface System.IDisposable with
        member _.Dispose() =
            ringBuffer1D.Dispose()
            resultFrame1D.Dispose()

type AccumulatorMode(gpu: Accelerator, width: int, height: int) =
    let totalPixels = int64 width * int64 height
    let maxFrames = 16
    let buffer1D = gpu.Allocate1D<byte>(int64 maxFrames * totalPixels)
    let resultFrame1D = gpu.Allocate1D<byte>(totalPixels)

    let mutable framesCount = 0
    
    let bufferView = buffer1D.View
    let resultView = resultFrame1D.View
    
    static let addFrameKernel (index: Index1D)
                              (newFrame: ArrayView1D<byte, Stride1D.Dense>)
                              (buffer: ArrayView1D<byte, Stride1D.Dense>)
                              (totalPixels: int64)
                              (frameCount: int) =
        let pixelIdx = index.X |> int64
        if pixelIdx < totalPixels then
            let offset = int64 frameCount * totalPixels + pixelIdx
            buffer.[offset] <- newFrame.[pixelIdx]

    static let computeModeKernel (index: Index1D)
                                (buffer: ArrayView1D<byte, Stride1D.Dense>)
                                (result: ArrayView1D<byte, Stride1D.Dense>)
                                (totalPixels: int64)
                                (count: int) =
        let pixelIdx = index.X |> int64
        if pixelIdx < totalPixels then
            if count = 0 then
                result.[pixelIdx] <- 0uy
            else
                let mutable maxCount = 0
                let mutable modeValue = 0uy
                
                for i in 0 .. count - 1 do
                    let valI = buffer.[int64 i * totalPixels + pixelIdx]
                    
                    let mutable currentCount = 1
                    for j in i + 1 .. count - 1 do
                        if buffer.[int64 j * totalPixels + pixelIdx] = valI then
                            currentCount <- currentCount + 1
                    
                    if currentCount > maxCount then
                        maxCount <- currentCount
                        modeValue <- valI
                    elif currentCount = maxCount && valI < modeValue then
                        modeValue <- valI
                
                result.[pixelIdx] <- modeValue

    let addFrame = gpu.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int>(System.Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int>(addFrameKernel))
    let computeMode = gpu.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int>(System.Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64, int>(computeModeKernel))

    do 
        buffer1D.MemSetToZero()
        resultFrame1D.MemSetToZero()

    member _.AddFrame(newFrameView: ArrayView1D<byte, Stride1D.Dense>) =
        if framesCount < maxFrames then
            addFrame.Invoke(int totalPixels, newFrameView, bufferView, totalPixels, framesCount)
            framesCount <- framesCount + 1

    member _.ComputeMode() =
        computeMode.Invoke(int totalPixels, bufferView, resultView, totalPixels, framesCount)
        gpu.Synchronize()
        ArrayView2D<byte, Stride2D.DenseX>(resultView, LongIndex2D(int64 width, int64 height), Stride2D.DenseX())

    member _.Reset() =
        framesCount <- 0

    member _.FramesCount = framesCount
    member _.MaxFrames = maxFrames
    member _.ResultView = ArrayView2D<byte, Stride2D.DenseX>(resultView, LongIndex2D(int64 width, int64 height), Stride2D.DenseX())

    member _.CopyResultTo(target: ArrayView1D<byte, Stride1D.Dense>) =
        resultView.CopyTo(target)

    interface System.IDisposable with
        member _.Dispose() =
            buffer1D.Dispose()
            resultFrame1D.Dispose()

module GPU =
    let context = 
        Context.Create(fun builder -> 
            builder
                .Cuda()
                .CPU()
                .Optimize(OptimizationLevel.O2) 
            |> ignore)

    let gpu = 
        if context.Devices.Length > 0 && context.Devices |> Seq.exists (fun d -> d.AcceleratorType = AcceleratorType.Cuda) then
            context.GetCudaDevice(0).CreateAccelerator(context)
        else
            context.GetCPUDevice(0).CreateAccelerator(context)
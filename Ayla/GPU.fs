module Ayla.GPU

open ILGPU
open ILGPU.Runtime
open ILGPU.Runtime.Cuda
open ILGPU.Algorithms

type SlidingWindowMode(gpu: Accelerator, width: int, height: int, windowSize: int) =
    let totalPixels = int64 width * int64 height
    // Ring buffer stores sampled frames: [windowSize][totalPixels]
    let ringBuffer1D = gpu.Allocate1D<byte>(int64 windowSize * totalPixels)
    // Histogram: [totalPixels][256] - stores counts of each intensity for each pixel
    // Using uint16 counters allows windowSize up to 65535
    let histogram1D = gpu.Allocate1D<uint16>(totalPixels * 256L)
    let resultFrame1D = gpu.Allocate1D<byte>(totalPixels)

    let mutable currentFrameIndex = 0
    let mutable windowFilled = false
    
    let ringView = ringBuffer1D.View
    let histogramView = histogram1D.View
    let resultView = resultFrame1D.View
    
    // Kernel to update histogram and ring buffer
    static let updateHistogramKernel (index: Index1D) 
                                     (newFrame: ArrayView1D<byte, Stride1D.Dense>)
                                     (ringBuffer: ArrayView1D<byte, Stride1D.Dense>)
                                     (histogram: ArrayView1D<uint16, Stride1D.Dense>)
                                     (totalPixels: int64)
                                     (windowSize: int)
                                     (frameIndex: int) =
        let pixelIdx = index.X |> int64
        if pixelIdx < totalPixels then
            let ringIdx = int64 (frameIndex % windowSize)
            let offset = ringIdx * totalPixels + pixelIdx
            
            // Subtract old value from histogram
            let oldVal = ringBuffer.[offset]
            let oldHistOffset = pixelIdx * 256L + int64 oldVal
            if histogram.[oldHistOffset] > 0us then
                histogram.[oldHistOffset] <- histogram.[oldHistOffset] - 1us
            
            // Add new value to ring buffer and histogram
            let newVal = newFrame.[pixelIdx]
            ringBuffer.[offset] <- newVal
            let newHistOffset = pixelIdx * 256L + int64 newVal
            histogram.[newHistOffset] <- histogram.[newHistOffset] + 1us

    // Kernel to find the mode for each pixel using the histogram
    static let computeModeKernel (index: Index1D)
                                (histogram: ArrayView1D<uint16, Stride1D.Dense>)
                                (result: ArrayView1D<byte, Stride1D.Dense>)
                                (totalPixels: int64) =
        let pixelIdx = index.X |> int64
        if pixelIdx < totalPixels then
            let mutable maxCount = 0us
            let mutable modeValue = 0uy
            let histBase = pixelIdx * 256L
            
            for i in 0 .. 255 do
                let count = histogram.[histBase + int64 i]
                if count > maxCount then
                    maxCount <- count
                    modeValue <- byte i
            
            result.[pixelIdx] <- modeValue

    let updateHistogram = gpu.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<uint16, Stride1D.Dense>, int64, int, int>(System.Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<uint16, Stride1D.Dense>, int64, int, int>(updateHistogramKernel))
    let computeMode = gpu.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<uint16, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64>(System.Action<Index1D, ArrayView1D<uint16, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int64>(computeModeKernel))

    do 
        // Zero out buffers
        ringBuffer1D.MemSetToZero()
        histogram1D.MemSetToZero()
        resultFrame1D.MemSetToZero()

    member _.ProcessFrame(newFrameView: ArrayView2D<byte, Stride2D.DenseX>) =
        let baseView = newFrameView.BaseView
        updateHistogram.Invoke(int totalPixels, baseView, ringView, histogramView, totalPixels, windowSize, currentFrameIndex)
        computeMode.Invoke(int totalPixels, histogramView, resultView, totalPixels)
        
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
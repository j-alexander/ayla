module Ayla.GPU

open ILGPU
open ILGPU.Runtime
open ILGPU.Runtime.Cuda
open ILGPU.Algorithms

type SlidingWindowMode(gpu: Accelerator, width: int, height: int, windowSize: int) =
    // Allocate as 1D and then view as 3D/2D to bypass F# overload resolution issues
    let ringBuffer1D = gpu.Allocate1D<byte>(int64 windowSize * int64 width * int64 height)
    let histograms1D = gpu.Allocate1D<int>(int64 width * int64 height * 256L)
    let resultFrame1D = gpu.Allocate1D<byte>(int64 width * int64 height)

    let ringBuffer = ArrayView3D<byte, Stride3D.DenseXY>(ringBuffer1D.View, LongIndex3D(int64 windowSize, int64 width, int64 height), Stride3D.DenseXY())
    let histograms = ArrayView3D<int, Stride3D.DenseXY>(histograms1D.View, LongIndex3D(int64 width, int64 height, 256L), Stride3D.DenseXY())
    let resultFrame = ArrayView2D<byte, Stride2D.DenseX>(resultFrame1D.View, LongIndex2D(int64 width, int64 height), Stride2D.DenseX())
    
    let mutable currentFrameIndex = 0
    let mutable windowFilled = false
    
    // Kernel to update histogram: subtract old value, add new value, update ring buffer
    static let updateHistogramKernel (index: Index2D) 
                                    (newFrame: ArrayView2D<byte, Stride2D.DenseX>)
                                    (ringBuffer: ArrayView3D<byte, Stride3D.DenseXY>)
                                    (histograms: ArrayView3D<int, Stride3D.DenseXY>)
                                    (frameIndex: int)
                                    (windowSize: int) =
        let x = index.X
        let y = index.Y
        
        let newValue = newFrame.[x, y]
        let ringIndex = int64 (frameIndex % windowSize)
        
        if frameIndex >= windowSize then
            let oldValue = int64 (ringBuffer.[ringIndex, int64 x, int64 y])
            histograms.[int64 x, int64 y, oldValue] <- histograms.[int64 x, int64 y, oldValue] - 1
        
        ringBuffer.[ringIndex, int64 x, int64 y] <- newValue
        let newValueIdx = int64 newValue
        histograms.[int64 x, int64 y, newValueIdx] <- histograms.[int64 x, int64 y, newValueIdx] + 1

    // Kernel to find the mode for each pixel
    static let computeModeKernel (index: Index2D)
                                (histograms: ArrayView3D<int, Stride3D.DenseXY>)
                                (result: ArrayView2D<byte, Stride2D.DenseX>) =
        let x = index.X
        let y = index.Y
        
        let mutable maxCount = 0
        let mutable modeValue = 0uy
        
        // If no frames processed yet, we might want to just show the current frame
        // but the histogram will have 1 for the current value anyway.
        
        for i in 0 .. 255 do
            let count = histograms.[int64 x, int64 y, int64 i]
            if count > maxCount then
                maxCount <- count
                modeValue <- byte i
        
        result.[x, y] <- modeValue

    let updateHistogram = gpu.LoadAutoGroupedStreamKernel<Index2D, ArrayView2D<byte, Stride2D.DenseX>, ArrayView3D<byte, Stride3D.DenseXY>, ArrayView3D<int, Stride3D.DenseXY>, int, int>(System.Action<Index2D, ArrayView2D<byte, Stride2D.DenseX>, ArrayView3D<byte, Stride3D.DenseXY>, ArrayView3D<int, Stride3D.DenseXY>, int, int>(updateHistogramKernel))
    let computeMode = gpu.LoadAutoGroupedStreamKernel<Index2D, ArrayView3D<int, Stride3D.DenseXY>, ArrayView2D<byte, Stride2D.DenseX>>(System.Action<Index2D, ArrayView3D<int, Stride3D.DenseXY>, ArrayView2D<byte, Stride2D.DenseX>>(computeModeKernel))

    do 
        // Zero out histograms to ensure a clean start
        histograms1D.MemSetToZero()

    member _.ProcessFrame(newFrameView: ArrayView2D<byte, Stride2D.DenseX>) =
        updateHistogram.Invoke(Index2D(int newFrameView.Extent.X, int newFrameView.Extent.Y), newFrameView, ringBuffer, histograms, currentFrameIndex, windowSize)
        computeMode.Invoke(Index2D(int newFrameView.Extent.X, int newFrameView.Extent.Y), histograms, resultFrame)
        gpu.Synchronize()
        currentFrameIndex <- currentFrameIndex + 1
        if currentFrameIndex >= windowSize then windowFilled <- true
        resultFrame

    member _.IsWindowFilled = windowFilled
    member _.CurrentFrameIndex = currentFrameIndex

    member _.ResultView = resultFrame

    interface System.IDisposable with
        member _.Dispose() =
            ringBuffer1D.Dispose()
            histograms1D.Dispose()
            resultFrame1D.Dispose()

module GPU =
    let context = Context.Create(fun builder -> builder.Cuda().Optimize(OptimizationLevel.O2) |> ignore)
    let gpu = 
        let device = context.GetCudaDevice(0)
        device.CreateAccelerator(context)
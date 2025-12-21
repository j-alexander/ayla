namespace Ayla

open System
open System.Threading
open ILGPU
open ILGPU.Runtime
open Ayla.GPU

type FrameProcessor(gpu: Accelerator, width: int, height: int) =
    let totalPixels = int64 width * int64 height
    
    let accL1 = new AccumulatorMode(gpu, width, height)

    let sw16f = new SlidingWindowMode(gpu, width, height, 16)
    let sw32f = new SlidingWindowMode(gpu, width, height, 16)

    let inputBuffer = gpu.Allocate1D<byte>(totalPixels)
    let res16f = gpu.Allocate1D<byte>(totalPixels)
    let res32f = gpu.Allocate1D<byte>(totalPixels)

    member _.Process(grayData: byte[]) =
        inputBuffer.CopyFromCPU(grayData)
        
        sw16f.ProcessFrame(inputBuffer.View)
        
        accL1.AddFrame(inputBuffer.View)
        if accL1.FramesCount >= 2 then
            let L1 = accL1.ComputeMode()
            sw32f.ProcessFrame(L1.BaseView)
            accL1.Reset()

    member _.UpdateResults() =
        sw16f.ComputeMode(16, res16f.View)
        sw32f.ComputeMode(16, res32f.View)

    member _.GetResult16f(data: byte[]) = res16f.CopyToCPU(data)
    member _.GetResult32f(data: byte[]) = res32f.CopyToCPU(data)

    member _.Dispose() =
        (accL1 :> IDisposable).Dispose()
        (sw16f :> IDisposable).Dispose()
        (sw32f :> IDisposable).Dispose()
        inputBuffer.Dispose()
        res16f.Dispose()
        res32f.Dispose()

    interface IDisposable with
        member this.Dispose() = this.Dispose()

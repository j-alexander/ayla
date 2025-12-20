namespace Ayla

open System
open System.Threading
open ILGPU
open ILGPU.Runtime
open Ayla.GPU

type FrameProcessor(gpu: Accelerator, width: int, height: int) =
    let totalPixels = int64 width * int64 height
    
    let accL1 = new AccumulatorMode(gpu, width, height)
    let accL2 = new AccumulatorMode(gpu, width, height)
    let accL3 = new AccumulatorMode(gpu, width, height)
    let accL4 = new AccumulatorMode(gpu, width, height)
    let accL5 = new AccumulatorMode(gpu, width, height)

    let sw16f = new SlidingWindowMode(gpu, width, height, 16)
    let sw32f = new SlidingWindowMode(gpu, width, height, 32)
    let sw64f = new SlidingWindowMode(gpu, width, height, 32)
    let sw128f = new SlidingWindowMode(gpu, width, height, 32)
    let sw256f = new SlidingWindowMode(gpu, width, height, 32)
    let sw512f = new SlidingWindowMode(gpu, width, height, 32)
    let sw1024f = new SlidingWindowMode(gpu, width, height, 32)

    let inputBuffer = gpu.Allocate1D<byte>(totalPixels)
    let res16f = gpu.Allocate1D<byte>(totalPixels)
    let res32f = gpu.Allocate1D<byte>(totalPixels)
    let res64f = gpu.Allocate1D<byte>(totalPixels)
    let res128f = gpu.Allocate1D<byte>(totalPixels)
    let res256f = gpu.Allocate1D<byte>(totalPixels)
    let res512f = gpu.Allocate1D<byte>(totalPixels)
    let res1024f = gpu.Allocate1D<byte>(totalPixels)

    member _.Process(grayData: byte[]) =
        inputBuffer.CopyFromCPU(grayData)
        
        sw16f.ProcessFrame(inputBuffer.View)
        sw32f.ProcessFrame(inputBuffer.View)
        
        accL1.AddFrame(inputBuffer.View)
        if accL1.FramesCount >= 2 then
            let L1 = accL1.ComputeMode()
            sw64f.ProcessFrame(L1.BaseView)
            accL2.AddFrame(L1.BaseView)
            accL1.Reset()

            if accL2.FramesCount >= 2 then
                let L2 = accL2.ComputeMode()
                sw128f.ProcessFrame(L2.BaseView)
                accL3.AddFrame(L2.BaseView)
                accL2.Reset()

                if accL3.FramesCount >= 2 then
                    let L3 = accL3.ComputeMode()
                    sw256f.ProcessFrame(L3.BaseView)
                    accL4.AddFrame(L3.BaseView)
                    accL3.Reset()

                    if accL4.FramesCount >= 2 then
                        let L4 = accL4.ComputeMode()
                        sw512f.ProcessFrame(L4.BaseView)
                        accL5.AddFrame(L4.BaseView)
                        accL4.Reset()

                        if accL5.FramesCount >= 2 then
                            let L5 = accL5.ComputeMode()
                            sw1024f.ProcessFrame(L5.BaseView)
                            accL5.Reset()

    member _.UpdateResults() =
        sw16f.ComputeMode(16, res16f.View)
        sw32f.ComputeMode(32, res32f.View)
        sw64f.ComputeMode(32, res64f.View)
        sw128f.ComputeMode(32, res128f.View)
        sw256f.ComputeMode(32, res256f.View)
        sw512f.ComputeMode(32, res512f.View)
        sw1024f.ComputeMode(32, res1024f.View)

    member _.GetResult16f(data: byte[]) = res16f.CopyToCPU(data)
    member _.GetResult32f(data: byte[]) = res32f.CopyToCPU(data)
    member _.GetResult64f(data: byte[]) = res64f.CopyToCPU(data)
    member _.GetResult128f(data: byte[]) = res128f.CopyToCPU(data)
    member _.GetResult256f(data: byte[]) = res256f.CopyToCPU(data)
    member _.GetResult512f(data: byte[]) = res512f.CopyToCPU(data)
    member _.GetResult1024f(data: byte[]) = res1024f.CopyToCPU(data)

    member _.Dispose() =
        (accL1 :> IDisposable).Dispose()
        (accL2 :> IDisposable).Dispose()
        (accL3 :> IDisposable).Dispose()
        (accL4 :> IDisposable).Dispose()
        (accL5 :> IDisposable).Dispose()
        (sw16f :> IDisposable).Dispose()
        (sw32f :> IDisposable).Dispose()
        (sw64f :> IDisposable).Dispose()
        (sw128f :> IDisposable).Dispose()
        (sw256f :> IDisposable).Dispose()
        (sw512f :> IDisposable).Dispose()
        (sw1024f :> IDisposable).Dispose()
        inputBuffer.Dispose()
        res16f.Dispose()
        res32f.Dispose()
        res64f.Dispose()
        res128f.Dispose()
        res256f.Dispose()
        res512f.Dispose()
        res1024f.Dispose()

    interface IDisposable with
        member this.Dispose() = this.Dispose()

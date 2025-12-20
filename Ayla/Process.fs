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
    let accL6 = new AccumulatorMode(gpu, width, height)
    let accL7 = new AccumulatorMode(gpu, width, height)
    let accL8 = new AccumulatorMode(gpu, width, height)
    let accL9 = new AccumulatorMode(gpu, width, height)
    let accL10 = new AccumulatorMode(gpu, width, height)

    let sw16f = new SlidingWindowMode(gpu, width, height, 16)
    let sw32f = new SlidingWindowMode(gpu, width, height, 16)
    let sw64f = new SlidingWindowMode(gpu, width, height, 16)
    let sw128f = new SlidingWindowMode(gpu, width, height, 16)
    let sw256f = new SlidingWindowMode(gpu, width, height, 16)
    let sw512f = new SlidingWindowMode(gpu, width, height, 16)
    let sw1024f = new SlidingWindowMode(gpu, width, height, 16)
    let sw2048f = new SlidingWindowMode(gpu, width, height, 16)
    let sw4096f = new SlidingWindowMode(gpu, width, height, 16)
    let sw8192f = new SlidingWindowMode(gpu, width, height, 16)
    let sw16384f = new SlidingWindowMode(gpu, width, height, 16)

    let inputBuffer = gpu.Allocate1D<byte>(totalPixels)
    let res16f = gpu.Allocate1D<byte>(totalPixels)
    let res32f = gpu.Allocate1D<byte>(totalPixels)
    let res64f = gpu.Allocate1D<byte>(totalPixels)
    let res128f = gpu.Allocate1D<byte>(totalPixels)
    let res256f = gpu.Allocate1D<byte>(totalPixels)
    let res512f = gpu.Allocate1D<byte>(totalPixels)
    let res1024f = gpu.Allocate1D<byte>(totalPixels)
    let res2048f = gpu.Allocate1D<byte>(totalPixels)
    let res4096f = gpu.Allocate1D<byte>(totalPixels)
    let res8192f = gpu.Allocate1D<byte>(totalPixels)
    let res16384f = gpu.Allocate1D<byte>(totalPixels)

    member _.Process(grayData: byte[]) =
        inputBuffer.CopyFromCPU(grayData)
        
        sw16f.ProcessFrame(inputBuffer.View)
        
        accL1.AddFrame(inputBuffer.View)
        if accL1.FramesCount >= 2 then
            let L1 = accL1.ComputeMode()
            sw32f.ProcessFrame(L1.BaseView)
            accL2.AddFrame(L1.BaseView)
            accL1.Reset()

            if accL2.FramesCount >= 2 then
                let L2 = accL2.ComputeMode()
                sw64f.ProcessFrame(L2.BaseView)
                accL3.AddFrame(L2.BaseView)
                accL2.Reset()

                if accL3.FramesCount >= 2 then
                    let L3 = accL3.ComputeMode()
                    sw128f.ProcessFrame(L3.BaseView)
                    accL4.AddFrame(L3.BaseView)
                    accL3.Reset()

                    if accL4.FramesCount >= 2 then
                        let L4 = accL4.ComputeMode()
                        sw256f.ProcessFrame(L4.BaseView)
                        accL5.AddFrame(L4.BaseView)
                        accL4.Reset()

                        if accL5.FramesCount >= 2 then
                            let L5 = accL5.ComputeMode()
                            sw512f.ProcessFrame(L5.BaseView)
                            accL6.AddFrame(L5.BaseView)
                            accL5.Reset()

                            if accL6.FramesCount >= 2 then
                                let L6 = accL6.ComputeMode()
                                sw1024f.ProcessFrame(L6.BaseView)
                                accL7.AddFrame(L6.BaseView)
                                accL6.Reset()

                                if accL7.FramesCount >= 2 then
                                    let L7 = accL7.ComputeMode()
                                    sw2048f.ProcessFrame(L7.BaseView)
                                    accL8.AddFrame(L7.BaseView)
                                    accL7.Reset()

                                    if accL8.FramesCount >= 2 then
                                        let L8 = accL8.ComputeMode()
                                        sw4096f.ProcessFrame(L8.BaseView)
                                        accL9.AddFrame(L8.BaseView)
                                        accL8.Reset()

                                        if accL9.FramesCount >= 2 then
                                            let L9 = accL9.ComputeMode()
                                            sw8192f.ProcessFrame(L9.BaseView)
                                            accL10.AddFrame(L9.BaseView)
                                            accL9.Reset()

                                            if accL10.FramesCount >= 2 then
                                                let L10 = accL10.ComputeMode()
                                                sw16384f.ProcessFrame(L10.BaseView)
                                                accL10.Reset()

    member _.UpdateResults() =
        sw16f.ComputeMode(16, res16f.View)
        sw32f.ComputeMode(16, res32f.View)
        sw64f.ComputeMode(16, res64f.View)
        sw128f.ComputeMode(16, res128f.View)
        sw256f.ComputeMode(16, res256f.View)
        sw512f.ComputeMode(16, res512f.View)
        sw1024f.ComputeMode(16, res1024f.View)
        sw2048f.ComputeMode(16, res2048f.View)
        sw4096f.ComputeMode(16, res4096f.View)
        sw8192f.ComputeMode(16, res8192f.View)
        sw16384f.ComputeMode(16, res16384f.View)

    member _.GetResult16f(data: byte[]) = res16f.CopyToCPU(data)
    member _.GetResult32f(data: byte[]) = res32f.CopyToCPU(data)
    member _.GetResult64f(data: byte[]) = res64f.CopyToCPU(data)
    member _.GetResult128f(data: byte[]) = res128f.CopyToCPU(data)
    member _.GetResult256f(data: byte[]) = res256f.CopyToCPU(data)
    member _.GetResult512f(data: byte[]) = res512f.CopyToCPU(data)
    member _.GetResult1024f(data: byte[]) = res1024f.CopyToCPU(data)
    member _.GetResult2048f(data: byte[]) = res2048f.CopyToCPU(data)
    member _.GetResult4096f(data: byte[]) = res4096f.CopyToCPU(data)
    member _.GetResult8192f(data: byte[]) = res8192f.CopyToCPU(data)
    member _.GetResult16384f(data: byte[]) = res16384f.CopyToCPU(data)

    member _.Dispose() =
        (accL1 :> IDisposable).Dispose()
        (accL2 :> IDisposable).Dispose()
        (accL3 :> IDisposable).Dispose()
        (accL4 :> IDisposable).Dispose()
        (accL5 :> IDisposable).Dispose()
        (accL6 :> IDisposable).Dispose()
        (accL7 :> IDisposable).Dispose()
        (accL8 :> IDisposable).Dispose()
        (accL9 :> IDisposable).Dispose()
        (accL10 :> IDisposable).Dispose()
        (sw16f :> IDisposable).Dispose()
        (sw32f :> IDisposable).Dispose()
        (sw64f :> IDisposable).Dispose()
        (sw128f :> IDisposable).Dispose()
        (sw256f :> IDisposable).Dispose()
        (sw512f :> IDisposable).Dispose()
        (sw1024f :> IDisposable).Dispose()
        (sw2048f :> IDisposable).Dispose()
        (sw4096f :> IDisposable).Dispose()
        (sw8192f :> IDisposable).Dispose()
        (sw16384f :> IDisposable).Dispose()
        inputBuffer.Dispose()
        res16f.Dispose()
        res32f.Dispose()
        res64f.Dispose()
        res128f.Dispose()
        res256f.Dispose()
        res512f.Dispose()
        res1024f.Dispose()
        res2048f.Dispose()
        res4096f.Dispose()
        res8192f.Dispose()
        res16384f.Dispose()

    interface IDisposable with
        member this.Dispose() = this.Dispose()

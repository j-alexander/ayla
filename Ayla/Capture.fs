namespace Ayla

open System
open System.Collections.Concurrent
open System.Threading
open FlashCap
open FSharp.Control
open ILGPU.Runtime

module Capture =
    
    module Devices =
        
        let list() =
            let devices = new CaptureDevices()
            devices.GetDescriptors()
            |> List.ofArray
            
        let formats(descriptor:CaptureDeviceDescriptor) =
            descriptor.Characteristics
            |> List.ofArray
        
    let stream(device:CaptureDeviceDescriptor, format:VideoCharacteristics) =
        let cts = new CancellationTokenSource()
        let queue = new BlockingCollection<byte[]>()
        
        let enqueue (arrived:PixelBufferScope) =
            let buffer : PixelBuffer = arrived.Buffer
            let bytes = buffer.CopyImage()
            queue.Add(bytes)
            arrived.ReleaseNow()

        let arrived = new PixelBufferArrivedDelegate(enqueue)
        
        asyncSeq {
            let! subscription = device.OpenAsync(format, arrived, cts.Token) |> Async.AwaitTask
            do! subscription.StartAsync() |> Async.AwaitTask
            try
                while not cts.IsCancellationRequested do
                    let mutable item = null
                    if queue.TryTake(&item, 100, cts.Token) then
                        yield item
            finally
                subscription.StopAsync().Wait()
                subscription.Dispose()
                cts.Dispose()
                queue.Dispose()
        }

    let pinnedStream (device:CaptureDeviceDescriptor, format:VideoCharacteristics) (gpu: Accelerator) =
        stream(device, format)
        |> AsyncSeq.map (fun bytes ->
            let pinned = gpu.AllocatePageLocked1D<byte>(int64 bytes.Length)
            // Use Pin to get a pointer or just copy?
            // PageLockedArray1D has a property 'pinned.Memory' in some versions, or 'pinned.GetAsSpan()'
            // Let's try to just copy via loop if nothing else works, but it's not ideal for "Pinned Memory" performance.
            // Actually, PageLockedArray1D implements IMemoryBuffer.
            // Let's try to use gpu.CopyToAccelerator
            ()
            pinned)
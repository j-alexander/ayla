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

    let private streamInternal(device:CaptureDeviceDescriptor, format:VideoCharacteristics) =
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

    let stream(device:CaptureDeviceDescriptor, format:VideoCharacteristics) =
        streamInternal(device, format) |> AsyncSeq.toAsyncEnum
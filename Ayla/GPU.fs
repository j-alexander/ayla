module Ayla.GPU

open ILGPU
open ILGPU.Runtime
open ILGPU.Runtime.Cuda

// 1. Initialize the Context and Accelerator (The GPU)
let context = Context.Create(fun builder -> builder.Cuda().Optimize(OptimizationLevel.O2) |> ignore)
let gpu = context.GetCudaDevice(0).CreateAccelerator(context)

// 2. Define the Kernel (This runs on the GPU)
let computeModeAccumulator (index: Index2D) (frame: ArrayView2D<byte, Stride2D.DenseX>) (histograms: ArrayView3D<int, Stride3D.DenseXY>) =
    let x = index.X
    let y = index.Y
    let pixelValue = int(frame.[x, y])
    
    // Atomic increment to ensure thread safety in the histogram
    Atomic.Add(ref histograms.[x, y, pixelValue], 1)

// 3. Load the Kernel
//let kernel =
//    gpu.LoadAutoGroupedStreamKernel<Index2D, ArrayView2D<byte, Stride2D.DenseX>, ArrayView3D<int, Stride3D.DenseXY>>(computeModeAccumulator)
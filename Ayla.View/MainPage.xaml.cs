using SkiaSharp;
using Ayla;
using ILGPU;
using ILGPU.Runtime;
using FSharp.Control;

namespace Ayla.View;

public partial class MainPage : ContentPage
{
	private Ayla.GPU.AccumulatorMode? _accL1;
	private Ayla.GPU.AccumulatorMode? _accL2;
	private Ayla.GPU.AccumulatorMode? _accL3;
	private Ayla.GPU.AccumulatorMode? _accL4;
	private Ayla.GPU.AccumulatorMode? _accL5;

	private Ayla.GPU.SlidingWindowMode? _sw16f;
	private Ayla.GPU.SlidingWindowMode? _sw32f;
	private Ayla.GPU.SlidingWindowMode? _sw64f;
	private Ayla.GPU.SlidingWindowMode? _sw128f;
	private Ayla.GPU.SlidingWindowMode? _sw256f;
	private Ayla.GPU.SlidingWindowMode? _sw512f;
	private Ayla.GPU.SlidingWindowMode? _sw1024f;
	
	private MemoryBuffer1D<byte, Stride1D.Dense>? _inputBuffer;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res16f;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res32f;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res64f;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res128f;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res256f;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res512f;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res1024f;

	private SKBitmap? _inputBitmap;
	private SKBitmap? _bitmap16f;
	private SKBitmap? _bitmap32f;
	private SKBitmap? _bitmap64f;
	private SKBitmap? _bitmap128f;
	private SKBitmap? _bitmap256f;
	private SKBitmap? _bitmap512f;
	private SKBitmap? _bitmap1024f;
	
	private CancellationTokenSource? _cts;
	private byte[]? _latestFrame;
	private int _frameCount;
	private DateTime _lastFpsUpdate = DateTime.Now;
	private int _lastFrameCount;

	public MainPage()
	{
		InitializeComponent();
		StartCapture();
	}

	private async void StartCapture()
	{
		try
		{
			var devices = Ayla.Capture.Devices.list();
			if (devices.IsEmpty)
			{
				StatusLabel.Text = "No capture devices found.";
				return;
			}

			var device = devices.FirstOrDefault(d => d.Description == "Logitech BRIO (DirectShow)") ?? devices.Head;
			var formats = Ayla.Capture.Devices.formats(device);
			if (formats.IsEmpty)
			{
				StatusLabel.Text = "No formats found for device.";
				return;
			}

			var format = formats.Head;
			
			int width = format.Width;
			int height = format.Height;
			double fps = format.FramesPerSecond;
			
			var gpu = Ayla.GPU.GPU.gpu;
			StatusLabel.Text = $"Selected: {format.Width}x{format.Height}@{format.FramesPerSecond} {format.PixelFormat} | GPU: {gpu.Name}";
			
			_accL1 = new Ayla.GPU.AccumulatorMode(gpu, width, height);
			_accL2 = new Ayla.GPU.AccumulatorMode(gpu, width, height);
			_accL3 = new Ayla.GPU.AccumulatorMode(gpu, width, height);
			_accL4 = new Ayla.GPU.AccumulatorMode(gpu, width, height);
			_accL5 = new Ayla.GPU.AccumulatorMode(gpu, width, height);

			_sw16f = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 16);
			_sw32f = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 32);
			_sw64f = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 32);
			_sw128f = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 32);
			_sw256f = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 32);
			_sw512f = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 32);
			_sw1024f = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 32);

			_inputBuffer = gpu.Allocate1D<byte>(width * height);
			_res16f = gpu.Allocate1D<byte>(width * height);
			_res32f = gpu.Allocate1D<byte>(width * height);
			_res64f = gpu.Allocate1D<byte>(width * height);
			_res128f = gpu.Allocate1D<byte>(width * height);
			_res256f = gpu.Allocate1D<byte>(width * height);
			_res512f = gpu.Allocate1D<byte>(width * height);
			_res1024f = gpu.Allocate1D<byte>(width * height);

			_inputBitmap = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap16f = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap32f = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap64f = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap128f = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap256f = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap512f = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap1024f = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			
			byte[] grayData = new byte[width * height];
			byte[] resultData = new byte[width * height];

			_cts = new CancellationTokenSource();
			var token = _cts.Token;
			var enumerable = Ayla.Capture.stream(device, format);

			// Producer loop
			_ = Task.Run(async () =>
			{
				try
				{
					await foreach (var frameData in enumerable.WithCancellation(token))
					{
						Interlocked.Exchange(ref _latestFrame, frameData);
					}
				}
				catch (OperationCanceledException) { }
				catch (Exception ex)
				{
					MainThread.BeginInvokeOnMainThread(() => StatusLabel.Text = $"Capture Error: {ex.Message}");
				}
			}, token);

			// Consumer loop
			_ = Task.Run(() =>
			{
				try
				{
					int fpsCounter = 0;
					DateTime lastSecond = DateTime.Now;

					while (!token.IsCancellationRequested)
					{
						var frameData = Interlocked.Exchange(ref _latestFrame, null);
						if (frameData == null)
						{
							Thread.Sleep(1);
							continue;
						}

						// Decode to grayscale
						bool decoded = false;
						if (frameData.Length == width * height * 2) {
							Parallel.For(0, width * height, i => grayData[i] = frameData[i * 2]);
							decoded = true;
						} else if (frameData.Length == width * height) {
							Buffer.BlockCopy(frameData, 0, grayData, 0, width * height);
							decoded = true;
						} else {
							// Basic fallbacks
							try {
								using var stream = new MemoryStream(frameData);
								using var bitmap = SKBitmap.Decode(stream);
								if (bitmap != null) {
									using var grayBitmap = new SKBitmap(new SKImageInfo(width, height, SKColorType.Gray8));
									bitmap.ScalePixels(grayBitmap, SKFilterQuality.Low);
									var pixels = grayBitmap.Bytes;
									Buffer.BlockCopy(pixels, 0, grayData, 0, Math.Min(pixels.Length, grayData.Length));
									decoded = true;
								}
							} catch { }
						}

						if (!decoded) continue;

						_inputBuffer.CopyFromCPU(grayData);
						
						// Update input bitmap
						lock (_inputBitmap) {
							unsafe {
								byte* ptr = (byte*)_inputBitmap.GetPixels().ToPointer();
								Parallel.For(0, width * height, i => {
									byte val = grayData[i];
									ptr[i * 4] = val; ptr[i * 4 + 1] = val; ptr[i * 4 + 2] = val; ptr[i * 4 + 3] = 255;
								});
							}
						}

						// Process hierarchical mode layers
						_sw16f.ProcessFrame(_inputBuffer.View);
						_sw32f.ProcessFrame(_inputBuffer.View);
						
						_accL1.AddFrame(_inputBuffer.View);
						if (_accL1.FramesCount >= 2)
						{
							var L1 = _accL1.ComputeMode();
							_sw64f.ProcessFrame(L1.BaseView);
							_accL2.AddFrame(L1.BaseView);
							_accL1.Reset();

							if (_accL2.FramesCount >= 2)
							{
								var L2 = _accL2.ComputeMode();
								_sw128f.ProcessFrame(L2.BaseView);
								_accL3.AddFrame(L2.BaseView);
								_accL2.Reset();

								if (_accL3.FramesCount >= 2)
								{
									var L3 = _accL3.ComputeMode();
									_sw256f.ProcessFrame(L3.BaseView);
									_accL4.AddFrame(L3.BaseView);
									_accL3.Reset();

									if (_accL4.FramesCount >= 2)
									{
										var L4 = _accL4.ComputeMode();
										_sw512f.ProcessFrame(L4.BaseView);
										_accL5.AddFrame(L4.BaseView);
										_accL4.Reset();

										if (_accL5.FramesCount >= 2)
										{
											var L5 = _accL5.ComputeMode();
											_sw1024f.ProcessFrame(L5.BaseView);
											_accL5.Reset();
										}
									}
								}
							}
						}

						fpsCounter++;

						var now = DateTime.Now;
						if ((now - lastSecond).TotalSeconds >= 0.1)
						{
							// Compute modes for display
							_sw16f.ComputeMode(16, _res16f.View);
							_sw32f.ComputeMode(32, _res32f.View);
							_sw64f.ComputeMode(32, _res64f.View);
							_sw128f.ComputeMode(32, _res128f.View);
							_sw256f.ComputeMode(32, _res256f.View);
							_sw512f.ComputeMode(32, _res512f.View);
							_sw1024f.ComputeMode(32, _res1024f.View);

							// Update bitmaps
							var longIndex = new LongIndex2D(width, height);
							var stride = new ILGPU.Stride2D.DenseX();
							UpdateBitmap(_bitmap16f, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res16f.View, longIndex, stride), resultData);
							UpdateBitmap(_bitmap32f, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res32f.View, longIndex, stride), resultData);
							UpdateBitmap(_bitmap64f, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res64f.View, longIndex, stride), resultData);
							UpdateBitmap(_bitmap128f, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res128f.View, longIndex, stride), resultData);
							UpdateBitmap(_bitmap256f, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res256f.View, longIndex, stride), resultData);
							UpdateBitmap(_bitmap512f, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res512f.View, longIndex, stride), resultData);
							UpdateBitmap(_bitmap1024f, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res1024f.View, longIndex, stride), resultData);

							double currentFps = fpsCounter / (now - lastSecond).TotalSeconds;
							MainThread.BeginInvokeOnMainThread(() => {
								StatusLabel.Text = $"FPS: {currentFps:F1} | 16f: {(_sw16f.IsWindowFilled(16) ? "R" : "F")} | 32f: {(_sw32f.IsWindowFilled(32) ? "R" : "F")} | 64f: {(_sw64f.IsWindowFilled(32) ? "R" : "F")} | 128f: {(_sw128f.IsWindowFilled(32) ? "R" : "F")} | 256f: {(_sw256f.IsWindowFilled(32) ? "R" : "F")} | 512f: {(_sw512f.IsWindowFilled(32) ? "R" : "F")} | 1024f: {(_sw1024f.IsWindowFilled(32) ? "R" : "F")}";
							});

							lastSecond = now;
							fpsCounter = 0;
						}

						MainThread.BeginInvokeOnMainThread(() =>
						{
							inputCanvasView.InvalidateSurface();
							mode16fCanvasView.InvalidateSurface();
							mode32fCanvasView.InvalidateSurface();
							mode64fCanvasView.InvalidateSurface();
							mode128fCanvasView.InvalidateSurface();
							mode256fCanvasView.InvalidateSurface();
							mode512fCanvasView.InvalidateSurface();
							mode1024fCanvasView.InvalidateSurface();
						});
					}
				}
				catch (OperationCanceledException) { }
				catch (Exception ex)
				{
					MainThread.BeginInvokeOnMainThread(() => StatusLabel.Text = $"Processing Error: {ex.Message}");
				}
			}, token);
		}
		catch (Exception ex)
		{
			StatusLabel.Text = $"Initialization Error: {ex.Message}";
		}
	}

	private void UpdateBitmap(SKBitmap bitmap, ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX> view, byte[] buffer)
	{
		lock (bitmap)
		{
			view.BaseView.CopyToCPU(buffer);
			unsafe
			{
				byte* ptr = (byte*)bitmap.GetPixels().ToPointer();
				Parallel.For(0, buffer.Length, i =>
				{
					byte val = buffer[i];
					ptr[i * 4] = val; ptr[i * 4 + 1] = val; ptr[i * 4 + 2] = val; ptr[i * 4 + 3] = 255;
				});
			}
		}
	}

	private void OnPaintInputSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _inputBitmap, "Input");
	private void OnPaint16fSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap16f, "16 Frames (~0.5s)");
	private void OnPaint32fSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap32f, "32 Frames (~1s)");
	private void OnPaint64fSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap64f, "64 Frames (~2s)");
	private void OnPaint128fSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap128f, "128 Frames (~4s)");
	private void OnPaint256fSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap256f, "256 Frames (~8s)");
	private void OnPaint512fSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap512f, "512 Frames (~16s)");
	private void OnPaint1024fSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap1024f, "1024 Frames (~30s)");

	private void DrawBitmap(SKCanvas canvas, SKImageInfo info, SKBitmap? bitmap, string label)
	{
		canvas.Clear(SKColors.Black);
		if (bitmap != null)
		{
			lock (bitmap)
			{
				float scale = Math.Min((float)info.Width / bitmap.Width, (float)info.Height / bitmap.Height);
				float w = bitmap.Width * scale;
				float h = bitmap.Height * scale;
				float x = (info.Width - w) / 2f;
				float y = (info.Height - h) / 2f;
				canvas.DrawBitmap(bitmap, new SKRect(x, y, x + w, y + h));
			}
		}
		
		using var paint = new SKPaint
		{
			Color = SKColors.White,
			TextSize = 24,
			IsAntialias = true,
			Typeface = SKTypeface.FromFamilyName("Arial", SKFontStyle.Bold)
		};
		canvas.DrawText(label, 10, 30, paint);
	}

	protected override void OnDisappearing()
	{
		base.OnDisappearing();
		_cts?.Cancel();
		(_accL1 as IDisposable)?.Dispose();
		(_accL2 as IDisposable)?.Dispose();
		(_accL3 as IDisposable)?.Dispose();
		(_accL4 as IDisposable)?.Dispose();
		(_accL5 as IDisposable)?.Dispose();
		(_sw16f as IDisposable)?.Dispose();
		(_sw32f as IDisposable)?.Dispose();
		(_sw64f as IDisposable)?.Dispose();
		(_sw128f as IDisposable)?.Dispose();
		(_sw256f as IDisposable)?.Dispose();
		(_sw512f as IDisposable)?.Dispose();
		(_sw1024f as IDisposable)?.Dispose();
		_inputBuffer?.Dispose();
		_res16f?.Dispose();
		_res32f?.Dispose();
		_res64f?.Dispose();
		_res128f?.Dispose();
		_res256f?.Dispose();
		_res512f?.Dispose();
		_res1024f?.Dispose();
	}
}

using SkiaSharp;
using Ayla;
using ILGPU;
using ILGPU.Runtime;
using FSharp.Control;

namespace Ayla.View;

public partial class MainPage : ContentPage
{
	private Ayla.GPU.AccumulatorMode? _mode02s;
	private Ayla.GPU.SlidingWindowMode? _window02s;
	private Ayla.GPU.AccumulatorMode? _mode2s_agg;
	private Ayla.GPU.SlidingWindowMode? _window2s;
	private Ayla.GPU.AccumulatorMode? _mode12s_agg;
	private Ayla.GPU.SlidingWindowMode? _window12s;
	
	private MemoryBuffer1D<byte, Stride1D.Dense>? _inputBuffer;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res3s;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res5s;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res10s;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res30s;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res60s;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res180s;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _res360s;

	private SKBitmap? _inputBitmap;
	private SKBitmap? _bitmap3s;
	private SKBitmap? _bitmap5s;
	private SKBitmap? _bitmap10s;
	private SKBitmap? _bitmap30s;
	private SKBitmap? _bitmap60s;
	private SKBitmap? _bitmap180s;
	private SKBitmap? _bitmap360s;
	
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
			
			_mode02s = new Ayla.GPU.AccumulatorMode(gpu, width, height);
			_window02s = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 50); // up to 10s (50 samples @ 0.2s)
			_mode2s_agg = new Ayla.GPU.AccumulatorMode(gpu, width, height);
			_window2s = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 30); // up to 60s (30 samples @ 2s)
			_mode12s_agg = new Ayla.GPU.AccumulatorMode(gpu, width, height);
			_window12s = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 30); // up to 360s (30 samples @ 12s)

			_inputBuffer = gpu.Allocate1D<byte>(width * height);
			_res3s = gpu.Allocate1D<byte>(width * height);
			_res5s = gpu.Allocate1D<byte>(width * height);
			_res10s = gpu.Allocate1D<byte>(width * height);
			_res30s = gpu.Allocate1D<byte>(width * height);
			_res60s = gpu.Allocate1D<byte>(width * height);
			_res180s = gpu.Allocate1D<byte>(width * height);
			_res360s = gpu.Allocate1D<byte>(width * height);
			_inputBitmap = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap3s = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap5s = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap10s = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap30s = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap60s = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap180s = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap360s = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			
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

						// Add to 0.2s accumulator
						_mode02s.AddFrame(_inputBuffer.View);
						fpsCounter++;

						var now = DateTime.Now;
						if ((now - lastSecond).TotalSeconds >= 0.2)
						{
							var mode02sView = _mode02s.ComputeMode();
							_window02s.ProcessFrame(mode02sView.BaseView);
							_mode2s_agg.AddFrame(mode02sView.BaseView);
							
							if (_mode2s_agg.FramesCount >= 10)
							{
								var mode2sAggView = _mode2s_agg.ComputeMode();
								_window2s.ProcessFrame(mode2sAggView.BaseView);
								_mode12s_agg.AddFrame(mode2sAggView.BaseView);
								_mode2s_agg.Reset();

								if (_mode12s_agg.FramesCount >= 6)
								{
									var mode12sAggView = _mode12s_agg.ComputeMode();
									_window12s.ProcessFrame(mode12sAggView.BaseView);
									_mode12s_agg.Reset();

									_window12s.ComputeMode(15, _res180s.View);
									_window12s.ComputeMode(30, _res360s.View);

									UpdateBitmap(_bitmap180s, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res180s.View, new LongIndex2D(width, height), new ILGPU.Stride2D.DenseX()), resultData);
									UpdateBitmap(_bitmap360s, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res360s.View, new LongIndex2D(width, height), new ILGPU.Stride2D.DenseX()), resultData);
								}
								
								_window2s.ComputeMode(15, _res30s.View);
								_window2s.ComputeMode(30, _res60s.View);

								UpdateBitmap(_bitmap30s, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res30s.View, new LongIndex2D(width, height), new ILGPU.Stride2D.DenseX()), resultData);
								UpdateBitmap(_bitmap60s, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res60s.View, new LongIndex2D(width, height), new ILGPU.Stride2D.DenseX()), resultData);
							}

							_mode02s.Reset();
							
							_window02s.ComputeMode(15, _res3s.View);
							_window02s.ComputeMode(25, _res5s.View);
							_window02s.ComputeMode(50, _res10s.View);

							// Update bitmaps
							UpdateBitmap(_bitmap3s, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res3s.View, new LongIndex2D(width, height), new ILGPU.Stride2D.DenseX()), resultData);
							UpdateBitmap(_bitmap5s, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res5s.View, new LongIndex2D(width, height), new ILGPU.Stride2D.DenseX()), resultData);
							UpdateBitmap(_bitmap10s, new ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX>(_res10s.View, new LongIndex2D(width, height), new ILGPU.Stride2D.DenseX()), resultData);

							double currentFps = fpsCounter / (now - lastSecond).TotalSeconds;
							MainThread.BeginInvokeOnMainThread(() => {
								StatusLabel.Text = $"FPS: {currentFps:F1} | 3s: {(_window02s.IsWindowFilled(15) ? "Ready" : "Filling")} | 5s: {(_window02s.IsWindowFilled(25) ? "Ready" : "Filling")} | 10s: {(_window02s.IsWindowFilled(50) ? "Ready" : "Filling")} | 30s: {(_window2s.IsWindowFilled(15) ? "Ready" : "Filling")} | 60s: {(_window2s.IsWindowFilled(30) ? "Ready" : "Filling")} | 180s: {(_window12s.IsWindowFilled(15) ? "Ready" : "Filling")} | 360s: {(_window12s.IsWindowFilled(30) ? "Ready" : "Filling")}";
							});

							lastSecond = now;
							fpsCounter = 0;
						}

						MainThread.BeginInvokeOnMainThread(() =>
						{
							inputCanvasView.InvalidateSurface();
							mode3sCanvasView.InvalidateSurface();
							mode5sCanvasView.InvalidateSurface();
							mode10sCanvasView.InvalidateSurface();
							mode30sCanvasView.InvalidateSurface();
							mode60sCanvasView.InvalidateSurface();
							mode180sCanvasView.InvalidateSurface();
							mode360sCanvasView.InvalidateSurface();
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
	private void OnPaint3sSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap3s, "3 Seconds");
	private void OnPaint5sSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap5s, "5 Seconds");
	private void OnPaint10sSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap10s, "10 Seconds");
	private void OnPaint30sSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap30s, "30 Seconds");
	private void OnPaint60sSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap60s, "60 Seconds");
	private void OnPaint180sSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap180s, "180 Seconds");
	private void OnPaint360sSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap360s, "360 Seconds");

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
		(_mode02s as IDisposable)?.Dispose();
		(_window02s as IDisposable)?.Dispose();
		(_mode2s_agg as IDisposable)?.Dispose();
		(_window2s as IDisposable)?.Dispose();
		(_mode12s_agg as IDisposable)?.Dispose();
		(_window12s as IDisposable)?.Dispose();
		_inputBuffer?.Dispose();
		_res3s?.Dispose();
		_res5s?.Dispose();
		_res10s?.Dispose();
		_res30s?.Dispose();
		_res60s?.Dispose();
		_res180s?.Dispose();
		_res360s?.Dispose();
	}
}

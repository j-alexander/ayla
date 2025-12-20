using SkiaSharp;
using Ayla;
using ILGPU;
using ILGPU.Runtime;
using FSharp.Control;

namespace Ayla.View;

public partial class MainPage : ContentPage
{
	private Ayla.GPU.AccumulatorMode? _mode1s;
	private Ayla.GPU.SlidingWindowMode? _mode10s;
	private Ayla.GPU.SlidingWindowMode? _mode60s;
	private Ayla.GPU.SlidingWindowMode? _mode180s;
	
	private MemoryBuffer1D<byte, Stride1D.Dense>? _inputBuffer;
	private SKBitmap? _inputBitmap;
	private SKBitmap? _bitmap10s;
	private SKBitmap? _bitmap60s;
	private SKBitmap? _bitmap180s;
	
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
			
			_mode1s = new Ayla.GPU.AccumulatorMode(gpu, width, height);
			_mode10s = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 10);
			_mode60s = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 60);
			_mode180s = new Ayla.GPU.SlidingWindowMode(gpu, width, height, 180);

			_inputBuffer = gpu.Allocate1D<byte>(width * height);
			_inputBitmap = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap10s = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap60s = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap180s = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			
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

						// Add to 1s accumulator
						_mode1s.AddFrame(_inputBuffer.View);
						fpsCounter++;

						var now = DateTime.Now;
						if ((now - lastSecond).TotalSeconds >= 1.0)
						{
							var mode1sView = _mode1s.ComputeMode();
							_mode10s.ProcessFrame(mode1sView.BaseView);
							_mode60s.ProcessFrame(mode1sView.BaseView);
							_mode180s.ProcessFrame(mode1sView.BaseView);
							
							_mode1s.Reset();
							
							// Update bitmaps
							UpdateBitmap(_bitmap10s, _mode10s.ResultView, resultData);
							UpdateBitmap(_bitmap60s, _mode60s.ResultView, resultData);
							UpdateBitmap(_bitmap180s, _mode180s.ResultView, resultData);

							double currentFps = fpsCounter / (now - lastSecond).TotalSeconds;
							MainThread.BeginInvokeOnMainThread(() => {
								StatusLabel.Text = $"FPS: {currentFps:F1} | 10s: {(_mode10s.IsWindowFilled ? "Ready" : "Filling")} | 60s: {(_mode60s.IsWindowFilled ? "Ready" : "Filling")} | 180s: {(_mode180s.IsWindowFilled ? "Ready" : "Filling")}";
							});

							lastSecond = now;
							fpsCounter = 0;
						}

						MainThread.BeginInvokeOnMainThread(() =>
						{
							inputCanvasView.InvalidateSurface();
							mode10sCanvasView.InvalidateSurface();
							mode60sCanvasView.InvalidateSurface();
							mode180sCanvasView.InvalidateSurface();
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

	private void OnPaintInputSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _inputBitmap);
	private void OnPaint10sSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap10s);
	private void OnPaint60sSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap60s);
	private void OnPaint180sSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e) => DrawBitmap(e.Surface.Canvas, e.Info, _bitmap180s);

	private void DrawBitmap(SKCanvas canvas, SKImageInfo info, SKBitmap? bitmap)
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
	}

	protected override void OnDisappearing()
	{
		base.OnDisappearing();
		_cts?.Cancel();
		(_mode1s as IDisposable)?.Dispose();
		(_mode10s as IDisposable)?.Dispose();
		(_mode60s as IDisposable)?.Dispose();
		(_mode180s as IDisposable)?.Dispose();
		_inputBuffer?.Dispose();
	}
}

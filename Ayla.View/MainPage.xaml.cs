using SkiaSharp;
using Ayla;
using ILGPU;
using ILGPU.Runtime;
using FSharp.Control;

namespace Ayla.View;

public partial class MainPage : ContentPage
{
	private Ayla.GPU.SlidingWindowMode? _slidingWindow;
	private MemoryBuffer1D<byte, Stride1D.Dense>? _inputBuffer;
	private SKBitmap? _inputBitmap;
	private SKBitmap? _processedBitmap;
	private CancellationTokenSource? _cts;
	private byte[]? _latestFrame;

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
			StatusLabel.Text = $"Capturing from {device.Name} ({format.Width}x{format.Height} @ {format.FramesPerSecond} FPS)";

			int width = format.Width;
			int height = format.Height;
			int windowSize = 10;

			var gpu = Ayla.GPU.GPU.gpu;
			_slidingWindow = new Ayla.GPU.SlidingWindowMode(gpu, width, height, windowSize);
			_inputBuffer = gpu.Allocate1D<byte>(width * height);
			_inputBitmap = new SKBitmap(width, height, SKColorType.Gray8, SKAlphaType.Opaque);
			_processedBitmap = new SKBitmap(width, height, SKColorType.Gray8, SKAlphaType.Opaque);

			_cts = new CancellationTokenSource();
			var token = _cts.Token;
			var enumerable = Ayla.Capture.stream(device, format);

			// Producer loop: keep only the latest frame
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

			// Consumer loop: process frames as fast as possible
			_ = Task.Run(() =>
			{
				try
				{
					while (!token.IsCancellationRequested)
					{
						var frameData = Interlocked.Exchange(ref _latestFrame, null);
						if (frameData == null)
						{
							Thread.Sleep(1);
							continue;
						}

						if (frameData.Length != width * height)
						{
							continue;
						}

						_inputBuffer.CopyFromCPU(frameData);
						var frameView = new ArrayView2D<byte, Stride2D.DenseX>(_inputBuffer.View, new LongIndex2D(width, height), new Stride2D.DenseX());

						// Copy input to its bitmap
						lock (_inputBitmap)
						{
							frameView.BaseView.CopyToCPU(_inputBitmap.GetPixelSpan());
						}
						
						var resultView = _slidingWindow.ProcessFrame(frameView);
						
						// Copy back to processed bitmap
						lock (_processedBitmap)
						{
							resultView.BaseView.CopyToCPU(_processedBitmap.GetPixelSpan());
						}

						MainThread.BeginInvokeOnMainThread(() =>
						{
							inputCanvasView.InvalidateSurface();
							processedCanvasView.InvalidateSurface();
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

	private void OnPaintInputSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e)
	{
		var canvas = e.Surface.Canvas;
		canvas.Clear(SKColors.Black);

		if (_inputBitmap != null)
		{
			lock (_inputBitmap)
			{
				var info = e.Info;
				float scale = Math.Min((float)info.Width / _inputBitmap.Width, (float)info.Height / _inputBitmap.Height);
				float w = _inputBitmap.Width * scale;
				float h = _inputBitmap.Height * scale;
				float x = (info.Width - w) / 2f;
				float y = (info.Height - h) / 2f;
				canvas.DrawBitmap(_inputBitmap, new SKRect(x, y, x + w, y + h));
			}
		}
	}

	private void OnPaintProcessedSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e)
	{
		var canvas = e.Surface.Canvas;
		canvas.Clear(SKColors.Black);

		if (_processedBitmap != null)
		{
			lock (_processedBitmap)
			{
				var info = e.Info;
				float scale = Math.Min((float)info.Width / _processedBitmap.Width, (float)info.Height / _processedBitmap.Height);
				float w = _processedBitmap.Width * scale;
				float h = _processedBitmap.Height * scale;
				float x = (info.Width - w) / 2f;
				float y = (info.Height - h) / 2f;
				canvas.DrawBitmap(_processedBitmap, new SKRect(x, y, x + w, y + h));
			}
		}
	}

	protected override void OnDisappearing()
	{
		base.OnDisappearing();
		_cts?.Cancel();
		(_slidingWindow as IDisposable)?.Dispose();
		_inputBuffer?.Dispose();
	}
}

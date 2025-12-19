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
	private SKBitmap? _bitmap;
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
			_bitmap = new SKBitmap(width, height, SKColorType.Gray8, SKAlphaType.Opaque);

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
						
						var resultView = _slidingWindow.ProcessFrame(frameView);
						
						// Copy back to bitmap
						lock (_bitmap)
						{
							resultView.BaseView.CopyToCPU(_bitmap.GetPixelSpan());
						}

						MainThread.BeginInvokeOnMainThread(() => canvasView.InvalidateSurface());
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

	private void OnPaintSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e)
	{
		var canvas = e.Surface.Canvas;
		canvas.Clear(SKColors.Black);

		if (_bitmap != null)
		{
			lock (_bitmap)
			{
				canvas.DrawBitmap(_bitmap, e.Info.Rect);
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

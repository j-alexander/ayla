using SkiaSharp;
using Ayla;
using ILGPU;
using ILGPU.Runtime;
using FSharp.Control;

namespace Ayla.View;

public partial class MainPage : ContentPage
{
	private Ayla.GPU.SlidingWindowMode? _slidingWindow;
	private SKBitmap? _bitmap;
	private CancellationTokenSource? _cts;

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

			var device = devices.Head;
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
			_bitmap = new SKBitmap(width, height, SKColorType.Gray8, SKAlphaType.Opaque);

			_cts = new CancellationTokenSource();
			var stream = Ayla.Capture.stream(device, format);

			// AsyncSeq to IAsyncEnumerable
			var enumerable = (System.Collections.Generic.IAsyncEnumerable<byte[]>)stream;

			await foreach (var frameData in enumerable.WithCancellation(_cts.Token))
			{
				if (frameData.Length != width * height)
				{
					// For now, only support Gray8 or exact size matches if the stream is already grayscale
					// If it's RGB, we might need conversion.
					continue;
				}

				using var frameBuffer = gpu.Allocate1D<byte>(frameData);
				var frameView = new ArrayView2D<byte, Stride2D.DenseX>(frameBuffer.View, new LongIndex2D(width, height), new Stride2D.DenseX());
				
				var resultView = _slidingWindow.ProcessFrame(frameView);
				
				// Copy back to bitmap
				var resultData = resultView.GetAsArray2D();
				unsafe
				{
					fixed (byte* ptr = resultData)
					{
						_bitmap.SetPixels((IntPtr)ptr);
					}
				}

				canvasView.InvalidateSurface();
			}
		}
		catch (Exception ex)
		{
			StatusLabel.Text = $"Error: {ex.Message}";
		}
	}

	private void OnPaintSurface(object sender, SkiaSharp.Views.Maui.SKPaintSurfaceEventArgs e)
	{
		var canvas = e.Surface.Canvas;
		canvas.Clear(SKColors.Black);

		if (_bitmap != null)
		{
			canvas.DrawBitmap(_bitmap, e.Info.Rect);
		}
	}

	protected override void OnDisappearing()
	{
		base.OnDisappearing();
		_cts?.Cancel();
		if (_slidingWindow is IDisposable disposable)
		{
			disposable.Dispose();
		}
	}
}

using SkiaSharp;
using Ayla;
using ILGPU;
using ILGPU.Runtime;
using FSharp.Control;

namespace Ayla.View;

public partial class MainPage : ContentPage
{
	private Ayla.FrameProcessor? _processor;
	
	private SKBitmap? _inputBitmap;
	private SKBitmap? _bitmap16f;
	private SKBitmap? _bitmap32f;
	
	private CancellationTokenSource? _cts;
	private byte[]? _latestFrame;
	private int _frameCount;
	private DateTime _lastFpsUpdate = DateTime.Now;
	private int _lastFrameCount;

	public MainPage()
	{
		InitializeComponent();
	}

	protected override void OnAppearing()
	{
		base.OnAppearing();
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

			FlashCap.CaptureDeviceDescriptor? device = null;
			if (devices.Length == 1)
			{
				device = devices.Head;
			}
			else
			{
				var deviceNames = devices.Select(d => d.Name).ToArray();
				var selectedName = await DisplayActionSheet("Select Camera", "Cancel", null, deviceNames);
				if (selectedName == "Cancel" || string.IsNullOrEmpty(selectedName))
				{
					StatusLabel.Text = "Camera selection cancelled.";
					return;
				}
				device = devices.FirstOrDefault(d => d.Name == selectedName);
			}

			if (device == null)
			{
				StatusLabel.Text = "No device selected.";
				return;
			}
			
			var formats = Ayla.Capture.Devices.formats(device);
			if (formats.IsEmpty)
			{
				StatusLabel.Text = "No formats found for device.";
				return;
			}

			FlashCap.VideoCharacteristics? format = null;
			if (formats.Length == 1)
			{
				format = formats.Head;
			}
			else
			{
				// Filter for some common sensible formats or just show all
				var filteredFormats = formats
					.Where(f => f.Width >= 640 && f.Width <= 1920)
					.ToList();

				var optionsList = filteredFormats.Any() ? filteredFormats : formats.ToList();
				
				// Group by width
				var widths = optionsList
					.Select(f => f.Width.ToString())
					.Distinct()
					.OrderByDescending(int.Parse)
					.ToArray();

				var selectedWidthStr = await DisplayActionSheet("Select Width", "Cancel", null, widths);
				if (selectedWidthStr == "Cancel" || string.IsNullOrEmpty(selectedWidthStr))
				{
					StatusLabel.Text = "Width selection cancelled.";
					return;
				}
				int selectedWidth = int.Parse(selectedWidthStr);

				// Get heights for the selected width
				var heights = optionsList
					.Where(f => f.Width == selectedWidth)
					.Select(f => f.Height.ToString())
					.Distinct()
					.OrderByDescending(int.Parse)
					.ToArray();

				int selectedHeight;
				if (heights.Length == 1)
				{
					selectedHeight = int.Parse(heights[0]);
				}
				else
				{
					var selectedHeightStr = await DisplayActionSheet("Select Height", "Cancel", null, heights);
					if (selectedHeightStr == "Cancel" || string.IsNullOrEmpty(selectedHeightStr))
					{
						StatusLabel.Text = "Height selection cancelled.";
						return;
					}
					selectedHeight = int.Parse(selectedHeightStr);
				}

				// Filter formats for the selected resolution
				var formatsForResolution = optionsList
					.Where(f => f.Width == selectedWidth && f.Height == selectedHeight)
					.OrderByDescending(f => f.FramesPerSecond)
					.ToList();

				if (formatsForResolution.Count == 1)
				{
					format = formatsForResolution[0];
				}
				else
				{
					var framerateOptions = formatsForResolution
						.Select(f => $"{f.FramesPerSecond:F2} fps ({f.PixelFormat})")
						.ToArray();

					var selectedFramerateStr = await DisplayActionSheet("Select Framerate", "Cancel", null, framerateOptions);
					if (selectedFramerateStr == "Cancel" || string.IsNullOrEmpty(selectedFramerateStr))
					{
						StatusLabel.Text = "Framerate selection cancelled.";
						return;
					}

					format = formatsForResolution[Array.IndexOf(framerateOptions, selectedFramerateStr)];
				}
			}

			if (format == null)
			{
				StatusLabel.Text = "No format selected.";
				return;
			}
			
			int width = format.Width;
			int height = format.Height;
			double fps = format.FramesPerSecond;
			
			var gpu = Ayla.GPU.GPU.gpu;
			StatusLabel.Text = $"Selected: {format.Width}x{format.Height}@{format.FramesPerSecond} {format.PixelFormat} | GPU: {gpu.Name}";

			_processor = new Ayla.FrameProcessor(gpu, width, height);

			_inputBitmap = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap16f = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_bitmap32f = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			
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
						_processor!.Process(grayData);

						fpsCounter++;

						var now = DateTime.Now;
						if ((now - lastSecond).TotalSeconds >= 0.1)
						{
							// Compute modes for display
							_processor.UpdateResults();

							// Update bitmaps
							UpdateBitmapFromProcessor(_bitmap16f!, _processor.GetResult16f, resultData);
							UpdateBitmapFromProcessor(_bitmap32f!, _processor.GetResult32f, resultData);

							double currentFps = fpsCounter / (now - lastSecond).TotalSeconds;
							MainThread.BeginInvokeOnMainThread(() => {
								StatusLabel.Text = $"FPS: {currentFps:F1}";
							});

							lastSecond = now;
							fpsCounter = 0;
						}

						MainThread.BeginInvokeOnMainThread(() =>
						{
							inputCanvasView.InvalidateSurface();
							mode16fCanvasView.InvalidateSurface();
							mode32fCanvasView.InvalidateSurface();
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

	private void UpdateBitmapFromProcessor(SKBitmap bitmap, Action<byte[]> getResult, byte[] buffer)
	{
		getResult(buffer);
		lock (bitmap)
		{
			unsafe
			{
				byte* ptr = (byte*)bitmap.GetPixels().ToPointer();
				int pixels = bitmap.Width * bitmap.Height;
				Parallel.For(0, pixels, i =>
				{
					byte val = buffer[i];
					ptr[i * 4] = val;
					ptr[i * 4 + 1] = val;
					ptr[i * 4 + 2] = val;
					ptr[i * 4 + 3] = 255;
				});
			}
		}
	}

	protected override void OnDisappearing()
	{
		base.OnDisappearing();
		_cts?.Cancel();
		_processor?.Dispose();
	}
}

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
			foreach (var f in formats)
			{
				Console.WriteLine($"[DEBUG_LOG] Device format: {f}");
			}
			if (formats.IsEmpty)
			{
				StatusLabel.Text = "No formats found for device.";
				return;
			}

			var format = formats.Head;
			// Log all available formats to see if we missed something
			foreach (var f in formats)
			{
				Console.WriteLine($"[DEBUG_LOG] Available Format: {f}");
			}
			
			// Prefer Gray8 if available, but FlashCap often gives YUY2 or RGB
			StatusLabel.Text = $"Selected: {format.Width}x{format.Height}@{format.FramesPerSecond} {format.PixelFormat}";
			
			int width = format.Width;
			int height = format.Height;
			double fps = format.FramesPerSecond;
			
			// To achieve a 60-second window at high FPS without using massive VRAM,
			// we sample the video stream.
			// The user has 10GB free VRAM. 4K frame is ~8.8MB.
			// Histogram (uint16) for 4K is ~4.5GB.
			// 10 FPS for 60s = 600 frames = ~5.3GB.
			// Total ~9.8GB. This should fit.
			int targetSamplingFps = 10;
			int sampleRate = (int)Math.Max(1.0, fps / (double)targetSamplingFps); 
			int windowSize = (int)(60.0 * fps / sampleRate);
			
			// Ensure windowSize doesn't exceed 65535 because GPU uses uint16 counters
			if (windowSize > 65535)
			{
				windowSize = 65535;
				sampleRate = (int)Math.Ceiling(60.0 * fps / 65535.0);
			}

			var gpu = Ayla.GPU.GPU.gpu;
			StatusLabel.Text = $"Selected: {format.Width}x{format.Height}@{format.FramesPerSecond} {format.PixelFormat} | GPU: {gpu.Name}";
			
			_slidingWindow = new Ayla.GPU.SlidingWindowMode(gpu, width, height, windowSize);
			_inputBuffer = gpu.Allocate1D<byte>(width * height);
			_inputBitmap = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			_processedBitmap = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Premul);
			
			// Reuse buffers to avoid allocations in the loop
			byte[] grayData = new byte[width * height];
			byte[] resultData = new byte[width * height];

			// Fill with red/blue to see if it's being cleared/drawn
			using (var canvas = new SKCanvas(_inputBitmap)) canvas.Clear(SKColors.Red);
			using (var canvas = new SKCanvas(_processedBitmap)) canvas.Clear(SKColors.Blue);

			_cts = new CancellationTokenSource();
			var token = _cts.Token;
			var enumerable = Ayla.Capture.stream(device, format);

			// Producer loop: keep only the latest frame
			_ = Task.Run(async () =>
			{
				try
				{
					MainThread.BeginInvokeOnMainThread(() => StatusLabel.Text += " | Producer Starting");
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
					MainThread.BeginInvokeOnMainThread(() => StatusLabel.Text += " | Consumer Started");
					while (!token.IsCancellationRequested)
					{
						var frameData = Interlocked.Exchange(ref _latestFrame, null);
						if (frameData == null)
						{
							Thread.Sleep(1);
							continue;
						}

						// Decode everything into grayscale byte array
						bool decoded = false;
						
						// Try SkiaSharp decoding (for JPEG/PNG etc)
						try
						{
							using var stream = new MemoryStream(frameData);
							using var codec = SKCodec.Create(stream, out var result);
							if (codec != null)
							{
								var info = new SKImageInfo(width, height, SKColorType.Gray8);
								using var tempBitmap = new SKBitmap(info);
								var decodeResult = codec.GetPixels(tempBitmap.Info, tempBitmap.GetPixels());
								
								if (decodeResult != SKCodecResult.Success && decodeResult != SKCodecResult.IncompleteInput)
								{
									// Try Rgba8888 as fallback for decoding
									var infoRgba = new SKImageInfo(width, height, SKColorType.Rgba8888);
									using var tempBitmapRgba = new SKBitmap(infoRgba);
									decodeResult = codec.GetPixels(tempBitmapRgba.Info, tempBitmapRgba.GetPixels());
									
									if (decodeResult == SKCodecResult.Success || decodeResult == SKCodecResult.IncompleteInput)
									{
										var pixels = tempBitmapRgba.Bytes;
										Parallel.For(0, width * height, i =>
										{
											grayData[i] = (byte)((pixels[i * 4] + pixels[i * 4 + 1] + pixels[i * 4 + 2]) / 3);
										});
										decoded = true;
									}
								}
								else
								{
									var pixels = tempBitmap.Bytes;
									int toCopy = Math.Min(pixels.Length, grayData.Length);
									Buffer.BlockCopy(pixels, 0, grayData, 0, toCopy);
									decoded = true;
								}

								if (!decoded)
								{
									string msg = $"SKCodec.GetPixels failed: {decodeResult}";
									Console.WriteLine($"[DEBUG_LOG] {msg}");
									MainThread.BeginInvokeOnMainThread(() => StatusLabel.Text = msg);
								}
							}
							else
							{
								string msg = $"SKCodec.Create failed: {result} for {frameData.Length} bytes";
								Console.WriteLine($"[DEBUG_LOG] {msg}");
								MainThread.BeginInvokeOnMainThread(() => StatusLabel.Text = msg);
							}
						}
						catch (Exception ex)
						{
							Console.WriteLine($"[DEBUG_LOG] SKCodec Exception: {ex.Message}");
						}

						// Fallback to manual decoding for common raw formats
						if (!decoded)
						{
							if (frameData.Length == width * height * 2) // Likely YUY2
							{
								Parallel.For(0, width * height, i =>
								{
									grayData[i] = frameData[i * 2]; // Y0 U0 Y1 V0 -> Y0 Y1...
								});
								decoded = true;
							}
							else if (frameData.Length == width * height * 3) // Likely RGB24
							{
								Parallel.For(0, width * height, i =>
								{
									grayData[i] = (byte)((frameData[i * 3] + frameData[i * 3 + 1] + frameData[i * 3 + 2]) / 3);
								});
								decoded = true;
							}
							else if (frameData.Length == width * height * 4) // Likely ARGB32 or RGB32
							{
								Parallel.For(0, width * height, i =>
								{
									grayData[i] = (byte)((frameData[i * 4] + frameData[i * 4 + 1] + frameData[i * 4 + 2]) / 3);
								});
								decoded = true;
							}
							else if (frameData.Length == width * height) // Already Gray8?
							{
								Buffer.BlockCopy(frameData, 0, grayData, 0, width * height);
								decoded = true;
							}
						}

						if (!decoded)
						{
							MainThread.BeginInvokeOnMainThread(() => StatusLabel.Text = $"Unknown Format: {frameData.Length} bytes for {width}x{height}");
							continue;
						}

						_inputBuffer.CopyFromCPU(grayData);
						var frameView = new ArrayView2D<byte, Stride2D.DenseX>(_inputBuffer.View, new LongIndex2D(width, height), new Stride2D.DenseX());

						// Copy input to its bitmap
						lock (_inputBitmap)
						{
							unsafe
							{
								byte* ptr = (byte*)_inputBitmap.GetPixels().ToPointer();
								Parallel.For(0, width * height, i =>
								{
									byte val = grayData[i];
									ptr[i * 4] = val;     // R
									ptr[i * 4 + 1] = val; // G
									ptr[i * 4 + 2] = val; // B
									ptr[i * 4 + 3] = 255; // A
								});
							}
						}
						
						// Only update the sliding window at the sampling rate
						ILGPU.Runtime.ArrayView2D<byte, ILGPU.Stride2D.DenseX> resultView;
						if (_frameCount % sampleRate == 0)
						{
							resultView = _slidingWindow.ProcessFrame(frameView);
						}
						else
						{
							resultView = _slidingWindow.ResultView;
						}
						
						_frameCount++;
						var now = DateTime.Now;
						var elapsed = now - _lastFpsUpdate;
						if (elapsed.TotalSeconds >= 1.0)
						{
							double currentFps = (_frameCount - _lastFrameCount) / elapsed.TotalSeconds;
							_lastFpsUpdate = now;
							_lastFrameCount = _frameCount;
							bool isFilled = _slidingWindow.IsWindowFilled;
							int currentIdx = _slidingWindow.CurrentFrameIndex;
							MainThread.BeginInvokeOnMainThread(() =>
							{
								string windowStatus = isFilled ? "Full" : $"Filling ({currentIdx}/{windowSize})";
								StatusLabel.Text = $"Capturing from {device.Name} ({width}x{height} @ {currentFps:F1} FPS) - Window: {windowStatus} (60s @ 1/{sampleRate}) - Total Frames: {_frameCount}";
							});
						}

						// Copy back to processed bitmap
						lock (_processedBitmap)
						{
							resultView.BaseView.CopyToCPU(resultData);

							// Diagnostic: Check if we have any non-zero data
							if (_frameCount % 60 == 0)
							{
								long sum = 0;
								for (int i = 0; i < resultData.Length; i++) sum += resultData[i];
								Console.WriteLine($"[DEBUG_LOG] Frame {_frameCount}: Result sum = {sum}, Window Filled: {_slidingWindow.IsWindowFilled}, Index: {_slidingWindow.CurrentFrameIndex}");
							}

							unsafe
							{
								byte* ptr = (byte*)_processedBitmap.GetPixels().ToPointer();
								Parallel.For(0, width * height, i =>
								{
									byte val = resultData[i];
									ptr[i * 4] = val;     // R
									ptr[i * 4 + 1] = val; // G
									ptr[i * 4 + 2] = val; // B
									ptr[i * 4 + 3] = 255; // A
								});
							}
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

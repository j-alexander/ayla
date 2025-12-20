namespace Ayla.View;

public partial class App : Application
{
	public App()
	{
		InitializeComponent();
	}

	protected override Window CreateWindow(IActivationState? activationState)
	{
		var window = new Window(new AppShell());

		var displayInfo = DeviceDisplay.MainDisplayInfo;
		
		// In MAUI, window dimensions are often in device-independent pixels (DIPs)
		// but displayInfo.Width/Height are in physical pixels.
		double screenWidth = displayInfo.Width / displayInfo.Density;
		double screenHeight = displayInfo.Height / displayInfo.Density;

		window.Width = screenWidth * 2.0 / 3.0;
		window.Height = screenHeight;
		window.X = screenWidth / 3.0;
		window.Y = 0;

		return window;
	}
}
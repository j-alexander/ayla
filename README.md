# ayla
experimentation with computer vision

## Development on macOS

To build and run this project on macOS, you need:

1. **Xcode**: Install Xcode from the App Store or Apple Developer site.
2. **Xcode Initialization**: Run the following command in your terminal to ensure the build tools are correctly initialized:
   ```bash
   sudo xcodebuild -runFirstLaunch
   ```
3. **.NET MAUI Workload**: Install the MAUI workload using the .NET CLI:
   ```bash
   dotnet workload install maui
   ```

## Building

```bash
dotnet build Ayla.sln
```

## Running Tests

```bash
dotnet test Ayla.Tests/Ayla.Tests.fsproj
```

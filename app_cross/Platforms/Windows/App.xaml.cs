using Microsoft.UI.Xaml;
using ScreenStressPredictor.Maui;

namespace ScreenStressPredictor.Maui.WinUI;

public partial class App : MauiWinUIApplication
{
    public App()
    {
        this.InitializeComponent();
    }

    protected override MauiApp CreateMauiApp() => MauiProgram.CreateMauiApp();
}
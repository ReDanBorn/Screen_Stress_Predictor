using Microsoft.Extensions.DependencyInjection;
using ScreenStressPredictor.Maui;   // ← добавить

namespace ScreenStressPredictor.Maui;

public partial class App : Application
{
    public App()
    {
        InitializeComponent();
    }

    protected override Window CreateWindow(IActivationState? activationState)
    {
        return new Window(new AppShell());
    }
}
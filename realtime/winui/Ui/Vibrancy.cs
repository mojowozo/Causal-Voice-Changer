// macOS-inspired vibrancy ("smart blending") for WinUI 3 surfaces and foregrounds.
//
// Stock DesktopAcrylicBackdrop and in-app AcrylicBrush flatten blurred colors toward neutral gray
// using high LuminosityOpacity, and NavigationView paints flat neutral-gray selection pills and
// uniform text on top. Here we:
//   1. Lower LuminosityOpacity on DesktopAcrylicController and in-app AcrylicBrush (with a faint
//      system-accent temperature) so color and brightness from behind the blur survive.
//   2. Replace flat gray pills, borders, and muted labels with chroma-preserving translucent
//      brushes (plusLighter-style top-lit additive lift in dark mode, plusDarker-style etched
//      recess in light mode) and 1px directional specular borders.

using System.Numerics;
using Microsoft.UI.Composition;
using Microsoft.UI.Composition.SystemBackdrops;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.Foundation;
using Windows.UI;
using Windows.UI.ViewManagement;

namespace CausalVC.Realtime.Ui;

sealed class VibrantDesktopBackdrop : SystemBackdrop
{
    readonly UISettings _uiSettings;
    DesktopAcrylicController? _controller;
    ICompositionSupportsSystemBackdrop? _target;
    XamlRoot? _xamlRoot;

    public VibrantDesktopBackdrop(UISettings uiSettings) => _uiSettings = uiSettings;

    protected override void OnTargetConnected(ICompositionSupportsSystemBackdrop connectedTarget, XamlRoot xamlRoot)
    {
        base.OnTargetConnected(connectedTarget, xamlRoot);
        _target = connectedTarget;
        _xamlRoot = xamlRoot;
        _controller = new DesktopAcrylicController();
        var config = GetDefaultSystemBackdropConfiguration(connectedTarget, xamlRoot);
        ApplyMaterial(_controller, config, xamlRoot);
        _controller.AddSystemBackdropTarget(connectedTarget);
        _controller.SetSystemBackdropConfiguration(config);
    }

    protected override void OnTargetDisconnected(ICompositionSupportsSystemBackdrop disconnectedTarget)
    {
        base.OnTargetDisconnected(disconnectedTarget);
        _target = null;
        _xamlRoot = null;
        if (_controller is not null)
        {
            _controller.RemoveSystemBackdropTarget(disconnectedTarget);
            _controller.Dispose();
            _controller = null;
        }
    }

    protected override void OnDefaultSystemBackdropConfigurationChanged(
        ICompositionSupportsSystemBackdrop target,
        XamlRoot xamlRoot)
    {
        base.OnDefaultSystemBackdropConfigurationChanged(target, xamlRoot);
        if (_controller is not null)
        {
            var config = GetDefaultSystemBackdropConfiguration(target, xamlRoot);
            ApplyMaterial(_controller, config, xamlRoot);
        }
    }

    public void Refresh()
    {
        if (_controller is not null && _target is not null && _xamlRoot is not null)
        {
            var config = GetDefaultSystemBackdropConfiguration(_target, _xamlRoot);
            ApplyMaterial(_controller, config, _xamlRoot);
        }
    }

    void ApplyMaterial(DesktopAcrylicController controller, SystemBackdropConfiguration config, XamlRoot xamlRoot)
    {
        if (config.IsHighContrast)
        {
            controller.ResetProperties();
            return;
        }

        bool dark = config.Theme switch
        {
            SystemBackdropTheme.Dark => true,
            SystemBackdropTheme.Light => false,
            _ => xamlRoot.Content is FrameworkElement fe
                ? fe.ActualTheme != ElementTheme.Light &&
                  (fe.ActualTheme == ElementTheme.Dark || Application.Current.RequestedTheme == ApplicationTheme.Dark)
                : Application.Current.RequestedTheme == ApplicationTheme.Dark,
        };

        Color accent = SafeGetColor(_uiSettings, UIColorType.Accent, Color.FromArgb(255, 96, 165, 250));
        if (dark)
        {
            controller.TintColor = VibrancyMath.Mix(Color.FromArgb(255, 0x1B, 0x1D, 0x22), accent, 0.08);
            controller.FallbackColor = VibrancyMath.Mix(Color.FromArgb(255, 0x1E, 0x20, 0x25), accent, 0.05);
            controller.TintOpacity = 0.52f;
            controller.LuminosityOpacity = 0.72f;
        }
        else
        {
            controller.TintColor = VibrancyMath.Mix(Color.FromArgb(255, 0xF4, 0xF5, 0xF8), accent, 0.06);
            controller.FallbackColor = VibrancyMath.Mix(Color.FromArgb(255, 0xF2, 0xF3, 0xF6), accent, 0.04);
            controller.TintOpacity = 0.54f;
            controller.LuminosityOpacity = 0.76f;
        }
    }

    internal static Color SafeGetColor(UISettings settings, UIColorType kind, Color fallback)
    {
        try { return settings.GetColorValue(kind); }
        catch { return fallback; }
    }
}

static class VibrancyMath
{
    public static Color Mix(Color a, Color b, double t)
    {
        t = Math.Clamp(t, 0.0, 1.0);
        return Color.FromArgb(
            (byte)Math.Clamp(Math.Round(a.A + (b.A - a.A) * t), 0, 255),
            (byte)Math.Clamp(Math.Round(a.R + (b.R - a.R) * t), 0, 255),
            (byte)Math.Clamp(Math.Round(a.G + (b.G - a.G) * t), 0, 255),
            (byte)Math.Clamp(Math.Round(a.B + (b.B - a.B) * t), 0, 255));
    }

    public static Color WithAlpha(Color c, double alpha) =>
        Color.FromArgb((byte)Math.Clamp(Math.Round(alpha * 255.0), 0, 255), c.R, c.G, c.B);

    public static (GradientStop Top, GradientStop Bottom, LinearGradientBrush Brush) VerticalBrush()
    {
        var top = new GradientStop { Offset = 0.0 };
        var bottom = new GradientStop { Offset = 1.0 };
        var stops = new GradientStopCollection();
        stops.Add(top);
        stops.Add(bottom);
        return (top, bottom, new LinearGradientBrush(stops, 90.0));
    }
}

sealed class WindowVibrancy
{
    static readonly string[] NavResourceKeys =
    [
        "NavigationViewItemForeground",
        "NavigationViewItemHeaderForeground",
        "NavigationViewItemForegroundPointerOver",
        "NavigationViewItemForegroundPressed",
        "NavigationViewItemForegroundSelected",
        "NavigationViewItemForegroundSelectedPointerOver",
        "NavigationViewItemForegroundSelectedPressed",
        "NavigationViewItemBackgroundSelected",
        "NavigationViewItemBackgroundSelectedPointerOver",
        "NavigationViewItemBackgroundSelectedPressed",
        "NavigationViewItemBackgroundPointerOver",
        "NavigationViewItemBackgroundPressed",
        "NavigationViewContentBackground",
        "NavigationViewContentGridBorderBrush",
    ];

    readonly FrameworkElement _root;
    readonly NavigationView _nav;
    readonly TextBlock _titleBarText;
    readonly DispatcherQueue _ui;
    readonly UISettings _uiSettings = new();
    readonly AccessibilitySettings _accessibility = new();
    readonly VibrantDesktopBackdrop? _backdrop;

    readonly SolidColorBrush _navMutedFg = new();
    readonly SolidColorBrush _navHoverFg = new();
    readonly SolidColorBrush _navActiveFg = new();
    readonly SolidColorBrush _navContentBg = new();
    readonly (GradientStop Top, GradientStop Bottom, LinearGradientBrush Brush) _navSelectedBg = VibrancyMath.VerticalBrush();
    readonly (GradientStop Top, GradientStop Bottom, LinearGradientBrush Brush) _navSelectedHoverBg = VibrancyMath.VerticalBrush();
    readonly (GradientStop Top, GradientStop Bottom, LinearGradientBrush Brush) _navSelectedPressedBg = VibrancyMath.VerticalBrush();
    readonly (GradientStop Top, GradientStop Bottom, LinearGradientBrush Brush) _navHoverBg = VibrancyMath.VerticalBrush();
    readonly (GradientStop Top, GradientStop Bottom, LinearGradientBrush Brush) _navPressedBg = VibrancyMath.VerticalBrush();
    readonly (GradientStop Top, GradientStop Bottom, LinearGradientBrush Brush) _navContentBorder = VibrancyMath.VerticalBrush();
    bool _navResourcesInstalled;

    WindowVibrancy(
        Window window,
        FrameworkElement root,
        NavigationView nav,
        TextBlock titleBarText,
        Border controlBarHost)
    {
        _root = root;
        _nav = nav;
        _titleBarText = titleBarText;
        _ui = window.DispatcherQueue;

        if (DesktopAcrylicController.IsSupported())
        {
            _backdrop = new VibrantDesktopBackdrop(_uiSettings);
            window.SystemBackdrop = _backdrop;
        }
        else if (MicaController.IsSupported())
        {
            window.SystemBackdrop = new MicaBackdrop();
        }

        controlBarHost.Translation = new Vector3(0, 0, 24);
        controlBarHost.Shadow = new ThemeShadow();

        Refresh();

        _root.ActualThemeChanged += (_, _) => Refresh();
        // High contrast turning on or off changes the system colors, so this also catches it.
        // (Not AccessibilitySettings.HighContrastChanged: it never fires in a desktop app, and on
        // Windows 10 subscribing to it throws "Element not found", so the window never opened.)
        TypedEventHandler<UISettings, object> onColors = (_, _) => _ui.TryEnqueue(Refresh);
        _uiSettings.ColorValuesChanged += onColors;
        window.Closed += (_, _) =>
        {
            _uiSettings.ColorValuesChanged -= onColors;
        };
    }

    public static WindowVibrancy Attach(
        Window window,
        FrameworkElement root,
        NavigationView nav,
        TextBlock titleBarText,
        Border controlBarHost) =>
        new(window, root, nav, titleBarText, controlBarHost);

    /// If even reading the setting fails, the normal look is drawn rather than no window.
    bool HighContrast()
    {
        try { return _accessibility.HighContrast; }
        catch { return false; }
    }

    bool IsDark() => _root.ActualTheme switch
    {
        ElementTheme.Dark => true,
        ElementTheme.Light => false,
        _ => Application.Current.RequestedTheme == ApplicationTheme.Dark,
    };

    void InstallNavResources()
    {
        if (_navResourcesInstalled) return;
        _nav.Resources["NavigationViewItemForeground"] = _navMutedFg;
        _nav.Resources["NavigationViewItemHeaderForeground"] = _navMutedFg;
        _nav.Resources["NavigationViewItemForegroundPointerOver"] = _navHoverFg;
        _nav.Resources["NavigationViewItemForegroundPressed"] = _navMutedFg;
        _nav.Resources["NavigationViewItemForegroundSelected"] = _navActiveFg;
        _nav.Resources["NavigationViewItemForegroundSelectedPointerOver"] = _navActiveFg;
        _nav.Resources["NavigationViewItemForegroundSelectedPressed"] = _navHoverFg;
        _nav.Resources["NavigationViewItemBackgroundSelected"] = _navSelectedBg.Brush;
        _nav.Resources["NavigationViewItemBackgroundSelectedPointerOver"] = _navSelectedHoverBg.Brush;
        _nav.Resources["NavigationViewItemBackgroundSelectedPressed"] = _navSelectedPressedBg.Brush;
        _nav.Resources["NavigationViewItemBackgroundPointerOver"] = _navHoverBg.Brush;
        _nav.Resources["NavigationViewItemBackgroundPressed"] = _navPressedBg.Brush;
        _nav.Resources["NavigationViewContentBackground"] = _navContentBg;
        _nav.Resources["NavigationViewContentGridBorderBrush"] = _navContentBorder.Brush;
        _navResourcesInstalled = true;
    }

    void ClearNavResources()
    {
        if (!_navResourcesInstalled) return;
        foreach (var key in NavResourceKeys) _nav.Resources.Remove(key);
        _navResourcesInstalled = false;
    }

    void Refresh()
    {
        _backdrop?.Refresh();

        var resources = Application.Current.Resources;
        if (HighContrast())
        {
            ClearNavResources();
            Color windowBg = VibrantDesktopBackdrop.SafeGetColor(_uiSettings, UIColorType.Background, Color.FromArgb(255, 0, 0, 0));
            Color windowFg = VibrantDesktopBackdrop.SafeGetColor(_uiSettings, UIColorType.Foreground, Color.FromArgb(255, 255, 255, 255));
            _titleBarText.Foreground = new SolidColorBrush(windowFg);
            SetGradient(resources, "VibrantCardBackgroundBrush", windowBg, windowBg);
            SetGradient(resources, "VibrantCardBorderBrush", windowFg, windowFg);
            SetSolid(resources, "VibrantDividerBrush", windowFg);
            SetSolid(resources, "VibrantSectionTitleBrush", windowFg);
            SetSolid(resources, "VibrantSecondaryTextBrush", windowFg);
            SetAcrylic(resources, "VibrantGlassAcrylicBrush", windowBg, 1.0, 1.0, windowBg);
            SetGradient(resources, "VibrantGlassBorderBrush", windowFg, windowFg);
            return;
        }

        InstallNavResources();
        _titleBarText.Foreground = _navMutedFg;

        bool dark = IsDark();
        Color accent = VibrantDesktopBackdrop.SafeGetColor(
            _uiSettings,
            dark ? UIColorType.AccentLight2 : UIColorType.AccentDark1,
            Color.FromArgb(255, 96, 165, 250));
        Color baseAccent = VibrantDesktopBackdrop.SafeGetColor(
            _uiSettings,
            UIColorType.Accent,
            Color.FromArgb(255, 59, 130, 246));

        if (dark)
        {
            Color white = Color.FromArgb(255, 255, 255, 255);
            Color pillLight = VibrancyMath.Mix(white, accent, 0.20);
            Color pillBody = VibrancyMath.Mix(white, baseAccent, 0.16);

            // Sidebar foregrounds & etched plusLighter selection/hover pills
            _navMutedFg.Color = VibrancyMath.WithAlpha(VibrancyMath.Mix(white, accent, 0.10), 0.74);
            _navHoverFg.Color = VibrancyMath.WithAlpha(VibrancyMath.Mix(white, accent, 0.08), 0.92);
            _navActiveFg.Color = VibrancyMath.Mix(white, accent, 0.14);

            SetStops(_navSelectedBg, VibrancyMath.WithAlpha(pillLight, 0.155), VibrancyMath.WithAlpha(pillBody, 0.090));
            SetStops(_navSelectedHoverBg, VibrancyMath.WithAlpha(pillLight, 0.195), VibrancyMath.WithAlpha(pillBody, 0.120));
            SetStops(_navSelectedPressedBg, VibrancyMath.WithAlpha(pillLight, 0.120), VibrancyMath.WithAlpha(pillBody, 0.075));
            SetStops(_navHoverBg, VibrancyMath.WithAlpha(pillLight, 0.090), VibrancyMath.WithAlpha(pillBody, 0.050));
            SetStops(_navPressedBg, VibrancyMath.WithAlpha(pillLight, 0.065), VibrancyMath.WithAlpha(pillBody, 0.038));

            _navContentBg.Color = VibrancyMath.WithAlpha(
                VibrancyMath.Mix(Color.FromArgb(255, 0x20, 0x22, 0x27), baseAccent, 0.05),
                0.52);
            SetStops(
                _navContentBorder,
                VibrancyMath.WithAlpha(pillLight, 0.16),
                VibrancyMath.WithAlpha(pillBody, 0.06));

            // Page cards, section labels, muted descriptions, and floating glass control bar
            Color cardSurface = VibrancyMath.Mix(Color.FromArgb(255, 0x2B, 0x2E, 0x35), baseAccent, 0.05);
            SetGradient(
                resources,
                "VibrantCardBackgroundBrush",
                VibrancyMath.WithAlpha(VibrancyMath.Mix(cardSurface, white, 0.06), 0.62),
                VibrancyMath.WithAlpha(cardSurface, 0.52));
            SetGradient(
                resources,
                "VibrantCardBorderBrush",
                VibrancyMath.WithAlpha(pillLight, 0.16),
                VibrancyMath.WithAlpha(white, 0.055));
            SetSolid(resources, "VibrantDividerBrush", VibrancyMath.WithAlpha(pillBody, 0.085));
            SetSolid(resources, "VibrantSectionTitleBrush", VibrancyMath.WithAlpha(VibrancyMath.Mix(white, accent, 0.14), 0.88));
            SetSolid(resources, "VibrantSecondaryTextBrush", VibrancyMath.WithAlpha(VibrancyMath.Mix(white, accent, 0.09), 0.70));

            Color glassTint = VibrancyMath.Mix(Color.FromArgb(255, 0x20, 0x22, 0x28), baseAccent, 0.08);
            Color glassFallback = VibrancyMath.Mix(Color.FromArgb(255, 0x24, 0x27, 0x2E), baseAccent, 0.06);
            SetAcrylic(resources, "VibrantGlassAcrylicBrush", glassTint, 0.60, 0.68, glassFallback);
            SetGradient(
                resources,
                "VibrantGlassBorderBrush",
                VibrancyMath.WithAlpha(pillLight, 0.24),
                VibrancyMath.WithAlpha(pillBody, 0.09));
        }
        else
        {
            Color ink = Color.FromArgb(255, 0x10, 0x12, 0x16);
            Color white = Color.FromArgb(255, 255, 255, 255);
            Color pillInk = VibrancyMath.Mix(ink, baseAccent, 0.22);

            // Sidebar foregrounds & etched plusDarker selection/hover pills
            _navMutedFg.Color = VibrancyMath.WithAlpha(VibrancyMath.Mix(ink, accent, 0.12), 0.70);
            _navHoverFg.Color = VibrancyMath.WithAlpha(VibrancyMath.Mix(ink, accent, 0.10), 0.88);
            _navActiveFg.Color = VibrancyMath.Mix(ink, accent, 0.16);

            SetStops(_navSelectedBg, VibrancyMath.WithAlpha(pillInk, 0.065), VibrancyMath.WithAlpha(pillInk, 0.105));
            SetStops(_navSelectedHoverBg, VibrancyMath.WithAlpha(pillInk, 0.090), VibrancyMath.WithAlpha(pillInk, 0.135));
            SetStops(_navSelectedPressedBg, VibrancyMath.WithAlpha(pillInk, 0.055), VibrancyMath.WithAlpha(pillInk, 0.085));
            SetStops(_navHoverBg, VibrancyMath.WithAlpha(pillInk, 0.040), VibrancyMath.WithAlpha(pillInk, 0.065));
            SetStops(_navPressedBg, VibrancyMath.WithAlpha(pillInk, 0.030), VibrancyMath.WithAlpha(pillInk, 0.050));

            _navContentBg.Color = VibrancyMath.WithAlpha(
                VibrancyMath.Mix(white, baseAccent, 0.025),
                0.60);
            SetStops(
                _navContentBorder,
                VibrancyMath.WithAlpha(white, 0.72),
                VibrancyMath.WithAlpha(pillInk, 0.09));

            // Page cards, section labels, muted descriptions, and floating glass control bar
            SetGradient(
                resources,
                "VibrantCardBackgroundBrush",
                VibrancyMath.WithAlpha(white, 0.82),
                VibrancyMath.WithAlpha(VibrancyMath.Mix(white, baseAccent, 0.03), 0.70));
            SetGradient(
                resources,
                "VibrantCardBorderBrush",
                VibrancyMath.WithAlpha(pillInk, 0.07),
                VibrancyMath.WithAlpha(pillInk, 0.13));
            SetSolid(resources, "VibrantDividerBrush", VibrancyMath.WithAlpha(pillInk, 0.075));
            SetSolid(resources, "VibrantSectionTitleBrush", VibrancyMath.WithAlpha(VibrancyMath.Mix(ink, accent, 0.16), 0.86));
            SetSolid(resources, "VibrantSecondaryTextBrush", VibrancyMath.WithAlpha(VibrancyMath.Mix(ink, accent, 0.10), 0.66));

            Color glassTint = VibrancyMath.Mix(Color.FromArgb(255, 0xF8, 0xF9, 0xFC), baseAccent, 0.06);
            Color glassFallback = VibrancyMath.Mix(Color.FromArgb(255, 0xF3, 0xF4, 0xF8), baseAccent, 0.04);
            SetAcrylic(resources, "VibrantGlassAcrylicBrush", glassTint, 0.62, 0.74, glassFallback);
            SetGradient(
                resources,
                "VibrantGlassBorderBrush",
                VibrancyMath.WithAlpha(white, 0.85),
                VibrancyMath.WithAlpha(pillInk, 0.14));
        }
    }

    static void SetStops((GradientStop Top, GradientStop Bottom, LinearGradientBrush Brush) target, Color top, Color bottom)
    {
        target.Top.Color = top;
        target.Bottom.Color = bottom;
    }

    static void SetSolid(ResourceDictionary resources, string key, Color color)
    {
        if (resources.TryGetValue(key, out var obj) && obj is SolidColorBrush brush)
            brush.Color = color;
    }

    static void SetGradient(ResourceDictionary resources, string key, Color top, Color bottom)
    {
        if (resources.TryGetValue(key, out var obj) && obj is LinearGradientBrush brush && brush.GradientStops.Count >= 2)
        {
            brush.GradientStops[0].Color = top;
            brush.GradientStops[1].Color = bottom;
        }
    }

    static void SetAcrylic(
        ResourceDictionary resources,
        string key,
        Color tint,
        double tintOpacity,
        double luminosityOpacity,
        Color fallback)
    {
        if (resources.TryGetValue(key, out var obj) && obj is AcrylicBrush brush)
        {
            brush.TintColor = tint;
            brush.TintOpacity = tintOpacity;
            brush.TintLuminosityOpacity = luminosityOpacity;
            brush.FallbackColor = fallback;
        }
    }
}

// The monitor shortcut: a key combination registered with Windows (RegisterHotKey), so it works
// while another app is in front, as during a call or a game. It is saved by the engine as text
// ("Ctrl+Alt+M", setting monitor_hotkey in docs/engine-protocol.md).

using System.Runtime.InteropServices;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Windows.System;

namespace CausalVC.Realtime.Ui;

/// RegisterHotKey's modifier flags.
[Flags]
public enum HotkeyModifiers : uint { None = 0, Alt = 1, Ctrl = 2, Shift = 4, Win = 8 }

/// A key with its modifiers.
public readonly record struct Hotkey(HotkeyModifiers Modifiers, VirtualKey Key)
{
    static readonly (HotkeyModifiers Flag, string Name)[] ModifierNames =
        [(HotkeyModifiers.Ctrl, "Ctrl"), (HotkeyModifiers.Alt, "Alt"), (HotkeyModifiers.Shift, "Shift"), (HotkeyModifiers.Win, "Win")];

    /// The keys a shortcut can end in, by their saved names.
    static readonly Dictionary<VirtualKey, string> KeyNames = BuildKeyNames();

    static Dictionary<VirtualKey, string> BuildKeyNames()
    {
        var names = new Dictionary<VirtualKey, string>();
        for (var key = VirtualKey.A; key <= VirtualKey.Z; key++) names[key] = key.ToString();
        for (int digit = 0; digit <= 9; digit++)
        {
            names[VirtualKey.Number0 + digit] = digit.ToString();
            names[VirtualKey.NumberPad0 + digit] = $"Numpad{digit}";
        }
        for (int number = 1; number <= 24; number++) names[VirtualKey.F1 + (number - 1)] = $"F{number}";
        names[VirtualKey.Add] = "NumpadAdd";
        names[VirtualKey.Subtract] = "NumpadSubtract";
        names[VirtualKey.Multiply] = "NumpadMultiply";
        names[VirtualKey.Divide] = "NumpadDivide";
        names[VirtualKey.Decimal] = "NumpadDecimal";
        names[VirtualKey.Pause] = "Pause";
        names[VirtualKey.Scroll] = "ScrollLock";
        names[VirtualKey.Insert] = "Insert";
        names[VirtualKey.Home] = "Home";
        names[VirtualKey.End] = "End";
        names[VirtualKey.PageUp] = "PageUp";
        names[VirtualKey.PageDown] = "PageDown";
        return names;
    }

    /// Keys that can be a shortcut on their own: nobody types them, so taking them from every
    /// other app costs nothing (F13-F24 suit a macro pad or stream deck).
    public bool NeedsModifier => !(Key is >= VirtualKey.F1 and <= VirtualKey.F24 or VirtualKey.Pause or VirtualKey.Scroll);

    public bool IsSupported => KeyNames.ContainsKey(Key);

    public bool IsValid => IsSupported && (Modifiers != HotkeyModifiers.None || !NeedsModifier);

    /// "Ctrl+Alt+M", as saved.
    public override string ToString() => Join("+");

    /// "Ctrl + Alt + M", as shown.
    public string Display => Join(" + ");

    string Join(string separator)
    {
        var modifiers = Modifiers;
        var parts = ModifierNames.Where(m => modifiers.HasFlag(m.Flag)).Select(m => m.Name).ToList();
        parts.Add(KeyNames.TryGetValue(Key, out var name) ? name : Key.ToString());
        return string.Join(separator, parts);
    }

    /// Modifiers held, as shown while a shortcut is being pressed ("Ctrl + Alt + …").
    public static string DisplayModifiers(HotkeyModifiers modifiers) =>
        string.Join(" + ", ModifierNames.Where(m => modifiers.HasFlag(m.Flag)).Select(m => m.Name).Append("…"));

    /// The saved text back as a shortcut; null for none or text this version does not know.
    public static Hotkey? Parse(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return null;
        var parts = text.Split('+', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0) return null;
        var modifiers = HotkeyModifiers.None;
        foreach (var part in parts[..^1])
        {
            var flag = part.ToLowerInvariant() switch
            {
                "ctrl" or "control" => HotkeyModifiers.Ctrl,
                "alt" => HotkeyModifiers.Alt,
                "shift" => HotkeyModifiers.Shift,
                "win" or "windows" or "super" => HotkeyModifiers.Win,
                _ => (HotkeyModifiers?)null,
            };
            if (flag is null) return null;
            modifiers |= flag.Value;
        }
        var key = KeyNames.FirstOrDefault(pair => string.Equals(pair.Value, parts[^1], StringComparison.OrdinalIgnoreCase)).Key;
        var hotkey = new Hotkey(modifiers, key);
        return key != VirtualKey.None && hotkey.IsValid ? hotkey : null;
    }

    /// The modifier keys held right now.
    public static HotkeyModifiers HeldModifiers()
    {
        var held = HotkeyModifiers.None;
        if (IsDown(VirtualKey.Control)) held |= HotkeyModifiers.Ctrl;
        if (IsDown(VirtualKey.Menu)) held |= HotkeyModifiers.Alt;
        if (IsDown(VirtualKey.Shift)) held |= HotkeyModifiers.Shift;
        if (IsDown(VirtualKey.LeftWindows) || IsDown(VirtualKey.RightWindows)) held |= HotkeyModifiers.Win;
        return held;
    }

    public static bool IsModifierKey(VirtualKey key) => key is VirtualKey.Control or VirtualKey.LeftControl
        or VirtualKey.RightControl or VirtualKey.Menu or VirtualKey.LeftMenu or VirtualKey.RightMenu
        or VirtualKey.Shift or VirtualKey.LeftShift or VirtualKey.RightShift or VirtualKey.LeftWindows
        or VirtualKey.RightWindows;

    static bool IsDown(VirtualKey key) => (GetKeyState((int)key) & 0x8000) != 0;

    [DllImport("user32.dll")]
    static extern short GetKeyState(int virtualKey);
}

/// One shortcut registered for a window; Pressed runs on the window's thread when it is pressed,
/// whichever app is in front.
public sealed class GlobalHotkey : IDisposable
{
    const int HotkeyId = 0x4356;
    const uint WmHotkey = 0x0312;
    const uint ModNoRepeat = 0x4000;
    const int GwlpWndProc = -4;

    readonly nint _hwnd;
    // Kept in fields: Windows calls the procedure for as long as the window has it.
    readonly WndProc _proc;
    readonly nint _procPointer;
    /// The window's own procedure, which gets every message but the shortcut's.
    readonly nint _previous;
    readonly Action _pressed;
    bool _registered;
    bool _disposed;

    public GlobalHotkey(nint hwnd, Action pressed)
    {
        _hwnd = hwnd;
        _pressed = pressed;
        _proc = WindowProc;
        _procPointer = Marshal.GetFunctionPointerForDelegate(_proc);
        _previous = SetWindowLongPtrW(hwnd, GwlpWndProc, _procPointer);
    }

    /// The shortcut registered now, or null.
    public Hotkey? Current { get; private set; }

    /// Register this shortcut in place of the last one (null: none). False when it could not be,
    /// as when another app already has it.
    public bool Set(Hotkey? hotkey)
    {
        Clear();
        if (hotkey is not { } key || _disposed) return true;
        _registered = RegisterHotKey(_hwnd, HotkeyId, (uint)key.Modifiers | ModNoRepeat, (uint)key.Key);
        if (_registered) Current = key;
        return _registered;
    }

    public void Clear()
    {
        if (_registered) UnregisterHotKey(_hwnd, HotkeyId);
        _registered = false;
        Current = null;
    }

    nint WindowProc(nint hwnd, uint message, nint wParam, nint lParam)
    {
        if (message == WmHotkey && wParam == HotkeyId)
        {
            _pressed();
            return 0;
        }
        return CallWindowProcW(_previous, hwnd, message, wParam, lParam);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Clear();
        // Give the window its procedure back, unless something replaced ours since (it calls ours).
        if (_previous != 0 && GetWindowLongPtrW(_hwnd, GwlpWndProc) == _procPointer)
            SetWindowLongPtrW(_hwnd, GwlpWndProc, _previous);
    }

    delegate nint WndProc(nint hwnd, uint message, nint wParam, nint lParam);

    [DllImport("user32.dll", SetLastError = true)]
    static extern bool RegisterHotKey(nint hwnd, int id, uint modifiers, uint virtualKey);

    [DllImport("user32.dll")]
    static extern bool UnregisterHotKey(nint hwnd, int id);

    // The app is 64-bit only (win-x64), where these are real exports of user32.
    [DllImport("user32.dll")]
    static extern nint SetWindowLongPtrW(nint hwnd, int index, nint value);

    [DllImport("user32.dll")]
    static extern nint GetWindowLongPtrW(nint hwnd, int index);

    [DllImport("user32.dll")]
    static extern nint CallWindowProcW(nint previous, nint hwnd, uint message, nint wParam, nint lParam);
}

/// Asks for a new shortcut: the keys pressed while it is open are shown, and Save keeps them.
public static class HotkeyDialog
{
    /// Changed is false when cancelled; otherwise Hotkey is the new shortcut, or null to remove it.
    public static async Task<(bool Changed, Hotkey? Hotkey)> ShowAsync(XamlRoot root, Hotkey? current)
    {
        Hotkey? captured = current;
        var keys = new TextBlock
        {
            Text = current?.Display ?? S.HotkeyWaiting,
            Style = Build.Style("SubtitleTextBlockStyle"),
            HorizontalAlignment = HorizontalAlignment.Center,
        };
        var problem = Build.Caption("");
        problem.Visibility = Visibility.Collapsed;
        var field = new Border
        {
            Style = Build.Style("SettingsCardStyle"),
            Padding = new Thickness(16, 20, 16, 20),
            MinWidth = 320,
            Child = keys,
        };
        var dialog = new ContentDialog
        {
            XamlRoot = root,
            Title = S.HotkeyDialogTitle,
            Content = new StackPanel { Spacing = 12, Children = { Build.Text(S.HotkeyDialogBody), field, problem } },
            PrimaryButtonText = S.HotkeySave,
            SecondaryButtonText = current is null ? "" : S.HotkeyRemove,
            CloseButtonText = S.Cancel,
            DefaultButton = ContentDialogButton.Primary,
            IsPrimaryButtonEnabled = captured is not null,
        };

        void ShowProblem(string? text)
        {
            problem.Text = text ?? "";
            problem.Visibility = text is null ? Visibility.Collapsed : Visibility.Visible;
        }

        dialog.PreviewKeyDown += (_, args) =>
        {
            var held = Hotkey.HeldModifiers();
            // Escape cancels, Tab moves between the buttons and Enter saves, as in any dialog.
            if (held == HotkeyModifiers.None && args.Key is VirtualKey.Escape or VirtualKey.Tab or VirtualKey.Enter) return;
            args.Handled = true;
            if (Hotkey.IsModifierKey(args.Key))
            {
                keys.Text = Hotkey.DisplayModifiers(held);
                return;
            }
            var pressed = new Hotkey(held, args.Key);
            if (!pressed.IsSupported) ShowProblem(S.HotkeyUnsupported);
            else if (!pressed.IsValid) ShowProblem(S.HotkeyNeedsModifier);
            else
            {
                ShowProblem(null);
                captured = pressed;
                dialog.IsPrimaryButtonEnabled = true;
            }
            keys.Text = captured?.Display ?? S.HotkeyWaiting;
        };
        // Modifiers let go without a key: show the shortcut so far again.
        dialog.PreviewKeyUp += (_, args) =>
        {
            if (!Hotkey.IsModifierKey(args.Key)) return;
            var held = Hotkey.HeldModifiers();
            keys.Text = held == HotkeyModifiers.None ? captured?.Display ?? S.HotkeyWaiting : Hotkey.DisplayModifiers(held);
        };

        return await dialog.ShowAsync() switch
        {
            ContentDialogResult.Primary => (captured != current, captured),
            ContentDialogResult.Secondary => (current is not null, null),
            _ => (false, current),
        };
    }
}

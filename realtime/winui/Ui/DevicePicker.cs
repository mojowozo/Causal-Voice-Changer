// A device chosen in steps instead of from one long list: the driver (WASAPI, ASIO, …), then the
// device, then, for an ASIO device with several channels, which of them. An interface with 18
// inputs is one entry under ASIO with its channels beside it, not 27 entries among every other
// device's.

using CausalVC.Realtime.Engine;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace CausalVC.Realtime.Ui;

public sealed class DevicePicker : Grid
{
    readonly ComboBox _driver = new() { MinWidth = 120, VerticalAlignment = VerticalAlignment.Center };
    readonly ComboBox _device = new()
    {
        MinWidth = 160,
        HorizontalAlignment = HorizontalAlignment.Stretch,
        VerticalAlignment = VerticalAlignment.Center,
    };
    readonly ComboBox _channels = new() { MinWidth = 140, VerticalAlignment = VerticalAlignment.Center };
    readonly Action<string?> _chosen;
    /// The first driver entry, which turns the device off (the monitor's "Disabled"); null for none.
    readonly string? _offText;
    /// The device last picked under each driver, so going back to a driver finds it again.
    readonly Dictionary<string, string> _lastByDriver = [];
    List<Device> _all = [];
    List<string> _drivers = [];
    List<string> _names = [];
    List<Device> _choices = [];
    string? _selected;
    bool _updating;

    /// <param name="chosen">Called with the label of the device picked, or null for off.</param>
    public DevicePicker(Action<string?> chosen, string? offText = null)
    {
        _chosen = chosen;
        _offText = offText;
        ColumnSpacing = 8;
        ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        ToolTipService.SetToolTip(_driver, S.DriverDetail);
        Children.Add(_driver);
        SetColumn(_device, 1);
        Children.Add(_device);
        SetColumn(_channels, 2);
        Children.Add(_channels);

        _driver.SelectionChanged += (_, _) => OnDriverChosen();
        _device.SelectionChanged += (_, _) => OnDeviceChosen();
        _channels.SelectionChanged += (_, _) =>
        {
            if (!_updating && _channels.SelectedIndex >= 0) Choose(_choices[_channels.SelectedIndex].Label);
        };
    }

    int Offset => _offText is null ? 0 : 1;

    /// Show the engine's devices with this one selected (null: off, or nothing chosen yet).
    public void Update(IReadOnlyList<Device> devices, string? selected)
    {
        _all = devices.ToList();
        _selected = selected;
        var current = selected is null ? null : _all.FirstOrDefault(device => device.Label == selected);
        if (current is not null) _lastByDriver[current.Api] = current.Label;
        // A device that is gone still shows its driver and name, with nothing picked.
        string? api = current?.Api ?? (selected is null ? null : Device.ApiOf(selected));
        _drivers = _all.Select(device => device.Api).Distinct().ToList();
        if (!string.IsNullOrEmpty(api) && !_drivers.Contains(api)) _drivers.Add(api);

        _updating = true;
        var driverItems = new List<string>();
        if (_offText is not null) driverItems.Add(_offText);
        driverItems.AddRange(_drivers);
        Build.SetItems(_driver, driverItems);
        int driverIndex = selected is null ? (_offText is null ? -1 : 0)
            : string.IsNullOrEmpty(api) ? -1 : _drivers.IndexOf(api) + Offset;
        if (_driver.SelectedIndex != driverIndex) _driver.SelectedIndex = driverIndex;

        bool showDevice = selected is not null;
        _names = showDevice ? _all.Where(device => device.Api == api).Select(device => device.Name).Distinct().ToList() : [];
        Build.SetItems(_device, _names);
        int deviceIndex = current is null ? -1 : _names.IndexOf(current.Name);
        if (_device.SelectedIndex != deviceIndex) _device.SelectedIndex = deviceIndex;
        _device.PlaceholderText = current is null && selected is not null ? S.DeviceMissing(Device.NameOf(selected)) : "";

        _choices = current is null ? [] : ChoicesOf(current.Api, current.Name);
        Build.SetItems(_channels, _choices.Select(ChannelText).ToList());
        int channelIndex = current is null ? -1 : _choices.FindIndex(device => device.Label == current.Label);
        if (_channels.SelectedIndex != channelIndex) _channels.SelectedIndex = channelIndex;
        _updating = false;

        _device.Visibility = showDevice ? Visibility.Visible : Visibility.Collapsed;
        _channels.Visibility = _choices.Count > 1 ? Visibility.Visible : Visibility.Collapsed;
    }

    void OnDriverChosen()
    {
        if (_updating || _driver.SelectedIndex < 0) return;
        if (_driver.SelectedIndex < Offset)
        {
            Choose(null);
            return;
        }
        string api = _drivers[_driver.SelectedIndex - Offset];
        if (_selected is not null && Device.ApiOf(_selected) == api) return;
        // Back to the device last used with this driver, else its first.
        string? label = _lastByDriver.TryGetValue(api, out var last) && _all.Any(device => device.Label == last)
            ? last
            : _all.FirstOrDefault(device => device.Api == api)?.Label;
        if (label is not null) Choose(label);
    }

    void OnDeviceChosen()
    {
        if (_updating || _device.SelectedIndex < 0) return;
        string api = _driver.SelectedIndex >= Offset ? _drivers[_driver.SelectedIndex - Offset] : "";
        string name = _names[_device.SelectedIndex];
        var choices = ChoicesOf(api, name);
        // Keep the same channels on the new device when it has them.
        string? channels = _channels.SelectedItem as string;
        var pick = choices.FirstOrDefault(device => ChannelText(device) == channels) ?? choices.FirstOrDefault();
        if (pick is not null) Choose(pick.Label);
    }

    /// A device's channel choices: its pairs, then its single channels, each in channel order
    /// (the engine lists them by label, where "10" comes before "2").
    List<Device> ChoicesOf(string api, string name) => _all
        .Where(device => device.Api == api && device.Name == name)
        .OrderBy(device => device.Channels.Distinct().Count() == 1 ? 1 : 0)
        .ThenBy(device => device.Channels.Count > 0 ? device.Channels[0] : 0)
        .ToList();

    void Choose(string? label)
    {
        if (label == _selected) return;
        // Shown at once; the engine's state, a moment later, confirms it (or puts back what it kept).
        Update(_all, label);
        _chosen(label);
    }

    /// "Channels 1 / 2" or "Channel 3", from the label's suffix ("… — 1 / 2"), else its channel list.
    public static string ChannelText(Device device)
    {
        int dash = device.Label.LastIndexOf(" — ", StringComparison.Ordinal);
        string? suffix = dash > 0 ? device.Label[(dash + 3)..] : null;
        if (suffix is null && device.Channels.Count > 0)
        {
            var distinct = device.Channels.Distinct().ToList();
            suffix = string.Join(" / ", distinct);
        }
        if (string.IsNullOrEmpty(suffix)) return S.AllChannels;
        return suffix.Contains('/') ? S.ChannelPair(suffix) : S.ChannelSingle(suffix);
    }
}

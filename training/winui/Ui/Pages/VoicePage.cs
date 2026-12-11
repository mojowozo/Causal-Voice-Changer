using System.Text.Json.Nodes;
using CausalVC.Training.Trainer;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.Storage.Pickers;

namespace CausalVC.Training.Ui.Pages;

/// The form for a new voice (../ui/src/pages.rs: voice_page). The trainer checks it; a field it
/// refuses shows the reason in place of its description until it is edited.
public sealed class VoicePage : PageBase
{
    const string WarningGlyph = "";

    static readonly string[] AudioExtensions = [".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".aac", ".wma"];

    readonly SettingsSection _runsSection = new(S.SectionRuns) { Visibility = Visibility.Collapsed };
    /// Typed or pasted, or filled in by the pickers.
    readonly TextBox _audio = new() { Width = 320, PlaceholderText = S.AudioPlaceholder };
    readonly TextBox _name = new() { Width = 240 };
    readonly NumberBox _steps = Number(1000);
    readonly NumberBox _saveEvery = Number(1000);
    readonly NumberBox _batch = Number(1);
    readonly ToggleSwitch _restart = Toggle();
    readonly ToggleSwitch _noise = Toggle();
    readonly ComboBox _base = new() { MinWidth = 220 };
    readonly ComboBox _gpu = new() { MinWidth = 220, ItemsSource = new[] { S.GpuLoading }, SelectedIndex = 0, IsEnabled = false };
    readonly ToggleSwitch _install = Toggle();
    readonly TextBlock _appModels = Build.Text("");
    readonly SettingRow _appModelsRow;
    /// Rows by the trainer's field names, with their usual descriptions.
    readonly Dictionary<string, (SettingRow Row, string Description)> _rows = [];
    List<string> _bases = ["default"];
    List<Gpu> _gpus = [];
    List<Run> _runs = [];
    TrainerState _state = new();
    string? _selectedRun;
    string _wantedGpu = "cuda:0";
    bool _formApplied;
    bool _loadingRun;

    public VoicePage(IHost host) : base(host)
    {
        _audio.VerticalAlignment = VerticalAlignment.Center;
        _audio.TextChanged += (_, _) => ClearError("audio");
        _appModels.MaxWidth = 320;
        _appModels.VerticalAlignment = VerticalAlignment.Center;
        _base.ItemsSource = new[] { S.BaseDefault };
        _base.SelectedIndex = 0;
        _gpu.SelectionChanged += (_, _) =>
        {
            if (_gpu.SelectedIndex >= 0 && _gpu.SelectedIndex < _gpus.Count) _wantedGpu = _gpus[_gpu.SelectedIndex].Id;
        };
        _install.Toggled += (_, _) => _appModelsRow!.Visibility = _install.IsOn ? Visibility.Visible : Visibility.Collapsed;
        _name.TextChanged += (_, _) =>
        {
            ClearError("name");
            if (!_loadingRun && _selectedRun is not null && _name.Text.Trim() != _selectedRun)
            {
                _selectedRun = null;
                RenderRuns();
            }
        };
        _steps.ValueChanged += (_, _) => ClearError("steps");
        _saveEvery.ValueChanged += (_, _) => ClearError("save_every");
        _batch.ValueChanged += (_, _) => ClearError("batch");

        Column.Children.Add(_runsSection);

        var audioRow = Row("audio", S.Audio, S.AudioDetail, Build.Row(
            _audio,
            Build.Button(S.ChooseFolder, async (_, _) => await PickAudioFolder(), ""),
            Build.Button(S.ChooseFile, async (_, _) => await PickAudioFile(), "")));
        Column.Children.Add(new SettingsSection(S.SectionDataset)
            .Add(audioRow)
            .Add(Row("name", S.VoiceName, S.VoiceNameDetail, _name)));

        Column.Children.Add(new SettingsSection(S.SectionTraining)
            .Add(Row("steps", S.Steps, S.StepsDetail, _steps))
            .Add(Row("save_every", S.SaveEvery, S.SaveEveryDetail, _saveEvery))
            .Add(Row("batch", S.Batch, S.BatchDetail, _batch))
            .Add(new SettingRow(S.Noise, S.NoiseDetail, _noise))
            .Add(new SettingRow(S.Restart, S.RestartDetail, _restart)));

        Column.Children.Add(new SettingsSection(S.SectionHardware)
            .Add(new SettingRow(S.Base, S.BaseDetail, _base))
            .Add(new SettingRow(S.Gpu, S.GpuDetail, _gpu)));

        _appModelsRow = new SettingRow(S.InstallFolder, control: Build.Row(
            _appModels, Build.Button(S.Change, async (_, _) => await PickAppModels())));
        Column.Children.Add(new SettingsSection(S.SectionInstall)
            .Add(new SettingRow(S.Install, S.InstallDetail, _install))
            .Add(_appModelsRow));

        _install.IsOn = true;
        _steps.Value = 10000;
        _saveEvery.Value = 10000;
        _batch.Value = 8;
    }

    static NumberBox Number(double step) => new()
    {
        Width = 140,
        Minimum = 1,
        SmallChange = step,
        LargeChange = step,
        SpinButtonPlacementMode = NumberBoxSpinButtonPlacementMode.Compact,
        ValidationMode = NumberBoxValidationMode.InvalidInputOverwritten,
        NumberFormatter = new Windows.Globalization.NumberFormatting.DecimalFormatter { FractionDigits = 0, IsGrouped = false },
    };

    static ToggleSwitch Toggle() => new() { OnContent = "", OffContent = "", MinWidth = 0 };

    SettingRow Row(string field, string title, string description, UIElement control)
    {
        var row = new SettingRow(title, description, control);
        _rows[field] = (row, description);
        return row;
    }

    /// The form as last used, once, when the trainer first says hello (it restarts after a
    /// crash; what was typed since stays).
    public void ApplyForm(Form form, List<string> bases)
    {
        _bases = bases.Count > 0 ? bases : new List<string> { "default" };
        _base.ItemsSource = _bases.Select(name => name == "default" ? S.BaseDefault : name).ToList();
        _base.SelectedIndex = Math.Max(0, _bases.IndexOf(form.Base));
        if (_formApplied) return;
        _formApplied = true;
        LoadForm(form);
    }

    void LoadForm(Form form)
    {
        _loadingRun = true;
        try
        {
            _base.SelectedIndex = Math.Max(0, _bases.IndexOf(form.Base));
            SetAudio(form.Audio);
            _name.Text = form.Name;
            _steps.Value = form.Steps;
            _saveEvery.Value = form.SaveEvery;
            _batch.Value = form.Batch;
            _noise.IsOn = form.Noise;
            _install.IsOn = form.AppModels.Length > 0;
            _appModels.Text = form.AppModels.Length > 0
                ? form.AppModels
                : TrainerConnection.ProjectDir() is { } root ? Path.Combine(root, "realtime", "models") : "";
            if (form.Device.Length > 0)
            {
                _wantedGpu = form.Device;
                if (_gpus.Count > 0) _gpu.SelectedIndex = Math.Max(0, _gpus.FindIndex(gpu => gpu.Id == _wantedGpu));
            }
            ClearErrors();
        }
        finally
        {
            _loadingRun = false;
        }
    }

    readonly HashSet<string> _checkedRuns = [];
    string _renderedRuns = "";

    public void SetRuns(List<Run> runs)
    {
        _runs = runs;
        if (_selectedRun is not null && !runs.Any(run => run.Name == _selectedRun)) _selectedRun = null;
        _checkedRuns.RemoveWhere(name => !runs.Any(run => run.Name == name));
        RenderRuns();
    }

    public override void Update(TrainerState state)
    {
        _state = state;
        _checkedRuns.RemoveWhere(IsRunBusy);
        if (_runs.Count > 0) RenderRuns();
    }

    bool IsRunBusy(string name) =>
        (_state.Running && _state.Current?.Name == name)
        || _state.Next?.Name == name
        || _state.Queue.Any(b => b.Name == name);

    void RenderRuns()
    {
        string key = $"{_selectedRun}\n{_name.Text.Trim()}\n" + string.Join("\n", _runs.Select(r =>
            $"{r.Name}\t{r.Step}\t{r.HasCheckpoint}\t{r.AudioExists}\t{r.Config.Steps}\t{r.Config.Batch}\t{r.Config.SaveEvery}\t{IsRunBusy(r.Name)}\t{_checkedRuns.Contains(r.Name)}"));
        if (key == _renderedRuns) return;
        _renderedRuns = key;

        _runsSection.Clear();
        _runsSection.Visibility = _runs.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        if (_runs.Count == 0) return;

        bool multi = _runs.Count > 1;
        int deletableCount = 0;
        int checkedCount = 0;
        foreach (var run in _runs)
        {
            var chosen = run;
            string progress = !chosen.HasCheckpoint
                ? S.RunNoCheckpoint
                : chosen.Step >= chosen.Config.Steps
                    ? S.RunComplete(chosen.Step, chosen.Config.Steps)
                    : S.Progress(chosen.Step, chosen.Config.Steps);
            string detail = $"{progress} · {S.RunSummary(chosen.Config.Batch, chosen.Config.SaveEvery)}";
            if (!chosen.AudioExists) detail += $" · {S.RunMissingAudio}";

            bool selected = _selectedRun == chosen.Name && _name.Text.Trim() == chosen.Name;
            var selectButton = selected
                ? Build.Button(S.RunSelected, (_, _) => SelectRun(chosen), "\uE73E", "AccentButtonStyle")
                : Build.Button(S.RunSelect, (_, _) => SelectRun(chosen));
            bool busy = IsRunBusy(chosen.Name);
            if (!busy)
            {
                deletableCount++;
                if (_checkedRuns.Contains(chosen.Name)) checkedCount++;
            }
            var deleteButton = Build.CriticalButton(S.Delete, async (_, _) => await ConfirmDeleteRuns([chosen.Name]), "\uE74D");
            deleteButton.IsEnabled = !busy;
            var row = new SettingRow(chosen.Name, detail, Build.Row(selectButton, deleteButton));
            if (multi)
            {
                var box = new CheckBox
                {
                    MinWidth = 0,
                    IsEnabled = !busy,
                    IsChecked = !busy && _checkedRuns.Contains(chosen.Name),
                };
                box.Checked += (_, _) => { _checkedRuns.Add(chosen.Name); RenderRuns(); };
                box.Unchecked += (_, _) => { _checkedRuns.Remove(chosen.Name); RenderRuns(); };
                row.Leading = box;
            }
            _runsSection.Add(row);
        }

        if (multi)
        {
            bool allChecked = deletableCount > 0 && checkedCount == deletableCount;
            var toggleAll = Build.Button(allChecked ? S.RunsClearSelection : S.RunsSelectAll, (_, _) =>
            {
                if (allChecked) _checkedRuns.Clear();
                else foreach (var r in _runs.Where(r => !IsRunBusy(r.Name))) _checkedRuns.Add(r.Name);
                RenderRuns();
            });
            toggleAll.IsEnabled = deletableCount > 0;
            var deleteSelected = Build.CriticalButton(S.RunsDeleteSelected(checkedCount), async (_, _) =>
            {
                var names = _runs.Where(r => _checkedRuns.Contains(r.Name) && !IsRunBusy(r.Name)).Select(r => r.Name).ToList();
                if (names.Count > 0) await ConfirmDeleteRuns(names);
            }, "\uE74D");
            deleteSelected.IsEnabled = checkedCount > 0;
            _runsSection.Add(new SettingRow(S.RunsDetail, null, Build.Row(toggleAll, deleteSelected)));
        }
        else
        {
            _runsSection.Add(Build.Caption(S.RunsDetail));
        }
    }

    void SelectRun(Run run)
    {
        LoadForm(run.Config);
        _restart.IsOn = false;
        _selectedRun = run.Name;
        RenderRuns();
        Host.Toast(S.RunLoaded(run.Name));
    }

    async Task ConfirmDeleteRuns(List<string> names)
    {
        if (names.Count == 0 || Host.XamlRoot is not { } root) return;
        string title;
        string body;
        if (names.Count == 1)
        {
            title = S.DeleteRunTitle(names[0]);
            body = S.DeleteRunBody;
        }
        else
        {
            string preview = names.Count <= 6
                ? string.Join(", ", names)
                : $"{string.Join(", ", names.Take(6))}, … (+{names.Count - 6})";
            title = S.DeleteRunsTitle(names.Count);
            body = S.DeleteRunsBody(preview);
        }
        var dialog = new ContentDialog
        {
            XamlRoot = root,
            Title = title,
            Content = Build.Text(body),
            PrimaryButtonText = S.Delete,
            CloseButtonText = S.Cancel,
            DefaultButton = ContentDialogButton.Close,
        };
        try
        {
            if (await dialog.ShowAsync() != ContentDialogResult.Primary) return;
        }
        catch (Exception error) when (error is InvalidOperationException or System.Runtime.InteropServices.COMException)
        {
            return;
        }
        foreach (var name in names)
        {
            _checkedRuns.Remove(name);
            if (_selectedRun == name) _selectedRun = null;
        }
        if (names.Count == 1)
        {
            Host.Send("delete_run", new JsonObject { ["name"] = names[0] });
            Host.Toast(S.RunDeleted(names[0]));
        }
        else
        {
            var list = new JsonArray();
            foreach (var name in names) list.Add(name);
            Host.Send("delete_runs", new JsonObject { ["names"] = list });
            Host.Toast(S.RunsDeleted(names.Count));
        }
        RenderRuns();
    }

    public void SetGpus(List<Gpu> gpus)
    {
        _gpus = gpus;
        _gpu.ItemsSource = gpus.Select(gpu => gpu.Label is { } label ? $"{label} ({gpu.Id})" : gpu.Id == "cpu" ? S.GpuCpu : gpu.Id).ToList();
        _gpu.SelectedIndex = Math.Max(0, gpus.FindIndex(gpu => gpu.Id == _wantedGpu));
        _gpu.IsEnabled = gpus.Count > 1;
    }

    /// The form as a build config (start or queue). Starting over applies to this build only.
    public JsonObject Config()
    {
        static JsonNode? Whole(NumberBox box) => double.IsNaN(box.Value) ? "" : JsonValue.Create((long)Math.Round(box.Value));
        var config = new JsonObject
        {
            ["name"] = _name.Text.Trim(),
            ["audio"] = _audio.Text.Trim(),
            ["steps"] = Whole(_steps),
            ["save_every"] = Whole(_saveEvery),
            ["batch"] = Whole(_batch),
            ["base"] = _base.SelectedIndex >= 0 && _base.SelectedIndex < _bases.Count ? _bases[_base.SelectedIndex] : "default",
            ["device"] = _wantedGpu,
            // Not offered in the window: every voice trains with the quality fixes.
            ["fixes"] = true,
            ["noise"] = _noise.IsOn,
            ["restart"] = _restart.IsOn,
            ["app_models"] = _install.IsOn ? _appModels.Text.Trim() : "",
        };
        _restart.IsOn = false;
        ClearErrors();
        return config;
    }

    public void ShowError(string field, string text)
    {
        if (!_rows.TryGetValue(field, out var entry)) return;
        entry.Row.Description = text;
        entry.Row.Glyph = WarningGlyph;
    }

    void ClearError(string field)
    {
        if (!_rows.TryGetValue(field, out var entry)) return;
        entry.Row.Description = entry.Description;
        entry.Row.Glyph = null;
    }

    void ClearErrors()
    {
        foreach (var field in _rows.Keys) ClearError(field);
    }

    void SetAudio(string path)
    {
        _audio.Text = path;
        _audio.SelectionStart = path.Length;  // the end of a long path, which names the folder
    }

    async Task PickAudioFolder()
    {
        var picker = new FolderPicker();
        picker.FileTypeFilter.Add("*");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, Host.Hwnd);
        if (await picker.PickSingleFolderAsync() is { } folder) SetAudio(folder.Path);
    }

    async Task PickAudioFile()
    {
        var picker = new FileOpenPicker();
        foreach (var extension in AudioExtensions) picker.FileTypeFilter.Add(extension);
        picker.FileTypeFilter.Add("*");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, Host.Hwnd);
        if (await picker.PickSingleFileAsync() is { } file) SetAudio(file.Path);
    }

    async Task PickAppModels()
    {
        var picker = new FolderPicker();
        picker.FileTypeFilter.Add("*");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, Host.Hwnd);
        if (await picker.PickSingleFolderAsync() is { } folder) _appModels.Text = folder.Path;
    }
}

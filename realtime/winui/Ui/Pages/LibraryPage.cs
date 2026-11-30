using System.Diagnostics;
using System.Text.Json.Nodes;
using CausalVC.Realtime.Engine;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace CausalVC.Realtime.Ui.Pages;

/// Search, models grouped by voice, rename and delete (library.rs).
public sealed class LibraryPage : PageBase
{
    readonly AutoSuggestBox _search = new() { PlaceholderText = S.LibrarySearch, QueryIcon = new SymbolIcon(Symbol.Find) };
    readonly ComboBox _sort = new() { ItemsSource = new[] { S.LibrarySortName, S.LibrarySortNewest }, SelectedIndex = 0 };
    readonly TextBlock _count = Build.Caption("");
    readonly StackPanel _groups = new() { Spacing = 4 };
    /// Why the Library is flagged in the navigation: which voices could be improved, and where to look.
    readonly InfoBar _attention = new() { Severity = InfoBarSeverity.Warning, IsClosable = false };  // amber, like the badge
    string _rendered = "";
    bool _upgradeOpen;  // one ContentDialog at a time: a second ShowAsync throws

    public LibraryPage(IHost host) : base(host)
    {
        _search.TextChanged += (_, _) => Render();
        _sort.SelectionChanged += (_, _) => Render();
        var toolbar = new Grid { ColumnSpacing = 8, Margin = new Thickness(0, 8, 0, 0) };
        toolbar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        toolbar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        toolbar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        toolbar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        toolbar.Children.Add(_search);
        Grid.SetColumn(_sort, 1);
        toolbar.Children.Add(_sort);
        var reload = Build.Button(S.Reload, (_, _) => Host.Send("reload_models"), "\uE72C");
        Grid.SetColumn(reload, 2);
        toolbar.Children.Add(reload);
        var add = Build.Button(S.LibraryAdd, async (_, _) => await AddVoices(), "\uE710");
        Grid.SetColumn(add, 3);
        toolbar.Children.Add(add);

        _attention.ActionButton = Build.Button(S.LibraryAttentionDismiss, (_, _) => Host.Send("acknowledge_upgrades"));
        Column.Children.Add(_attention);
        Column.Children.Add(toolbar);
        Column.Children.Add(_count);
        Column.Children.Add(_groups);
    }

    public override void Update(EngineState state) => Render();

    /// Voice files chosen in a file picker, imported as if dropped on the window.
    async Task AddVoices()
    {
        var picker = new Windows.Storage.Pickers.FileOpenPicker();
        foreach (var type in new[] { ".cvc", ".json" }) picker.FileTypeFilter.Add(type);
        WinRT.Interop.InitializeWithWindow.Initialize(picker, Host.Hwnd);
        var files = await picker.PickMultipleFilesAsync();
        var paths = files.Select(file => file.Path).Where(path => !string.IsNullOrEmpty(path)).ToList();
        if (paths.Count > 0) Host.ImportModels(paths);
    }

    void Render()
    {
        if (Host.State is not { } state) return;
        bool newest = _sort.SelectedIndex == 1;
        string query = _search.Text ?? "";
        string? convertingWith = state.Running && state.Function == "vc" ? state.Settings.ModelName : null;
        // Rebuilding the rows resets focus and hover, so only when something shown changed.
        string key = string.Join("\n", state.Models.Select(m =>
                $"{m.Name}\t{m.Voice}\t{m.SizeBytes}\t{m.Modified}\t{m.Upgrade?.Level}\t{m.Upgrade?.Dismissed}\t{m.Upgrade?.CanUpdate}\t{m.Upgrade?.Seen}\t{m.Upgrade?.Recordings}"))
            + $"\n{query}\n{newest}\n{state.Settings.ModelName}\n{convertingWith}\n{state.VoiceUpdate}\n"
            + string.Join("\t", state.Voices.Select(v => $"{v.Name}:{v.Checkpoint}"));
        if (key == _rendered) return;
        _rendered = key;

        int attention = Library.AttentionCount(state);
        var (updates, rebuilds) = Library.AttentionKinds(state);
        _attention.IsOpen = attention > 0;
        _attention.Title = S.LibraryAttentionTitle(attention);
        _attention.Message = string.Join(" ", new[]
        {
            updates > 0 ? S.LibraryAttentionUpdates(updates) : null,
            rebuilds > 0 ? S.LibraryAttentionRebuilds(rebuilds) : null,
            S.LibraryAttentionBody,
        }.OfType<string>());

        var groups = Library.Grouped(state.Models, query, newest);
        _count.Text = S.LibraryCount(groups.Sum(group => group.Models.Count), state.Models.Count);
        _groups.Children.Clear();
        if (state.Models.Count == 0) _groups.Children.Add(Build.Text(S.ModelsEmpty));
        else if (groups.Count == 0) _groups.Children.Add(Build.Text(S.LibraryNoMatch));
        foreach (var (voice, models) in groups)
        {
            var section = new SettingsSection(S.LibraryVoice(voice, models.Count),
                Build.Row(UpgradeBadge(voice, state), VoiceDeleteButton(voice, state, convertingWith)));
            foreach (var model in models) section.Add(ModelRow(model, state, convertingWith));
            _groups.Children.Add(section);
        }
    }

    SettingRow ModelRow(Model model, EngineState state, string? convertingWith)
    {
        string title = Library.CheckpointLabel(model);
        bool selected = model.Name == state.Settings.ModelName;
        bool inUse = convertingWith == model.Name;

        var use = Build.Button(selected ? S.LibrarySelected : S.LibraryUse,
            (_, _) => Host.SendSetting("model_name", model.Name));
        use.IsEnabled = !selected;
        var rename = Build.IconButton("\uE8AC", inUse ? S.LibraryRenameInUse : S.LibraryRename, async (_, _) => await Rename(model.Name));
        rename.IsEnabled = !inUse;
        var export = Build.IconButton("\uE72D", S.LibraryExport, async (_, _) => await Export(model.Name));
        var folder = Build.IconButton("\uE838", S.LibraryOpenFolder, (_, _) => OpenFolder(model));
        var delete = Build.IconButton("\uE74D", inUse ? S.LibraryDeleteInUse : S.LibraryDelete, async (_, _) => await Delete(model.Name));
        ((FontIcon)delete.Content).Foreground = Build.CriticalBrush;
        delete.IsEnabled = !inUse;
        // A disabled button shows no tooltip, so the reason sits on a wrapper.
        var controls = Build.Row(use, Tip(rename, inUse ? S.LibraryRenameInUse : S.LibraryRename), export, folder,
            Tip(delete, inUse ? S.LibraryDeleteInUse : S.LibraryDelete));

        var row = new SettingRow(title, $"{Library.FormatSize(model.SizeBytes)} · {Library.FormatDate(model.Modified)}", controls)
        {
            Glyph = selected ? "\uE73E" : null,
        };
        ToolTipService.SetToolTip(row, model.Name);
        return row;
    }

    /// Moves the voice and all its checkpoints (also those a search hides) to the Recycle Bin.
    Border VoiceDeleteButton(string voice, EngineState state, string? convertingWith)
    {
        var checkpoints = state.Models
            .Where(model => string.Equals(Library.VoiceOf(model), voice, StringComparison.OrdinalIgnoreCase))
            .ToList();
        bool inUse = checkpoints.Any(model => model.Name == convertingWith);
        string tip = inUse ? S.LibraryDeleteVoiceInUse : S.LibraryDeleteVoice;
        var delete = Build.IconButton("\uE74D", tip, async (_, _) => await DeleteVoice(voice, checkpoints.Count));
        ((FontIcon)delete.Content).Foreground = Build.CriticalBrush;
        delete.IsEnabled = !inUse;
        return Tip(delete, tip);
    }

    List<Model> Checkpoints(string voice, EngineState state) => state.Models
        .Where(model => string.Equals(Library.VoiceOf(model), voice, StringComparison.OrdinalIgnoreCase))
        .ToList();

    /// "Update available" or "Rebuild recommended" when the voice would gain from one, opening what it would
    /// bring; "Updating…" while it is being updated; nothing otherwise.
    UIElement UpgradeBadge(string voice, EngineState state)
    {
        if (string.Equals(state.VoiceUpdate, voice, StringComparison.OrdinalIgnoreCase))
            return Build.Caption(S.LibraryUpdating);
        var upgrade = Library.UpgradeModel(voice, Checkpoints(voice, state), state.Settings.ModelName, state.Voices)?.Upgrade;
        if (upgrade is null || !upgrade.Shows) return new StackPanel();
        var badge = Build.Button(upgrade.Level == "rebuild" ? S.LibraryRebuildBadge : S.LibraryUpdateBadge,
            async (_, _) => await ShowUpgrade(voice), "\uE895", "AccentButtonStyle");
        ToolTipService.SetToolTip(badge, S.LibraryUpgradeTip);
        return badge;
    }

    async Task ShowUpgrade(string voice)
    {
        if (_upgradeOpen) return;
        _upgradeOpen = true;
        try
        {
            await ShowUpgradeDialog(voice);
        }
        finally
        {
            _upgradeOpen = false;
        }
    }

    async Task ShowUpgradeDialog(string voice)
    {
        if (Host.State is not { } state) return;
        var checkpoints = Checkpoints(voice, state);
        var upgrade = Library.UpgradeModel(voice, checkpoints, state.Settings.ModelName, state.Voices)?.Upgrade;
        if (upgrade is null) return;
        var body = new StackPanel { Spacing = 8 };
        HyperlinkButton? useRecordings = null;
        void AddItems(string kind)
        {
            foreach (var item in upgrade.Items.Where(item => item.Kind == kind)) body.Children.Add(Build.Text($"• {item.Text}"));
        }
        if (upgrade.Has("update"))
        {
            body.Children.Add(Build.Text(S.UpgradeUpdateHeading, "BodyStrongTextBlockStyle"));
            AddItems("update");
            if (!upgrade.Recordings)  // a voice from someone else: the update estimates its brightness from the voice
            {
                body.Children.Add(Build.Caption(S.UpgradeEstimate));
                useRecordings = new HyperlinkButton { Content = S.UpgradeUseRecordings, Padding = new Thickness(0) };
                body.Children.Add(useRecordings);
            }
        }
        if (upgrade.Has("rebuild"))
        {
            body.Children.Add(Build.Text(S.UpgradeRebuildHeading, "BodyStrongTextBlockStyle"));
            AddItems("rebuild");
            body.Children.Add(Build.Caption(S.UpgradeRebuildHow));
        }
        if (!upgrade.Tracked) body.Children.Add(Build.Caption(S.UpgradeUntracked));
        bool inUse = state.Running && state.Function == "vc" && checkpoints.Any(model => model.Name == state.Settings.ModelName);
        if (upgrade.Has("update") && inUse) body.Children.Add(Build.Caption(S.UpgradeInUse));
        var dialog = new ContentDialog
        {
            XamlRoot = Host.XamlRoot,
            Title = S.UpgradeTitle(voice),
            Content = new ScrollViewer { Content = body, MaxHeight = 360 },
            SecondaryButtonText = S.UpgradeDismiss,
            CloseButtonText = S.UpgradeNotNow,
            DefaultButton = ContentDialogButton.Close,
        };
        bool ready = !inUse && state.VoiceUpdate is null;
        if (upgrade.Has("update"))
        {
            dialog.PrimaryButtonText = S.UpgradeUpdateNow;
            dialog.IsPrimaryButtonEnabled = upgrade.CanUpdate && ready;
            dialog.DefaultButton = ContentDialogButton.Primary;
        }
        bool pickRecordings = false;
        if (useRecordings is not null)
        {
            useRecordings.IsEnabled = ready;
            useRecordings.Click += (_, _) =>
            {
                pickRecordings = true;
                dialog.Hide();
            };
        }
        var result = await dialog.ShowAsync();
        if (pickRecordings)
        {
            var picker = new Windows.Storage.Pickers.FolderPicker();
            picker.FileTypeFilter.Add("*");
            WinRT.Interop.InitializeWithWindow.Initialize(picker, Host.Hwnd);
            if (await picker.PickSingleFolderAsync() is { } folder)
                Host.Send("update_voice", new JsonObject { ["voice"] = voice, ["audio"] = folder.Path });
            return;
        }
        if (result == ContentDialogResult.Primary) Host.Send("update_voice", new JsonObject { ["voice"] = voice });
        else if (result == ContentDialogResult.Secondary) Host.Send("dismiss_upgrade", new JsonObject { ["voice"] = voice });
    }

    async Task DeleteVoice(string voice, int count)
    {
        var dialog = new ContentDialog
        {
            XamlRoot = Host.XamlRoot,
            Title = S.DeleteVoiceTitle,
            Content = Build.Text(S.DeleteVoiceBody(voice, count)),
            PrimaryButtonText = S.DeleteModelConfirm,
            CloseButtonText = S.Cancel,
            DefaultButton = ContentDialogButton.Close,
        };
        if (await dialog.ShowAsync() == ContentDialogResult.Primary)
            Host.Send("delete_voice", new JsonObject { ["voice"] = voice });
    }

    static Border Tip(UIElement child, string tip)
    {
        var wrapper = new Border { Child = child, Background = new Microsoft.UI.Xaml.Media.SolidColorBrush(Windows.UI.Color.FromArgb(0, 0, 0, 0)) };
        ToolTipService.SetToolTip(wrapper, tip);
        return wrapper;
    }

    /// The folder the engine reports for the model (a checkpoint lives in its voice's folder, not
    /// one named after it); models\<name> from an older engine. Explorer opens the home folder
    /// for a path that doesn't exist, so that is checked first.
    void OpenFolder(Model model)
    {
        var folder = model.Folder;
        if (string.IsNullOrEmpty(folder))
        {
            var root = EngineConnection.ProjectDir();
            if (root is null) return;
            folder = Path.Combine(root, "models", model.Name);
        }
        if (!Directory.Exists(folder))
        {
            Host.Toast($"{folder} not found");
            return;
        }
        try
        {
            Process.Start(new ProcessStartInfo("explorer.exe") { ArgumentList = { folder } });
        }
        catch (Exception error)
        {
            Host.Toast(error.Message);
        }
    }

    async Task Export(string name)
    {
        var picker = new Windows.Storage.Pickers.FileSavePicker
        {
            SuggestedFileName = name,
            SuggestedStartLocation = Windows.Storage.Pickers.PickerLocationId.DocumentsLibrary,
        };
        picker.FileTypeChoices.Add(S.VoiceFileType, new List<string> { ".cvc" });
        WinRT.Interop.InitializeWithWindow.Initialize(picker, Host.Hwnd);
        var file = await picker.PickSaveFileAsync();
        // The picker creates an empty file; the engine replaces it with the voice.
        if (file is not null) Host.Send("export_model", new JsonObject { ["name"] = name, ["path"] = file.Path });
    }

    async Task Delete(string name)
    {
        var dialog = new ContentDialog
        {
            XamlRoot = Host.XamlRoot,
            Title = S.DeleteModelTitle,
            Content = Build.Text(S.DeleteModelBody(name)),
            PrimaryButtonText = S.DeleteModelConfirm,
            CloseButtonText = S.Cancel,
            DefaultButton = ContentDialogButton.Close,
        };
        if (await dialog.ShowAsync() == ContentDialogResult.Primary)
            Host.Send("delete_model", new JsonObject { ["name"] = name });
    }

    async Task Rename(string name)
    {
        var input = new TextBox { Text = name };
        var dialog = new ContentDialog
        {
            XamlRoot = Host.XamlRoot,
            Title = S.RenameModelTitle,
            Content = new StackPanel { Spacing = 12, Children = { Build.Text(S.RenameModelBody), input } },
            PrimaryButtonText = S.RenameModelConfirm,
            CloseButtonText = S.Cancel,
            DefaultButton = ContentDialogButton.Primary,
            IsPrimaryButtonEnabled = false,
        };
        input.TextChanged += (_, _) =>
        {
            var trimmed = input.Text.Trim();
            dialog.IsPrimaryButtonEnabled = trimmed.Length > 0 && trimmed != name;
        };
        dialog.Opened += (_, _) =>
        {
            input.Focus(FocusState.Programmatic);
            input.SelectAll();
        };
        if (await dialog.ShowAsync() == ContentDialogResult.Primary)
        {
            var newName = input.Text.Trim();
            if (newName.Length > 0 && newName != name)
                Host.Send("rename_model", new JsonObject { ["name"] = name, ["new_name"] = newName });
        }
    }
}

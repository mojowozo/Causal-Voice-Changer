// Model library logic, as in ../ui/src/library.rs: model folder names such as
// "Willow-shortstream-50m-1.6_200e_14200s" are split into the voice, a description of the
// run, and the checkpoint's epochs, so checkpoints of one voice are grouped together.

using CausalVC.Realtime.Engine;

namespace CausalVC.Realtime.Ui;

public readonly record struct ModelName(string Voice, string Detail, uint? Epochs);

public static class Library
{
    /// Split "Voice-detail_200e_14200s" into voice, detail and epochs. Names that do not
    /// follow the pattern become their own voice.
    public static ModelName Parse(string name)
    {
        string baseName = name;
        uint? epochs = null;
        // A trailing _<n>e_<n>s (epochs and steps).
        int last = name.LastIndexOf('_');
        int previous = last > 0 ? name.LastIndexOf('_', last - 1) : -1;
        if (previous >= 0)
        {
            var epoch = Number(name[(previous + 1)..last], 'e');
            var steps = Number(name[(last + 1)..], 's');
            if (epoch is not null && steps is not null)
            {
                baseName = name[..previous];
                epochs = epoch;
            }
        }
        int split = baseName.IndexOfAny(['-', '_', ' ']);
        return split > 0
            ? new ModelName(baseName[..split], baseName[(split + 1)..], epochs)
            : new ModelName(baseName, "", epochs);
    }

    static uint? Number(string text, char unit)
    {
        if (text.Length < 2 || text[^1] != unit) return null;
        var digits = text[..^1];
        return digits.All(char.IsAsciiDigit) && uint.TryParse(digits, out uint value) ? value : null;
    }

    /// Every whitespace-separated word of the query appears in the name.
    public static bool Matches(string name, string query)
    {
        name = name.ToLowerInvariant();
        return query.ToLowerInvariant()
            .Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)
            .All(name.Contains);
    }

    /// The voice a model belongs to: the engine's (its folder, models/Kira/Kira-1000s.cvc),
    /// else the first part of its name (an older engine).
    public static string VoiceOf(Model model) => model.Voice.Length > 0 ? model.Voice : Parse(model.Name).Voice;

    /// A short name for a checkpoint within its voice: "10000 steps" for Kira-10000s, else
    /// the part of its name after the voice.
    public static string CheckpointLabel(Model model)
    {
        string voice = VoiceOf(model);
        string rest = model.Name.StartsWith(voice, StringComparison.OrdinalIgnoreCase)
            ? model.Name[voice.Length..].TrimStart('-', '_', ' ')
            : model.Name;
        if (model.Step is long step && rest == $"{step}s") return S.CheckpointStep(step);
        var parsed = Parse(model.Name);
        return (parsed.Detail.Length > 0, parsed.Epochs) switch
        {
            (true, uint epochs) => S.LibraryCheckpoint(parsed.Detail, epochs),
            (false, uint epochs) => S.LibraryEpochs(epochs),
            _ when rest.Length > 0 => rest,
            _ => model.Name,
        };
    }

    /// Models matching the query (by name or voice), grouped by voice; newest sorts groups and
    /// their models by date (newest first), otherwise by name, and checkpoints by step.
    public static List<(string Voice, List<Model> Models)> Grouped(IEnumerable<Model> models, string query, bool newest)
    {
        var groups = new List<(string Voice, List<Model> Models)>();
        foreach (var model in models.Where(model => Matches($"{VoiceOf(model)} {model.Name}", query)))
        {
            var voice = VoiceOf(model);
            int at = groups.FindIndex(group => string.Equals(group.Voice, voice, StringComparison.OrdinalIgnoreCase));
            if (at >= 0) groups[at].Models.Add(model);
            else groups.Add((voice, [model]));
        }
        // OrderBy is a stable sort, like the Rust front end's.
        var sorted = groups.Select(group => (group.Voice, newest
            ? group.Models.OrderByDescending(model => model.Modified).ToList()
            : group.Models
                .OrderBy(model => model.Step is null)
                .ThenBy(model => model.Step)
                .ThenBy(model => Parse(model.Name).Detail.ToLowerInvariant(), StringComparer.Ordinal)
                .ThenBy(model => Parse(model.Name).Epochs)
                .ToList()));
        return newest
            ? sorted.OrderByDescending(group => group.Item2.Max(model => model.Modified)).ToList()
            : sorted.OrderBy(group => group.Voice.ToLowerInvariant(), StringComparer.Ordinal).ToList();
    }

    public static string FormatSize(long bytes)
    {
        double megabytes = bytes / 1_000_000.0;
        return megabytes >= 1000
            ? $"{(megabytes / 1000).ToString("0.0", System.Globalization.CultureInfo.InvariantCulture)} GB"
            : $"{megabytes:0} MB";
    }

    public static string FormatDate(long unixSeconds) =>
        DateTimeOffset.FromUnixTimeSeconds(unixSeconds).UtcDateTime.ToString("yyyy-MM-dd");

    /// A voice: a .cvc file, or an installed voice's description (.nextvc.json is the earlier spelling).
    public static bool IsModelFile(string path)
    {
        var lower = path.ToLowerInvariant();
        return lower.EndsWith(".cvc") || lower.EndsWith(".causalvc.json") || lower.EndsWith(".nextvc.json");
    }

    /// The checkpoint whose upgrade a voice's header shows: the selected one when it is this voice's,
    /// else the one picking the voice loads, else its newest.
    public static Model? UpgradeModel(string voice, IReadOnlyList<Model> checkpoints, string selected, IEnumerable<Voice> voices)
    {
        Model? ByName(string name) => checkpoints.FirstOrDefault(model => model.Name == name);
        return ByName(selected)
            ?? voices.Where(v => string.Equals(v.Name, voice, StringComparison.OrdinalIgnoreCase))
                .Select(v => ByName(v.Checkpoint)).FirstOrDefault(model => model is not null)
            ?? checkpoints.OrderByDescending(model => model.Step ?? 0).ThenByDescending(model => model.Modified).FirstOrDefault();
    }

    /// How many voices would gain from an update or a rebuild the user hasn't dismissed (for the Library's
    /// entry in the navigation).
    public static int AttentionCount(EngineState state) => AttentionVoices(state).Count;

    /// How many of the voices calling for attention can take a quick update, and how many would gain from a
    /// rebuild (a voice can count in both).
    public static (int Updates, int Rebuilds) AttentionKinds(EngineState state)
    {
        var upgrades = state.Models
            .GroupBy(model => VoiceOf(model), StringComparer.OrdinalIgnoreCase)
            .Select(group => UpgradeModel(group.Key, group.ToList(), state.Settings.ModelName, state.Voices)?.Upgrade)
            .Where(upgrade => upgrade?.Calls == true)
            .ToList();
        return (upgrades.Count(u => u!.Has("update")), upgrades.Count(u => u!.Has("rebuild")));
    }

    /// Whether any voice shows an update or rebuild badge (the Library then offers to dismiss them all).
    public static bool AnyBadge(EngineState state) => state.Models
        .GroupBy(model => VoiceOf(model), StringComparer.OrdinalIgnoreCase)
        .Any(group => UpgradeModel(group.Key, group.ToList(), state.Settings.ModelName, state.Voices)?.Upgrade?.Shows == true);

    /// The voices calling for attention (an update or rebuild not yet acknowledged or dismissed), by name.
    public static List<string> AttentionVoices(EngineState state) => state.Models
        .GroupBy(model => VoiceOf(model), StringComparer.OrdinalIgnoreCase)
        .Where(group => UpgradeModel(group.Key, group.ToList(), state.Settings.ModelName, state.Voices)?.Upgrade?.Calls == true)
        .Select(group => group.Key)
        .OrderBy(voice => voice, StringComparer.OrdinalIgnoreCase)
        .ToList();
}

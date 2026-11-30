// Connection to the Python engine (python -m engine.server), as in ../ui/src/engine.rs.
//
// On Windows the engine listens on a loopback TCP port and writes the port and a random
// token to %LOCALAPPDATA%\CausalVC\realtime-engine.json; the first line a client sends is
// {"auth": token}. After that the protocol is newline-delimited JSON, as documented in
// ../docs/engine-protocol.md. The connection starts the engine when none answers, and
// reconnects forever when it drops.

using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace CausalVC.Realtime.Engine;

public sealed class EngineConnection : IAsyncDisposable
{
    /// Seconds the engine keeps running after its last client disconnects.
    const string EngineIdleExitSeconds = "10";
    /// The first start after installing PyTorch can take a while (antivirus scanning its files).
    static readonly TimeSpan SpawnConnectTimeout = TimeSpan.FromSeconds(90);
    /// Why the last attempt to reach the engine failed (null: no file yet), for the error shown.
    static string? s_lastConnectError;
    static readonly TimeSpan ReconnectDelay = TimeSpan.FromSeconds(1);

    readonly Action<EngineEvent> _post;
    readonly CancellationTokenSource _stop = new();
    readonly object _writeLock = new();
    long _nextId = 1;
    StreamWriter? _writer;
    Task? _loop;

    /// <param name="post">Receives every event; called on a background thread.</param>
    public EngineConnection(Action<EngineEvent> post) => _post = post;

    /// This copy of the app's endpoint file: one per app folder, so a window never talks to the
    /// engine of another copy (an older release unpacked elsewhere, say, whose engine is still
    /// running). Matches engine.protocol.default_endpoint_file().
    public static string EndpointFile { get; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "CausalVC", ProjectDir() is { } dir ? $"realtime-engine-{AppKey(dir)}.json" : "realtime-engine.json");

    /// Everything the engine printed since it last started (engine.protocol.log_path).
    public static string LogFile => Path.ChangeExtension(EndpointFile, ".log");

    /// engine.protocol.app_key: 64-bit FNV-1a of the folder's full path in UTF-8, lowercased
    /// (as Windows paths are compared), as 16 hex digits.
    public static string AppKey(string dir)
    {
        var path = Path.TrimEndingDirectorySeparator(Path.GetFullPath(dir)).ToLowerInvariant();
        ulong hash = 0xcbf29ce484222325;
        foreach (var b in Encoding.UTF8.GetBytes(path))
            hash = (hash ^ b) * 0x100000001b3;
        return hash.ToString("x16");
    }

    public void Start() => _loop = Task.Run(() => RunAsync(_stop.Token));

    /// Queue one command; returns its request id, or null when not connected.
    public long? Send(string cmd, JsonObject? args = null)
    {
        lock (_writeLock)
        {
            if (_writer is null) return null;
            long id = _nextId++;
            var line = new JsonObject { ["id"] = id, ["cmd"] = cmd, ["args"] = args ?? new JsonObject() };
            try
            {
                _writer.Write(line.ToJsonString() + "\n");
                _writer.Flush();
            }
            catch (Exception)
            {
                // The read loop notices the broken connection and reports it.
                return null;
            }
            return id;
        }
    }

    async Task RunAsync(CancellationToken stop)
    {
        while (!stop.IsCancellationRequested)
        {
            TcpClient client;
            try
            {
                client = await ConnectAsync(stop);
            }
            catch (OperationCanceledException) { return; }
            catch (Exception error)
            {
                _post(new EngineEvent.Disconnected(error.Message));
                await Delay(ReconnectDelay * 3, stop);
                continue;
            }

            string reason;
            using (client)
            {
                var stream = client.GetStream();
                var reader = new StreamReader(stream, new UTF8Encoding(false));
                lock (_writeLock)
                    _writer = new StreamWriter(stream, new UTF8Encoding(false)) { NewLine = "\n" };
                _post(new EngineEvent.Connected());
                reason = await ReadLoopAsync(reader, stop);
                lock (_writeLock) _writer = null;
            }
            if (stop.IsCancellationRequested) return;
            _post(new EngineEvent.Disconnected(reason));
            await Delay(ReconnectDelay, stop);
        }
    }

    async Task<string> ReadLoopAsync(StreamReader reader, CancellationToken stop)
    {
        try
        {
            while (true)
            {
                string? line = await reader.ReadLineAsync(stop);
                if (line is null) return "The engine closed the connection.";
                if (line.Length == 0) continue;
                EngineEvent? parsed;
                try { parsed = EngineEvent.Parse(line); }
                catch (Exception) { parsed = null; } // a newer engine's message we do not know
                if (parsed is not null) _post(parsed);
            }
        }
        catch (OperationCanceledException) { return "Closed."; }
        catch (Exception error) { return error.Message; }
    }

    static async Task Delay(TimeSpan delay, CancellationToken stop)
    {
        try { await Task.Delay(delay, stop); } catch (OperationCanceledException) { }
    }

    /// Connect to a running engine, or start one and wait until it answers.
    async Task<TcpClient> ConnectAsync(CancellationToken stop)
    {
        var client = await TryConnectAsync(stop);
        if (client is not null) return client;

        var process = SpawnEngine();
        var deadline = DateTime.UtcNow + SpawnConnectTimeout;
        while (true)
        {
            await Task.Delay(150, stop);
            client = await TryConnectAsync(stop);
            if (client is not null) return client;
            if (process.HasExited)
                throw new InvalidOperationException(ExitedMessage(process.ExitCode));
            if (DateTime.UtcNow >= deadline)
                throw new TimeoutException(
                    $"The engine did not start within {SpawnConnectTimeout.TotalSeconds:0} s." + ConnectDetail() + LogDetail());
        }
    }

    /// Why the engine stopped before this window could connect, from the end of its log.
    static string ExitedMessage(int code)
    {
        var tail = LogTail();
        if (tail.Contains("No window connected"))
            return "The engine started, but this window could not connect to it. Security software, a firewall "
                + "or a VPN may be blocking connections to this computer's own address (127.0.0.1): allow "
                + "CausalVC.Realtime.exe and the python.exe in .venv-win\\Scripts, or pause it to check."
                + ConnectDetail() + $"\n\nEngine log: {LogFile}";
        if (tail.Contains("Another engine is already listening"))
            return "An engine is already running for this copy of the app, but this window could not connect to it."
                + ConnectDetail() + LogDetail();
        return $"The engine stopped while starting (code {code})." + LogDetail();
    }

    static string ConnectDetail() =>
        s_lastConnectError is { } error ? $"\n\nLast connection attempt: {error}" : "";

    static string LogDetail()
    {
        var tail = LogTail();
        return tail.Length == 0 ? $"\n\nNo engine log was written ({LogFile})."
            : $"\n\nLast lines of the engine log ({LogFile}):\n{tail}";
    }

    /// The last dozen lines the engine printed ("" when there is no log).
    static string LogTail()
    {
        try
        {
            using var stream = new FileStream(LogFile, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var reader = new StreamReader(stream, new UTF8Encoding(false));
            var lines = reader.ReadToEnd().Split('\n').Select(line => line.TrimEnd('\r'))
                .Where(line => line.Trim().Length > 0).ToArray();
            return string.Join("\n", lines.Skip(Math.Max(0, lines.Length - 12)));
        }
        catch (Exception) { return ""; }
    }

    static async Task<TcpClient?> TryConnectAsync(CancellationToken stop)
    {
        int port;
        string token;
        try
        {
            using var json = JsonDocument.Parse(await File.ReadAllTextAsync(EndpointFile, stop));
            port = json.RootElement.GetProperty("port").GetInt32();
            token = json.RootElement.GetProperty("token").GetString() ?? "";
        }
        catch (OperationCanceledException) { throw; }
        catch (FileNotFoundException) { return null; } // no engine yet
        catch (DirectoryNotFoundException) { return null; }
        catch (Exception error) // a half-written file, or one this window may not read
        {
            s_lastConnectError = $"could not read {EndpointFile}: {error.Message}";
            return null;
        }

        // A plain IPv4 socket, like the engine's. The default TcpClient is an IPv6 socket that reaches
        // 127.0.0.1 as ::ffff:127.0.0.1, which fails on some machines (IPv6 partly turned off, VPN or
        // network-filter drivers) although IPv4 loopback works.
        var client = new TcpClient(AddressFamily.InterNetwork) { NoDelay = true };
        try
        {
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(stop);
            timeout.CancelAfter(TimeSpan.FromSeconds(2));
            await client.ConnectAsync(IPAddress.Loopback, port, timeout.Token);
            var auth = Encoding.UTF8.GetBytes(new JsonObject { ["auth"] = token }.ToJsonString() + "\n");
            await client.GetStream().WriteAsync(auth, stop);
            return client;
        }
        catch (OperationCanceledException) when (!stop.IsCancellationRequested)
        {
            s_lastConnectError = $"no answer from 127.0.0.1:{port} within 2 s";
            client.Dispose();
            return null;
        }
        catch (SocketException error)
        {
            // A stale file left by an engine that crashed, or a connection something refused.
            s_lastConnectError = $"127.0.0.1:{port}: {error.Message} ({error.SocketErrorCode})";
            client.Dispose();
            return null;
        }
    }

    /// The realtime/ folder: CAUSALVC_REALTIME_DIR, or the first ancestor of the exe or the
    /// working directory that contains engine\server.py.
    public static string? ProjectDir()
    {
        var configured = Environment.GetEnvironmentVariable("CAUSALVC_REALTIME_DIR");
        if (!string.IsNullOrEmpty(configured)) return configured;
        foreach (var start in new[] { AppContext.BaseDirectory, Environment.CurrentDirectory })
        {
            for (var dir = new DirectoryInfo(start); dir is not null; dir = dir.Parent)
                if (File.Exists(Path.Combine(dir.FullName, "engine", "server.py")))
                    return dir.FullName;
        }
        return null;
    }

    static Process SpawnEngine()
    {
        var root = ProjectDir() ?? throw new InvalidOperationException(
            "Could not find the project folder (engine\\server.py). Set CAUSALVC_REALTIME_DIR.");
        var repository = Path.GetFullPath(Path.Combine(root, ".."));
        // run-realtime.bat keeps the Windows environment in .venv-win (the folder may be shared
        // with Linux, whose environment is .venv). That is the environment the launchers install
        // and check PyTorch in, so it comes first: an environment of the app's own (realtime\.venv)
        // is only for a copy of the app outside the repository, and one left behind by an older
        // setup must not win (it may hold a PyTorch build that can't start on this graphics card).
        string[] candidates =
        [
            Path.Combine(repository, ".venv-win", "Scripts", "python.exe"),
            Path.Combine(root, ".venv", "Scripts", "python.exe"),
            Path.Combine(repository, ".venv", "Scripts", "python.exe"),
        ];
        // run-realtime.bat names the environment it installed and checked PyTorch in.
        var launcher = Environment.GetEnvironmentVariable("CAUSALVC_PYTHON");
        var python = (!string.IsNullOrEmpty(launcher) && File.Exists(launcher) ? launcher : null)
            ?? candidates.FirstOrDefault(File.Exists) ?? throw new InvalidOperationException(
            $"Python environment not found ({candidates[0]}). Run run-realtime.bat once: it installs everything.");

        var start = new ProcessStartInfo(python)
        {
            WorkingDirectory = root,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        foreach (var arg in new[] { "-m", "engine.server", "--exit-when-idle", EngineIdleExitSeconds, "--socket", "tcp:" + EndpointFile })
            start.ArgumentList.Add(arg);
        // Device names and log text are Unicode; the hidden console's code page is not.
        start.Environment["PYTHONUTF8"] = "1";
        start.Environment["PYTHONIOENCODING"] = "utf-8";
        return Process.Start(start) ?? throw new InvalidOperationException($"Could not start {python}.");
    }

    public async ValueTask DisposeAsync()
    {
        _stop.Cancel();
        if (_loop is not null)
        {
            try { await _loop.WaitAsync(TimeSpan.FromSeconds(1)); } catch (Exception) { }
        }
    }
}

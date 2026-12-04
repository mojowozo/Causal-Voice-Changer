// Interactive 2D Pitch Shaping curve canvas (Input Hz -> Output Hz, log-Hz grid) for WinUI 3.
// Mirrors ../ui/src/pitch_curve.rs: renders combined effective curve + floor/ceiling zones + live pitch dot.

using System.Globalization;
using Microsoft.UI;
using Microsoft.UI.Input;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
using Windows.UI;

namespace CausalVC.Realtime.Ui;

public sealed class PitchCurveCanvas : UserControl
{
    const double InMinHz = 60.0;
    const double InMaxHz = 480.0;
    const double OutMinHz = 60.0;
    const double OutMaxHz = 640.0;
    const double PadL = 44.0;
    const double PadR = 16.0;
    const double PadT = 16.0;
    const double PadB = 26.0;
    const int MaxCustomPoints = 9;
    static readonly double[] GridHz = [80, 120, 180, 260, 400];
    static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;

    readonly Canvas _canvas = new()
    {
        Height = 215,
        HorizontalAlignment = HorizontalAlignment.Stretch,
        Background = new SolidColorBrush(Microsoft.UI.Colors.Transparent),
    };
    readonly Action<List<double[]>> _onPointsChanged;

    string _mode = "off";
    double _strength = 0.35;
    double _baselineHz = 120.0;
    double _pitchSt;
    double _offsetHz;
    double _floorHz;
    double _floorKeep = 0.25;
    double _ceilingHz;
    double _ceilingKeep = 0.25;
    List<double[]> _points = [[-12, -12], [-6, -6], [0, 0], [6, 6], [12, 12]];
    double _liveInHz;
    double _liveOutHz;
    int? _draggingPoint;

    public PitchCurveCanvas(Action<List<double[]>> onPointsChanged)
    {
        _onPointsChanged = onPointsChanged;
        Content = new Border
        {
            CornerRadius = new CornerRadius(10),
            BorderThickness = new Thickness(1),
            BorderBrush = new SolidColorBrush(Color.FromArgb(32, 180, 180, 180)),
            Background = new SolidColorBrush(Color.FromArgb(40, 128, 128, 128)),
            Child = _canvas,
        };

        _canvas.SizeChanged += (_, _) => Redraw();
        _canvas.PointerPressed += OnPointerPressed;
        _canvas.PointerMoved += OnPointerMoved;
        _canvas.PointerReleased += OnPointerReleased;
        _canvas.PointerCaptureLost += (_, _) => _draggingPoint = null;
    }

    public void UpdateState(
        string mode, double strength, double baselineHz, double pitchSt, double offsetHz,
        double floorHz, double floorKeep, double ceilingHz, double ceilingKeep,
        List<double[]> points)
    {
        // Every state the engine sends comes here; most change nothing drawn.
        bool unchanged = mode == _mode && strength == _strength && baselineHz == _baselineHz
            && pitchSt == _pitchSt && offsetHz == _offsetHz && floorHz == _floorHz && floorKeep == _floorKeep
            && ceilingHz == _ceilingHz && ceilingKeep == _ceilingKeep
            && (_draggingPoint is not null || SamePoints(points, _points));
        if (unchanged) return;
        _mode = mode;
        _strength = strength;
        _baselineHz = baselineHz;
        _pitchSt = pitchSt;
        _offsetHz = offsetHz;
        _floorHz = floorHz;
        _floorKeep = floorKeep;
        _ceilingHz = ceilingHz;
        _ceilingKeep = ceilingKeep;
        if (_draggingPoint is null)
            _points = points.Select(p => new[] { p[0], p[1] }).ToList();
        Redraw();
    }

    static bool SamePoints(List<double[]> a, List<double[]> b) =>
        a.Count == b.Count && a.Zip(b).All(pair => pair.First.AsSpan().SequenceEqual(pair.Second));

    public void UpdateLivePitch(double inHz, double outHz)
    {
        if (Math.Abs(inHz - _liveInHz) < 0.5 && Math.Abs(outHz - _liveOutHz) < 0.5) return;
        _liveInHz = inHz;
        _liveOutHz = outHz;
        Redraw();
    }

    static double LogNorm(double hz, double lo, double hi) =>
        (Math.Log(Math.Clamp(hz, lo, hi)) - Math.Log(lo)) / (Math.Log(hi) - Math.Log(lo));

    static double InvLogNorm(double t, double lo, double hi) =>
        Math.Exp(Math.Log(lo) + Math.Clamp(t, 0.0, 1.0) * (Math.Log(hi) - Math.Log(lo)));

    Rect PlotRect()
    {
        double w = Math.Max(_canvas.ActualWidth - PadL - PadR, 40.0);
        double h = Math.Max(_canvas.ActualHeight - PadT - PadB, 40.0);
        return new Rect(PadL, PadT, w, h);
    }

    static Point HzToPoint(double inHz, double outHz, Rect r)
    {
        double tx = LogNorm(inHz, InMinHz, InMaxHz);
        double ty = LogNorm(outHz, OutMinHz, OutMaxHz);
        return new Point(r.X + tx * r.Width, r.Y + (1.0 - ty) * r.Height);
    }

    static double PchipEval(double[] xs, double[] ys, double q)
    {
        int n = xs.Length;
        if (n == 0) return q;
        if (n == 1) return q + (ys[0] - xs[0]);
        if (q <= xs[0]) return ys[0] + (q - xs[0]);
        if (q >= xs[n - 1]) return ys[n - 1] + (q - xs[n - 1]);
        var h = new double[n - 1];
        var d = new double[n - 1];
        for (int i = 0; i < n - 1; i++)
        {
            h[i] = Math.Max(xs[i + 1] - xs[i], 1e-4);
            d[i] = (ys[i + 1] - ys[i]) / h[i];
        }
        var m = new double[n];
        if (n == 2)
        {
            m[0] = m[1] = d[0];
        }
        else
        {
            for (int i = 1; i < n - 1; i++)
            {
                if (d[i - 1] * d[i] > 0)
                {
                    double w1 = 2 * h[i] + h[i - 1];
                    double w2 = h[i] + 2 * h[i - 1];
                    m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
                }
            }
            double m0 = ((2 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1]);
            if (m0 * d[0] <= 0) m0 = 0;
            else if (d[0] * d[1] <= 0 && Math.Abs(m0) > Math.Abs(3 * d[0])) m0 = 3 * d[0];
            m[0] = m0;

            double mn = ((2 * h[n - 2] + h[n - 3]) * d[n - 2] - h[n - 2] * d[n - 3]) / (h[n - 2] + h[n - 3]);
            if (mn * d[n - 2] <= 0) mn = 0;
            else if (d[n - 2] * d[n - 3] <= 0 && Math.Abs(mn) > Math.Abs(3 * d[n - 2])) mn = 3 * d[n - 2];
            m[n - 1] = mn;
        }
        int seg = 0;
        while (seg < n - 2 && q > xs[seg + 1]) seg++;
        double t = (q - xs[seg]) / h[seg];
        double t2 = t * t, t3 = t2 * t;
        return (2 * t3 - 3 * t2 + 1) * ys[seg]
            + (t3 - 2 * t2 + t) * h[seg] * m[seg]
            + (-2 * t3 + 3 * t2) * ys[seg + 1]
            + (t3 - t2) * h[seg] * m[seg + 1];
    }

    double EvalCurveDelta(double xSt)
    {
        double s = Math.Clamp(_strength, 0.0, 1.0);
        if (_mode == "m2f" && s > 0)
        {
            double sUp = 1.0 + 0.65 * s, sDn = 1.0 + 0.30 * s;
            return xSt >= 0 ? (sUp - 1.0) * 10.0 * Math.Tanh(xSt / 10.0) : (sDn - 1.0) * 7.0 * Math.Tanh(xSt / 7.0);
        }
        if (_mode == "f2m" && s > 0)
        {
            double sUp = 1.0 - 0.45 * s, sDn = 1.0 - 0.35 * s;
            return xSt >= 0 ? (sUp - 1.0) * 10.0 * Math.Tanh(xSt / 10.0) : (sDn - 1.0) * 7.0 * Math.Tanh(xSt / 7.0);
        }
        if (_mode == "custom" && _points.Count >= 2)
        {
            var xs = _points.Select(p => p[0]).ToArray();
            var ys = _points.Select(p => p[1]).ToArray();
            return PchipEval(xs, ys, xSt) - xSt;
        }
        return 0.0;
    }

    double MapLinear(double inHz) =>
        Math.Clamp(inHz * Math.Pow(2.0, _pitchSt / 12.0) + _offsetHz, 32.0, 1400.0);

    double MapFull(double inHz)
    {
        double piv = Math.Clamp(_baselineHz, 50.0, 500.0);
        double xSt = 12.0 * Math.Log2(inHz / piv);
        double ySt = xSt + EvalCurveDelta(xSt);
        double f0c = Math.Clamp(piv * Math.Pow(2.0, ySt / 12.0), 32.0, 1400.0);
        double y = Math.Clamp(f0c * Math.Pow(2.0, _pitchSt / 12.0) + _offsetHz, 32.0, 1400.0);
        if (_floorHz > 0)
        {
            double fl = _ceilingHz > 0 ? Math.Min(_floorHz, _ceilingHz) : _floorHz;
            if (y < fl) y = fl * Math.Pow(y / fl, Math.Clamp(_floorKeep, 0.0, 1.0));
        }
        if (_ceilingHz > 0 && y > _ceilingHz)
            y = _ceilingHz * Math.Pow(y / _ceilingHz, Math.Clamp(_ceilingKeep, 0.0, 1.0));
        return Math.Clamp(y, 32.0, 1400.0);
    }

    Point ControlPointScreen(int idx, Rect r)
    {
        double piv = Math.Clamp(_baselineHz, 50.0, 500.0);
        double inHz = Math.Clamp(piv * Math.Pow(2.0, _points[idx][0] / 12.0), InMinHz, InMaxHz);
        double f0c = Math.Clamp(piv * Math.Pow(2.0, _points[idx][1] / 12.0), 32.0, 1400.0);
        double outHz = Math.Clamp(f0c * Math.Pow(2.0, _pitchSt / 12.0) + _offsetHz, OutMinHz, OutMaxHz);
        return HzToPoint(inHz, outHz, r);
    }

    (double XSt, double YSt) ScreenToSt(Point pos, Rect r)
    {
        double tx = Math.Clamp((pos.X - r.X) / r.Width, 0.0, 1.0);
        double ty = Math.Clamp(1.0 - (pos.Y - r.Y) / r.Height, 0.0, 1.0);
        double inHz = InvLogNorm(tx, InMinHz, InMaxHz);
        double outHz = InvLogNorm(ty, OutMinHz, OutMaxHz);
        double piv = Math.Clamp(_baselineHz, 50.0, 500.0);
        double ratio = Math.Pow(2.0, _pitchSt / 12.0);
        double f0c = Math.Clamp((outHz - _offsetHz) / ratio, 32.0, 1400.0);
        return (Math.Clamp(12.0 * Math.Log2(inHz / piv), -18.0, 18.0),
                Math.Clamp(12.0 * Math.Log2(f0c / piv), -24.0, 24.0));
    }

    static double Dist(Point a, Point b) => double.Hypot(a.X - b.X, a.Y - b.Y);

    void OnPointerPressed(object sender, PointerRoutedEventArgs e)
    {
        if (_mode != "custom") return;
        var pt = e.GetCurrentPoint(_canvas);
        var pos = pt.Position;
        var r = PlotRect();
        if (pt.Properties.IsRightButtonPressed && _points.Count > 2)
        {
            for (int i = 1; i < _points.Count - 1; i++)
            {
                if (Dist(ControlPointScreen(i, r), pos) <= 12.0)
                {
                    _points.RemoveAt(i);
                    _onPointsChanged(_points.Select(p => new[] { p[0], p[1] }).ToList());
                    Redraw();
                    return;
                }
            }
            return;
        }
        if (!pt.Properties.IsLeftButtonPressed) return;
        for (int i = 0; i < _points.Count; i++)
        {
            if (Dist(ControlPointScreen(i, r), pos) <= 12.0)
            {
                _draggingPoint = i;
                _canvas.CapturePointer(e.Pointer);
                return;
            }
        }
        if (pos.X >= r.X && pos.X <= r.X + r.Width && pos.Y >= r.Y && pos.Y <= r.Y + r.Height && _points.Count < MaxCustomPoints)
        {
            var (xSt, ySt) = ScreenToSt(pos, r);
            if (_points.All(p => Math.Abs(p[0] - xSt) >= 0.75))
            {
                _points.Add([xSt, ySt]);
                _points.Sort((a, b) => a[0].CompareTo(b[0]));
                for (int i = 1; i < _points.Count; i++)
                    if (_points[i][1] < _points[i - 1][1]) _points[i][1] = _points[i - 1][1];
                _draggingPoint = _points.FindIndex(p => Math.Abs(p[0] - xSt) < 1e-3);
                _canvas.CapturePointer(e.Pointer);
                _onPointsChanged(_points.Select(p => new[] { p[0], p[1] }).ToList());
                Redraw();
            }
        }
    }

    void OnPointerMoved(object sender, PointerRoutedEventArgs e)
    {
        if (_mode != "custom" || _draggingPoint is not int idx || idx < 0 || idx >= _points.Count) return;
        var pos = e.GetCurrentPoint(_canvas).Position;
        var (xSt, ySt) = ScreenToSt(pos, PlotRect());
        if (idx > 0)
        {
            xSt = Math.Max(xSt, _points[idx - 1][0] + 0.5);
            ySt = Math.Max(ySt, _points[idx - 1][1]);
        }
        if (idx + 1 < _points.Count)
        {
            xSt = Math.Min(xSt, _points[idx + 1][0] - 0.5);
            ySt = Math.Min(ySt, _points[idx + 1][1]);
        }
        _points[idx] = [xSt, ySt];
        Redraw();
    }

    void OnPointerReleased(object sender, PointerRoutedEventArgs e)
    {
        if (_draggingPoint is not null)
        {
            _draggingPoint = null;
            _canvas.ReleasePointerCapture(e.Pointer);
            _onPointsChanged(_points.Select(p => new[] { p[0], p[1] }).ToList());
        }
    }

    void Redraw()
    {
        _canvas.Children.Clear();
        if (_canvas.ActualWidth < 80 || _canvas.ActualHeight < 60) return;
        var r = PlotRect();
        var accent = Color.FromArgb(255, 96, 165, 250);
        if (Application.Current.Resources.TryGetValue("SystemAccentColor", out object? res) && res is Color accentColor)
            accent = accentColor;
        var gridBrush = new SolidColorBrush(Color.FromArgb(36, 160, 160, 160));
        var labelBrush = new SolidColorBrush(Color.FromArgb(140, 160, 160, 160));

        // Floor / ceiling shaded zones
        if (_floorHz > OutMinHz)
        {
            double fy = HzToPoint(InMinHz, _floorHz, r).Y;
            double zh = Math.Max(r.Y + r.Height - fy, 0);
            if (zh > 1)
            {
                var rect = new Rectangle { Width = r.Width, Height = zh, Fill = new SolidColorBrush(Color.FromArgb(26, 242, 166, 64)) };
                Canvas.SetLeft(rect, r.X); Canvas.SetTop(rect, fy);
                _canvas.Children.Add(rect);
                _canvas.Children.Add(new Line { X1 = r.X, Y1 = fy, X2 = r.X + r.Width, Y2 = fy, Stroke = new SolidColorBrush(Color.FromArgb(140, 242, 166, 64)), StrokeThickness = 1 });
            }
        }
        if (_ceilingHz > OutMinHz && _ceilingHz < OutMaxHz)
        {
            double cy = HzToPoint(InMinHz, _ceilingHz, r).Y;
            double zh = Math.Max(cy - r.Y, 0);
            if (zh > 1)
            {
                var rect = new Rectangle { Width = r.Width, Height = zh, Fill = new SolidColorBrush(Color.FromArgb(26, 235, 97, 115)) };
                Canvas.SetLeft(rect, r.X); Canvas.SetTop(rect, r.Y);
                _canvas.Children.Add(rect);
                _canvas.Children.Add(new Line { X1 = r.X, Y1 = cy, X2 = r.X + r.Width, Y2 = cy, Stroke = new SolidColorBrush(Color.FromArgb(140, 235, 97, 115)), StrokeThickness = 1 });
            }
        }

        // Grid + labels
        foreach (double hz in GridHz)
        {
            var px = HzToPoint(hz, OutMinHz, r);
            _canvas.Children.Add(new Line { X1 = px.X, Y1 = r.Y, X2 = px.X, Y2 = r.Y + r.Height, Stroke = gridBrush, StrokeThickness = 1 });
            var tx = new TextBlock { Text = hz.ToString("0", Invariant), FontSize = 10, Foreground = labelBrush };
            Canvas.SetLeft(tx, px.X - 10); Canvas.SetTop(tx, r.Y + r.Height + 4);
            _canvas.Children.Add(tx);

            var py = HzToPoint(InMinHz, hz, r);
            _canvas.Children.Add(new Line { X1 = r.X, Y1 = py.Y, X2 = r.X + r.Width, Y2 = py.Y, Stroke = gridBrush, StrokeThickness = 1 });
            var ty = new TextBlock { Text = hz.ToString("0", Invariant), FontSize = 10, Foreground = labelBrush, Width = 36, TextAlignment = TextAlignment.Right };
            Canvas.SetLeft(ty, 4); Canvas.SetTop(ty, py.Y - 7);
            _canvas.Children.Add(ty);
        }

        // Baseline vertical guide
        double bx = HzToPoint(Math.Clamp(_baselineHz, InMinHz, InMaxHz), OutMinHz, r).X;
        _canvas.Children.Add(new Line { X1 = bx, Y1 = r.Y, X2 = bx, Y2 = r.Y + r.Height, Stroke = new SolidColorBrush(Color.FromArgb(90, accent.R, accent.G, accent.B)), StrokeThickness = 1.2 });

        // Flat linear reference line
        var refPts = new PointCollection();
        for (int i = 0; i <= 48; i++)
        {
            double inHz = InvLogNorm(i / 48.0, InMinHz, InMaxHz);
            refPts.Add(HzToPoint(inHz, MapLinear(inHz), r));
        }
        _canvas.Children.Add(new Polyline { Points = refPts, Stroke = new SolidColorBrush(Color.FromArgb(64, 160, 160, 160)), StrokeThickness = 1.2 });

        // Main effective curve (glow + crisp stroke)
        var curvePts = new PointCollection();
        for (int i = 0; i <= 100; i++)
        {
            double inHz = InvLogNorm(i / 100.0, InMinHz, InMaxHz);
            curvePts.Add(HzToPoint(inHz, MapFull(inHz), r));
        }
        _canvas.Children.Add(new Polyline { Points = curvePts, Stroke = new SolidColorBrush(Color.FromArgb(46, accent.R, accent.G, accent.B)), StrokeThickness = 6.0, StrokeLineJoin = PenLineJoin.Round });
        var curvePts2 = new PointCollection();
        foreach (var p in curvePts) curvePts2.Add(p);
        _canvas.Children.Add(new Polyline { Points = curvePts2, Stroke = new SolidColorBrush(accent), StrokeThickness = 2.4, StrokeLineJoin = PenLineJoin.Round });

        // Custom mode control points
        if (_mode == "custom")
        {
            for (int i = 0; i < _points.Count; i++)
            {
                var c = ControlPointScreen(i, r);
                double rad = _draggingPoint == i ? 6.5 : 5.0;
                var dot = new Ellipse { Width = rad * 2, Height = rad * 2, Fill = new SolidColorBrush(accent), Stroke = new SolidColorBrush(Microsoft.UI.Colors.White), StrokeThickness = 1.8 };
                Canvas.SetLeft(dot, c.X - rad); Canvas.SetTop(dot, c.Y - rad);
                _canvas.Children.Add(dot);
            }
        }

        // Live input & output pitch crosshairs, axis markers, curve-delta connector, and readout
        var inColor = Color.FromArgb(255, 56, 189, 248);
        if (_liveInHz >= 32.0 && _liveOutHz >= 32.0)
        {
            var lp = HzToPoint(_liveInHz, _liveOutHz, r);
            double axisX_y = r.Y + r.Height;

            // Vertical crosshair down to Input Hz axis
            _canvas.Children.Add(new Line
            {
                X1 = lp.X, Y1 = lp.Y, X2 = lp.X, Y2 = axisX_y,
                Stroke = new SolidColorBrush(Color.FromArgb(140, inColor.R, inColor.G, inColor.B)),
                StrokeThickness = 1.3,
            });
            // Horizontal crosshair left to Output Hz axis
            _canvas.Children.Add(new Line
            {
                X1 = r.X, Y1 = lp.Y, X2 = lp.X, Y2 = lp.Y,
                Stroke = new SolidColorBrush(Color.FromArgb(140, accent.R, accent.G, accent.B)),
                StrokeThickness = 1.3,
            });

            // Connector between flat-shift reference and live shaped output
            var refPt = HzToPoint(_liveInHz, MapLinear(_liveInHz), r);
            if (Math.Abs(refPt.Y - lp.Y) > 2.0)
            {
                _canvas.Children.Add(new Line
                {
                    X1 = refPt.X, Y1 = refPt.Y, X2 = lp.X, Y2 = lp.Y,
                    Stroke = new SolidColorBrush(Color.FromArgb(120, 180, 180, 180)),
                    StrokeThickness = 1.5,
                });
                var refDot = new Ellipse { Width = 6, Height = 6, Fill = new SolidColorBrush(Color.FromArgb(140, 180, 180, 180)) };
                Canvas.SetLeft(refDot, refPt.X - 3); Canvas.SetTop(refDot, refPt.Y - 3);
                _canvas.Children.Add(refDot);
            }

            // Input marker on bottom axis & Output marker on left axis
            var inMark = new Ellipse { Width = 8, Height = 8, Fill = new SolidColorBrush(inColor) };
            Canvas.SetLeft(inMark, lp.X - 4); Canvas.SetTop(inMark, axisX_y - 4);
            _canvas.Children.Add(inMark);

            var outMark = new Ellipse { Width = 8, Height = 8, Fill = new SolidColorBrush(accent) };
            Canvas.SetLeft(outMark, r.X - 4); Canvas.SetTop(outMark, lp.Y - 4);
            _canvas.Children.Add(outMark);

            var halo = new Ellipse { Width = 20, Height = 20, Fill = new SolidColorBrush(Color.FromArgb(55, accent.R, accent.G, accent.B)) };
            Canvas.SetLeft(halo, lp.X - 10); Canvas.SetTop(halo, lp.Y - 10);
            _canvas.Children.Add(halo);

            var dot = new Ellipse { Width = 11, Height = 11, Fill = new SolidColorBrush(accent), Stroke = new SolidColorBrush(Microsoft.UI.Colors.White), StrokeThickness = 2.0 };
            Canvas.SetLeft(dot, lp.X - 5.5); Canvas.SetTop(dot, lp.Y - 5.5);
            _canvas.Children.Add(dot);

            var badge = new TextBlock { Text = $"In {_liveInHz:0} Hz  →  Out {_liveOutHz:0} Hz", FontSize = 11.5 };
            Canvas.SetLeft(badge, r.X + 8); Canvas.SetTop(badge, r.Y + 4);
            _canvas.Children.Add(badge);
        }
        else
        {
            var badge = new TextBlock { Text = "In — Hz  →  Out — Hz", FontSize = 11, Foreground = labelBrush };
            Canvas.SetLeft(badge, r.X + 8); Canvas.SetTop(badge, r.Y + 4);
            _canvas.Children.Add(badge);
        }
    }
}

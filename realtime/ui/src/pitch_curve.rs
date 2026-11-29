//! Interactive 2D Pitch Shaping curve canvas (Input Hz -> Output Hz, log-Hz grid).
//!
//! Renders the combined effective mapping (contour curve + semitone shift + offset + floor + ceiling),
//! a live pitch dot riding the curve as you speak, and draggable control points in Custom mode.

use cosmic::iced::alignment::{Horizontal, Vertical};
use cosmic::iced::mouse;
use cosmic::iced::widget::canvas::{
    self, Canvas, Frame, Geometry, Path, Stroke, Text, stroke::LineCap, stroke::LineJoin,
};
use cosmic::iced::{Color, Length, Point, Rectangle, Size};
use cosmic::{Element, Renderer, Theme};

use crate::app::Message;

const IN_MIN_HZ: f32 = 60.0;
const IN_MAX_HZ: f32 = 480.0;
const OUT_MIN_HZ: f32 = 60.0;
const OUT_MAX_HZ: f32 = 640.0;
const PAD_L: f32 = 44.0;
const PAD_R: f32 = 16.0;
const PAD_T: f32 = 16.0;
const PAD_B: f32 = 26.0;
const GRID_HZ: [f32; 5] = [80.0, 120.0, 180.0, 260.0, 400.0];
const MAX_CUSTOM_POINTS: usize = 9;

#[derive(Clone, Debug)]
pub struct PitchCurveView {
    pub mode: String,
    pub strength: f32,
    pub baseline_hz: f32,
    pub pitch_st: f32,
    pub offset_hz: f32,
    pub floor_hz: f32,
    pub floor_keep: f32,
    pub ceiling_hz: f32,
    pub ceiling_keep: f32,
    pub points: Vec<[f32; 2]>,
    pub live_in_hz: f32,
    pub live_out_hz: f32,
}

#[derive(Default)]
pub struct CanvasState {
    dragging_point: Option<usize>,
    hover_point: Option<usize>,
}

pub fn view(props: PitchCurveView) -> Element<'static, Message> {
    Canvas::new(props)
        .width(Length::Fill)
        .height(Length::Fixed(215.0))
        .into()
}

fn log_norm(hz: f32, lo: f32, hi: f32) -> f32 {
    let clamped = hz.clamp(lo, hi);
    (clamped.ln() - lo.ln()) / (hi.ln() - lo.ln())
}

fn inv_log_norm(t: f32, lo: f32, hi: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    (lo.ln() + t * (hi.ln() - lo.ln())).exp()
}

fn plot_rect(bounds: Size) -> Rectangle {
    Rectangle {
        x: PAD_L,
        y: PAD_T,
        width: (bounds.width - PAD_L - PAD_R).max(40.0),
        height: (bounds.height - PAD_T - PAD_B).max(40.0),
    }
}

fn hz_to_point(in_hz: f32, out_hz: f32, r: Rectangle) -> Point {
    let tx = log_norm(in_hz, IN_MIN_HZ, IN_MAX_HZ);
    let ty = log_norm(out_hz, OUT_MIN_HZ, OUT_MAX_HZ);
    Point::new(r.x + tx * r.width, r.y + (1.0 - ty) * r.height)
}

fn pchip_eval(xs: &[f32], ys: &[f32], q: f32) -> f32 {
    let n = xs.len();
    if n == 0 {
        return q;
    }
    if n == 1 {
        return q + (ys[0] - xs[0]);
    }
    if q <= xs[0] {
        return ys[0] + (q - xs[0]);
    }
    if q >= xs[n - 1] {
        return ys[n - 1] + (q - xs[n - 1]);
    }
    let mut h = vec![0.0f32; n - 1];
    let mut d = vec![0.0f32; n - 1];
    for i in 0..n - 1 {
        h[i] = (xs[i + 1] - xs[i]).max(1e-4);
        d[i] = (ys[i + 1] - ys[i]) / h[i];
    }
    let mut m = vec![0.0f32; n];
    if n == 2 {
        m[0] = d[0];
        m[1] = d[0];
    } else {
        for i in 1..n - 1 {
            if d[i - 1] * d[i] > 0.0 {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
            }
        }
        let mut m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1]);
        if m0 * d[0] <= 0.0 {
            m0 = 0.0;
        } else if d[0] * d[1] <= 0.0 && m0.abs() > (3.0 * d[0]).abs() {
            m0 = 3.0 * d[0];
        }
        m[0] = m0;

        let mut mn = ((2.0 * h[n - 2] + h[n - 3]) * d[n - 2] - h[n - 2] * d[n - 3])
            / (h[n - 2] + h[n - 3]);
        if mn * d[n - 2] <= 0.0 {
            mn = 0.0;
        } else if d[n - 2] * d[n - 3] <= 0.0 && mn.abs() > (3.0 * d[n - 2]).abs() {
            mn = 3.0 * d[n - 2];
        }
        m[n - 1] = mn;
    }
    let mut seg = 0;
    while seg < n - 2 && q > xs[seg + 1] {
        seg += 1;
    }
    let t = (q - xs[seg]) / h[seg];
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * ys[seg] + h10 * h[seg] * m[seg] + h01 * ys[seg + 1] + h11 * h[seg] * m[seg + 1]
}

impl PitchCurveView {
    fn eval_curve_delta(&self, x_st: f32) -> f32 {
        let s = self.strength.clamp(0.0, 1.0);
        match self.mode.as_str() {
            "m2f" if s > 0.0 => {
                let (s_up, s_dn) = (1.0 + 0.65 * s, 1.0 + 0.30 * s);
                if x_st >= 0.0 {
                    (s_up - 1.0) * 10.0 * (x_st / 10.0).tanh()
                } else {
                    (s_dn - 1.0) * 7.0 * (x_st / 7.0).tanh()
                }
            }
            "f2m" if s > 0.0 => {
                let (s_up, s_dn) = (1.0 - 0.45 * s, 1.0 - 0.35 * s);
                if x_st >= 0.0 {
                    (s_up - 1.0) * 10.0 * (x_st / 10.0).tanh()
                } else {
                    (s_dn - 1.0) * 7.0 * (x_st / 7.0).tanh()
                }
            }
            "custom" if self.points.len() >= 2 => {
                let xs: Vec<f32> = self.points.iter().map(|p| p[0]).collect();
                let ys: Vec<f32> = self.points.iter().map(|p| p[1]).collect();
                pchip_eval(&xs, &ys, x_st) - x_st
            }
            _ => 0.0,
        }
    }

    fn map_linear(&self, in_hz: f32) -> f32 {
        let ratio = 2.0f32.powf(self.pitch_st / 12.0);
        (in_hz * ratio + self.offset_hz).clamp(32.0, 1400.0)
    }

    fn map_full(&self, in_hz: f32) -> f32 {
        let piv = self.baseline_hz.clamp(50.0, 500.0);
        let x_st = 12.0 * (in_hz / piv).log2();
        let y_st = x_st + self.eval_curve_delta(x_st);
        let f0_c = (piv * 2.0f32.powf(y_st / 12.0)).clamp(32.0, 1400.0);
        let ratio = 2.0f32.powf(self.pitch_st / 12.0);
        let mut y = (f0_c * ratio + self.offset_hz).clamp(32.0, 1400.0);
        if self.floor_hz > 0.0 {
            let fl = if self.ceiling_hz > 0.0 {
                self.floor_hz.min(self.ceiling_hz)
            } else {
                self.floor_hz
            };
            if y < fl {
                y = fl * (y / fl).powf(self.floor_keep.clamp(0.0, 1.0));
            }
        }
        if self.ceiling_hz > 0.0 && y > self.ceiling_hz {
            y = self.ceiling_hz * (y / self.ceiling_hz).powf(self.ceiling_keep.clamp(0.0, 1.0));
        }
        y.clamp(32.0, 1400.0)
    }

    fn control_point_screen(&self, idx: usize, r: Rectangle) -> Point {
        let piv = self.baseline_hz.clamp(50.0, 500.0);
        let pt = self.points[idx];
        let in_hz = (piv * 2.0f32.powf(pt[0] / 12.0)).clamp(IN_MIN_HZ, IN_MAX_HZ);
        let f0_c = (piv * 2.0f32.powf(pt[1] / 12.0)).clamp(32.0, 1400.0);
        let ratio = 2.0f32.powf(self.pitch_st / 12.0);
        let out_hz = (f0_c * ratio + self.offset_hz).clamp(OUT_MIN_HZ, OUT_MAX_HZ);
        hz_to_point(in_hz, out_hz, r)
    }

    fn screen_to_st(&self, pos: Point, r: Rectangle) -> (f32, f32) {
        let tx = ((pos.x - r.x) / r.width).clamp(0.0, 1.0);
        let ty = (1.0 - (pos.y - r.y) / r.height).clamp(0.0, 1.0);
        let in_hz = inv_log_norm(tx, IN_MIN_HZ, IN_MAX_HZ);
        let out_hz = inv_log_norm(ty, OUT_MIN_HZ, OUT_MAX_HZ);
        let piv = self.baseline_hz.clamp(50.0, 500.0);
        let ratio = 2.0f32.powf(self.pitch_st / 12.0);
        let f0_c = ((out_hz - self.offset_hz) / ratio).clamp(32.0, 1400.0);
        let x_st = (12.0 * (in_hz / piv).log2()).clamp(-18.0, 18.0);
        let y_st = (12.0 * (f0_c / piv).log2()).clamp(-24.0, 24.0);
        (x_st, y_st)
    }
}

impl canvas::Program<Message, Theme, Renderer> for PitchCurveView {
    type State = CanvasState;

    fn update(
        &self,
        state: &mut Self::State,
        event: &cosmic::iced::Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<canvas::Action<Message>> {
        if self.mode != "custom" {
            state.dragging_point = None;
            state.hover_point = None;
            return None;
        }
        let r = plot_rect(bounds.size());
        let cosmic::iced::Event::Mouse(mouse_event) = event else {
            return None;
        };
        let pos = cursor.position_in(bounds);

        match mouse_event {
            mouse::Event::CursorMoved { .. } => {
                let p = pos?;
                if let Some(idx) = state.dragging_point {
                    let mut pts = self.points.clone();
                    if idx < pts.len() {
                        let (mut x_st, mut y_st) = self.screen_to_st(p, r);
                        if idx > 0 {
                            x_st = x_st.max(pts[idx - 1][0] + 0.5);
                            y_st = y_st.max(pts[idx - 1][1]);
                        }
                        if idx + 1 < pts.len() {
                            x_st = x_st.min(pts[idx + 1][0] - 0.5);
                            y_st = y_st.min(pts[idx + 1][1]);
                        }
                        pts[idx] = [x_st, y_st];
                        return Some(canvas::Action::publish(Message::PitchCurvePointsChanged(pts)));
                    }
                }
                let hit = (0..self.points.len()).find(|&i| {
                    let c = self.control_point_screen(i, r);
                    c.distance(p) <= 11.0
                });
                state.hover_point = hit;
                None
            }
            mouse::Event::ButtonPressed(mouse::Button::Left) => {
                let p = pos?;
                if let Some(idx) = (0..self.points.len()).find(|&i| {
                    let c = self.control_point_screen(i, r);
                    c.distance(p) <= 12.0
                }) {
                    state.dragging_point = Some(idx);
                    return Some(canvas::Action::capture());
                }
                // Click inside plot to insert a new control point
                if r.contains(p) && self.points.len() < MAX_CUSTOM_POINTS {
                    let (x_st, y_st) = self.screen_to_st(p, r);
                    let mut pts = self.points.clone();
                    if pts.iter().all(|pt| (pt[0] - x_st).abs() >= 0.75) {
                        pts.push([x_st, y_st]);
                        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
                        for i in 1..pts.len() {
                            if pts[i][1] < pts[i - 1][1] {
                                pts[i][1] = pts[i - 1][1];
                            }
                        }
                        if let Some(new_idx) = pts.iter().position(|pt| (pt[0] - x_st).abs() < 1e-3) {
                            state.dragging_point = Some(new_idx);
                        }
                        return Some(canvas::Action::publish(Message::PitchCurvePointsChanged(pts)));
                    }
                }
                None
            }
            mouse::Event::ButtonPressed(mouse::Button::Right) => {
                let p = pos?;
                if self.points.len() > 2 {
                    if let Some(idx) = (0..self.points.len()).find(|&i| {
                        i > 0 && i + 1 < self.points.len() && self.control_point_screen(i, r).distance(p) <= 12.0
                    }) {
                        let mut pts = self.points.clone();
                        pts.remove(idx);
                        state.dragging_point = None;
                        state.hover_point = None;
                        return Some(canvas::Action::publish(Message::PitchCurvePointsChanged(pts)));
                    }
                }
                None
            }
            mouse::Event::ButtonReleased(mouse::Button::Left) => {
                if state.dragging_point.take().is_some() {
                    return Some(canvas::Action::capture());
                }
                None
            }
            _ => None,
        }
    }

    fn draw(
        &self,
        state: &Self::State,
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry<Renderer>> {
        let cosmic_theme = theme.cosmic();
        let accent: Color = cosmic_theme.accent_color().into();
        let bg_base: Color = cosmic_theme.bg_component_color().into();
        let text_col: Color = cosmic_theme.on_bg_color().into();
        let muted = Color { a: 0.45, ..text_col };
        let grid_col = Color { a: 0.14, ..text_col };

        let mut frame = Frame::new(renderer, bounds.size());
        let r = plot_rect(bounds.size());

        // Rounded card backdrop
        let card = Path::rounded_rectangle(Point::ORIGIN, bounds.size(), 10.0.into());
        frame.fill(&card, Color { a: 0.65, ..bg_base });
        frame.stroke(
            &card,
            Stroke::default().with_color(Color { a: 0.12, ..text_col }).with_width(1.0),
        );

        // Shaded floor / ceiling soft-limit zones
        if self.floor_hz > OUT_MIN_HZ {
            let fy = hz_to_point(IN_MIN_HZ, self.floor_hz, r).y;
            let zone_h = (r.y + r.height - fy).max(0.0);
            if zone_h > 1.0 {
                frame.fill_rectangle(
                    Point::new(r.x, fy),
                    Size::new(r.width, zone_h),
                    Color::from_rgba(0.95, 0.65, 0.25, 0.10),
                );
                let line = Path::line(Point::new(r.x, fy), Point::new(r.x + r.width, fy));
                frame.stroke(
                    &line,
                    Stroke::default()
                        .with_color(Color::from_rgba(0.95, 0.65, 0.25, 0.55))
                        .with_width(1.0),
                );
            }
        }
        if self.ceiling_hz > OUT_MIN_HZ && self.ceiling_hz < OUT_MAX_HZ {
            let cy = hz_to_point(IN_MIN_HZ, self.ceiling_hz, r).y;
            let zone_h = (cy - r.y).max(0.0);
            if zone_h > 1.0 {
                frame.fill_rectangle(
                    Point::new(r.x, r.y),
                    Size::new(r.width, zone_h),
                    Color::from_rgba(0.92, 0.38, 0.45, 0.10),
                );
                let line = Path::line(Point::new(r.x, cy), Point::new(r.x + r.width, cy));
                frame.stroke(
                    &line,
                    Stroke::default()
                        .with_color(Color::from_rgba(0.92, 0.38, 0.45, 0.55))
                        .with_width(1.0),
                );
            }
        }

        // Musical log-Hz gridlines + axis labels
        for &hz in &GRID_HZ {
            let p_x = hz_to_point(hz, OUT_MIN_HZ, r);
            frame.stroke(
                &Path::line(Point::new(p_x.x, r.y), Point::new(p_x.x, r.y + r.height)),
                Stroke::default().with_color(grid_col).with_width(1.0),
            );
            frame.fill_text(Text {
                content: format!("{hz:.0}"),
                position: Point::new(p_x.x, r.y + r.height + 5.0),
                color: muted,
                size: 10.5.into(),
                align_x: Horizontal::Center.into(),
                align_y: Vertical::Top,
                ..Text::default()
            });

            let p_y = hz_to_point(IN_MIN_HZ, hz, r);
            frame.stroke(
                &Path::line(Point::new(r.x, p_y.y), Point::new(r.x + r.width, p_y.y)),
                Stroke::default().with_color(grid_col).with_width(1.0),
            );
            frame.fill_text(Text {
                content: format!("{hz:.0}"),
                position: Point::new(r.x - 6.0, p_y.y),
                color: muted,
                size: 10.5.into(),
                align_x: Horizontal::Right.into(),
                align_y: Vertical::Center,
                ..Text::default()
            });
        }

        // Baseline (pivot) vertical guide
        let piv = self.baseline_hz.clamp(IN_MIN_HZ, IN_MAX_HZ);
        let px = hz_to_point(piv, OUT_MIN_HZ, r).x;
        frame.stroke(
            &Path::line(Point::new(px, r.y), Point::new(px, r.y + r.height)),
            Stroke::default().with_color(Color { a: 0.35, ..accent }).with_width(1.2),
        );

        // Flat linear reference curve (no shaping)
        let ref_path = Path::new(|b| {
            for i in 0..=48 {
                let t = i as f32 / 48.0;
                let in_hz = inv_log_norm(t, IN_MIN_HZ, IN_MAX_HZ);
                let out_hz = self.map_linear(in_hz);
                let pt = hz_to_point(in_hz, out_hz, r);
                if i == 0 {
                    b.move_to(pt);
                } else {
                    b.line_to(pt);
                }
            }
        });
        frame.stroke(
            &ref_path,
            Stroke::default().with_color(Color { a: 0.25, ..text_col }).with_width(1.2),
        );

        // Effective shaped curve (subtle glow + crisp main stroke)
        let curve_path = Path::new(|b| {
            for i in 0..=120 {
                let t = i as f32 / 120.0;
                let in_hz = inv_log_norm(t, IN_MIN_HZ, IN_MAX_HZ);
                let out_hz = self.map_full(in_hz);
                let pt = hz_to_point(in_hz, out_hz, r);
                if i == 0 {
                    b.move_to(pt);
                } else {
                    b.line_to(pt);
                }
            }
        });
        frame.stroke(
            &curve_path,
            Stroke {
                width: 6.0,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                ..Stroke::default().with_color(Color { a: 0.18, ..accent })
            },
        );
        frame.stroke(
            &curve_path,
            Stroke {
                width: 2.5,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                ..Stroke::default().with_color(accent)
            },
        );

        // Draggable control points in Custom mode
        if self.mode == "custom" {
            for i in 0..self.points.len() {
                let c = self.control_point_screen(i, r);
                let active = state.dragging_point == Some(i) || state.hover_point == Some(i);
                let radius = if active { 6.5 } else { 5.0 };
                frame.fill(&Path::circle(c, radius + 2.0), Color { a: 0.22, ..accent });
                frame.fill(&Path::circle(c, radius), accent);
                frame.fill(&Path::circle(c, 2.2), Color::WHITE);
            }
        }

        // Live input & output pitch crosshairs, axis markers, curve-delta connector, and readout
        let in_color = Color::from_rgb(0.22, 0.74, 0.97); // crisp cyan for input pitch
        if self.live_in_hz >= 32.0 && self.live_out_hz >= 32.0 {
            let live_pt = hz_to_point(self.live_in_hz, self.live_out_hz, r);
            let axis_x_pt = Point::new(live_pt.x, r.y + r.height);
            let axis_y_pt = Point::new(r.x, live_pt.y);

            // Vertical crosshair down to Input Hz axis
            frame.stroke(
                &Path::line(live_pt, axis_x_pt),
                Stroke::default()
                    .with_color(Color { a: 0.55, ..in_color })
                    .with_width(1.3),
            );
            // Horizontal crosshair left to Output Hz axis
            frame.stroke(
                &Path::line(live_pt, axis_y_pt),
                Stroke::default()
                    .with_color(Color { a: 0.55, ..accent })
                    .with_width(1.3),
            );

            // Connector between flat-shift reference and live shaped output
            let ref_pt = hz_to_point(self.live_in_hz, self.map_linear(self.live_in_hz), r);
            if (ref_pt.y - live_pt.y).abs() > 2.0 {
                frame.stroke(
                    &Path::line(ref_pt, live_pt),
                    Stroke::default()
                        .with_color(Color { a: 0.45, ..text_col })
                        .with_width(1.5),
                );
                frame.fill(&Path::circle(ref_pt, 3.0), Color { a: 0.55, ..text_col });
            }

            // Input marker on bottom axis & Output marker on left axis
            frame.fill(&Path::circle(axis_x_pt, 4.0), in_color);
            frame.fill(&Path::circle(axis_y_pt, 4.0), accent);

            // Glowing live intersection dot
            frame.fill(&Path::circle(live_pt, 11.0), Color { a: 0.22, ..accent });
            frame.fill(&Path::circle(live_pt, 6.0), Color::WHITE);
            frame.fill(&Path::circle(live_pt, 4.0), accent);

            frame.fill_text(Text {
                content: format!("In {:.0} Hz  →  Out {:.0} Hz", self.live_in_hz, self.live_out_hz),
                position: Point::new(r.x + 8.0, r.y + 4.0),
                color: text_col,
                size: 11.5.into(),
                align_x: Horizontal::Left.into(),
                align_y: Vertical::Top,
                ..Text::default()
            });
        } else {
            frame.fill_text(Text {
                content: "In — Hz  →  Out — Hz".to_string(),
                position: Point::new(r.x + 8.0, r.y + 4.0),
                color: muted,
                size: 11.0.into(),
                align_x: Horizontal::Left.into(),
                align_y: Vertical::Top,
                ..Text::default()
            });
        }

        vec![frame.into_geometry()]
    }

    fn mouse_interaction(
        &self,
        state: &Self::State,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Interaction {
        if self.mode != "custom" {
            return mouse::Interaction::default();
        }
        if state.dragging_point.is_some() {
            return mouse::Interaction::Grabbing;
        }
        if state.hover_point.is_some() {
            return mouse::Interaction::Grab;
        }
        if cursor.is_over(bounds) {
            mouse::Interaction::Crosshair
        } else {
            mouse::Interaction::default()
        }
    }
}

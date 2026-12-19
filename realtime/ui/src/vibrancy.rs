//! macOS-inspired vibrancy ("smart blending") for COSMIC surfaces and foregrounds.
//!
//! Instead of placing flat neutral-gray pills, borders, and muted labels over the
//! window surface, foreground elements pull subtle hue and brightness from the
//! active backdrop and accent palette—using `plusLighter`-style additive lift in
//! dark mode, `plusDarker`-style burn in light mode, and directional top-lit
//! etched rims so controls look recessed into glass rather than pasted on top.

use std::borrow::Cow;

use cosmic::app::{Action as AppAction, Core};
use cosmic::iced::border::Radius;
use cosmic::iced::gradient::Linear;
use cosmic::iced::{Background, Border, Color, Gradient, Length, Radians, Shadow, Vector};
use cosmic::prelude::*;
use cosmic::widget::segmented_button::{self, Appearance, ItemAppearance, ItemStatusAppearance};
use cosmic::widget::{self, menu, settings};
use cosmic::Theme;

fn mix(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    Color {
        r: a.r + (b.r - a.r) * t,
        g: a.g + (b.g - a.g) * t,
        b: a.b + (b.b - a.b) * t,
        a: a.a + (b.a - a.a) * t,
    }
}

fn with_alpha(c: Color, a: f32) -> Color {
    Color {
        a: a.clamp(0.0, 1.0),
        ..c
    }
}

/// Dark-mode `plusLighter` (Linear Dodge) approximation: shifts brightness up
/// while preserving the underlying surface + accent chroma instead of graying out.
fn plus_lighter(base: Color, tint: Color, tint_amount: f32, lift: f32, alpha: f32) -> Color {
    let c = mix(base, tint, tint_amount);
    Color {
        r: (c.r + lift).clamp(0.0, 1.0),
        g: (c.g + lift).clamp(0.0, 1.0),
        b: (c.b + lift).clamp(0.0, 1.0),
        a: alpha.clamp(0.0, 1.0),
    }
}

/// Light-mode `plusDarker` (Linear Burn) approximation: deepens brightness while
/// keeping the underlying surface + accent hue alive rather than washing out to gray.
fn plus_darker(base: Color, tint: Color, tint_amount: f32, burn: f32, alpha: f32) -> Color {
    let c = mix(base, tint, tint_amount);
    Color {
        r: (c.r - burn).clamp(0.0, 1.0),
        g: (c.g - burn).clamp(0.0, 1.0),
        b: (c.b - burn).clamp(0.0, 1.0),
        a: alpha.clamp(0.0, 1.0),
    }
}

fn vertical_gradient(top: Color, bottom: Color) -> Background {
    Background::Gradient(Gradient::Linear(
        Linear::new(Radians::PI)
            .add_stop(0.0, top)
            .add_stop(1.0, bottom),
    ))
}

/// Chroma-preserving muted text for section headers ("Voice", "Audio", "Library"...):
/// subtly pulls temperature from the backdrop and accent color so it looks etched in.
pub fn heading_text_style(theme: &Theme) -> cosmic::iced::widget::text::Style {
    let cosmic = theme.cosmic();
    let selected_fill = cosmic.accent.base.into();
    let selected_text_color = Some(cosmic.on_accent_color().into());
    if cosmic.is_high_contrast {
        return cosmic::iced::widget::text::Style {
            color: None,
            selected_fill,
            selected_text_color,
        };
    }
    let on_bg: Color = cosmic.on_bg_color().into();
    let bg: Color = cosmic.background(theme.transparent).base.into();
    let accent: Color = cosmic.accent_text_color().into();
    let tinted = mix(mix(on_bg, bg, 0.14), accent, 0.14);
    cosmic::iced::widget::text::Style {
        color: Some(with_alpha(tinted, if cosmic.is_dark { 0.86 } else { 0.82 })),
        selected_fill,
        selected_text_color,
    }
}

/// Chroma-preserving muted secondary caption text.
pub fn caption_text_style(theme: &Theme) -> cosmic::iced::widget::text::Style {
    let cosmic = theme.cosmic();
    let selected_fill = cosmic.accent.base.into();
    let selected_text_color = Some(cosmic.on_accent_color().into());
    if cosmic.is_high_contrast {
        return cosmic::iced::widget::text::Style {
            color: None,
            selected_fill,
            selected_text_color,
        };
    }
    let on_bg: Color = cosmic.on_bg_color().into();
    let bg: Color = cosmic.background(theme.transparent).base.into();
    let accent: Color = cosmic.accent_text_color().into();
    let tinted = mix(mix(on_bg, bg, 0.22), accent, 0.10);
    cosmic::iced::widget::text::Style {
        color: Some(with_alpha(tinted, if cosmic.is_dark { 0.74 } else { 0.70 })),
        selected_fill,
        selected_text_color,
    }
}

/// A section heading with subtle backdrop-infused vibrancy.
pub fn section_heading<'a>(
    title: impl Into<Cow<'a, str>> + 'a,
) -> widget::Text<'a, Theme, cosmic::Renderer> {
    widget::text::heading(title).class(cosmic::theme::Text::Custom(heading_text_style))
}

/// A secondary caption with subtle backdrop-infused vibrancy.
pub fn caption<'a>(
    text: impl Into<Cow<'a, str>> + 'a,
) -> widget::Text<'a, Theme, cosmic::Renderer> {
    widget::text::caption(text).class(cosmic::theme::Text::Custom(caption_text_style))
}

/// A settings section card with an etched glass surface and rim.
pub fn section<'a, Message: Clone + 'static>() -> settings::Section<'a, Message> {
    settings::section::with_column(widget::list_column().style(card_style()))
}

/// A titled settings section card with a vibrant etched heading and glass card surface.
pub fn section_titled<'a, Message: Clone + 'static>(
    title: impl Into<Cow<'a, str>> + 'a,
) -> settings::Section<'a, Message> {
    section().header(section_heading(title))
}

/// Etched glass container style for settings cards and banners.
pub fn card_style() -> cosmic::theme::Container<'static> {
    cosmic::theme::Container::custom(|theme| {
        let cosmic = theme.cosmic();
        let comp = &cosmic.background(theme.transparent).component;
        let base: Color = comp.base.into();
        let on: Color = comp.on.into();
        let accent: Color = cosmic.accent_color().into();
        let radius: Radius = cosmic.corner_radii.radius_s.into();

        if cosmic.is_high_contrast {
            return cosmic::iced::widget::container::Style {
                icon_color: Some(on),
                text_color: Some(on),
                background: Some(Background::Color(base)),
                border: Border {
                    color: comp.border.into(),
                    width: 1.0,
                    radius,
                },
                ..Default::default()
            };
        }

        let (top, bottom, rim) = if cosmic.is_dark {
            (
                plus_lighter(base, accent, 0.04, 0.028, base.a.max(0.84)),
                plus_lighter(base, accent, 0.02, 0.004, base.a.max(0.80)),
                with_alpha(
                    plus_lighter(base, accent, 0.14, 0.16, 1.0),
                    0.26,
                ),
            )
        } else {
            (
                plus_lighter(base, Color::WHITE, 0.25, 0.02, base.a.max(0.88)),
                plus_darker(base, accent, 0.03, 0.012, base.a.max(0.84)),
                with_alpha(
                    plus_darker(base, accent, 0.12, 0.14, 1.0),
                    0.22,
                ),
            )
        };

        cosmic::iced::widget::container::Style {
            icon_color: Some(on),
            text_color: Some(on),
            background: Some(vertical_gradient(top, bottom)),
            border: Border {
                color: rim,
                width: 1.0,
                radius,
            },
            shadow: Shadow::default(),
            snap: true,
        }
    })
}

/// Ambient glass tint state for the bottom control bar.
#[derive(Clone, Copy, Debug)]
pub enum ControlBarTint {
    Idle,
    /// Active voice conversion (`0..=1` intensity).
    Accent(f32),
    /// Active passthrough (`0..=1` intensity).
    Amber(f32),
}

/// Etched glass container style for the bottom control bar, optionally infused
/// with a subtle live state/audio-reactive tint.
pub fn control_bar_style(mode: ControlBarTint) -> cosmic::theme::Container<'static> {
    cosmic::theme::Container::custom(move |theme| {
        let cosmic = theme.cosmic();
        let comp = &cosmic.background(theme.transparent).component;
        let base: Color = comp.base.into();
        let on: Color = comp.on.into();
        let accent: Color = cosmic.accent_color().into();
        let radius: Radius = cosmic.corner_radii.radius_s.into();

        let live_tint = match mode {
            ControlBarTint::Idle => None,
            ControlBarTint::Accent(level) => Some((accent, level.clamp(0.0, 1.0))),
            ControlBarTint::Amber(level) => {
                Some((Color::from_rgb(0.96, 0.68, 0.15), level.clamp(0.0, 1.0)))
            }
        };

        if cosmic.is_high_contrast {
            let (border_color, width) = match live_tint {
                Some((tint, _)) => (tint, 1.5),
                None => (comp.border.into(), 1.0),
            };
            return cosmic::iced::widget::container::Style {
                icon_color: Some(on),
                text_color: Some(on),
                background: Some(Background::Color(base)),
                border: Border {
                    color: border_color,
                    width,
                    radius,
                },
                ..Default::default()
            };
        }

        let (bleed_color, bleed_strength) = match live_tint {
            Some((tint, level)) => (tint, 0.055 + 0.065 * level),
            None => (accent, 0.035),
        };

        let (top, bottom, idle_rim) = if cosmic.is_dark {
            (
                plus_lighter(base, bleed_color, bleed_strength, 0.042, base.a.max(0.88)),
                plus_lighter(base, bleed_color, bleed_strength * 0.5, 0.008, base.a.max(0.84)),
                with_alpha(plus_lighter(base, accent, 0.16, 0.20, 1.0), 0.34),
            )
        } else {
            (
                plus_lighter(base, bleed_color, bleed_strength * 0.7, 0.025, base.a.max(0.90)),
                plus_darker(base, bleed_color, bleed_strength * 0.5, 0.014, base.a.max(0.86)),
                with_alpha(plus_darker(base, accent, 0.14, 0.18, 1.0), 0.28),
            )
        };

        let (border_color, border_width) = match live_tint {
            Some((tint, level)) => (with_alpha(tint, 0.46 + 0.28 * level), 1.5),
            None => (idle_rim, 1.0),
        };

        cosmic::iced::widget::container::Style {
            icon_color: Some(on),
            text_color: Some(on),
            background: Some(vertical_gradient(top, bottom)),
            border: Border {
                color: border_color,
                width: border_width,
                radius,
            },
            shadow: Shadow {
                color: Color::from_rgba(0.0, 0.0, 0.0, if cosmic.is_dark { 0.24 } else { 0.10 }),
                offset: Vector::new(0.0, 2.0),
                blur_radius: 10.0,
            },
            snap: true,
        }
    })
}

fn nav_pill_status(
    pane_base: Color,
    accent: Color,
    text_color: Color,
    radius: Radius,
    is_dark: bool,
    strength: f32,
) -> ItemStatusAppearance {
    let (top, bottom, rim) = if is_dark {
        (
            with_alpha(
                plus_lighter(pane_base, accent, 0.26, 0.24, 1.0),
                0.28 * strength,
            ),
            with_alpha(
                plus_lighter(pane_base, accent, 0.18, 0.12, 1.0),
                0.18 * strength,
            ),
            with_alpha(
                plus_lighter(pane_base, accent, 0.30, 0.36, 1.0),
                0.32 * strength,
            ),
        )
    } else {
        (
            with_alpha(
                plus_darker(pane_base, accent, 0.22, 0.10, 1.0),
                0.14 * strength,
            ),
            with_alpha(
                plus_darker(pane_base, accent, 0.28, 0.16, 1.0),
                0.21 * strength,
            ),
            with_alpha(
                plus_darker(pane_base, accent, 0.26, 0.24, 1.0),
                0.24 * strength,
            ),
        )
    };
    let item = ItemAppearance {
        border: Border {
            color: rim,
            width: 1.0,
            radius,
        },
    };
    ItemStatusAppearance {
        background: Some(vertical_gradient(top, bottom)),
        first: item,
        middle: item,
        last: item,
        text_color,
    }
}

fn nav_segmented_style(theme: &Theme) -> Appearance {
    let cosmic = theme.cosmic();
    let pane = cosmic.primary(theme.transparent);
    let pane_base: Color = pane.base.into();
    let on_pane: Color = pane.on.into();
    let accent: Color = cosmic.accent_color().into();
    let accent_text: Color = cosmic.accent_text_color().into();
    let radius: Radius = cosmic.corner_radii.radius_s.into();

    if cosmic.is_high_contrast {
        let item = ItemAppearance {
            border: Border {
                color: pane.component.border.into(),
                width: 1.0,
                radius,
            },
        };
        let active = ItemStatusAppearance {
            background: Some(Background::Color(with_alpha(accent, 0.28))),
            first: item,
            middle: item,
            last: item,
            text_color: accent_text,
        };
        return Appearance {
            active_width: 0.0,
            border: Border::default(),
            inactive: ItemStatusAppearance {
                background: None,
                first: item,
                middle: item,
                last: item,
                text_color: on_pane,
            },
            hover: nav_pill_status(pane_base, accent, accent_text, radius, cosmic.is_dark, 0.55),
            pressed: nav_pill_status(pane_base, accent, accent_text, radius, cosmic.is_dark, 0.42),
            active,
            ..Default::default()
        };
    }

    // Inactive items pull subtle hue from the sidebar backdrop and accent rather than flat gray.
    let muted_fg = with_alpha(
        mix(mix(on_pane, pane_base, 0.16), accent_text, 0.10),
        if cosmic.is_dark { 0.76 } else { 0.74 },
    );
    // Active item snaps to a luminous accent-infused foreground over the etched glass pill.
    let active_fg = mix(on_pane, accent_text, if cosmic.is_dark { 0.68 } else { 0.74 });
    let hover_fg = mix(on_pane, accent_text, 0.30);

    let inactive_item = ItemAppearance {
        border: Border {
            color: Color::TRANSPARENT,
            width: 0.0,
            radius,
        },
    };

    Appearance {
        active_width: 0.0,
        border: Border::default(),
        inactive: ItemStatusAppearance {
            background: None,
            first: inactive_item,
            middle: inactive_item,
            last: inactive_item,
            text_color: muted_fg,
        },
        hover: nav_pill_status(pane_base, accent, hover_fg, radius, cosmic.is_dark, 0.55),
        pressed: nav_pill_status(pane_base, accent, hover_fg, radius, cosmic.is_dark, 0.40),
        active: nav_pill_status(pane_base, accent, active_fg, radius, cosmic.is_dark, 1.0),
        ..Default::default()
    }
}

fn nav_container_style(theme: &Theme) -> cosmic::iced::widget::container::Style {
    let cosmic = theme.cosmic();
    let pane = cosmic.primary(theme.transparent);
    let base: Color = pane.base.into();
    let on: Color = cosmic.on_bg_color().into();
    let accent: Color = cosmic.accent_color().into();
    let radius: Radius = cosmic.corner_radii.radius_s.into();

    if cosmic.is_high_contrast {
        return cosmic::iced::widget::container::Style {
            icon_color: Some(on),
            text_color: Some(on),
            background: Some(Background::Color(base)),
            border: Border {
                width: 1.0,
                color: pane.divider.into(),
                radius,
            },
            shadow: Shadow::default(),
            snap: true,
        };
    }

    let (top, bottom, rim) = if cosmic.is_dark {
        (
            plus_lighter(base, accent, 0.045, 0.022, (base.a * 0.94).max(0.76)),
            plus_lighter(base, accent, 0.025, 0.002, (base.a * 0.92).max(0.72)),
            with_alpha(plus_lighter(base, accent, 0.16, 0.18, 1.0), 0.24),
        )
    } else {
        (
            plus_lighter(base, Color::WHITE, 0.30, 0.018, (base.a * 0.94).max(0.80)),
            plus_darker(base, accent, 0.035, 0.014, (base.a * 0.92).max(0.76)),
            with_alpha(plus_darker(base, accent, 0.14, 0.15, 1.0), 0.20),
        )
    };

    cosmic::iced::widget::container::Style {
        icon_color: Some(on),
        text_color: Some(on),
        background: Some(vertical_gradient(top, bottom)),
        border: Border {
            width: 1.0,
            color: rim,
            radius,
        },
        shadow: Shadow::default(),
        snap: true,
    }
}

/// Custom vibrant navigation sidebar replacing libcosmic's flat neutral-gray selection bar.
pub fn nav_bar<'a, Message: Clone + 'static>(
    nav_model: &'a widget::nav_bar::Model,
    core: &Core,
    context_menu: Option<Vec<menu::Tree<cosmic::Action<Message>>>>,
) -> Option<Element<'a, cosmic::Action<Message>>> {
    if !core.nav_bar_active() {
        return None;
    }

    let space = cosmic::theme::spacing();
    let segmented = segmented_button::vertical(nav_model)
        .on_activate(|id| cosmic::Action::Cosmic(AppAction::NavBar(id)))
        .on_context(|id| cosmic::Action::Cosmic(AppAction::NavBarContext(id)))
        .context_menu(context_menu)
        .window_id_maybe(core.main_window_id())
        .on_surface_action(|action| cosmic::Action::Surface(action.flatten()))
        .button_height(34)
        .button_padding([space.space_s, space.space_xxs, space.space_s, space.space_xxs])
        .button_spacing(space.space_xs)
        .spacing(space.space_xxxs)
        .style(cosmic::theme::SegmentedButton::Custom(Box::new(
            nav_segmented_style,
        )));

    let inner = widget::scrollable(widget::container(segmented).padding(space.space_xxs))
        .height(Length::Fill);

    let mut outer = widget::container(inner)
        .width(Length::Shrink)
        .height(Length::Fill)
        .class(cosmic::theme::Container::custom(nav_container_style));

    if !core.is_condensed() {
        outer = outer.max_width(280);
    }

    Some(outer.into())
}

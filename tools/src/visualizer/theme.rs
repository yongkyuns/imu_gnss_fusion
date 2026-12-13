use eframe::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, Stroke, Style, TextStyle, Theme, Visuals,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiDensity {
    Comfortable,
    Compact,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UiTheme {
    Light,
    #[default]
    Dark,
}

/// Shared visual roles for the workspace, drawers, and ordinary egui widgets.
#[derive(Clone, Copy)]
pub struct UiPalette {
    pub canvas: Color32,
    pub surface: Color32,
    pub raised: Color32,
    pub hover: Color32,
    pub text: Color32,
    pub muted_text: Color32,
    pub outline: Color32,
    pub control_outline: Color32,
    pub accent: Color32,
    pub on_accent: Color32,
    pub selection: Color32,
    pub on_selection: Color32,
    pub warning: Color32,
    pub error: Color32,
    pub link: Color32,
}

impl UiPalette {
    pub fn from_visuals(visuals: &Visuals) -> Self {
        if visuals.dark_mode {
            UiTheme::Dark.palette()
        } else {
            UiTheme::Light.palette()
        }
    }
}

impl UiTheme {
    pub fn palette(self) -> UiPalette {
        match self {
            Self::Dark => UiPalette {
                canvas: Color32::from_rgb(20, 23, 28),
                surface: Color32::from_rgb(27, 31, 37),
                raised: Color32::from_rgb(34, 39, 47),
                hover: Color32::from_rgb(43, 50, 60),
                text: Color32::from_rgb(234, 239, 246),
                muted_text: Color32::from_rgb(166, 178, 194),
                outline: Color32::from_rgb(47, 55, 66),
                control_outline: Color32::from_rgb(68, 81, 98),
                accent: Color32::from_rgb(239, 139, 94),
                on_accent: Color32::from_rgb(38, 22, 15),
                selection: Color32::from_rgb(66, 39, 29),
                on_selection: Color32::from_rgb(246, 163, 126),
                warning: Color32::from_rgb(237, 185, 85),
                error: Color32::from_rgb(255, 139, 139),
                link: Color32::from_rgb(133, 188, 255),
            },
            Self::Light => UiPalette {
                canvas: Color32::from_rgb(244, 246, 249),
                surface: Color32::from_rgb(255, 255, 255),
                raised: Color32::from_rgb(239, 242, 246),
                hover: Color32::from_rgb(229, 234, 241),
                text: Color32::from_rgb(31, 40, 53),
                muted_text: Color32::from_rgb(80, 93, 112),
                outline: Color32::from_rgb(215, 222, 231),
                control_outline: Color32::from_rgb(175, 189, 207),
                accent: Color32::from_rgb(177, 69, 31),
                on_accent: Color32::WHITE,
                selection: Color32::from_rgb(255, 234, 224),
                on_selection: Color32::from_rgb(150, 58, 29),
                warning: Color32::from_rgb(131, 83, 0),
                error: Color32::from_rgb(183, 48, 57),
                link: Color32::from_rgb(30, 94, 173),
            },
        }
    }

    pub fn from_value(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "light" | "positron" => Some(Self::Light),
            "dark" | "dark-matter" | "dark_matter" => Some(Self::Dark),
            _ => None,
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            Self::Light => "Light",
            Self::Dark => "Dark",
        }
    }

    pub fn storage_value(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Dark => "dark",
        }
    }

    fn egui_theme(self) -> Theme {
        match self {
            Self::Light => Theme::Light,
            Self::Dark => Theme::Dark,
        }
    }
}

pub fn apply(ctx: &egui::Context, density: UiDensity, theme: UiTheme) {
    ctx.set_theme(theme.egui_theme());
    ctx.set_style(build_style(density, theme));
    ctx.set_visuals(build_visuals(theme));
}

fn build_style(density: UiDensity, theme: UiTheme) -> Style {
    let mut style = Style::default();
    // Compact mode reduces chrome and spacing without shrinking body text below 14 px.
    let (body, heading, small, gap, button_padding) = match density {
        UiDensity::Comfortable => (15.0, 22.0, 13.0, 8.0, egui::vec2(12.0, 7.0)),
        UiDensity::Compact => (14.0, 20.0, 12.5, 6.0, egui::vec2(10.0, 5.0)),
    };

    style.text_styles = [
        (
            TextStyle::Heading,
            FontId::new(heading, FontFamily::Proportional),
        ),
        (
            TextStyle::Name("Heading2".into()),
            FontId::new(heading - 3.0, FontFamily::Proportional),
        ),
        (TextStyle::Body, FontId::new(body, FontFamily::Proportional)),
        (
            TextStyle::Monospace,
            FontId::new(body - 1.0, FontFamily::Monospace),
        ),
        (
            TextStyle::Button,
            FontId::new(body, FontFamily::Proportional),
        ),
        (
            TextStyle::Small,
            FontId::new(small, FontFamily::Proportional),
        ),
    ]
    .into();

    style.spacing.item_spacing = egui::vec2(gap, gap);
    style.spacing.button_padding = button_padding;
    style.spacing.menu_margin = egui::Margin::same(10);
    style.spacing.window_margin = egui::Margin::same(12);
    style.spacing.indent = 16.0;
    style.spacing.combo_width = 180.0;
    style.spacing.slider_width = 180.0;
    style.spacing.interact_size = egui::vec2(36.0, body + 2.0 * button_padding.y);
    style.visuals = build_visuals(theme);

    style
}

fn build_visuals(theme: UiTheme) -> Visuals {
    let palette = theme.palette();
    let mut visuals = match theme {
        UiTheme::Dark => Visuals::dark(),
        UiTheme::Light => Visuals::light(),
    };
    // Leave text color contextual so selected, focused, and disabled widgets retain
    // their own foregrounds instead of inheriting a single global override.
    visuals.override_text_color = None;
    visuals.weak_text_color = Some(palette.muted_text);
    visuals.disabled_alpha = if theme == UiTheme::Dark { 0.58 } else { 0.64 };
    visuals.panel_fill = palette.canvas;
    visuals.window_fill = palette.surface;
    visuals.faint_bg_color = palette.raised;
    visuals.extreme_bg_color = palette.canvas;
    visuals.text_edit_bg_color = Some(palette.canvas);
    visuals.code_bg_color = palette.raised;
    visuals.warn_fg_color = palette.warning;
    visuals.error_fg_color = palette.error;
    visuals.hyperlink_color = palette.link;
    visuals.selection.bg_fill = palette.selection;
    visuals.selection.stroke = Stroke::new(1.0_f32, palette.on_selection);
    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.menu_corner_radius = CornerRadius::same(8);
    visuals.window_stroke = Stroke::new(1.0_f32, palette.outline);

    for widget in [
        &mut visuals.widgets.noninteractive,
        &mut visuals.widgets.inactive,
        &mut visuals.widgets.hovered,
        &mut visuals.widgets.active,
        &mut visuals.widgets.open,
    ] {
        widget.corner_radius = CornerRadius::same(5);
        widget.expansion = 0.0;
        widget.bg_stroke = Stroke::new(1.0_f32, palette.control_outline);
        widget.fg_stroke = Stroke::new(1.0_f32, palette.text);
    }
    visuals.widgets.noninteractive.bg_fill = palette.surface;
    visuals.widgets.noninteractive.weak_bg_fill = palette.surface;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, palette.outline);
    visuals.widgets.inactive.bg_fill = palette.raised;
    visuals.widgets.inactive.weak_bg_fill = palette.raised;
    visuals.widgets.hovered.bg_fill = palette.hover;
    visuals.widgets.hovered.weak_bg_fill = palette.hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, palette.accent);
    visuals.widgets.active.bg_fill = palette.selection;
    visuals.widgets.active.weak_bg_fill = palette.selection;
    visuals.widgets.active.bg_stroke = Stroke::new(1.5_f32, palette.accent);
    // egui also uses this foreground for every heading and strong label.
    // Selected controls retain their accent through visuals.selection.stroke.
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, palette.text);
    visuals.widgets.open.bg_fill = palette.selection;
    visuals.widgets.open.weak_bg_fill = palette.selection;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, palette.accent);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, palette.on_selection);

    visuals
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luminance(color: Color32) -> f64 {
        let linear = |v: u8| {
            let v = f64::from(v) / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * linear(color.r()) + 0.7152 * linear(color.g()) + 0.0722 * linear(color.b())
    }

    #[test]
    fn workspace_text_and_action_pairs_have_readable_contrast_in_both_themes() {
        for theme in [UiTheme::Light, UiTheme::Dark] {
            let p = theme.palette();
            assert_eq!(build_visuals(theme).strong_text_color(), p.text);
            for (foreground, background) in [
                (p.text, p.canvas),
                (p.text, p.surface),
                (p.text, p.raised),
                (p.muted_text, p.canvas),
                (p.muted_text, p.surface),
                (p.muted_text, p.raised),
                (p.on_accent, p.accent),
                (p.on_selection, p.selection),
                (p.warning, p.surface),
                (p.error, p.surface),
                (p.link, p.surface),
            ] {
                let a = luminance(foreground);
                let b = luminance(background);
                let contrast = (a.max(b) + 0.05) / (a.min(b) + 0.05);
                assert!(
                    contrast >= 4.5,
                    "{theme:?}: {foreground:?} / {background:?}: {contrast:.2}"
                );
            }
        }
    }
}

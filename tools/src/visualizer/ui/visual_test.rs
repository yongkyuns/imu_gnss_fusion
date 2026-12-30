//! Opt-in screenshots of the real egui workspace using an offscreen wgpu target.
//!
//! Run with a native graphics adapter (a software Vulkan adapter is sufficient):
//! `cargo test -p fusion_tools --lib render_workspace_screenshots -- --ignored --nocapture`
//! PNGs are written to `target/visual-qa`; no browser or display server is used.
//!
//! `render_documentation_walkthrough` writes the recorded and synthetic media
//! to `target/docs-media`. Set `IMU_GNSS_DOC_SCENE=playback` or `synthetic` to
//! capture one scene, and `IMU_GNSS_DOC_FRAME_DIR` to put intermediate PNGs on a
//! larger temporary volume. The normal native Mapbox/OSM source is used unless
//! `IMU_GNSS_DOC_MAPBOX_TILE_ORIGIN=http://127.0.0.1:PORT` supplies a local bridge
//! for unchanged, HTTPS-verified Mapbox dark-v11 512 px @2x tile responses at
//! `/{z}/{x}/{y}.png`. Keep its public token in process memory and retain provider
//! attribution. This optional transport is confined to the ignored capture test.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use anyhow::{Context as _, Result};
use eframe::{App as _, egui, egui_wgpu, wgpu};

use crate::visualizer::model::{PlotData, VisualizerMountMode};
use crate::visualizer::pipeline::generic::{
    build_generic_replay_plot_data, parse_generic_replay_csvs_with_optional_motion,
};
use crate::visualizer::pipeline::synthetic::{
    SyntheticNoiseMode, SyntheticVisualizerConfig, build_synthetic_plot_data,
};
use crate::visualizer::pipeline::{FusionTuningConfig, GnssOutageConfig};
use crate::visualizer::theme::{UiDensity, UiTheme};

use super::runtime::{DEFAULT_UI_SCALE, create_app};
use super::workspace_state::{AnalysisPlot, WorkspaceLayout};
use super::{App, ReplayState};

const VIEWPORT: [u32; 2] = [1440, 1024];
const WEB_VIEWPORT: [u32; 2] = [1536, 726];
const SCENARIO: &str = "\
initial lat=32 lon=120 alt=20 speed=0 yaw=0 pitch=0 roll=0
wait 20s
repeat 3 {
    accelerate 1.0m/s^2 for 8s
    hold 12s
    turn left 10dps for 9s
    hold 12s
    brake 1.0m/s^2 for 8s
    hold 11s
}
";

fn synthetic_result() -> Result<(PlotData, ReplayState)> {
    // The recording is deterministic; replay it once instead of constructing
    // it concurrently for every UI test. Each test still owns its data and app.
    static RECORDING: std::sync::OnceLock<std::result::Result<(PlotData, ReplayState), String>> =
        std::sync::OnceLock::new();
    match RECORDING.get_or_init(|| build_synthetic_result().map_err(|error| error.to_string())) {
        Ok(recording) => Ok(recording.clone()),
        Err(error) => Err(anyhow::anyhow!(error.clone())),
    }
}

fn build_synthetic_result() -> Result<(PlotData, ReplayState)> {
    let synthetic = SyntheticVisualizerConfig {
        motion_def: None,
        motion_label: "Synthetic city turns".to_owned(),
        motion_text: Some(SCENARIO.to_owned()),
        noise_mode: SyntheticNoiseMode::Low,
        disable_imu_noise: false,
        disable_gnss_noise: false,
        seed: 17,
        mount_rpy_deg: [3.0, -2.0, 1.5],
        imu_hz: 100.0,
        gnss_hz: 10.0,
        gnss_time_shift_ms: 0.0,
        early_vel_bias_ned_mps: [0.0; 3],
        early_fault_window_s: None,
    };
    let filter_cfg = FusionTuningConfig::default();
    // The synthetic definition supplies the initial car heading independently.
    let gnss_outages = GnssOutageConfig::default();
    let data = build_synthetic_plot_data(
        &synthetic,
        VisualizerMountMode::Auto,
        filter_cfg,
        gnss_outages,
    )?;
    anyhow::ensure!(
        data.navigation_initialized,
        "synthetic visual fixture must initialize from its independent heading prior"
    );
    Ok((
        data,
        ReplayState {
            bytes: Vec::new(),
            synthetic: Some(synthetic),
            max_records: None,
            misalignment: VisualizerMountMode::Auto,
            filter_cfg,
            gnss_outages,
        },
    ))
}

fn recorded_result() -> Result<(PlotData, ReplayState)> {
    recorded_result_from("parking-lot-figure8-nominal-001", true)
}

fn recorded_result_from(
    dataset_id: &str,
    reference_prior: bool,
) -> Result<(PlotData, ReplayState)> {
    let dataset = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../web/datasets")
        .join(dataset_id);
    let read = |name: &str| -> Result<String> {
        let file = std::fs::File::open(dataset.join(format!("{name}.csv.gz")))?;
        let mut text = String::new();
        flate2::read::GzDecoder::new(file).read_to_string(&mut text)?;
        Ok(text)
    };
    let imu = read("imu")?;
    let gnss = read("gnss")?;
    let attitude = read("reference_attitude")?;
    let mount = read("reference_mount")?;
    let position = read("reference_position")?;
    let motion = read("reference_motion")?;
    let input = parse_generic_replay_csvs_with_optional_motion(
        &imu,
        &gnss,
        Some(&attitude),
        Some(&mount),
        Some(&position),
        Some(&motion),
    )?;
    let filter_cfg = FusionTuningConfig::default();
    let misalignment = if reference_prior {
        // This fixture supplies the recorded mounting separately from GNSS course.
        VisualizerMountMode::Manual
    } else {
        VisualizerMountMode::Auto
    };
    let gnss_outages = GnssOutageConfig::default();
    println!("Replaying {dataset_id} (reference startup prior: {reference_prior})");
    let data = build_generic_replay_plot_data(&input, misalignment, filter_cfg, gnss_outages)?;
    println!(
        "Replayed {dataset_id}: initialized={}, degraded={}, health mask={}",
        data.navigation_initialized, data.navigation_degraded, data.navigation_health_reason_mask
    );
    anyhow::ensure!(
        data.navigation_initialized,
        "{dataset_id} did not initialize (reference startup prior: {reference_prior})"
    );
    Ok((
        data,
        ReplayState {
            bytes: imu.into_bytes(),
            synthetic: None,
            max_records: None,
            misalignment,
            filter_cfg,
            gnss_outages,
        },
    ))
}

fn workspace(
    data: PlotData,
    replay: ReplayState,
    theme: UiTheme,
    layout: WorkspaceLayout,
) -> (App, egui::Context) {
    let context = egui::Context::default();
    let creation = eframe::CreationContext::_new_kittest(context.clone());
    let mut app = create_app(&creation, data, false, Some(replay));
    app.ui_theme = theme;
    crate::visualizer::theme::apply(&context, UiDensity::Comfortable, theme);
    app.workspace.layout = layout;
    app.workspace.show_experiment = false;
    app.workspace.plots = vec![AnalysisPlot::Heading, AnalysisPlot::MountPitch];
    app.show_uncertainty = true;
    (app, context)
}

fn settled_frame(app: &mut App, context: &egui::Context, viewport: [u32; 2]) -> egui::FullOutput {
    let mut output = egui::FullOutput::default();
    let mut frame = eframe::Frame::_new_kittest();
    for index in 0..4 {
        let input = viewport_input(viewport, index as f64 / 60.0);
        output.append(context.run(input, |ctx| app.update(ctx, &mut frame)));
    }
    assert!((output.pixels_per_point - DEFAULT_UI_SCALE).abs() < f32::EPSILON);
    output
}

fn viewport_input(viewport: [u32; 2], time: f64) -> egui::RawInput {
    // Match a browser at 100% zoom and DPR 1; egui's own scale is applied by create_app.
    let mut input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(viewport[0] as f32, viewport[1] as f32) / DEFAULT_UI_SCALE,
        )),
        time: Some(time),
        ..Default::default()
    };
    input
        .viewports
        .entry(egui::ViewportId::ROOT)
        .or_default()
        .native_pixels_per_point = Some(1.0);
    input
}

fn input_frame(
    app: &mut App,
    context: &egui::Context,
    tick: &mut u32,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    input_frame_for_viewport(app, context, tick, VIEWPORT, egui::Modifiers::NONE, events)
}

fn input_frame_for_viewport(
    app: &mut App,
    context: &egui::Context,
    tick: &mut u32,
    viewport: [u32; 2],
    modifiers: egui::Modifiers,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    *tick += 1;
    let mut input = viewport_input(viewport, 1.0 + *tick as f64 / 30.0);
    input.modifiers = modifiers;
    input.events = events;
    let mut frame = eframe::Frame::_new_kittest();
    context.run(input, |ctx| app.update(ctx, &mut frame))
}

fn painted_label_position(output: &egui::FullOutput, label: &str) -> Option<egui::Pos2> {
    fn find(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
        match shape {
            egui::Shape::Text(text) if text.galley.text() == label => {
                Some(text.visual_bounding_rect().center())
            }
            egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| find(shape, label)),
            _ => None,
        }
    }
    output.shapes.iter().find_map(|shape| {
        find(&shape.shape, label).filter(|position| shape.clip_rect.contains(*position))
    })
}

fn painted_label_center(output: &egui::FullOutput, label: &str) -> egui::Pos2 {
    painted_label_position(output, label)
        .unwrap_or_else(|| panic!("Visible label not found: {label}"))
}

fn click_at(
    app: &mut App,
    context: &egui::Context,
    tick: &mut u32,
    pos: egui::Pos2,
) -> egui::FullOutput {
    click_at_viewport(app, context, tick, VIEWPORT, pos)
}

fn click_at_viewport(
    app: &mut App,
    context: &egui::Context,
    tick: &mut u32,
    viewport: [u32; 2],
    pos: egui::Pos2,
) -> egui::FullOutput {
    for pressed in [true, false] {
        input_frame_for_viewport(
            app,
            context,
            tick,
            viewport,
            egui::Modifiers::NONE,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
    }
    // Popups get their final measured geometry on the following frame.
    input_frame_for_viewport(
        app,
        context,
        tick,
        viewport,
        egui::Modifiers::NONE,
        Vec::new(),
    )
}

fn drag_from_to(
    app: &mut App,
    context: &egui::Context,
    tick: &mut u32,
    from: egui::Pos2,
    to: egui::Pos2,
) -> egui::FullOutput {
    input_frame(
        app,
        context,
        tick,
        vec![
            egui::Event::PointerMoved(from),
            egui::Event::PointerButton {
                pos: from,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ],
    );
    input_frame(app, context, tick, vec![egui::Event::PointerMoved(to)]);
    input_frame(
        app,
        context,
        tick,
        vec![egui::Event::PointerButton {
            pos: to,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    input_frame(app, context, tick, Vec::new())
}

fn visit(shape: &egui::Shape, f: &mut impl FnMut(&egui::Shape)) {
    f(shape);
    if let egui::Shape::Vec(shapes) = shape {
        for shape in shapes {
            visit(shape, f);
        }
    }
}
fn cursor_columns(output: &egui::FullOutput, color: egui::Color32) -> Vec<(egui::Rect, f32)> {
    let mut columns = Vec::new();
    for clipped in &output.shapes {
        visit(&clipped.shape, &mut |shape| {
            if let egui::Shape::Circle(circle) = shape
                && circle.fill == color
                && circle.radius < 2.0
                && clipped.clip_rect.contains(circle.center)
                && !columns.iter().any(|(rect, x): &(egui::Rect, f32)| {
                    *rect == clipped.clip_rect && (*x - circle.center.x).abs() < 0.1
                })
            {
                columns.push((clipped.clip_rect, circle.center.x));
            }
        });
    }
    columns.sort_by(|a, b| a.0.center().x.total_cmp(&b.0.center().x));
    columns
}

fn plot_memory(context: &egui::Context, plot: AnalysisPlot) -> egui_plot::PlotMemory {
    egui_plot::PlotMemory::load(context, super::plots::time_series_plot_id(plot.title()))
        .expect("selected plot was drawn")
}

fn timeline_time(output: &egui::FullOutput) -> f64 {
    let y = painted_label_center(output, "Timeline").y;
    output
        .shapes
        .iter()
        .find_map(|clipped| {
            let mut time = None;
            visit(&clipped.shape, &mut |shape| {
                if let egui::Shape::Text(text) = shape {
                    let position = text.visual_bounding_rect().center();
                    if (position.y - y).abs() < 2.0 && clipped.clip_rect.contains(position) {
                        time = text
                            .galley
                            .text()
                            .strip_suffix(" s")
                            .and_then(|value| value.parse().ok());
                    }
                }
            });
            time
        })
        .expect("timeline paints its selected time")
}

fn map_cursor_points(output: &egui::FullOutput, plot_frames: &[egui::Rect]) -> Vec<egui::Pos2> {
    let timeline_y = painted_label_center(output, "Timeline").y;
    let mut points = Vec::new();
    for clipped in &output.shapes {
        visit(&clipped.shape, &mut |shape| {
            if let egui::Shape::Circle(circle) = shape
                && (circle.radius - 5.0).abs() < 0.01
                && circle.center.y < timeline_y - 20.0
                && clipped.clip_rect.contains(circle.center)
                && !plot_frames
                    .iter()
                    .any(|frame| frame.contains(circle.center))
            {
                points.push(circle.center);
            }
        });
    }
    points
}

#[test]
fn geographic_route_hover_updates_timeline_after_scrubbing_and_events_toggle() -> Result<()> {
    use super::state::DataOrigin;
    use crate::visualizer::model::{MapCursorSample, RoadEventSample, Trace};

    let (mut data, replay) = synthetic_result()?;
    let name = "Navigation path (lon,lat)";
    let coordinates = [[120.0, 32.0], [120.004, 32.0]];
    data.navigation_map = vec![Trace {
        name: name.into(),
        points: coordinates.to_vec(),
    }];
    data.map_cursor = coordinates
        .into_iter()
        .zip([40.0, 120.0])
        .map(|(point, t_s)| MapCursorSample {
            trace_name: name.into(),
            t_s,
            lon_deg: point[0],
            lat_deg: point[1],
            yaw_deg: None,
        })
        .collect();
    data.road_events.push(RoadEventSample {
        kind: "speed bump".into(),
        t_s: 80.0,
        lon_deg: 120.002,
        lat_deg: 32.0,
        ..Default::default()
    });
    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::SideBySide);
    app.data_origin = DataOrigin::Real;
    app.workspace.recenter_requested = true;
    app.show_reference = false;
    app.show_gnss_map = false;
    assert!(!app.show_events);
    assert!(app.timeseries_event_markers().is_empty());
    let mut output = settled_frame(&mut app, &context, VIEWPORT);
    let mut tick = 0;
    let toggle = painted_label_center(&output, "Road events");
    output = click_at(&mut app, &context, &mut tick, toggle);
    assert!(app.show_events);
    assert!(!app.timeseries_event_markers().is_empty());
    let toggle = painted_label_center(&output, "Road events");
    click_at(&mut app, &context, &mut tick, toggle);
    assert!(!app.show_events);
    assert!(app.timeseries_event_markers().is_empty());

    // Use the actual rendered endpoints to target the route's midpoint.
    app.shared_cursor_t_s = Some(40.0);
    output = input_frame(&mut app, &context, &mut tick, Vec::new());
    let plot_frames: Vec<_> = app
        .workspace
        .plots
        .iter()
        .map(|&plot| *plot_memory(&context, plot).transform().frame())
        .collect();
    let start = map_cursor_points(&output, &plot_frames)[0];
    app.shared_cursor_t_s = Some(120.0);
    output = input_frame(&mut app, &context, &mut tick, Vec::new());
    let end = map_cursor_points(&output, &plot_frames)[0];
    assert!(start.distance(end) > 25.0);
    let scrub = painted_label_center(&output, "Timeline") + egui::vec2(260.0, 0.0);
    click_at(&mut app, &context, &mut tick, scrub);
    assert_eq!(app.workspace.pinned_t_s, None);
    output = input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::PointerMoved(start.lerp(end, 0.5))],
    );
    assert!((app.active_cursor().unwrap() - 80.0).abs() < 0.1);
    assert!((timeline_time(&output) - 80.0).abs() < 0.1);
    assert_eq!(app.update_inspector_cursor_t_s, app.active_cursor());
    assert!(
        !cursor_columns(
            &output,
            super::colors::shared_cursor_color(&context.style().visuals)
        )
        .is_empty()
    );
    Ok(())
}

#[test]
fn synthetic_route_hover_uses_trajectory_time() -> Result<()> {
    use crate::visualizer::model::Trace;

    let (mut data, replay) = synthetic_result()?;
    data.navigation_cmp_pos = vec![
        Trace {
            name: "Navigation posN [m]".into(),
            points: vec![[40.0, 0.0], [120.0, 0.0]],
        },
        Trace {
            name: "Navigation posE [m]".into(),
            points: vec![[40.0, 0.0], [120.0, 100.0]],
        },
    ];
    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::SideBySide);
    app.show_reference = false;
    app.show_gnss_map = false;
    app.shared_cursor_t_s = Some(40.0);
    let output = settled_frame(&mut app, &context, VIEWPORT);
    let plot_frames: Vec<_> = app
        .workspace
        .plots
        .iter()
        .map(|&plot| *plot_memory(&context, plot).transform().frame())
        .collect();
    let start = map_cursor_points(&output, &plot_frames)[0];
    let mut tick = 0;
    app.shared_cursor_t_s = Some(120.0);
    let output = input_frame(&mut app, &context, &mut tick, Vec::new());
    let end = map_cursor_points(&output, &plot_frames)[0];
    let output = input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::PointerMoved(start.lerp(end, 0.5))],
    );
    assert!((timeline_time(&output) - 80.0).abs() < 0.1);
    assert_eq!(app.workspace.pinned_t_s, None);
    Ok(())
}

#[test]
fn hovering_either_plot_updates_timeline_other_plot_and_map_in_the_same_frame() -> Result<()> {
    let (data, replay) = synthetic_result()?;
    for layout in [WorkspaceLayout::MapAndPlots, WorkspaceLayout::SideBySide] {
        let (mut app, context) = workspace(data.clone(), replay.clone(), UiTheme::Dark, layout);
        settled_frame(&mut app, &context, VIEWPORT);
        let mut tick = 0;
        let mut previous_markers = None;
        for (plot, fraction) in [
            (AnalysisPlot::Heading, 0.31),
            (AnalysisPlot::MountPitch, 0.72),
        ] {
            let transform = plot_memory(&context, plot).transform();
            let frame = transform.frame();
            // Inspection follows the x coordinate anywhere in the plot, without
            // requiring the pointer to find one of the thin sampled curves.
            let pointer = egui::pos2(
                frame.left() + frame.width() * fraction,
                frame.top() + frame.height() * 0.65,
            );
            let expected_time = transform.value_from_position(pointer).x;
            let output = input_frame(
                &mut app,
                &context,
                &mut tick,
                vec![egui::Event::PointerMoved(pointer)],
            );
            assert!(
                (app.active_cursor().expect("plot hover selects a time") - expected_time).abs()
                    < 1.0e-6,
                "{layout:?}: hover time should match the plot's horizontal axis"
            );
            assert_eq!(app.workspace.pinned_t_s, None);
            assert!(
                (timeline_time(&output) - expected_time).abs() <= 0.01,
                "{layout:?}: the visible timeline must move in the pointer-input frame"
            );
            let cursors = cursor_columns(
                &output,
                super::colors::shared_cursor_color(&context.style().visuals),
            );
            let mut plot_frames = Vec::new();
            for selected in [AnalysisPlot::Heading, AnalysisPlot::MountPitch] {
                let transform = plot_memory(&context, selected).transform();
                let frame = *transform.frame();
                let x = transform.position_from_point_x(expected_time);
                assert!(
                    cursors.iter().any(|(clip, cursor_x)| {
                        clip.intersects(frame) && (cursor_x - x).abs() < 0.5
                    }),
                    "{layout:?}: {selected:?} should paint the same inspection time"
                );
                plot_frames.push(frame);
            }
            let markers = map_cursor_points(&output, &plot_frames);
            assert!(
                !markers.is_empty(),
                "{layout:?}: the map must paint an inspection marker in this frame"
            );
            if let Some(previous) = previous_markers {
                assert_ne!(
                    markers, previous,
                    "map markers move with the inspected time"
                );
            }
            previous_markers = Some(markers);

            // Moving away lets the user read the values without resetting to zero.
            let output = input_frame(
                &mut app,
                &context,
                &mut tick,
                vec![egui::Event::PointerMoved(egui::pos2(400.0, 65.0))],
            );
            assert!(
                (timeline_time(&output) - expected_time).abs() <= 0.01,
                "leaving the plot retains the last inspected time"
            );
        }
    }
    Ok(())
}

#[test]
fn plot_interval_selection_and_timeline_handles_stay_linked_without_moving_the_pin() -> Result<()> {
    let (data, replay) = synthetic_result()?;
    let shift = egui::Modifiers {
        shift: true,
        ..egui::Modifiers::NONE
    };
    for layout in [WorkspaceLayout::MapAndPlots, WorkspaceLayout::SideBySide] {
        let (mut app, context) = workspace(data.clone(), replay.clone(), UiTheme::Dark, layout);
        settled_frame(&mut app, &context, VIEWPORT);
        let mut tick = 0;
        let data_revision = app.workspace.data_revision;
        let range_revision = app.workspace.range_revision;
        let target = if layout == WorkspaceLayout::SideBySide {
            AnalysisPlot::MountPitch
        } else {
            AnalysisPlot::Heading
        };
        let transform = plot_memory(&context, target).transform();
        let at = |time| {
            egui::pos2(
                transform.position_from_point_x(time),
                transform.frame().center().y,
            )
        };
        let from = at(120.0);
        let to = at(40.0);
        let expected = [
            transform.value_from_position(to).x,
            transform.value_from_position(from).x,
        ];
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: shift,
        };
        input_frame_for_viewport(
            &mut app,
            &context,
            &mut tick,
            VIEWPORT,
            shift,
            vec![egui::Event::PointerMoved(from), button(from, true)],
        );
        input_frame_for_viewport(
            &mut app,
            &context,
            &mut tick,
            VIEWPORT,
            shift,
            vec![egui::Event::PointerMoved(to)],
        );
        assert_eq!(
            app.workspace.time_range, None,
            "the preview commits on release"
        );
        let mut output = input_frame_for_viewport(
            &mut app,
            &context,
            &mut tick,
            VIEWPORT,
            shift,
            vec![button(to, false)],
        );
        let range = app
            .workspace
            .time_range
            .expect("Shift-drag selects an interval");
        assert!((range[0] - expected[0]).abs() < 1.0e-6 && (range[1] - expected[1]).abs() < 1.0e-6);
        assert_eq!(
            app.workspace.pinned_t_s, None,
            "selecting an interval must not pin its release"
        );
        assert_eq!(app.workspace.range_revision, range_revision + 1);
        let assert_linked_bounds = |range: [f64; 2]| {
            for plot in [AnalysisPlot::Heading, AnalysisPlot::MountPitch] {
                let memory = plot_memory(&context, plot);
                let bounds = memory.bounds();
                assert!(
                    (bounds.min()[0] - range[0]).abs() < 1.0e-5
                        && (bounds.max()[0] - range[1]).abs() < 1.0e-5,
                    "{layout:?}: {plot:?} must use the selected interval in the release frame"
                );
            }
        };
        assert_linked_bounds(range);
        assert!(painted_label_position(&output, "Plot interval 40.0–120.0 s · 80.0 s").is_some());

        // Establish an independent inspection pin through the visible timeline.
        let position = painted_label_center(&output, "Timeline") + egui::vec2(260.0, 0.0);
        output = click_at(&mut app, &context, &mut tick, position);
        assert_eq!(app.workspace.pinned_t_s, None);
        let position = painted_label_center(&output, "Pin time");
        click_at(&mut app, &context, &mut tick, position);
        let pin = app
            .workspace
            .pinned_t_s
            .expect("explicit pin holds inspection");
        for index in 0_usize..2 {
            let before = app.workspace.time_range.unwrap();
            let handle = context
                .read_response(egui::Id::new(("timeline_interval", index)))
                .expect("selected interval exposes both endpoints")
                .rect
                .center();
            let delta = if index == 0 { 30.0 } else { -30.0 };
            output = drag_from_to(
                &mut app,
                &context,
                &mut tick,
                handle,
                handle + egui::vec2(delta, 0.0),
            );
            let after = app
                .workspace
                .time_range
                .expect("moving an endpoint keeps an interval");
            assert_eq!(
                after[1 - index],
                before[1 - index],
                "the opposite endpoint stays fixed"
            );
            assert!((after[index] - before[index]) * f64::from(delta) > 0.0);
            assert_eq!(app.workspace.pinned_t_s, Some(pin));
            assert!((timeline_time(&output) - pin).abs() <= 0.01);
            assert_linked_bounds(after);
        }

        let before = app.workspace.time_range.unwrap();
        let start = context
            .read_response(egui::Id::new(("timeline_interval", 0_usize)))
            .unwrap()
            .rect
            .center();
        let end = context
            .read_response(egui::Id::new(("timeline_interval", 1_usize)))
            .unwrap()
            .rect
            .center();
        drag_from_to(
            &mut app,
            &context,
            &mut tick,
            start,
            end + egui::vec2(40.0, 0.0),
        );
        let clamped = app
            .workspace
            .time_range
            .expect("an endpoint clamps instead of clearing or crossing");
        assert!(clamped[0] < clamped[1]);
        assert_eq!(clamped[1], before[1]);
        assert_eq!(app.workspace.pinned_t_s, Some(pin));

        let start = context
            .read_response(egui::Id::new(("timeline_interval", 0_usize)))
            .unwrap()
            .rect
            .center();
        output = drag_from_to(
            &mut app,
            &context,
            &mut tick,
            start,
            start - egui::vec2(30.0, 0.0),
        );
        let expanded = app
            .workspace
            .time_range
            .expect("the start remains selectable after clamping");
        assert!(expanded[0] < clamped[0] - 0.1);
        assert_eq!(expanded[1], clamped[1]);
        assert_eq!(app.workspace.pinned_t_s, Some(pin));
        assert_linked_bounds(expanded);

        let position = painted_label_center(&output, "Whole recording");
        click_at(&mut app, &context, &mut tick, position);
        assert_eq!(app.workspace.time_range, None);
        assert_eq!(app.workspace.pinned_t_s, Some(pin));
        assert_linked_bounds(app.workspace.recording_range.unwrap());
        assert_eq!(
            app.workspace.data_revision, data_revision,
            "inspection does not rerun the filter"
        );
    }
    Ok(())
}

#[test]
fn comparison_menu_pins_applied_settings_and_remains_usable_in_a_short_viewport() -> Result<()> {
    let (data, replay) = synthetic_result()?;
    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::SideBySide);
    let viewport = [1024, 640];
    let mut tick = 0;
    let mut output = settled_frame(&mut app, &context, viewport);
    let applied = app.workspace.applied.as_ref().unwrap().settings.clone();
    app.tuning_cfg.initialization.min_start_speed_mps = 2.37;
    app.update_settings_changed();
    assert!(app.workspace.settings_changed);
    let position = painted_label_center(&output, "Compare");
    output = click_at_viewport(&mut app, &context, &mut tick, viewport, position);
    let position = painted_label_center(&output, "Use current run as baseline");
    output = click_at_viewport(&mut app, &context, &mut tick, viewport, position);
    assert!(app.workspace.baseline_pinned);
    assert!(app.workspace.show_baseline);
    assert!(app.ghost_data.is_some());
    assert_eq!(app.workspace.previous.as_ref().unwrap().settings, applied);
    assert!(
        egui::Popup::is_any_open(&context),
        "comparison controls stay open for inspection"
    );

    for keep in [false, true] {
        let position = painted_label_center(&output, "Keep baseline on rerun");
        output = click_at_viewport(&mut app, &context, &mut tick, viewport, position);
        assert_eq!(app.workspace.baseline_pinned, keep);
        assert_eq!(app.workspace.previous.as_ref().unwrap().settings, applied);
        assert!(app.ghost_data.is_some());
        assert!(egui::Popup::is_any_open(&context));
    }
    let position = painted_label_center(&output, "Applied settings differences");
    click_at_viewport(&mut app, &context, &mut tick, viewport, position);
    for _ in 0..6 {
        output = input_frame_for_viewport(
            &mut app,
            &context,
            &mut tick,
            viewport,
            egui::Modifiers::NONE,
            Vec::new(),
        );
    }
    let screen = egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(viewport[0] as f32, viewport[1] as f32) / DEFAULT_UI_SCALE,
    );
    for label in [
        "Use current run as baseline",
        "Keep baseline on rerun",
        "Applied settings match.",
        "Comparison JSON",
        "Samples CSV",
    ] {
        let mut visible = false;
        for clipped in &output.shapes {
            visit(&clipped.shape, &mut |shape| {
                if let egui::Shape::Text(text) = shape
                    && text.galley.text() == label
                {
                    let bounds = text.visual_bounding_rect();
                    visible |=
                        screen.contains_rect(bounds) && clipped.clip_rect.contains_rect(bounds);
                }
            });
        }
        assert!(
            visible,
            "comparison menu keeps {label:?} fully visible at {viewport:?}"
        );
    }
    assert!(
        app.workspace.settings_changed,
        "comparison excludes pending edits"
    );
    Ok(())
}

#[test]
fn plot_wheel_scrolls_the_dock_while_modified_wheel_zooms_the_plot() -> Result<()> {
    let (data, replay) = synthetic_result()?;
    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::SideBySide);
    app.workspace.columns = 1;
    app.workspace.plots = vec![
        AnalysisPlot::Heading,
        AnalysisPlot::MountPitch,
        AnalysisPlot::Roll,
        AnalysisPlot::Pitch,
        AnalysisPlot::VelocityNorth,
    ];
    settled_frame(&mut app, &context, VIEWPORT);
    let mut tick = 0;
    let before = plot_memory(&context, AnalysisPlot::Heading);
    let pointer = before.transform().frame().center();
    input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![
            egui::Event::PointerMoved(pointer),
            egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, -6.0),
                modifiers: egui::Modifiers::NONE,
            },
        ],
    );
    input_frame(&mut app, &context, &mut tick, Vec::new());
    let scrolled = plot_memory(&context, AnalysisPlot::Heading);
    assert!(
        scrolled.transform().frame().top() < before.transform().frame().top() - 4.0,
        "ordinary wheel movement should move the dock contents"
    );
    assert_eq!(
        scrolled.bounds(),
        before.bounds(),
        "ordinary scrolling must leave both plot axes unchanged"
    );

    let pointer = scrolled.transform().frame().center();
    input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![
            egui::Event::PointerMoved(pointer),
            egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, 6.0),
                modifiers: egui::Modifiers::COMMAND,
            },
        ],
    );
    input_frame(&mut app, &context, &mut tick, Vec::new());
    let zoomed = plot_memory(&context, AnalysisPlot::Heading);
    assert!(zoomed.bounds().width() < scrolled.bounds().width());
    assert!(zoomed.bounds().height() < scrolled.bounds().height());
    assert_eq!(
        zoomed.transform().frame().top(),
        scrolled.transform().frame().top(),
        "a deliberate zoom gesture must not scroll the dock"
    );
    Ok(())
}

#[test]
fn workspace_divider_plot_height_and_expansion_respond_to_direct_input() -> Result<()> {
    let (data, replay) = synthetic_result()?;
    for layout in [WorkspaceLayout::MapAndPlots, WorkspaceLayout::SideBySide] {
        let (mut app, context) = workspace(data.clone(), replay.clone(), UiTheme::Dark, layout);
        settled_frame(&mut app, &context, VIEWPORT);
        let mut tick = 0;
        let divider = context
            .read_response(egui::Id::new("workspace_divider"))
            .expect("workspace has a draggable divider")
            .rect
            .center();
        let before = plot_memory(&context, AnalysisPlot::Heading).transform();
        let old_fraction = app.workspace.map_fraction;
        let offset = if layout == WorkspaceLayout::SideBySide {
            egui::vec2(70.0, 0.0)
        } else {
            egui::vec2(0.0, -45.0)
        };
        drag_from_to(&mut app, &context, &mut tick, divider, divider + offset);
        let after = plot_memory(&context, AnalysisPlot::Heading).transform();
        if layout == WorkspaceLayout::SideBySide {
            assert!(app.workspace.map_fraction > old_fraction);
            assert!(after.frame().left() > before.frame().left() + 40.0);
        } else {
            assert!(app.workspace.map_fraction < old_fraction);
            assert!(after.frame().top() < before.frame().top() - 25.0);
        }

        let height_grip = context
            .read_response(egui::Id::new(("plot_height", AnalysisPlot::Heading)))
            .expect("ordinary plot has a bottom resize grip")
            .rect
            .center();
        let original_height = app.workspace.plot_height;
        let mut output = drag_from_to(
            &mut app,
            &context,
            &mut tick,
            height_grip,
            height_grip + egui::vec2(0.0, 35.0),
        );
        assert!(app.workspace.plot_height > original_height + 20.0);
        assert!(app.workspace.plot_height < original_height + 45.0);
        let saved_height = app.workspace.plot_height;
        let saved_plots = app.workspace.plots.clone();
        let saved_fraction = app.workspace.map_fraction;
        let normal_height = plot_memory(&context, AnalysisPlot::Heading)
            .transform()
            .frame()
            .height();

        let position = painted_label_center(&output, "Arrange");
        output = click_at(&mut app, &context, &mut tick, position);
        let position = painted_label_center(&output, "Expand this plot");
        output = click_at(&mut app, &context, &mut tick, position);
        assert_eq!(app.workspace.focused_plot, Some(AnalysisPlot::Heading));
        let expanded = plot_memory(&context, AnalysisPlot::Heading).transform();
        let timeline = egui::containers::panel::PanelState::load(
            &context,
            egui::Id::new("recording_timeline"),
        )
        .expect("timeline was drawn")
        .rect;
        assert!(
            expanded.frame().height() > normal_height + 35.0,
            "{layout:?}: expanding a plot should give it useful extra height"
        );
        assert!(
            (timeline.top() - expanded.frame().bottom()).abs() < 90.0,
            "{layout:?}: the expanded plot should use the dock down to the timeline"
        );
        let position = painted_label_center(&output, "Show all plots");
        click_at(&mut app, &context, &mut tick, position);
        assert_eq!(app.workspace.focused_plot, None);
        assert_eq!(app.workspace.plots, saved_plots);
        assert_eq!(app.workspace.plot_height, saved_height);
        assert_eq!(app.workspace.map_fraction, saved_fraction);
        assert!(
            (plot_memory(&context, AnalysisPlot::Heading)
                .transform()
                .frame()
                .height()
                - normal_height)
                .abs()
                < 1.0,
            "restoring the arrangement returns the plot to its chosen height"
        );
    }
    Ok(())
}

#[test]
fn pinned_cursor_stays_fixed_while_hover_tooltip_inspects_another_time() -> Result<()> {
    let (data, replay) = synthetic_result()?;
    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::MapAndPlots);
    let mut tick = 0;
    for _ in 0..4 {
        input_frame(&mut app, &context, &mut tick, Vec::new());
    }
    let plot = plot_memory(&context, AnalysisPlot::Heading).transform();
    let point = egui::pos2(
        plot.frame().left() + plot.frame().width() * 0.25,
        plot.frame().center().y,
    );
    let output = click_at(&mut app, &context, &mut tick, point);
    assert_eq!(app.workspace.pinned_t_s, None);
    let inspected = app.active_cursor().unwrap();
    let position = painted_label_center(&output, "Pin time");
    let mut output = click_at(&mut app, &context, &mut tick, position);
    let pinned = app
        .workspace
        .pinned_t_s
        .expect("explicit pin holds its time");
    assert_eq!(pinned, inspected);
    let color = super::colors::shared_cursor_color(&context.style().visuals);
    let before = cursor_columns(&output, color);
    assert_eq!(before.len(), 2, "both selected plots paint a shared cursor");
    let (target, pinned_x) = before[1];
    let line_color =
        super::colors::trace_color("Navigation mount pitch [deg]", &context.style().visuals);
    let mut candidates = Vec::new();
    for clipped in &output.shapes {
        if clipped.clip_rect != target {
            continue;
        }
        visit(&clipped.shape, &mut |shape| {
            if let egui::Shape::Path(path) = shape
                && matches!(&path.stroke.color, egui::epaint::ColorMode::Solid(color) if *color == line_color)
            {
                candidates.extend(path.points.iter().copied().filter(|point| {
                    target.contains(*point) && (point.x - pinned_x).abs() > target.width() * 0.25
                }));
            }
        });
    }
    let hover = candidates
        .into_iter()
        .min_by(|a, b| {
            let desired = target.left() + target.width() * 0.8;
            (a.x - desired).abs().total_cmp(&(b.x - desired).abs())
        })
        .expect("a visible trace point away from the pinned time");
    input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::PointerMoved(hover)],
    );
    // A new egui tooltip area first performs an invisible sizing pass. Keep
    // the pointer in place for the next frame before inspecting its paint.
    output = input_frame(&mut app, &context, &mut tick, Vec::new());
    let after = cursor_columns(&output, color);
    for (rect, x) in before {
        let (_, current_x) = after
            .iter()
            .find(|(current_rect, _)| *current_rect == rect)
            .expect("shared cursor remains painted");
        assert!(
            (current_x - x).abs() < 0.5,
            "hover must not move a pinned shared cursor"
        );
    }
    assert_eq!(app.active_cursor(), Some(pinned));
    let mut inspected_time = None;
    for clipped in &output.shapes {
        visit(&clipped.shape, &mut |shape| {
            if let egui::Shape::Text(text) = shape {
                inspected_time = text
                    .galley
                    .text()
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("x = ")
                            .and_then(|time| time.parse::<f64>().ok())
                    })
                    .or(inspected_time);
            }
        });
    }
    assert!(
        (inspected_time.expect("hover tooltip still reports its local time") - pinned).abs() > 1.0
    );
    let expected = plot_memory(&context, AnalysisPlot::MountPitch)
        .transform()
        .value_from_position(hover)
        .x;
    output = input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert_eq!(app.workspace.pinned_t_s, None);
    assert!(
        (timeline_time(&output) - expected).abs() <= 0.01,
        "Escape immediately resumes following the pointer over a plot"
    );
    Ok(())
}

#[test]
fn workspace_exposes_all_navigation_state_estimates_and_uncertainty() -> Result<()> {
    let (data, replay) = synthetic_result()?;
    let plots = [
        AnalysisPlot::PositionNorth,
        AnalysisPlot::PositionEast,
        AnalysisPlot::PositionDown,
        AnalysisPlot::VelocityNorth,
        AnalysisPlot::VelocityEast,
        AnalysisPlot::VelocityDown,
        AnalysisPlot::Roll,
        AnalysisPlot::Pitch,
        AnalysisPlot::Heading,
        AnalysisPlot::GyroCorrection,
        AnalysisPlot::AccelCorrection,
        AnalysisPlot::MountRoll,
        AnalysisPlot::MountPitch,
        AnalysisPlot::MountYaw,
        AnalysisPlot::GnssImuDelay,
        AnalysisPlot::AntennaHeight,
        AnalysisPlot::RearAxleDistance,
    ];
    let mut states = std::collections::HashSet::new();
    for plot in plots {
        let traces = plot.traces(&data);
        assert!(AnalysisPlot::ALL.contains(&plot));
        assert!(
            traces
                .iter()
                .any(|trace| trace.name.starts_with("Navigation "))
        );
        for trace in traces
            .into_iter()
            .filter(|trace| trace.name.starts_with("Navigation "))
        {
            states.insert(trace.name.as_str());
            let (sigma_name, _) = super::uncertainty::sigma_channel(&trace.name).unwrap();
            let sigma = data.trace_by_name(sigma_name).unwrap();
            assert_eq!(trace.points.len(), sigma.points.len());
            assert!(
                trace
                    .points
                    .iter()
                    .zip(&sigma.points)
                    .all(|(mean, sigma)| mean[0] == sigma[0])
            );
            assert!(trace.points.iter().all(|point| point[1].is_finite()));
            assert!(
                sigma
                    .points
                    .iter()
                    .any(|point| point[1].is_finite() && point[1] > 0.0)
            );
        }
    }
    assert_eq!(states.len(), 21);

    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::MapAndPlots);
    app.workspace.plot_search = "antenna offset".into();
    let output = settled_frame(&mut app, &context, VIEWPORT);
    let position = painted_label_center(&output, "Plots · 2");
    let mut tick = 0;
    let output = click_at(&mut app, &context, &mut tick, position);
    assert!(painted_label_position(&output, AnalysisPlot::AntennaHeight.title()).is_some());
    Ok(())
}

#[test]
fn plot_picker_search_uses_available_current_and_baseline_traces() -> Result<()> {
    let (mut data, replay) = synthetic_result()?;
    data.sat_cn0.clear();
    let mut baseline = PlotData::default();
    baseline.sat_cn0.push(data.imu_raw_gyro[0].clone());
    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::MapAndPlots);
    app.workspace.plot_search = "carrier-to-noise".into();
    app.ghost_data = Some(baseline);
    let output = settled_frame(&mut app, &context, VIEWPORT);
    let mut tick = 0;
    let position = painted_label_center(&output, "Plots · 2");
    let output = click_at(&mut app, &context, &mut tick, position);
    let title = AnalysisPlot::GnssQuality.title();
    assert!(painted_label_position(&output, title).is_none());
    assert!(painted_label_position(&output, "No matching plots with samples").is_some());

    app.workspace.show_baseline = true;
    let output = input_frame(&mut app, &context, &mut tick, Vec::new());
    assert!(painted_label_position(&output, title).is_some());
    assert!(painted_label_position(&output, "No matching plots with samples").is_none());

    app.workspace
        .set_plot_visible(AnalysisPlot::GnssQuality, true);
    app.workspace.show_baseline = false;
    let output = input_frame(&mut app, &context, &mut tick, Vec::new());
    assert!(painted_label_position(&output, title).is_some());
    Ok(())
}

#[test]
fn workspace_editors_keep_popups_open_while_searching_and_adjusting() -> Result<()> {
    let (data, replay) = synthetic_result()?;
    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::MapAndPlots);
    let mut output = settled_frame(&mut app, &context, VIEWPORT);
    let mut tick = 0;

    let position = painted_label_center(&output, "Plots · 2");
    output = click_at(&mut app, &context, &mut tick, position);
    let position = painted_label_center(&output, "Find a plot");
    click_at(&mut app, &context, &mut tick, position);
    assert!(
        egui::Popup::is_any_open(&context),
        "clicking the search field must leave its popup open"
    );
    input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::Text("roll".to_owned())],
    );
    output = input_frame(&mut app, &context, &mut tick, Vec::new());
    assert_eq!(app.workspace.plot_search, "roll");
    assert!(egui::Popup::is_any_open(&context));
    assert!(painted_label_position(&output, "Car roll · deg").is_some());
    assert!(painted_label_position(&output, "Mount roll · deg").is_some());
    assert!(painted_label_position(&output, "Car pitch · deg").is_none());
    output = click_at(&mut app, &context, &mut tick, egui::pos2(400.0, 65.0));
    assert!(
        !egui::Popup::is_any_open(&context),
        "outside click dismisses"
    );
    assert_eq!(app.workspace.plot_search, "roll");

    let position = painted_label_center(&output, "Layout");
    output = click_at(&mut app, &context, &mut tick, position);
    let value_label = format!("{:.0} px", app.workspace.plot_height);
    let position = painted_label_center(&output, &value_label);
    click_at(&mut app, &context, &mut tick, position);
    assert!(egui::Popup::is_any_open(&context));
    input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::Text("260".to_owned())],
    );
    output = input_frame(&mut app, &context, &mut tick, Vec::new());
    assert_eq!(app.workspace.plot_height, 260.0);
    assert!(painted_label_position(&output, "Plot columns").is_some());
    assert!(egui::Popup::is_any_open(&context));
    output = click_at(&mut app, &context, &mut tick, egui::pos2(400.0, 65.0));

    let position = painted_label_center(&output, "Interval");
    output = click_at(&mut app, &context, &mut tick, position);
    let [start, end] = app.workspace.recording_range.expect("recording range");
    let from_y = painted_label_center(&output, "From").y;
    let position = output
        .shapes
        .iter()
        .find_map(|clipped| {
            let egui::Shape::Text(text) = &clipped.shape else {
                return None;
            };
            let position = text.visual_bounding_rect().center();
            let number = text.galley.text().strip_suffix(" s")?.parse::<f64>().ok()?;
            ((position.y - from_y).abs() < 2.0
                && (number - start).abs() < 0.01
                && clipped.clip_rect.contains(position))
            .then_some(position)
        })
        .expect("visible From numeric editor, independent of scale-dependent decimal precision");
    click_at(&mut app, &context, &mut tick, position);
    assert!(egui::Popup::is_any_open(&context));
    input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::Text("12".to_owned())],
    );
    output = input_frame(&mut app, &context, &mut tick, Vec::new());
    assert_eq!(app.workspace.time_range, Some([12.0, end]));
    assert!(egui::Popup::is_any_open(&context));
    let position = painted_label_center(&output, "Whole recording");
    output = click_at(&mut app, &context, &mut tick, position);
    assert_eq!(app.workspace.time_range, None);
    assert!(
        !egui::Popup::is_any_open(&context),
        "explicit final actions still dismiss their popup"
    );

    let position = painted_label_center(&output, "Layers");
    output = click_at(&mut app, &context, &mut tick, position);
    let position = painted_label_center(&output, "Road event types");
    click_at(&mut app, &context, &mut tick, position);
    for _ in 0..4 {
        output = input_frame(&mut app, &context, &mut tick, Vec::new());
    }
    let previous = app.event_visibility.show_speed_bump;
    let position = painted_label_center(&output, "Speed bumps");
    click_at(&mut app, &context, &mut tick, position);
    assert_ne!(app.event_visibility.show_speed_bump, previous);
    assert!(egui::Popup::is_any_open(&context));
    input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert!(!egui::Popup::is_any_open(&context), "Escape dismisses");
    Ok(())
}

#[test]
fn workspace_controls_respond_to_pointer_and_keyboard_input() -> Result<()> {
    let (data, replay) = synthetic_result()?;
    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::MapAndPlots);
    let mut output = settled_frame(&mut app, &context, VIEWPORT);
    let mut tick = 0;
    let position = painted_label_center(&output, "±3σ");
    output = click_at(&mut app, &context, &mut tick, position);
    assert!(
        !app.show_uncertainty,
        "Uncertainty checkbox should hide bands"
    );
    let position = painted_label_center(&output, "±3σ");
    output = click_at(&mut app, &context, &mut tick, position);
    assert!(
        app.show_uncertainty,
        "Uncertainty checkbox should restore bands"
    );

    let position = painted_label_center(&output, "Layout");
    output = click_at(&mut app, &context, &mut tick, position);
    let position = painted_label_center(&output, "Plots beside map");
    click_at(&mut app, &context, &mut tick, position);
    assert_eq!(app.workspace.layout, WorkspaceLayout::SideBySide);
    // Close the layout popup with an outside click before another menu opens.
    output = click_at(&mut app, &context, &mut tick, egui::pos2(400.0, 65.0));

    let position = painted_label_center(&output, "Plots · 2");
    output = click_at(&mut app, &context, &mut tick, position);
    let position = painted_label_center(&output, "Car roll · deg");
    click_at(&mut app, &context, &mut tick, position);
    assert!(app.workspace.plots.contains(&AnalysisPlot::Roll));
    assert_eq!(app.workspace.plots.len(), 3);
    output = click_at(&mut app, &context, &mut tick, egui::pos2(400.0, 65.0));

    let position = painted_label_center(&output, "Arrange");
    output = click_at(&mut app, &context, &mut tick, position);
    let position = painted_label_center(&output, "Move later");
    output = click_at(&mut app, &context, &mut tick, position);
    assert_eq!(app.workspace.plots[0], AnalysisPlot::MountPitch);
    assert_eq!(app.workspace.plots[1], AnalysisPlot::Heading);

    let position = painted_label_center(&output, "Timeline") + egui::vec2(260.0, 0.0);
    output = click_at(&mut app, &context, &mut tick, position);
    assert_eq!(app.workspace.pinned_t_s, None);
    let position = painted_label_center(&output, "Pin time");
    click_at(&mut app, &context, &mut tick, position);
    let pinned = app.workspace.pinned_t_s.expect("explicit pin holds time");
    let [start, end] = app.workspace.recording_range.expect("recording range");
    assert!(pinned > start && pinned < end);
    input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert_eq!(
        app.workspace.pinned_t_s, None,
        "Escape should release the cursor"
    );
    output = input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    let position = painted_label_center(&output, "Layout");
    output = click_at(&mut app, &context, &mut tick, position);
    let position = painted_label_center(&output, "Map focus");
    click_at(&mut app, &context, &mut tick, position);
    assert_eq!(app.workspace.layout, WorkspaceLayout::MapOnly);
    output = click_at(&mut app, &context, &mut tick, egui::pos2(400.0, 65.0));
    let position = painted_label_center(&output, "Timeline") + egui::vec2(260.0, 0.0);
    output = click_at(&mut app, &context, &mut tick, position);
    assert_eq!(app.workspace.pinned_t_s, None);
    let position = painted_label_center(&output, "Pin time");
    click_at(&mut app, &context, &mut tick, position);
    assert!(app.workspace.pinned_t_s.is_some());
    output = input_frame(
        &mut app,
        &context,
        &mut tick,
        vec![egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert_eq!(
        app.active_cursor(),
        None,
        "Map focus must not retain a stale cursor after Escape"
    );
    let position = painted_label_center(&output, "Timeline") + egui::vec2(320.0, 0.0);
    output = click_at(&mut app, &context, &mut tick, position);
    assert_eq!(app.workspace.pinned_t_s, None);
    let position = painted_label_center(&output, "Pin time");
    output = click_at(&mut app, &context, &mut tick, position);
    assert!(app.workspace.pinned_t_s.is_some());
    let position = painted_label_center(&output, "Pinned");
    output = click_at(&mut app, &context, &mut tick, position);
    assert_eq!(
        app.active_cursor(),
        None,
        "Pinned control should release cursor in Map focus"
    );
    let position = painted_label_center(&output, "Plots · 3");
    output = click_at(&mut app, &context, &mut tick, position);
    let position = painted_label_center(&output, "Default plots");
    output = click_at(&mut app, &context, &mut tick, position);
    assert_eq!(app.workspace.layout, WorkspaceLayout::SideBySide);
    assert_eq!(
        app.workspace.plots,
        [AnalysisPlot::Heading, AnalysisPlot::MountPitch]
    );
    assert!(!egui::Popup::is_any_open(&context));

    let position = painted_label_center(&output, "Layout");
    output = click_at(&mut app, &context, &mut tick, position);
    let position = painted_label_center(&output, "Map focus");
    output = click_at(&mut app, &context, &mut tick, position);
    let position = painted_label_center(&output, "Plots · 2");
    output = click_at(&mut app, &context, &mut tick, position);
    let position = painted_label_center(&output, "Car roll · deg");
    click_at(&mut app, &context, &mut tick, position);
    assert_eq!(app.workspace.layout, WorkspaceLayout::SideBySide);
    assert!(app.workspace.plots.contains(&AnalysisPlot::Roll));
    Ok(())
}

#[test]
fn compact_workspace_time_axes_paint_distinct_numeric_ticks() -> Result<()> {
    fn text_shapes<'a>(shape: &'a egui::Shape, output: &mut Vec<&'a egui::epaint::TextShape>) {
        match shape {
            egui::Shape::Text(text) => output.push(text),
            egui::Shape::Vec(shapes) => {
                for shape in shapes {
                    text_shapes(shape, output);
                }
            }
            _ => {}
        }
    }

    let (data, replay) = synthetic_result()?;
    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::default());
    crate::visualizer::theme::apply(&context, UiDensity::Compact, UiTheme::Dark);
    let output = settled_frame(&mut app, &context, WEB_VIEWPORT);
    let mut labels = Vec::new();
    for clipped in &output.shapes {
        let mut texts = Vec::new();
        text_shapes(&clipped.shape, &mut texts);
        labels.extend(texts.into_iter().filter_map(|text| {
            let rect = text.visual_bounding_rect();
            clipped.clip_rect.contains(rect.center()).then_some((
                text.galley.text(),
                rect,
                clipped.clip_rect,
            ))
        }));
    }
    let time_axes: Vec<_> = labels
        .iter()
        .filter(|(text, _, _)| *text == "Time · s")
        .collect();
    assert_eq!(time_axes.len(), 2, "both default plot axes must be visible");
    for (_, axis_rect, clip_rect) in time_axes {
        let mut ticks: Vec<f64> = labels
            .iter()
            .filter(|(_, rect, clip)| {
                clip == clip_rect
                    && rect.center().y < axis_rect.top()
                    && rect.center().y > axis_rect.top() - 2.0 * axis_rect.height()
            })
            .filter_map(|(text, _, _)| text.parse::<f64>().ok())
            .collect();
        ticks.sort_by(f64::total_cmp);
        ticks.dedup();
        assert!(
            ticks.len() >= 3,
            "time axis at {axis_rect:?} must paint several distinct numeric ticks, found {ticks:?}"
        );
    }
    Ok(())
}

#[test]
fn first_geographic_frame_uses_the_requested_scaled_viewport_for_route_fit() -> Result<()> {
    // Keep this ordinary test independent of network access and tile credentials.
    struct OfflineTiles;
    impl walkers::sources::TileSource for OfflineTiles {
        fn tile_url(&self, _tile_id: walkers::TileId) -> String {
            String::new()
        }

        fn attribution(&self) -> walkers::sources::Attribution {
            walkers::sources::TileSource::attribution(&walkers::sources::OpenStreetMap)
        }
    }

    let (data, replay) = recorded_result()?;
    let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::default());
    crate::visualizer::theme::apply(&context, UiDensity::Compact, UiTheme::Dark);
    app.map_tiles = walkers::HttpTiles::new(OfflineTiles, context.clone());
    assert!(app.workspace.recenter_requested);
    let input = viewport_input(WEB_VIEWPORT, 0.0);
    let expected_rect = input.screen_rect.expect("fixture viewport");
    let mut frame = eframe::Frame::_new_kittest();
    let output = context.run(input, |ctx| app.update(ctx, &mut frame));
    assert_eq!(context.input(egui::InputState::content_rect), expected_rect);
    assert!((output.pixels_per_point - DEFAULT_UI_SCALE).abs() < f32::EPSILON);
    assert!(!app.workspace.recenter_requested);
    let pixel_tolerance = output.pixels_per_point.recip();
    let timeline_rect =
        egui::containers::panel::PanelState::load(&context, egui::Id::new("recording_timeline"))
            .expect("timeline panel was drawn")
            .rect;
    assert!(
        expected_rect
            .expand(pixel_tolerance)
            .contains_rect(timeline_rect),
        "the first visible timeline must fit inside the viewport: {timeline_rect:?} vs {expected_rect:?}"
    );
    assert!(
        painted_label_position(
            &output,
            "Hover plot or route to inspect · Shift-drag for interval · Esc follows pointer"
        )
        .is_some(),
        "the timeline's second row must be visible on the first frame"
    );
    // The map legend uses the same clip rectangle as its route painter.
    let map_rect = output
        .shapes
        .iter()
        .find_map(|clipped| match &clipped.shape {
            egui::Shape::Text(text) if text.galley.text() == "Input GNSS" => {
                Some(clipped.clip_rect)
            }
            _ => None,
        })
        .expect("map source legend was painted");
    assert!(
        expected_rect
            .expand(pixel_tolerance)
            .contains_rect(map_rect)
            && map_rect.bottom() <= timeline_rect.top() + pixel_tolerance,
        "the map must fit above the complete timeline: {map_rect:?} vs {timeline_rect:?}"
    );
    let projector = walkers::Projector::new(map_rect, &app.map_memory, app.map_center);
    // fitted_route_view reserves 48 logical points on each side of the route.
    let route_rect = map_rect.shrink(48.0).expand(pixel_tolerance);
    for trace in &app.data.navigation_map {
        for &[lon, lat] in &trace.points {
            if lon.is_finite() && lat.is_finite() {
                let point = projector.project(walkers::lon_lat(lon, lat)).to_pos2();
                assert!(
                    route_rect.contains(point),
                    "the first route fit must retain its viewport padding: {} at {point:?} outside {route_rect:?}",
                    trace.name
                );
            }
        }
    }
    let first_zoom = app.map_memory.zoom();
    let first_center = app.map_center;

    for index in 1..4 {
        let _ = context.run(viewport_input(WEB_VIEWPORT, index as f64 / 60.0), |ctx| {
            app.update(ctx, &mut frame);
        });
    }
    app.workspace.recenter_requested = true;
    let _ = context.run(viewport_input(WEB_VIEWPORT, 4.0 / 60.0), |ctx| {
        app.update(ctx, &mut frame);
    });
    assert_eq!(app.map_center, first_center);
    assert!(
        (app.map_memory.zoom() - first_zoom).abs() < 0.02,
        "initial route fit must match the fit after viewport settling: {first_zoom} vs {}",
        app.map_memory.zoom()
    );
    Ok(())
}

#[test]
fn workspace_layouts_produce_finite_visible_geometry() -> Result<()> {
    let (data, replay) = synthetic_result()?;
    assert!(
        data.navigation_cmp_att
            .iter()
            .any(|trace| trace.name == "Navigation yaw [deg]" && trace.points.len() > 10),
        "visual fixture must initialize navigation"
    );
    for theme in [UiTheme::Dark, UiTheme::Light] {
        for layout in [
            WorkspaceLayout::MapAndPlots,
            WorkspaceLayout::SideBySide,
            WorkspaceLayout::MapOnly,
        ] {
            for viewport in [VIEWPORT, [1024, 768], [640, 800], WEB_VIEWPORT] {
                let (mut app, context) = workspace(data.clone(), replay.clone(), theme, layout);
                if viewport == WEB_VIEWPORT {
                    crate::visualizer::theme::apply(&context, UiDensity::Compact, theme);
                }
                let output = settled_frame(&mut app, &context, viewport);
                if layout == WorkspaceLayout::MapAndPlots
                    && [WEB_VIEWPORT, [1024, 768]].contains(&viewport)
                {
                    let timeline = egui::containers::panel::PanelState::load(
                        &context,
                        egui::Id::new("recording_timeline"),
                    )
                    .expect("timeline was drawn")
                    .rect;
                    let mut visible_axes = 0;
                    for clipped in &output.shapes {
                        visit(&clipped.shape, &mut |shape| {
                            if let egui::Shape::Text(text) = shape
                                && text.galley.text() == "Time · s"
                            {
                                let rect = text.visual_bounding_rect();
                                if clipped.clip_rect.contains_rect(rect)
                                    && rect.bottom() <= timeline.top()
                                {
                                    visible_axes += 1;
                                }
                            }
                        });
                    }
                    assert_eq!(
                        visible_axes, 2,
                        "{theme:?} {viewport:?}: both stacked charts must paint their complete time-axis labels above the timeline"
                    );
                }
                let primitives = context.tessellate(output.shapes, output.pixels_per_point);
                assert!(!primitives.is_empty(), "workspace did not paint");
                let mut visible_vertices = 0;
                for (primitive_index, primitive) in primitives.iter().enumerate() {
                    assert!(
                        primitive.clip_rect.is_finite(),
                        "{theme:?} {layout:?} {viewport:?} primitive {primitive_index}: {:?}",
                        primitive.clip_rect
                    );
                    if let egui::epaint::Primitive::Mesh(mesh) = &primitive.primitive {
                        assert!(mesh.is_valid());
                        for (vertex_index, vertex) in mesh.vertices.iter().enumerate() {
                            assert!(
                                vertex.pos.is_finite(),
                                "{theme:?} {layout:?} {viewport:?} primitive {primitive_index} vertex {vertex_index}/{}: {vertex:?}; clip {:?}; texture {:?}",
                                mesh.vertices.len(),
                                primitive.clip_rect,
                                mesh.texture_id
                            );
                            if primitive.clip_rect.contains(vertex.pos) {
                                visible_vertices += 1;
                            }
                        }
                    }
                }
                assert!(
                    visible_vertices > 100,
                    "workspace produced no useful content"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a native wgpu adapter; writes screenshots for visual inspection"]
fn render_workspace_screenshots() -> Result<()> {
    let output_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/visual-qa");
    std::fs::create_dir_all(&output_dir)?;
    let (data, replay) = synthetic_result()?;
    let mut renderer = pollster::block_on(OffscreenRenderer::new())?;
    for (theme, theme_name) in [(UiTheme::Dark, "dark"), (UiTheme::Light, "light")] {
        for (layout, layout_name) in [
            (WorkspaceLayout::MapAndPlots, "map-plots"),
            (WorkspaceLayout::SideBySide, "side-by-side"),
        ] {
            for viewport in [VIEWPORT, [1024, 768], WEB_VIEWPORT] {
                let (mut app, context) = workspace(data.clone(), replay.clone(), theme, layout);
                if viewport == WEB_VIEWPORT {
                    crate::visualizer::theme::apply(&context, UiDensity::Compact, theme);
                }
                let output = settled_frame(&mut app, &context, viewport);
                let path = output_dir.join(format!(
                    "workspace-{theme_name}-{layout_name}-{}x{}.png",
                    viewport[0], viewport[1]
                ));
                renderer.save(&context, output, viewport, &path)?;
                println!("Rendered {}", path.display());
                if viewport == WEB_VIEWPORT && layout == WorkspaceLayout::SideBySide {
                    assert!(app.pin_current_as_baseline());
                    app.workspace.select_range(Some([60.0, 120.0]));
                    let mut tick = 0;
                    let mut output = input_frame_for_viewport(
                        &mut app,
                        &context,
                        &mut tick,
                        viewport,
                        egui::Modifiers::NONE,
                        Vec::new(),
                    );
                    let position = painted_label_center(&output, "Compare");
                    // Retain every font-atlas update as the popup adds glyphs,
                    // just as a live renderer uploads textures on every frame.
                    for pressed in [true, false] {
                        output.append(input_frame_for_viewport(
                            &mut app,
                            &context,
                            &mut tick,
                            viewport,
                            egui::Modifiers::NONE,
                            vec![
                                egui::Event::PointerMoved(position),
                                egui::Event::PointerButton {
                                    pos: position,
                                    button: egui::PointerButton::Primary,
                                    pressed,
                                    modifiers: egui::Modifiers::NONE,
                                },
                            ],
                        ));
                    }
                    for _ in 0..6 {
                        output.append(input_frame_for_viewport(
                            &mut app,
                            &context,
                            &mut tick,
                            viewport,
                            egui::Modifiers::NONE,
                            Vec::new(),
                        ));
                    }
                    let path = output_dir.join(format!(
                        "workspace-comparison-{theme_name}-{}x{}.png",
                        viewport[0], viewport[1]
                    ));
                    renderer.save(&context, output, viewport, &path)?;
                    println!("Rendered {}", path.display());
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a native wgpu adapter; replays bundled data and requests public map tiles"]
fn render_geographic_workspace_screenshots() -> Result<()> {
    let output_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/visual-qa");
    std::fs::create_dir_all(&output_dir)?;
    let (data, replay) = recorded_result()?;
    let mut renderer = pollster::block_on(OffscreenRenderer::new())?;
    for (theme, theme_name) in [(UiTheme::Dark, "dark"), (UiTheme::Light, "light")] {
        let (mut app, context) = workspace(
            data.clone(),
            replay.clone(),
            theme,
            WorkspaceLayout::default(),
        );
        crate::visualizer::theme::apply(&context, UiDensity::Compact, theme);
        app.map_tiles = super::maps::map_tiles_from_token("", theme, context.clone());
        app.workspace.pinned_t_s = Some(70.0);
        app.workspace.select_range(Some([45.0, 105.0]));
        if let Some(run) = &mut app.workspace.applied {
            run.label = "Parking-lot figure eight 001".to_owned();
        }
        let mut output = egui::FullOutput::default();
        let mut frame = eframe::Frame::_new_kittest();
        // Give the actual map provider time to fetch and decode tiles. A failed
        // provider still renders the real geographic overlay for inspection.
        for index in 0..240 {
            let input = viewport_input(WEB_VIEWPORT, index as f64 / 20.0);
            output.append(context.run(input, |ctx| app.update(ctx, &mut frame)));
            std::thread::sleep(Duration::from_millis(50));
        }
        let path = output_dir.join(format!(
            "workspace-geographic-{theme_name}-{}x{}.png",
            WEB_VIEWPORT[0], WEB_VIEWPORT[1]
        ));
        let tile_texture_updates = output
            .textures_delta
            .set
            .iter()
            .filter(|(id, _)| *id != egui::TextureId::Managed(0))
            .count();
        renderer.save(&context, output, WEB_VIEWPORT, &path)?;
        println!(
            "Rendered {} (tile texture updates: {}, provider requests in progress: {})",
            path.display(),
            tile_texture_updates,
            app.map_tiles.stats().in_progress
        );
        if theme == UiTheme::Dark {
            app.map_color_source = super::maps::MapColorSource::Speed;
            let mut metric_output = egui::FullOutput::default();
            for index in 240..244 {
                metric_output.append(
                    context.run(viewport_input(WEB_VIEWPORT, index as f64 / 20.0), |ctx| {
                        app.update(ctx, &mut frame)
                    }),
                );
            }
            let metric_path = output_dir.join(format!(
                "workspace-geographic-{theme_name}-speed-{}x{}.png",
                WEB_VIEWPORT[0], WEB_VIEWPORT[1]
            ));
            renderer.save(&context, metric_output, WEB_VIEWPORT, &metric_path)?;
            println!(
                "Rendered {} (speed color scale with selected interval 45–105 s)",
                metric_path.display()
            );
        }
    }
    Ok(())
}

/// Reproducible documentation media from the same UI used by native and web.
/// These captures illustrate controls, not navigation accuracy or browser startup.
#[test]
#[ignore = "requires a native wgpu adapter; writes documentation animation frames"]
fn render_documentation_walkthrough() -> Result<()> {
    let output_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/docs-media");
    std::fs::create_dir_all(&output_dir)?;
    let viewport = [1440, 760];
    let mut renderer = pollster::block_on(OffscreenRenderer::new())?;

    let selected_scene = std::env::var("IMU_GNSS_DOC_SCENE").ok();
    if selected_scene.as_deref() != Some("synthetic") {
        // A real hosted trip with automatic startup. The optional reference traces
        // are displayed for comparison; neither reference heading nor mount is fed
        // to this evaluation's initializer.
        let dataset_id = "urban-short-turn-loop-nominal-001";
        let (data, replay) = recorded_result_from(dataset_id, false)?;
        let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::default());
        app.workspace.applied.as_mut().unwrap().label = "Urban short turn loop 001".to_owned();
        if let Ok(origin) = std::env::var("IMU_GNSS_DOC_MAPBOX_TILE_ORIGIN") {
            // Optional local transport when native network requests stall. The source
            // must serve unchanged Mapbox dark-v11 @2x tiles, fetched with verified HTTPS.
            // No synthetic imagery or replacement provider attribution is allowed.
            anyhow::ensure!(
                origin.starts_with("http://127.0.0.1:"),
                "documentation tile transport must be local"
            );
            app.map_tiles =
                walkers::HttpTiles::new(DocumentationMapboxTiles { origin }, context.clone());
        }
        let mut output = settled_frame(&mut app, &context, viewport);
        let mut frame = eframe::Frame::_new_kittest();
        // Use the normal native provider and cache. MAPBOX_ACCESS_TOKEN is optional;
        // absent credentials use the actual OpenStreetMap source, never a mock map.
        for index in 0..600 {
            output.append(
                context.run(viewport_input(viewport, 1.0 + index as f64 / 20.0), |ctx| {
                    app.update(ctx, &mut frame)
                }),
            );
            let tile_updates = output
                .textures_delta
                .set
                .iter()
                .filter(|(id, _)| *id != egui::TextureId::Managed(0))
                .count();
            if index >= 20 && tile_updates > 1 && app.map_tiles.stats().in_progress == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let tile_updates = output
            .textures_delta
            .set
            .iter()
            .filter(|(id, _)| *id != egui::TextureId::Managed(0))
            .count();
        println!(
            "Documentation map: {tile_updates} tile texture updates; {} requests pending",
            app.map_tiles.stats().in_progress
        );
        let mut capture = DocumentationCapture::new(
            &mut renderer,
            &context,
            viewport,
            &output_dir,
            "playback",
            output,
        )?;
        capture.hold(&mut app, 6)?;
        capture.move_to_time(&mut app, AnalysisPlot::Heading, 40.0, 3)?;
        capture.poster("demo-playback-dark.png")?;
        capture.move_to_time(&mut app, AnalysisPlot::Heading, 92.0, 22)?;
        capture.click_label(&mut app, "Pin time", 0)?;
        let pinned = app
            .workspace
            .pinned_t_s
            .context("recorded explicit pin must hold time")?;
        capture.move_to(&mut app, egui::pos2(740.0, 70.0), 5)?;
        capture.hold(&mut app, 8)?;
        anyhow::ensure!(
            app.active_cursor() == Some(pinned),
            "recorded pin must remain fixed outside plot"
        );
        capture.escape(&mut app)?;
        anyhow::ensure!(
            app.workspace.pinned_t_s.is_none(),
            "Escape releases recorded inspection"
        );
        capture.select_interval(&mut app, AnalysisPlot::Heading, [55.0, 100.0])?;
        capture.hold(&mut app, 10)?;
        capture.move_to_time(&mut app, AnalysisPlot::Heading, 61.0, 3)?;
        capture.move_to_time(&mut app, AnalysisPlot::Heading, 91.0, 18)?;
        capture.click_label(&mut app, "Pin time", 0)?;
        capture.move_to(&mut app, egui::pos2(740.0, 70.0), 4)?;
        capture.hold(&mut app, 10)?;
        println!(
            "Documentation recorded scene: {dataset_id}, automatic startup, interval 55–100 s, {} frames",
            capture.frame_index
        );
        drop(capture);
    }

    if selected_scene.as_deref() != Some("playback") {
        // The deterministic synthetic fixture declares its independent heading
        // prior explicitly. Show its known truth and estimated Euler uncertainty,
        // then expand the mounting plot and inspect the first qualified turn.
        let (data, replay) = synthetic_result()?;
        let (mut app, context) = workspace(data, replay, UiTheme::Dark, WorkspaceLayout::default());
        app.workspace.applied.as_mut().unwrap().label =
            "Synthetic city turns · low noise · independent heading prior".to_owned();
        app.show_uncertainty = false;
        let output = settled_frame(&mut app, &context, viewport);
        let mut capture = DocumentationCapture::new(
            &mut renderer,
            &context,
            viewport,
            &output_dir,
            "synthetic",
            output,
        )?;
        capture.hold(&mut app, 8)?;
        capture.click_label(&mut app, "±3σ", 0)?;
        anyhow::ensure!(
            app.show_uncertainty,
            "uncertainty control must show modeled bands"
        );
        capture.move_to_time(&mut app, AnalysisPlot::Heading, 50.0, 4)?;
        capture.poster("demo-synthetic-dark.png")?;
        capture.hold(&mut app, 8)?;
        capture.click_label(&mut app, "Arrange", 1)?;
        capture.hold(&mut app, 6)?;
        capture.click_label(&mut app, "Expand this plot", 0)?;
        anyhow::ensure!(
            app.workspace.focused_plot == Some(AnalysisPlot::MountPitch),
            "mounting plot must expand"
        );
        capture.hold(&mut app, 8)?;
        capture.select_interval(&mut app, AnalysisPlot::MountPitch, [20.0, 65.0])?;
        capture.hold(&mut app, 8)?;
        capture.move_to_time(&mut app, AnalysisPlot::MountPitch, 23.0, 3)?;
        capture.move_to_time(&mut app, AnalysisPlot::MountPitch, 60.0, 22)?;
        capture.click_label(&mut app, "Pin time", 0)?;
        capture.move_to(&mut app, egui::pos2(740.0, 70.0), 4)?;
        capture.hold(&mut app, 10)?;
        capture.click_label(&mut app, "Show all plots", 0)?;
        anyhow::ensure!(
            app.workspace.focused_plot.is_none(),
            "all selected plots must be restored"
        );
        capture.hold(&mut app, 10)?;
        println!(
            "Documentation synthetic scene: known truth, uncertainty, expanded mounting plot, interval 20–65 s, {} frames",
            capture.frame_index
        );
    }
    println!("Documentation media written to {}", output_dir.display());
    Ok(())
}

struct DocumentationMapboxTiles {
    origin: String,
}

impl walkers::sources::TileSource for DocumentationMapboxTiles {
    fn tile_url(&self, id: walkers::TileId) -> String {
        format!("{}/{}/{}/{}.png", self.origin, id.zoom, id.x, id.y)
    }

    fn tile_size(&self) -> u32 {
        512
    }

    fn attribution(&self) -> walkers::sources::Attribution {
        walkers::sources::Mapbox::default().attribution()
    }
}

/// Capture every actual UI input frame. The pointer marker only supplies the
/// missing operating-system cursor in an offscreen target; it tracks the exact
/// event position, and the ring appears only while the real button is pressed.
struct DocumentationCapture<'a> {
    renderer: &'a mut OffscreenRenderer,
    context: &'a egui::Context,
    viewport: [u32; 2],
    output_dir: PathBuf,
    frames_dir: PathBuf,
    frame_index: usize,
    output: egui::FullOutput,
    pointer: Option<egui::Pos2>,
}

impl<'a> DocumentationCapture<'a> {
    fn new(
        renderer: &'a mut OffscreenRenderer,
        context: &'a egui::Context,
        viewport: [u32; 2],
        output_dir: &Path,
        scene: &str,
        output: egui::FullOutput,
    ) -> Result<Self> {
        let frames_dir = std::env::var_os("IMU_GNSS_DOC_FRAME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| output_dir.to_owned())
            .join(scene);
        // Never clear unrelated test output or the whole documentation folder.
        if frames_dir.exists() {
            std::fs::remove_dir_all(&frames_dir)?;
        }
        std::fs::create_dir_all(&frames_dir)?;
        let mut capture = Self {
            renderer,
            context,
            viewport,
            output_dir: output_dir.to_owned(),
            frames_dir,
            frame_index: 0,
            output,
            pointer: None,
        };
        capture.save()?;
        Ok(capture)
    }

    fn save(&mut self) -> Result<()> {
        self.renderer.save(
            self.context,
            self.output.clone(),
            self.viewport,
            &self
                .frames_dir
                .join(format!("frame_{:04}.png", self.frame_index)),
        )?;
        self.frame_index += 1;
        Ok(())
    }

    fn frame(
        &mut self,
        app: &mut App,
        modifiers: egui::Modifiers,
        events: Vec<egui::Event>,
    ) -> Result<()> {
        for event in &events {
            if let egui::Event::PointerMoved(position) = event {
                self.pointer = Some(*position);
            }
        }
        let mut input = viewport_input(self.viewport, 20.0 + self.frame_index as f64 / 8.0);
        input.modifiers = modifiers;
        input.events = events;
        let mut frame = eframe::Frame::_new_kittest();
        let mut draw = |ctx: &egui::Context| {
            app.update(ctx, &mut frame);
            if let Some(pointer) = ctx.pointer_hover_pos() {
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Tooltip,
                    egui::Id::new("documentation_pointer"),
                ));
                if ctx.input(|input| input.pointer.primary_down()) {
                    painter.circle_stroke(
                        pointer,
                        14.0,
                        egui::Stroke::new(2.5_f32, egui::Color32::from_rgb(255, 154, 91)),
                    );
                }
                painter.add(egui::Shape::convex_polygon(
                    vec![
                        pointer,
                        pointer + egui::vec2(1.0, 18.0),
                        pointer + egui::vec2(13.0, 12.0),
                    ],
                    egui::Color32::WHITE,
                    egui::Stroke::new(1.3_f32, egui::Color32::BLACK),
                ));
            }
        };
        self.output = self.context.run(input, &mut draw);
        // A live window draws idle frames between GIF samples. Retain one such
        // frame so deferred layout and linked cursors settle before capture;
        // this also avoids debug-only warnings from artificially driving an
        // input change on every single render pass.
        let mut settled = viewport_input(
            self.viewport,
            20.0 + self.frame_index as f64 / 8.0 + 1.0 / 60.0,
        );
        settled.modifiers = modifiers;
        self.output.append(self.context.run(settled, draw));
        self.save()
    }

    fn hold(&mut self, app: &mut App, frames: usize) -> Result<()> {
        for _ in 0..frames {
            self.frame(app, egui::Modifiers::NONE, Vec::new())?;
        }
        Ok(())
    }

    fn poster(&self, name: &str) -> Result<()> {
        std::fs::copy(
            self.frames_dir
                .join(format!("frame_{:04}.png", self.frame_index - 1)),
            self.output_dir.join(name),
        )?;
        Ok(())
    }

    fn move_to(&mut self, app: &mut App, to: egui::Pos2, frames: usize) -> Result<()> {
        let from = self.pointer.unwrap_or(to);
        for index in 1..=frames {
            let position = from.lerp(to, index as f32 / frames as f32);
            self.frame(
                app,
                egui::Modifiers::NONE,
                vec![egui::Event::PointerMoved(position)],
            )?;
        }
        Ok(())
    }

    fn move_to_time(
        &mut self,
        app: &mut App,
        plot: AnalysisPlot,
        time: f64,
        frames: usize,
    ) -> Result<()> {
        let transform = plot_memory(self.context, plot).transform();
        let position = egui::pos2(
            transform.position_from_point_x(time),
            transform.frame().center().y,
        );
        self.move_to(app, position, frames)
    }

    fn click_at_pointer(&mut self, app: &mut App) -> Result<()> {
        let pos = self.pointer.context("a click requires a visible pointer")?;
        for pressed in [true, false] {
            self.frame(
                app,
                egui::Modifiers::NONE,
                vec![egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                }],
            )?;
        }
        self.hold(app, 2)
    }

    fn click_label(&mut self, app: &mut App, label: &str, index: usize) -> Result<()> {
        let mut positions = Vec::new();
        for clipped in &self.output.shapes {
            visit(&clipped.shape, &mut |shape| {
                if let egui::Shape::Text(text) = shape
                    && text.galley.text() == label
                    && clipped
                        .clip_rect
                        .contains(text.visual_bounding_rect().center())
                {
                    positions.push(text.visual_bounding_rect().center());
                }
            });
        }
        positions.sort_by(|a, b| a.y.total_cmp(&b.y).then_with(|| a.x.total_cmp(&b.x)));
        let position = *positions
            .get(index)
            .with_context(|| format!("visible label {label} occurrence {index}"))?;
        self.move_to(app, position, 4)?;
        self.click_at_pointer(app)
    }

    fn escape(&mut self, app: &mut App) -> Result<()> {
        for pressed in [true, false] {
            self.frame(
                app,
                egui::Modifiers::NONE,
                vec![egui::Event::Key {
                    key: egui::Key::Escape,
                    physical_key: Some(egui::Key::Escape),
                    pressed,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }],
            )?;
        }
        Ok(())
    }

    fn select_interval(
        &mut self,
        app: &mut App,
        plot: AnalysisPlot,
        expected: [f64; 2],
    ) -> Result<()> {
        let transform = plot_memory(self.context, plot).transform();
        let at = |time| {
            egui::pos2(
                transform.position_from_point_x(time),
                transform.frame().center().y,
            )
        };
        let from = at(expected[0]);
        let to = at(expected[1]);
        self.move_to(app, from, 4)?;
        let shift = egui::Modifiers {
            shift: true,
            ..egui::Modifiers::NONE
        };
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: shift,
        };
        let before_pin = app.workspace.pinned_t_s;
        self.frame(app, shift, vec![button(from, true)])?;
        for index in 1..=14 {
            self.frame(
                app,
                shift,
                vec![egui::Event::PointerMoved(
                    from.lerp(to, index as f32 / 14.0),
                )],
            )?;
        }
        self.frame(app, shift, vec![button(to, false)])?;
        let range = app
            .workspace
            .time_range
            .context("Shift-drag must select an interval")?;
        anyhow::ensure!(
            (range[0] - expected[0]).abs() < 1.0e-4 && (range[1] - expected[1]).abs() < 1.0e-4,
            "selected interval {range:?} must match {expected:?}"
        );
        anyhow::ensure!(
            app.workspace.pinned_t_s == before_pin,
            "interval selection must preserve pin state"
        );
        let memory = plot_memory(self.context, plot);
        let bounds = memory.bounds();
        anyhow::ensure!(
            (bounds.min()[0] - range[0]).abs() < 1.0e-4
                && (bounds.max()[0] - range[1]).abs() < 1.0e-4,
            "selected plot must use the interval immediately"
        );
        Ok(())
    }
}

struct OffscreenRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: egui_wgpu::Renderer,
}

impl OffscreenRenderer {
    async fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .context("No offscreen graphics adapter; install a software Vulkan driver if needed")?;
        println!("Visual QA adapter: {:?}", adapter.get_info());
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("visual-qa-device"),
                ..Default::default()
            })
            .await?;
        let renderer = egui_wgpu::Renderer::new(
            &device,
            wgpu::TextureFormat::Rgba8Unorm,
            egui_wgpu::RendererOptions::PREDICTABLE,
        );
        Ok(Self {
            device,
            queue,
            renderer,
        })
    }

    fn save(
        &mut self,
        context: &egui::Context,
        output: egui::FullOutput,
        viewport: [u32; 2],
        path: &Path,
    ) -> Result<()> {
        for (id, delta) in &output.textures_delta.set {
            self.renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        let paint_jobs = context.tessellate(output.shapes, output.pixels_per_point);
        let size = wgpu::Extent3d {
            width: viewport[0],
            height: viewport[1],
            depth_or_array_layers: 1,
        };
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("visual-qa-target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let row_bytes = viewport[0] * 4;
        let padded_row_bytes = row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("visual-qa-readback"),
            size: u64::from(padded_row_bytes) * u64::from(viewport[1]),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: viewport,
            pixels_per_point: output.pixels_per_point,
        };
        let commands = self.renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("visual-qa-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.renderer
                .render(&mut pass.forget_lifetime(), &paint_jobs, &screen);
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row_bytes),
                    rows_per_image: None,
                },
            },
            size,
        );
        self.queue.submit(
            commands
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        let (sender, receiver) = mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(30)),
        })?;
        receiver.recv_timeout(Duration::from_secs(30))??;
        let mapped = readback.slice(..).get_mapped_range();
        let pixels: Vec<u8> = mapped
            .chunks_exact(padded_row_bytes as usize)
            .flat_map(|row| row[..row_bytes as usize].iter().copied())
            .collect();
        image::save_buffer(
            path,
            &pixels,
            viewport[0],
            viewport[1],
            image::ColorType::Rgba8,
        )?;
        drop(mapped);
        readback.unmap();
        for id in &output.textures_delta.free {
            self.renderer.free_texture(id);
        }
        Ok(())
    }
}

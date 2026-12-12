mod expression_list;
mod graph;
mod katex_font;
mod label;
mod math_field;
mod quad_renderer;
mod state;
mod timer;
mod ui;
mod utility;

use std::{
    collections::VecDeque,
    f64,
    sync::Arc,
    time::{Duration, Instant},
};

use glam::{DVec2, UVec2, dvec2, vec2};
use winit::{
    dpi::PhysicalSize,
    event::{ElementState, MouseButton, StartCause, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{CursorIcon, Window, WindowAttributes, WindowId},
};

use crate::{
    ui::{Bounds, Context, CursorMode, Event, Response},
    utility::AsGlam,
};

const MAX_WORKSHEET_BYTES: usize = 4 * 1024 * 1024;

fn local_worksheet_path() -> Option<std::path::PathBuf> {
    let root = if cfg!(target_os = "windows") {
        std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|home| std::path::PathBuf::from(home).join("Library/Application Support"))
    } else {
        std::env::var_os("XDG_DATA_HOME").map(std::path::PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| std::path::PathBuf::from(home).join(".local/share")))
    }?;
    Some(root.join("NovaCalc").join("worksheet.json"))
}

fn read_local_worksheet(path: &std::path::Path) -> std::io::Result<Option<String>> {
    use std::io::Read;
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut bytes = Vec::new();
    file.take((MAX_WORKSHEET_BYTES + 1) as u64).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_WORKSHEET_BYTES {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Worksheet exceeds size limit"));
    }
    String::from_utf8(bytes).map(Some).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData,e))
}

fn save_local_worksheet(path: &std::path::Path, json: &str) -> std::io::Result<()> {
    use std::io::Write;
    if json.len() > MAX_WORKSHEET_BYTES {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Worksheet exceeds size limit"));
    }
    let directory = path.parent().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "Missing worksheet directory"))?;
    std::fs::create_dir_all(directory)?;
    let temp = directory.join(format!("worksheet-{}.tmp",std::process::id()));
    let result = (|| {
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(json.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temp,path)
    })();
    if result.is_err() { let _ = std::fs::remove_file(&temp); }
    result
}

fn main() -> Result<(), winit::error::EventLoopError> {
    struct AppRaw(Option<App>);

    impl winit::application::ApplicationHandler for AppRaw {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            if self.0.is_none() {
                self.0 = Some(App::new(event_loop));
            }
        }

        fn new_events(&mut self, event_loop: &ActiveEventLoop, cause: StartCause) {
            if let Some(app) = &mut self.0 {
                app.new_events(event_loop, cause);
            }
        }

        fn window_event(
            &mut self,
            event_loop: &ActiveEventLoop,
            window_id: WindowId,
            event: WindowEvent,
        ) {
            if let Some(app) = &mut self.0 {
                app.window_event(event_loop, window_id, event);
            }
        }

        fn exiting(&mut self, _: &ActiveEventLoop) {
            self.0 = None;
        }
    }

    EventLoop::new()?.run_app(&mut AppRaw(None))
}

struct FrameTimeTracker {
    instants: VecDeque<Instant>,
    smoothing: Duration,
}

impl FrameTimeTracker {
    fn new(smoothing: Duration) -> Self {
        Self {
            instants: VecDeque::from([Instant::now()]),
            smoothing,
        }
    }

    fn track(&mut self) -> (Duration, u32) {
        let elapsed = self.instants.front().unwrap().elapsed();
        let n_frames = self.instants.len() as u32;
        let frame_time = elapsed / n_frames;

        while self
            .instants
            .front()
            .is_some_and(|i| i.elapsed() >= self.smoothing)
        {
            self.instants.pop_front();
        }

        self.instants.push_back(Instant::now());
        (frame_time, n_frames)
    }
}

struct App {
    events: Vec<(WindowEvent, f64)>,
    request_redraw: bool,
    /// Used to limit `ControlFlowWait` usage to only when redraw hasn't already
    /// been requested.
    redraw_has_been_requested: bool,
    window: Arc<Window>,
    graphics: AppGraphics,
    main_thing: MainThing,
    session_path: Option<std::path::PathBuf>,
    context: Context,
    start_time: Instant,
    frame_time_tracker: FrameTimeTracker,
}

pub struct AppGraphics {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    pub surface: wgpu::Surface<'static>,
}

impl AppGraphics {
    fn new(window: &Arc<Window>) -> Self {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let surface = instance.create_surface(Arc::clone(window)).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("Failed to find an appropriate adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .expect("Failed to create device");
        let size = window.inner_size().as_glam().max(UVec2::splat(1));
        let mut config = surface
            .get_default_config(&adapter, size.x, size.y)
            .unwrap();
        config.format = config.format.remove_srgb_suffix();
        config.present_mode = wgpu::PresentMode::Fifo;
        let present_modes = surface.get_capabilities(&adapter).present_modes;
        if present_modes.contains(&wgpu::PresentMode::Mailbox) {
            config.present_mode = wgpu::PresentMode::Mailbox;
        }
        surface.configure(&device, &config);

        Self {
            device,
            queue,
            config,
            surface,
        }
    }
    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        self.config.width = new_size.width.max(1);
        self.config.height = new_size.height.max(1);
        self.surface.configure(&self.device, &self.config);
    }
    fn get_surface_texture(&mut self) -> Option<wgpu::SurfaceTexture> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Suboptimal(tex)
            | wgpu::CurrentSurfaceTexture::Success(tex) => Some(tex),
            v @ (wgpu::CurrentSurfaceTexture::Occluded | wgpu::CurrentSurfaceTexture::Timeout) => {
                println!("surface.get_current_texture() returned {v:?}");
                None
            }
            v => todo!("handle wgpu surface error {v:?}"),
        }
    }
}

impl App {
    fn new(event_loop: &ActiveEventLoop) -> App {
        let window = Arc::new(
            event_loop
                .create_window(
                    WindowAttributes::default()
                        .with_title("NovaCalc — Calculator (F2: Graphing)")
                        .with_theme(Some(winit::window::Theme::Light)),
                )
                .unwrap(),
        );

        let graphics = AppGraphics::new(&window);

        let mut main_thing = MainThing::new(&graphics);
        let mut session_path = local_worksheet_path();
        if let Some(path) = session_path.as_ref() {
            match read_local_worksheet(path) {
                Ok(Some(json)) => {
                    if let Err(e) = main_thing.expression_list.restore_session(&json) {
                        eprintln!("Could not restore local worksheet: {e}; original file preserved.");
                        session_path = None;
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    eprintln!("Could not read local worksheet: {e}; original file preserved.");
                    session_path = None;
                }
            }
        }
        main_thing.graph_paper.set_degree_mode(main_thing.expression_list.degree_mode());
        let context = Context::new(&window);
        App {
            events: vec![],
            request_redraw: false,
            redraw_has_been_requested: false,
            window,
            context,
            main_thing,
            session_path,
            graphics,
            start_time: Instant::now(),
            frame_time_tracker: FrameTimeTracker::new(Duration::from_secs_f64(1.0)),
        }
    }

    fn new_events(&mut self, event_loop: &ActiveEventLoop, cause: StartCause) {
        if matches!(cause, StartCause::ResumeTimeReached { .. }) {
            self.request_redraw = true;
            self.redraw_has_been_requested = true;
            self.window.request_redraw();
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let time = self.start_time.elapsed().as_secs_f64();

        if true {
            // Pool events and only execute them on RedrawRequested to work around a
            // weird issue where taking more than 8ms during a non-RedrawRequested
            // event meant winit didn't give us any chance to redraw, making our app
            // appear frozen even though under the hood it was running fine. With
            // this method we get extraneous RedrawRequested events, but it's okay
            // because we only actually redraw when self.request_redraw is set to
            // true by fake_window_event.
            if event != WindowEvent::RedrawRequested {
                self.window.request_redraw();
                self.events.push((event, time));
                return;
            }

            for (event, time) in std::mem::take(&mut self.events).drain(..) {
                self.fake_window_event(event_loop, window_id, event, time);
            }

            if self.request_redraw {
                self.request_redraw = false;
                self.fake_window_event(event_loop, window_id, WindowEvent::RedrawRequested, time);
                // AnimationFrame might have requested redraw
                if self.request_redraw {
                    self.window.request_redraw();
                }
            }
        } else {
            self.fake_window_event(event_loop, window_id, event, time);
            if self.request_redraw {
                self.request_redraw = false;
                self.window.request_redraw();
            }
        }
    }

    fn update_main_thing(&mut self, event: &Event, bounds: Bounds) {
        let response = self.main_thing.update(&self.context, event, bounds);
        self.request_redraw |= response.requested_redraw;
        self.window.set_title(if self.main_thing.graph_visible {
            "NovaCalc — Graphing (F2: Calculator)"
        } else {
            "NovaCalc — Calculator (F2: Graphing)"
        });

        if matches!(event, Event::CursorMoved { .. }) {
            self.window.set_cursor_visible(true);
        }

        // TODO this isn't a good solution to setting cursor icon because sometimes
        // things won't respond to all events to remember to set their cursor icons
        match response.cursor_mode {
            CursorMode::NoPreference => {
                self.window.set_cursor(CursorIcon::Default);
            }
            CursorMode::Hidden => self.window.set_cursor_visible(false),
            CursorMode::Icon(icon) => {
                self.window.set_cursor(icon);
            }
        }
    }

    fn fake_window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
        time: f64,
    ) {
        let previous_cursor = self.context.cursor;
        self.context.update(&event, time);
        let bounds = Bounds {
            pos: DVec2::ZERO,
            size: self.window.inner_size().as_glam().as_dvec2() / self.context.scale_factor,
        };

        'update: {
            let my_event = match event.clone() {
                WindowEvent::ModifiersChanged(_) => Event::ModifiersChanged,
                WindowEvent::KeyboardInput { event, .. } => Event::KeyboardInput(event),
                // Ignore redundant CursorMoved events that happen sometimes (at least on macOS)
                WindowEvent::CursorMoved { .. } if previous_cursor != self.context.cursor => {
                    Event::CursorMoved { previous_cursor }
                }
                // Is this delta a physical size? Do we need to convert it to
                // logical? I think it's already logical because my trackpad
                // feels less sensitive when I decrease my Mac's scale factor.
                WindowEvent::MouseWheel { delta, .. } => Event::MouseWheel(match delta {
                    winit::event::MouseScrollDelta::LineDelta(x, y) => vec2(x, y).as_dvec2() * 60.0,
                    winit::event::MouseScrollDelta::PixelDelta(delta) => delta.as_glam(),
                }),
                WindowEvent::MouseInput { state, button, .. } => Event::MouseInput(state, button),
                WindowEvent::PinchGesture { delta, .. } => Event::PinchGesture(delta),
                _ => break 'update,
            };
            self.update_main_thing(&my_event, bounds);
        }

        match event {
            WindowEvent::Resized(new_size) => {
                self.graphics.resize(new_size);
                self.request_redraw = true;
            }
            WindowEvent::ScaleFactorChanged { .. } => self.request_redraw = true,
            WindowEvent::Occluded(false) => self.request_redraw = true,
            WindowEvent::RedrawRequested => {
                if let Some(surface_texture) = self.graphics.get_surface_texture() {
                    // TODO bit gross that we are reaching into context here
                    self.context.time = self.start_time.elapsed().as_secs_f64();
                    self.context.remove_completed_redraw_requests();
                    self.redraw_has_been_requested = false;
                    self.update_main_thing(&Event::AnimationFrame, bounds);

                    let surface_view = surface_texture.texture.create_view(&Default::default());
                    let command_buffer = self.main_thing.render(
                        &self.context,
                        &self.graphics,
                        &surface_view,
                        bounds,
                    );
                    self.graphics.queue.submit(command_buffer);
                    self.window.pre_present_notify();
                    surface_texture.present();

                    let (frame_time, n_frames) = self.frame_time_tracker.track();
                    if false {
                        println!(
                            "{n_frames} frame average: {frame_time:#.1?} ({:.1} fps)",
                            1.0 / frame_time.as_secs_f64()
                        );
                    }
                }
            }
            WindowEvent::CloseRequested => {
                if let Some(path) = &self.session_path {
                    match self.main_thing.expression_list.session_json() {
                        Ok(json) => {
                            if let Err(e) = save_local_worksheet(path, &json) {
                                eprintln!("Could not save local worksheet: {e}");
                            }
                        }
                        Err(e) => eprintln!("Could not serialize local worksheet: {e}"),
                    }
                }
                event_loop.exit();
            }
            _ => {}
        };

        self.redraw_has_been_requested |= self.request_redraw;
        if !self.redraw_has_been_requested
            && let Some(time) = self.context.get_next_requested_redraw_time()
            && time < f64::INFINITY
        {
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                self.start_time + Duration::from_secs_f64(time.max(0.0)),
            ));
        } else {
            event_loop.set_control_flow(ControlFlow::Wait)
        }
    }
}

const RESIZER_WIDTH: f64 = 25.0;
const MIN_EXPRESSION_LIST_WIDTH: f64 = 320.0;

// Native adaptive keypad. Keep the worksheet as the single source of input.
type PadKey = (&'static str, &'static str, Option<math_field::NodeField>);
fn keypad_keys(algebra: bool, second: bool) -> Vec<PadKey> {
    use math_field::NodeField::*;
    let mut keys = if algebra {
        vec![
            ("x","x",None), ("y","y",None), ("z","z",None), ("a","a",None), ("b","b",None),
            ("x^2","^{2}",None), ("x^n","^{}",Some(ScriptUpper)), ("sqrt",r"\sqrt{}",Some(RadicalArg)), ("frac",r"\frac{}{}",Some(FracNum)), ("=", "=",None),
        ]
    } else if second {
        vec![
            ("arcsin",r"\arcsin",None), ("arccos",r"\arccos",None), ("arctan",r"\arctan",None), ("10^x","10^{}",Some(ScriptUpper)), ("e^x","e^{}",Some(ScriptUpper)),
            ("x^3","^{3}",None), ("x^-1","^{-1}",None), ("cbrt",r"\sqrt[3]{}",Some(RadicalArg)), ("abs",r"\left|\right|",Some(BracketInner)), ("e","e",None),
        ]
    } else {
        vec![
            ("sin",r"\sin",None), ("cos",r"\cos",None), ("tan",r"\tan",None), ("log",r"\log",None), ("ln",r"\ln",None),
            ("x^2","^{2}",None), ("x^n","^{}",Some(ScriptUpper)), ("sqrt",r"\sqrt{}",Some(RadicalArg)), ("frac",r"\frac{}{}",Some(FracNum)), ("pi",r"\pi",None),
        ]
    };
    keys.extend([
        ("7","7",None), ("8","8",None), ("9","9",None), ("DEL","DEL",None), ("AC","AC",None),
        ("4","4",None), ("5","5",None), ("6","6",None), ("*",r"\times",None), ("/",r"\div",None),
        ("1","1",None), ("2","2",None), ("3","3",None), ("+","+",None), ("-","-",None),
        ("0","0",None), (".",".",None), ("(","(",None), (")",")",None), ("EXE","EXE",None),
        ("Ans","Ans",None), ("e","e",None), ("!","!",None), (",",",",None), ("=","=",None),
        ("STO","STO",None), ("MR","MR",None), ("MC","MC",None), ("x","x",None), ("y","y",None),
    ]);
    keys
}
fn pad_button(bounds: Bounds, index: usize, columns: usize, rows: usize) -> Bounds {
    let size = dvec2(bounds.size.x / columns as f64, bounds.size.y / rows as f64);
    Bounds { pos: bounds.pos + dvec2((index % columns) as f64, (index / columns) as f64) * size + 3.0, size: (size - 6.0).max(DVec2::ZERO) }
}
fn draw_pad_button(ctx: &Context, bounds: Bounds, label: &str, active: bool, draw: &mut impl FnMut(quad_renderer::Quad)) {
    use crate::{label::Label, katex_font::Font, quad_renderer::Quad};
    if bounds.is_empty() { return; }
    let bg = if active { [208,225,247] } else if bounds.contains(ctx.cursor) { [220,226,234] } else { [239,242,246] };
    draw(Quad::rectangle(bounds.pos, bounds.pos + bounds.size, bg));
    let label = Label::new(label, 15.0, Font::MainRegular);
    label.render_from_top_left(bounds.pos + (bounds.size - label.size()) / 2.0, [30,39,49], draw);
}

struct MainThing {
    graph_visible: bool,
    keypad_visible: bool,
    algebra_keypad: bool,
    second_keypad: bool,
    keypad_pressed: Option<usize>,
    raw_resizer_size: f64,
    clamped_resizer_size: f64,
    dragging: Option<f64>,
    quad_renderer: quad_renderer::QuadRenderer,
    expression_list: expression_list::ExpressionList,
    graph_paper: graph::GraphPaper,
}

impl MainThing {
    fn new(graphics: &AppGraphics) -> MainThing {
        MainThing {
            graph_visible: false,
            keypad_visible: true,
            algebra_keypad: false,
            second_keypad: false,
            keypad_pressed: None,
            raw_resizer_size: f64::NAN,
            clamped_resizer_size: 0.0,
            dragging: None,
            quad_renderer: quad_renderer::QuadRenderer::new(graphics),
            expression_list: expression_list::ExpressionList::new(),
            graph_paper: graph::GraphPaper::new(graphics),
        }
    }

    fn panels(&self, bounds: Bounds) -> (Bounds, Bounds, Bounds) {
        let header_height = bounds.size.y.min(38.0).max(0.0);
        let pad_height = if self.keypad_visible && !self.graph_visible && bounds.size.y >= 260.0 {
            (bounds.size.y * 0.55).min(400.0)
        } else { 0.0 };
        let header = Bounds { pos: bounds.pos, size: dvec2(bounds.size.x, header_height) };
        let workspace = Bounds { pos: bounds.pos + dvec2(0.0, header_height), size: dvec2(bounds.size.x, (bounds.size.y - header_height - pad_height).max(0.0)) };
        let pad = Bounds { pos: dvec2(bounds.left(), bounds.bottom() - pad_height), size: dvec2(bounds.size.x, pad_height) };
        (header, workspace, pad)
    }

    fn update(&mut self, ctx: &Context, event: &Event, bounds: Bounds) -> Response {
        let mut response = Response::default();
        let (header, workspace, pad) = self.panels(bounds);
        let hit = if header.contains(ctx.cursor) {
            (0..6).find(|&i| pad_button(header,i,6,1).contains(ctx.cursor))
        } else if pad.contains(ctx.cursor) {
            (0..40).find(|&i| pad_button(pad,i,5,8).contains(ctx.cursor)).map(|i| i + 6)
        } else { None };
        if let Event::MouseInput(ElementState::Pressed, MouseButton::Left) = event
            && (header.contains(ctx.cursor) || pad.contains(ctx.cursor))
        {
            self.keypad_pressed = hit;
            response.consume_event();
            response.request_redraw();
            return response;
        }
        if let Event::MouseInput(ElementState::Released, MouseButton::Left) = event
            && let Some(pressed) = self.keypad_pressed.take()
        {
            if hit == Some(pressed) {
                match pressed {
                    0 => { self.graph_visible = !self.graph_visible; self.dragging = None; }
                    1 => self.keypad_visible = !self.keypad_visible,
                    2 => { self.algebra_keypad = !self.algebra_keypad; self.second_keypad = false; },
                    3 => self.expression_list.toggle_exact_results(),
                    4 => { self.second_keypad = !self.second_keypad; self.algebra_keypad = false; },
                    5 => {
                        self.expression_list.toggle_degree_mode();
                        self.graph_paper.set_degree_mode(self.expression_list.degree_mode());
                    },
                    i => {
                        let keys = keypad_keys(self.algebra_keypad, self.second_keypad);
                        let (_, action, enter) = &keys[i - 6];
                        self.expression_list.keypad_action(action, enter.clone());
                    }
                }
            }
            response.consume_event();
            response.request_redraw();
            return response;
        }
        if matches!(event, Event::CursorMoved { .. }) { response.request_redraw(); }
        if hit.is_some() && self.keypad_pressed.is_none() {
            response.cursor_mode = CursorMode::Icon(CursorIcon::Pointer);
        }
        let bounds = workspace;


        if let Event::KeyboardInput(key) = event
            && key.state == ElementState::Pressed
            && !key.repeat
            && key.logical_key == winit::keyboard::Key::Named(winit::keyboard::NamedKey::F2)
        {
            self.graph_visible = !self.graph_visible;
            self.dragging = None;
            response.consume_event();
            response.request_redraw();
            return response;
        }

        if !self.graph_visible {
            response = response.or_else(|| self.expression_list.update_popup(ctx, event, bounds));
            return response.or_else(|| {
                let (r, geometry, graph_state) = self.expression_list.update(ctx, event, bounds);
                if let Some((geometry, vm_vars)) = geometry {
                    self.graph_paper.set_geometry(geometry, vm_vars);
                }
                if let Some(graph_state) = graph_state {
                    self.graph_paper.set_graph_state(graph_state);
                }
                r
            });
        }

        if let Event::CursorMoved { .. } = event
            && let Some(offset) = self.dragging
        {
            self.raw_resizer_size =
                (ctx.cursor.x + offset - bounds.left()).clamp(0.0, bounds.size.x);
            response.consume_event();
        }

        let resized = {
            let previous_clamped = self.clamped_resizer_size;
            let expression_list_width = if self.raw_resizer_size.is_finite() {
                self.raw_resizer_size.min(bounds.size.x)
            } else {
                bounds.size.x * 0.3
            };
            self.clamped_resizer_size = if expression_list_width == 0.0
                || expression_list_width >= MIN_EXPRESSION_LIST_WIDTH
            {
                expression_list_width
            } else if expression_list_width < RESIZER_WIDTH
                || MIN_EXPRESSION_LIST_WIDTH > bounds.size.x
            {
                0.0
            } else {
                MIN_EXPRESSION_LIST_WIDTH
            };
            previous_clamped != self.clamped_resizer_size
        };

        if resized {
            response.request_redraw();
        }

        let x = bounds.left() + self.clamped_resizer_size;
        let offset = x - ctx.cursor.x;
        let hovering = offset.abs() <= RESIZER_WIDTH / 2.0;

        let x = ctx.round(x);
        let left = Bounds {
            pos: bounds.pos,
            size: dvec2(x - bounds.left(), bounds.size.y),
        };
        let right = Bounds {
            pos: dvec2(x, bounds.pos.y),
            size: dvec2(bounds.right() - x, bounds.size.y),
        };

        response = response.or_else(|| self.expression_list.update_popup(ctx, event, left));

        response = response.or_else(|| {
            let mut response = Response::default();
            if let Event::MouseInput(state, MouseButton::Left) = event {
                match state {
                    ElementState::Pressed if hovering => {
                        self.dragging = Some(offset);
                        response.consume_event();
                    }
                    ElementState::Released if self.dragging.is_some() => {
                        self.dragging = None;
                        response.consume_event();
                        self.raw_resizer_size = self.clamped_resizer_size;
                    }
                    _ => {}
                }
            }
            response
        });

        if hovering && !ctx.left_mouse_button_already_pressed || self.dragging.is_some() {
            response.cursor_mode = CursorMode::Icon(CursorIcon::ColResize);

            // Really should be using TouchPhase here to not interrupt people
            // who started using these before we got hovered
            if matches!(event, Event::MouseWheel(_) | Event::PinchGesture(_)) {
                response.consume_event();
            }
        }

        response.or_else(|| {
            let (r_graph, dragged_point) = self.graph_paper.update(ctx, event, right);

            if let Some((i, p)) = dragged_point {
                self.expression_list.point_dragged(i, p);
            }

            let (r_expression_list, geometry, graph_state) =
                self.expression_list.update(ctx, event, left);

            if let Some((geometry, vm_vars)) = geometry {
                self.graph_paper.set_geometry(geometry, vm_vars);
            }

            if let Some(graph_state) = graph_state {
                self.graph_paper.set_graph_state(graph_state);
            }

            r_graph.or(r_expression_list)
        })
    }

    fn render(
        &mut self,
        ctx: &Context,
        graphics: &AppGraphics,
        view: &wgpu::TextureView,
        bounds: Bounds,
    ) -> Option<wgpu::CommandBuffer> {
        if bounds.is_empty() {
            return None;
        }

        let mut encoder = graphics.device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("main_thing_clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });

        let (header, bounds, pad) = self.panels(bounds);
        let x = if self.graph_visible {
            ctx.round(bounds.left() + self.clamped_resizer_size)
        } else {
            bounds.right()
        };
        let left = Bounds {
            pos: bounds.pos,
            size: dvec2(x - bounds.left(), bounds.size.y),
        };
        let right = Bounds {
            pos: dvec2(x, bounds.pos.y),
            size: dvec2(bounds.right() - x, bounds.size.y),
        };
        // Render graph paper first because it does a fullscreen MSAA resolve
        // which would otherwise overwrite the expression list
        if self.graph_visible {
            self.graph_paper.render(ctx, graphics, view, &mut encoder, right);
        }

        let mut indices = vec![];
        let mut vertices = vec![];
        let draw_quad = &mut |quad: quad_renderer::Quad| {
            quad.into_triangles(ctx, &mut vertices, &mut indices);
        };

        if self.graph_visible {
            self.graph_paper.render_buttons(ctx, right, draw_quad);
        }
        self.expression_list.render(ctx, left, draw_quad);
        for (i, label) in [
            if self.graph_visible { "Calculator" } else { "Graph" },
            if self.keypad_visible { "Hide keys" } else { "Show keys" },
            if self.algebra_keypad { "Algebra" } else { "Scientific" },
            if self.expression_list.exact_results() { "Exact" } else { "Decimal" },
            if self.second_keypad { "2nd ON" } else { "2nd" },
            if self.expression_list.degree_mode() { "DEG" } else { "RAD" },
        ].into_iter().enumerate() {
            draw_pad_button(ctx, pad_button(header,i,6,1), label, self.keypad_pressed == Some(i), draw_quad);
        }
        if !pad.is_empty() {
            for (i,(label,_,_)) in keypad_keys(self.algebra_keypad, self.second_keypad).into_iter().enumerate() {
                draw_pad_button(ctx, pad_button(pad,i,5,8), label, self.keypad_pressed == Some(i+6) || (label == "MR" && self.expression_list.has_memory()), draw_quad);
            }
        }
        self.expression_list.render_popup(ctx, left, draw_quad);
        self.quad_renderer
            .render(ctx, graphics, view, &mut encoder, &vertices, &indices);
        Some(encoder.finish())
    }
}

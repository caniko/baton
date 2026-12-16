#![cfg_attr(target_family = "wasm", no_main)]

mod api;
mod app;
mod controls;
mod model;
mod platform;
mod screens;
mod viewer;

use gpui::*;

#[cfg(target_os = "linux")]
fn main() {
    let app = gpui_platform::linux(WindowingModes::HEADLESS | WindowingModes::WAYLAND)
        .with_windowing(WindowingRequest::Headless);
    app.run(|cx| {
        let connect =
            cx.request_windowing(WindowingRequest::Windowed(GraphicalEnvironment::detect()));
        cx.spawn(async move |cx| {
            let start = connect.await.and_then(|_| {
                cx.update(|cx| {
                    anyhow::ensure!(cx.compositor_name() == "Wayland", "no Wayland compositor");
                    open(cx)
                })
            });
            if let Err(e) = start {
                eprintln!("Baton requires a working Wayland session: {e:#}");
                std::process::exit(1);
            }
        })
        .detach();
    });
}

#[cfg(target_family = "wasm")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() {
    gpui_platform::web_init();
    gpui_platform::single_threaded_web().run(|cx| {
        if let Err(e) = open(cx) {
            platform::startup_error(&e.to_string());
        }
    });
}

fn open(cx: &mut App) -> anyhow::Result<()> {
    cx.text_system().add_fonts(vec![
        std::borrow::Cow::Borrowed(include_bytes!("../assets/IBMPlexSans-Regular.ttf")),
        std::borrow::Cow::Borrowed(include_bytes!("../assets/IBMPlexSans-SemiBold.ttf")),
        std::borrow::Cow::Borrowed(include_bytes!("../assets/IBMPlexMono-Regular.ttf")),
        std::borrow::Cow::Borrowed(include_bytes!("../assets/SpaceGrotesk-Bold.ttf")),
    ])?;
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(Bounds::centered(
            None,
            size(px(1440.), px(900.)),
            cx,
        ))),
        titlebar: Some(TitlebarOptions {
            title: Some("Baton · Screening Room".into()),
            ..Default::default()
        }),
        app_id: Some("baton".into()),
        ..Default::default()
    };
    let task = cx.open_window(options, |window, cx| {
        cx.new(|cx| app::Room::new(window, cx))
    });
    cx.spawn(async move |_| {
        if let Err(e) = task.await {
            platform::startup_error(&format!("Cannot open the screening room: {e:#}"));
        }
    })
    .detach();
    cx.on_window_closed(|cx, _| {
        if cx.windows().is_empty() {
            cx.quit();
        }
    })
    .detach();
    cx.activate(true);
    Ok(())
}

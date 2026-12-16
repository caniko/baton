use crate::{
    api::{Body, Client, Request, Response},
    app::Room,
};
use anyhow::{Context as _, Result, ensure};
use gpui::{AppContext, Context, PathPromptOptions};
use gstreamer::{self as gst, prelude::*};
use gstreamer_app::AppSink;
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::LazyLock,
    time::Duration,
};

pub type Upload = PathBuf;
pub fn details(path: &Upload) -> Result<(String, u64)> {
    Ok((
        path.file_name()
            .and_then(|s| s.to_str())
            .context("Choose UTF-8 filenames")?
            .into(),
        path.metadata()?.len(),
    ))
}
pub fn startup_error(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}
fn url(path: &str) -> Result<String> {
    let port = std::env::var("BATON_PORT")
        .unwrap_or_else(|_| "8765".into())
        .parse::<u16>()?;
    Ok(format!("http://127.0.0.1:{port}/api/v1/{path}"))
}
static AGENT: LazyLock<ureq::Agent> = LazyLock::new(|| {
    ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(180)))
        .http_status_as_error(false)
        .build()
        .into()
});
pub async fn send(client: &Client, r: Request) -> Result<Response> {
    let headers = r.headers(&client.key);
    client
        .executor
        .spawn(async move {
            let address = url(&r.path)?;
            let a = &*AGENT;
            let mut res = match r.body {
                Body::Get => headers
                    .into_iter()
                    .fold(a.get(address), |r, (k, v)| r.header(k, v))
                    .call()?,
                Body::Json(data) => headers
                    .into_iter()
                    .fold(a.post(address), |r, (k, v)| r.header(k, v))
                    .send(serde_json::to_vec(&data)?)?,
                Body::File(file) => headers
                    .into_iter()
                    .fold(a.put(address), |r, (k, v)| r.header(k, v))
                    .send(File::open(file)?)?,
            };
            let status = res.status().as_u16();
            let metadata = res
                .headers()
                .get("X-Frame")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            let data = res
                .body_mut()
                .with_config()
                .limit(96 * 1024 * 1024)
                .read_to_vec()?;
            Ok(Response {
                status,
                metadata,
                data,
            })
        })
        .await
}
pub fn choose(cx: &mut Context<Room>) {
    let selected = cx.prompt_for_paths(PathPromptOptions {
        files: true,
        directories: false,
        multiple: true,
        prompt: Some("Select media".into()),
    });
    cx.spawn(async move |this, cx| {
        let result = selected.await.map_err(anyhow::Error::from).and_then(|r| r);
        let _ = this.update(cx, |room, cx| {
            match result {
                Ok(Some(files)) => room.set_files(files),
                Ok(None) => return,
                Err(e) => room.error = e.to_string(),
            }
            cx.notify()
        });
    })
    .detach();
}
pub fn download(client: Client, path: String, cx: &mut Context<Room>) {
    let selected = cx.prompt_for_new_path(Path::new("."), Some("baton.zip"));
    cx.spawn(async move |this, cx| {
        let result = cx
            .background_spawn(async move {
                if let Some(file) = selected.await?? {
                    let mut response = AGENT
                        .get(url(&path)?)
                        .header("Authorization", format!("Bearer {}", client.key))
                        .call()?;
                    ensure!(
                        response.status().is_success(),
                        "Download failed: {}",
                        response.status()
                    );
                    let mut out = File::create_new(&file).context("Choose a new ZIP filename")?;
                    if let Err(e) = std::io::copy(&mut response.body_mut().as_reader(), &mut out) {
                        std::fs::remove_file(file)?;
                        return Err(e.into());
                    }
                }
                Ok::<_, anyhow::Error>(())
            })
            .await;
        if let Err(e) = result {
            let _ = this.update(cx, |room, cx| {
                room.error = e.to_string();
                cx.notify()
            });
        }
    })
    .detach();
}

pub struct Movie {
    player: gst::Element,
    sink: AppSink,
    start: f64,
    end: f64,
    ready: bool,
}
impl Movie {
    pub fn play(client: &Client, path: &str, start: f64, end: f64) -> Result<Self> {
        gst::init()?;
        let sink = AppSink::builder()
            .caps(
                &gst::Caps::builder("video/x-raw")
                    .field("format", "BGRA")
                    .build(),
            )
            .sync(true)
            .max_buffers(1)
            .drop(true)
            .build();
        let player = gst::ElementFactory::make("playbin")
            .property("uri", url(path)?)
            .property("video-sink", &sink)
            .property("mute", true)
            .build()?;
        let key = client.key.clone();
        player.connect("source-setup", false, move |v| {
            let src = v[1].get::<gst::Element>().ok()?;
            if src.find_property("automatic-redirect").is_some()
                && src.find_property("extra-headers").is_some()
            {
                src.set_property("automatic-redirect", false);
                src.set_property("proxy", "");
                src.set_property(
                    "extra-headers",
                    gst::Structure::builder("headers")
                        .field("Authorization", format!("Bearer {key}"))
                        .build(),
                );
            }
            None
        });
        player.set_state(gst::State::Paused)?;
        Ok(Self {
            player,
            sink,
            start,
            end,
            ready: false,
        })
    }
    pub fn tick(&mut self, frame: &mut Option<image::RgbaImage>) -> Result<Option<f64>> {
        let bus = self.player.bus().context("No playback bus")?;
        while let Some(msg) = bus.pop() {
            match msg.view() {
                gst::MessageView::Error(err) => anyhow::bail!("Playback: {}", err.error()),
                gst::MessageView::Eos(_) => return Ok(None),
                gst::MessageView::AsyncDone(_) if !self.ready => {
                    self.ready = true;
                    let t = |s: f64| gst::ClockTime::from_nseconds((s * 1e9) as u64);
                    self.player.seek(
                        1.,
                        gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE,
                        gst::SeekType::Set,
                        t(self.start),
                        gst::SeekType::Set,
                        t(self.end),
                    )?;
                    self.player.set_property("mute", false);
                    self.player.set_state(gst::State::Playing)?;
                }
                _ => (),
            }
        }
        if self.ready
            && let Some(s) = self.sink.try_pull_sample(gst::ClockTime::ZERO)
        {
            let caps = s
                .caps()
                .and_then(|c| c.structure(0))
                .context("Missing video dimensions")?;
            let buf = s.buffer().context("Missing image")?;
            let pixels = buf.map_readable()?;
            *frame = Some(
                image::RgbaImage::from_raw(
                    caps.get::<i32>("width")? as u32,
                    caps.get::<i32>("height")? as u32,
                    pixels.to_vec(),
                )
                .context("Invalid video frame")?,
            );
        }
        Ok(Some(
            self.player
                .query_position::<gst::ClockTime>()
                .map(|t| t.nseconds() as f64 / 1e9)
                .unwrap_or(self.start)
                .max(self.start),
        ))
    }
}
impl Drop for Movie {
    fn drop(&mut self) {
        let _ = self.player.set_state(gst::State::Null);
    }
}

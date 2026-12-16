use crate::{
    api::{Body, Client, Request, Response},
    app::Room,
};
use anyhow::{Result, anyhow};
use gpui::Context;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    CanvasRenderingContext2d, Document, HtmlAnchorElement, HtmlCanvasElement, HtmlVideoElement,
};
mod semantics;
pub use semantics::*;

pub type Upload = web_sys::File;
pub fn details(file: &Upload) -> Result<(String, u64)> {
    Ok((file.name(), file.size() as u64))
}
fn window() -> web_sys::Window {
    web_sys::window().expect("browser window")
}
fn document() -> Document {
    window().document().expect("application document")
}
fn js(err: JsValue) -> anyhow::Error {
    anyhow!("Browser: {err:?}")
}
pub fn startup_error(msg: &str) {
    if let Some(b) = document().body() {
        b.set_inner_text(msg)
    }
}
pub fn hash() -> String {
    window()
        .location()
        .hash()
        .unwrap_or_default()
        .trim_start_matches('#')
        .to_owned()
}
pub fn navigate(id: &str) {
    if hash() != id {
        let _ = window().location().set_hash(id);
    }
}
pub async fn send(client: &Client, r: Request) -> Result<Response> {
    let options = web_sys::RequestInit::new();
    options.set_redirect(web_sys::RequestRedirect::Error);
    match &r.body {
        Body::Get => (),
        Body::Json(data) => {
            options.set_method("POST");
            options.set_body(&JsValue::from_str(&data.to_string()));
        }
        Body::File(file) => {
            options.set_method("PUT");
            options.set_body(file);
        }
    }
    let request = web_sys::Request::new_with_str_and_init(&format!("/api/v1/{}", r.path), &options)
        .map_err(js)?;
    for (name, value) in r.headers(&client.key) {
        request.headers().set(name, &value).map_err(js)?;
    }
    let response: web_sys::Response = JsFuture::from(window().fetch_with_request(&request))
        .await
        .map_err(js)?
        .unchecked_into();
    let metadata = response.headers().get("X-Frame").map_err(js)?;
    let buf = JsFuture::from(response.array_buffer().map_err(js)?)
        .await
        .map_err(js)?;
    Ok(Response {
        status: response.status(),
        metadata,
        data: js_sys::Uint8Array::new(&buf).to_vec(),
    })
}
pub fn choose(_: &mut Context<Room>) {
    if let Some(input) = document().get_element_by_id("files") {
        input.unchecked_into::<web_sys::HtmlInputElement>().click()
    }
}
pub fn download(_: Client, path: String, _: &mut Context<Room>) {
    if let Ok(a) = document().create_element("a") {
        let a: HtmlAnchorElement = a.unchecked_into();
        a.set_href(&format!("/api/v1/{path}"));
        a.set_download("baton.zip");
        a.click();
    }
}

pub struct Movie {
    video: HtmlVideoElement,
    canvas: HtmlCanvasElement,
    ctx: CanvasRenderingContext2d,
    end: f64,
    last: f64,
    failed: std::rc::Rc<std::cell::Cell<bool>>,
}
impl Movie {
    pub fn play(_: &Client, path: &str, start: f64, end: f64) -> Result<Self> {
        let video: HtmlVideoElement = document()
            .create_element("video")
            .map_err(js)?
            .unchecked_into();
        video.set_attribute("playsinline", "").map_err(js)?;
        video.set_attribute("hidden", "").map_err(js)?;
        video.set_src(&format!("/api/v1/{path}"));
        video.set_current_time(start);
        let canvas: HtmlCanvasElement = document()
            .create_element("canvas")
            .map_err(js)?
            .unchecked_into();
        let ctx = canvas
            .get_context("2d")
            .map_err(js)?
            .ok_or_else(|| anyhow!("Video canvas unavailable"))?
            .unchecked_into();
        let play = video.play().map_err(js)?;
        let failed = std::rc::Rc::new(std::cell::Cell::new(false));
        let status = failed.clone();
        wasm_bindgen_futures::spawn_local(async move {
            status.set(JsFuture::from(play).await.is_err())
        });
        document()
            .body()
            .unwrap()
            .append_child(&video)
            .map_err(js)?;
        Ok(Self {
            video,
            canvas,
            ctx,
            end,
            last: -1.,
            failed,
        })
    }
    pub fn tick(&mut self, frame: &mut Option<image::RgbaImage>) -> Result<Option<f64>> {
        let v = &self.video;
        if self.failed.get() || v.error().is_some() {
            anyhow::bail!("Cannot play WebM. Check browser media permissions and VP9 support.")
        }
        let t = v.current_time();
        if v.ended() || t >= self.end {
            return Ok(None);
        }
        if v.ready_state() >= 2 && (t - self.last).abs() >= 1. / 60. {
            self.last = t;
            let w = v.video_width().min(1280);
            let h = v.video_height() * w / v.video_width();
            if self.canvas.width() != w || self.canvas.height() != h {
                self.canvas.set_width(w);
                self.canvas.set_height(h);
            }
            self.ctx
                .draw_image_with_html_video_element_and_dw_and_dh(v, 0., 0., w.into(), h.into())
                .map_err(js)?;
            let mut data = self
                .ctx
                .get_image_data(0., 0., w.into(), h.into())
                .map_err(js)?
                .data()
                .0;
            for px in data.as_chunks_mut::<4>().0 {
                px.swap(0, 2)
            }
            *frame = image::RgbaImage::from_raw(w, h, data);
        }
        Ok(Some(t))
    }
}
impl Drop for Movie {
    fn drop(&mut self) {
        let _ = self.video.pause();
        self.video.remove();
        self.video.remove_attribute("src").ok();
        self.video.load();
    }
}

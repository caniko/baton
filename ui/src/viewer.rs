use crate::{
    api::{Client, Request, artifact, scoped},
    app::{Room, Tab},
    model::{Anchor, Project, Shot, Take, Vertex},
    platform::Movie,
};
use anyhow::{Result, ensure};
use gpui::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    collections::{HashMap, HashSet, VecDeque},
    rc::Rc,
    sync::Arc,
    time::Duration,
};

#[derive(Default, Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum Mode {
    Original,
    #[default]
    Parent,
    Take,
    Wipe,
}
type Picture = Arc<RenderImage>;
#[derive(Default)]
pub struct Viewer {
    pub frame: u32,
    pub mode: Mode,
    pub zoom: f32,
    pub pan: (f32, f32),
    pub rectangle: bool,
    pub wipe: f32,
    pub drawing: Vec<Vertex>,
    drag: Option<Point<Pixels>>,
    geometry: Rc<Cell<Bounds<Pixels>>>,
    pending: Option<Task<()>>,
    key: Vec<String>,
    images: Vec<Picture>,
    retired: Vec<Picture>,
    movie: Option<Movie>,
    tracked: bool,
    timer: Option<Task<()>>,
    thumbs: HashMap<String, Picture>,
    queue: VecDeque<String>,
    queued: HashSet<String>,
    fetching: bool,
}
#[derive(Deserialize)]
struct Metadata {
    frame_index: u32,
    source_or_parent_sha256: String,
    media_sha256: String,
    dimensions: [u32; 2],
    content_rectangle: [u32; 4],
    rate: String,
}
struct Exact {
    path: String,
    index: u32,
    canonical: String,
    size: [u32; 2],
    rect: [u32; 4],
    rate: String,
}
impl Exact {
    fn new(p: &Project, s: &Shot, v: Option<&Take>, i: u32) -> Self {
        let src = &p.sources[&s.source];
        let (path, index, canonical) = if let Some(v) = v {
            (format!("versions/{}/frames/{i}", v.id), i, &v.canonical)
        } else {
            (
                format!("sources/{}/frames/{}", s.source, s.start + i),
                s.start + i,
                &src.canonical,
            )
        };
        Self {
            path: scoped(&p.id, &path),
            index,
            canonical: canonical.clone(),
            size: p.size,
            rect: src.rect,
            rate: p.rate.clone(),
        }
    }
}
fn image(data: image::RgbaImage) -> Picture {
    Arc::new(RenderImage::new(vec![image::Frame::new(data)]))
}
async fn picture(
    client: &Client,
    path: &str,
    exact: Option<Exact>,
    small: bool,
) -> Result<Picture> {
    let r = client.request(Request::get(path)).await?;
    client
        .executor
        .spawn(async move {
            if let Some(expected) = &exact {
                let m: Metadata = serde_json::from_str(
                    r.metadata
                        .as_deref()
                        .ok_or_else(|| anyhow::anyhow!("Missing frame identity"))?,
                )?;
                ensure!(
                    m.frame_index == expected.index
                        && m.source_or_parent_sha256 == expected.canonical
                        && m.dimensions == expected.size
                        && m.content_rectangle == expected.rect
                        && m.rate == expected.rate
                        && m.media_sha256 == format!("{:x}", Sha256::digest(&r.data)),
                    "Frame does not match the selected source"
                );
            }
            let mut img = image::load_from_memory(&r.data)?;
            if let Some(e) = exact {
                ensure!(
                    [img.width(), img.height()] == e.size,
                    "Unexpected image size"
                )
            }
            if small {
                img = img.thumbnail(360, 200)
            }
            let mut data = img.into_rgba8();
            for p in data.pixels_mut() {
                p.0.swap(0, 2)
            }
            Ok(image(data))
        })
        .await
}
fn fit(area: Bounds<Pixels>, [w, h]: [u32; 2], zoom: f32, pan: (f32, f32)) -> Bounds<Pixels> {
    let scale =
        (f32::from(area.size.width) / w as f32).min(f32::from(area.size.height) / h as f32) * zoom;
    let sz = size(px(w as f32 * scale), px(h as f32 * scale));
    Bounds::new(
        area.center() - point(sz.width / 2., sz.height / 2.) + point(px(pan.0), px(pan.1)),
        sz,
    )
}
fn normalized(
    b: Bounds<Pixels>,
    pos: Point<Pixels>,
    [w, h]: [u32; 2],
    rect: [u32; 4],
) -> Option<Vertex> {
    let x = f64::from((pos.x - b.left()) / b.size.width);
    let y = f64::from((pos.y - b.top()) / b.size.height);
    let [l, t, cw, ch] = rect;
    ((l as f64..=(l + cw) as f64).contains(&(x * w as f64))
        && (t as f64..=(t + ch) as f64).contains(&(y * h as f64)))
    .then_some(Vertex { x, y })
}
impl Viewer {
    pub fn reset(&mut self) {
        self.retired.append(&mut self.images);
        self.retired.extend(self.thumbs.drain().map(|(_, i)| i));
        *self = Self {
            retired: std::mem::take(&mut self.retired),
            zoom: 1.,
            wipe: 50.,
            ..Self::default()
        };
    }
    pub fn ready(&self) -> bool {
        !self.images.is_empty() && self.pending.is_none()
    }
    pub fn playing(&self) -> bool {
        self.movie.is_some() || self.tracked
    }
    pub fn stop(&mut self) {
        self.movie = None;
        self.tracked = false;
        self.timer = None;
        self.drawing.clear();
        self.drag = None;
    }
    pub fn retry(&mut self) {
        self.key.clear()
    }
    pub fn thumb(&self, path: &str) -> Option<Picture> {
        self.thumbs.get(path).cloned()
    }
    fn queue(&mut self, path: String) {
        if self.queued.insert(path.clone()) {
            self.queue.push_back(path)
        }
    }
}
impl Room {
    pub fn seek(&mut self, n: u32) {
        self.viewer.stop();
        self.viewer.frame = self.shot().map_or(0, |s| n.min(s.len() - 1));
    }
    fn current_media(&self) -> (Option<&Take>, Option<&Take>) {
        let take = self.take();
        let parent = take
            .map(|v| &v.parent)
            .unwrap_or(&self.work.note.parent)
            .as_ref()
            .and_then(|id| self.project.versions.get(id));
        (
            match self.viewer.mode {
                Mode::Original => None,
                Mode::Parent => parent,
                _ => take,
            },
            parent,
        )
    }
    pub fn play(&mut self, cx: &mut Context<Self>) {
        if self.viewer.playing() {
            self.viewer.stop();
            return;
        }
        let Some(s) = self.shot() else { return };
        let n = &self.work.note;
        if self.viewer.mode == Mode::Parent && self.mask().is_some_and(|m| m.tracking.is_some()) {
            if self.viewer.frame < n.start || self.viewer.frame + 1 >= n.end {
                self.viewer.frame = n.start
            }
            self.viewer.tracked = true;
            self.advance_tracking(cx);
            return;
        }
        let take = self.current_media().0;
        let (offset, key) = take
            .map_or((s.start, &self.project.sources[&s.source].artifact), |t| {
                (0, &t.artifact)
            });
        let f = if self.viewer.frame + 1 == s.len() {
            0
        } else {
            self.viewer.frame
        };
        let rate = self.project.fps();
        match Movie::play(
            &self.client,
            &artifact(&self.project.id, key),
            f64::from(offset + f) / rate,
            f64::from(offset + s.len()) / rate,
        ) {
            Ok(movie) => {
                self.viewer.movie = Some(movie);
                self.viewer.pending = None;
                self.viewer.key.clear();
                self.viewer.frame = f;
                self.viewer.retired.append(&mut self.viewer.images);
            }
            Err(e) => self.error = e.to_string(),
        }
    }
    fn advance_tracking(&mut self, cx: &mut Context<Self>) {
        if !self.viewer.tracked || !self.viewer.ready() || self.viewer.timer.is_some() {
            return;
        }
        self.viewer.timer = Some(cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(125))
                .await;
            let _ = this.update(cx, |room, cx| {
                room.viewer.timer = None;
                if room.viewer.frame + 1 >= room.work.note.end {
                    room.viewer.stop()
                } else {
                    room.viewer.frame += 1;
                    room.sync_view(cx)
                }
                cx.notify();
            });
        }));
    }
    pub fn tick(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        for old in self.viewer.retired.drain(..) {
            let _ = window.drop_image(old);
        }
        if self.viewer.movie.is_none() {
            return;
        }
        let Some(s) = self.shot() else {
            self.viewer.stop();
            return;
        };
        let len = s.len();
        let offset = if self.current_media().0.is_some() {
            0
        } else {
            s.start
        };
        let mut frame = None;
        let Some(movie) = self.viewer.movie.as_mut() else {
            return;
        };
        match movie.tick(&mut frame) {
            Ok(Some(t)) => {
                self.viewer.frame = ((t * self.project.fps()) as u32)
                    .saturating_sub(offset)
                    .min(len - 1);
                if let Some(data) = frame {
                    self.viewer.retired.append(&mut self.viewer.images);
                    self.viewer.images.push(image(data));
                }
                window.request_animation_frame();
            }
            end => {
                if let Err(e) = end {
                    self.error = e.to_string()
                } else {
                    self.viewer.frame = len - 1
                }
                self.viewer.stop();
                self.sync_view(cx);
            }
        }
    }
    pub fn sync_view(&mut self, cx: &mut Context<Self>) {
        if self.project.id.is_empty() {
            return;
        }
        for shot in &self.project.shots {
            self.viewer
                .queue(Self::thumbnail_path(&self.project, shot, shot.start));
        }
        for a in self.project.assets.values() {
            if let Some(k) = &a.image {
                self.viewer.queue(artifact(&self.project.id, k));
            }
        }
        if self.sheet == Some(crate::app::Sheet::Trim)
            && let Some(s) = self
                .project
                .shots
                .iter()
                .find(|s| s.id == self.work.current)
        {
            for i in &self.project.sources[&s.source].cuts {
                if *i > s.start && *i < s.end {
                    for f in [i - 1, *i] {
                        self.viewer.queue(Self::thumbnail_path(&self.project, s, f));
                    }
                }
            }
        }
        self.next_thumbnail(cx);
        let Some(s) = self.shot() else {
            self.viewer.stop();
            return;
        };
        if self.viewer.movie.is_some() {
            return;
        }
        let (take, parent) = self.current_media();
        let primary = Exact::new(&self.project, s, take, self.viewer.frame);
        let mut keys = vec![primary.path.clone()];
        let mut specs = vec![Some(primary)];
        if self.viewer.mode == Mode::Wipe && take.is_some() {
            let prev = Exact::new(&self.project, s, parent, self.viewer.frame);
            keys.push(prev.path.clone());
            specs.push(Some(prev));
        } else if self.viewer.mode == Mode::Parent
            && let Some(m) = self.mask()
            && let Some(key) = m
                .overlays
                .get(&self.viewer.frame)
                .or_else(|| m.anchors.get(&self.viewer.frame).map(|a| &a.overlay))
        {
            keys.push(artifact(&self.project.id, key));
            specs.push(None);
        }
        if keys == self.viewer.key {
            return;
        }
        self.viewer.key = keys.clone();
        self.viewer.timer = None;
        self.viewer.retired.append(&mut self.viewer.images);
        self.viewer.drawing.clear();
        let client = self.client.clone();
        self.viewer.pending = Some(cx.spawn(async move |this, cx| {
            let result = async {
                let mut images = Vec::with_capacity(keys.len());
                for (path, spec) in keys.iter().zip(specs) {
                    images.push(picture(&client, path, spec, false).await?);
                }
                Ok::<_, anyhow::Error>(images)
            }
            .await;
            let _ = this.update(cx, |room, cx| {
                if room.viewer.key != keys {
                    return;
                }
                room.viewer.pending = None;
                match result {
                    Ok(images) => {
                        room.viewer.images = images;
                        room.advance_tracking(cx);
                    }
                    Err(e) => {
                        room.viewer.stop();
                        room.error = format!("Frame unavailable: {e}")
                    }
                }
                cx.notify()
            });
        }));
    }
    pub fn thumbnail_path(p: &Project, s: &Shot, n: u32) -> String {
        scoped(&p.id, &format!("sources/{}/frames/{n}", s.source))
    }
    pub fn queue_cover(&mut self, path: String, cx: &mut Context<Self>) {
        self.viewer.queue(path);
        self.next_thumbnail(cx);
    }
    fn next_thumbnail(&mut self, cx: &mut Context<Self>) {
        if self.viewer.fetching {
            return;
        }
        let Some(path) = self.viewer.queue.pop_front() else {
            return;
        };
        let client = self.client.clone();
        let project = self.project.id.clone();
        self.viewer.fetching = true;
        cx.spawn(async move |this, cx| {
            let thumb = picture(&client, &path, None, true).await;
            let _ = this.update(cx, |room, cx| {
                if room.project.id != project {
                    return;
                }
                if let Ok(img) = thumb {
                    room.viewer.thumbs.insert(path, img);
                }
                room.viewer.fetching = false;
                room.next_thumbnail(cx);
                cx.notify();
            });
        })
        .detach();
    }
    fn gesture(&mut self, pos: Point<Pixels>, start: bool, cx: &mut Context<Self>) {
        let Some(s) = self.shot() else { return };
        let n = &self.work.note;
        let v = &self.viewer;
        let enable = self.work.tab == Tab::Note
            && !s.locked
            && n.primitive == "localized_edit"
            && v.mode == Mode::Parent
            && v.ready()
            && !v.playing()
            && (n.start..n.end).contains(&v.frame);
        let rect = self.project.sources[&s.source].rect;
        if !enable {
            if self.viewer.zoom > 1. && (start || self.viewer.drag.is_some()) {
                if let Some(prev) = self.viewer.drag {
                    let d = pos - prev;
                    self.viewer.pan.0 += f32::from(d.x);
                    self.viewer.pan.1 += f32::from(d.y);
                }
                self.viewer.drag = Some(pos);
                cx.notify()
            }
            return;
        }
        let Some(pt) = normalized(v.geometry.get(), pos, self.project.size, rect) else {
            if start {
                self.error = "Start inside the picture, not the bars.".into();
                cx.notify()
            }
            return;
        };
        let points = &mut self.viewer.drawing;
        if start {
            points.clear();
            points.push(pt);
            self.error.clear()
        } else if let Some(&first) = points.first() {
            if self.viewer.rectangle {
                *points = vec![
                    first,
                    Vertex {
                        x: pt.x,
                        y: first.y,
                    },
                    pt,
                    Vertex {
                        x: first.x,
                        y: pt.y,
                    },
                ]
            } else if points.len() < 512 && points.last() != Some(&pt) {
                points.push(pt)
            }
        } else {
            return;
        }
        cx.notify()
    }
    fn finish_gesture(&mut self, cx: &mut Context<Self>) {
        self.viewer.drag = None;
        let points = std::mem::take(&mut self.viewer.drawing);
        if points.is_empty() {
            return;
        }
        if points.len() < 3 {
            self.error = "Draw a closed region inside the picture.".into();
            cx.notify();
            return;
        }
        let frame = self.viewer.frame;
        let n = &mut self.work.note;
        n.anchors.retain(|a| a.frame != frame);
        if n.anchors.len() >= 8 {
            self.error = "Use at most eight anchors.".into()
        } else {
            n.anchors.push(Anchor { frame, points });
            n.anchor = frame;
            self.work.dirty = true;
            self.sync_view(cx);
        }
        cx.notify();
    }
    pub fn monitor(&self, cx: &Context<Self>) -> Stateful<Div> {
        let v = &self.viewer;
        let (zoom, pan, dim, mode, wipe) = (v.zoom, v.pan, self.project.size, v.mode, v.wipe);
        let images = v.images.clone();
        let geo = v.geometry.clone();
        let points = if !v.drawing.is_empty() {
            v.drawing.clone()
        } else if mode == Mode::Parent && !v.playing() {
            self.work
                .note
                .anchors
                .iter()
                .find(|a| a.frame == v.frame)
                .map(|a| a.points.clone())
                .unwrap_or_default()
        } else {
            vec![]
        };
        let label = if v.ready() {
            format!("Frame {}", v.frame)
        } else {
            "Loading frame".into()
        };
        div()
            .relative()
            .flex_1()
            .min_h_0()
            .w_full()
            .overflow_hidden()
            .bg(rgb(0x101113))
            .id("monitor")
            .role(Role::Image)
            .aria_label(label.clone())
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|room, e: &MouseDownEvent, _, cx| room.gesture(e.position, true, cx)),
            )
            .on_mouse_move(cx.listener(|room, e: &MouseMoveEvent, _, cx| {
                if e.pressed_button == Some(MouseButton::Left) {
                    room.gesture(e.position, false, cx)
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|room, _, _, cx| room.finish_gesture(cx)),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|room, _, _, cx| room.finish_gesture(cx)),
            )
            .child(
                canvas(
                    move |area, _, _| {
                        let bounds = fit(area, dim, zoom, pan);
                        geo.set(bounds);
                        bounds
                    },
                    move |area, bounds, window, _| {
                        #[cfg(target_family = "wasm")]
                        crate::platform::describe_frame(area, bounds, &label, images.len(), mode);
                        let paint = |window: &mut Window, clip, img| {
                            let _ =
                                window.paint_image(clip, bounds, Corners::default(), img, 0, false);
                        };
                        let mut images = images.into_iter();
                        if let Some(img) = images.next() {
                            paint(window, area, img)
                        }
                        if let Some(img) = images.next() {
                            if mode == Mode::Wipe {
                                let x = bounds.left() + bounds.size.width * (wipe / 100.);
                                paint(
                                    window,
                                    Bounds::from_corners(area.origin, point(x, area.bottom())),
                                    img,
                                );
                                window.paint_quad(fill(
                                    Bounds::new(
                                        point(x, bounds.top()),
                                        size(px(2.), bounds.size.height),
                                    ),
                                    rgb(0xf2b561),
                                ));
                            } else {
                                paint(window, area, img)
                            }
                        }
                        if points.len() > 1 {
                            let map = |v: &Vertex| {
                                point(
                                    bounds.left() + bounds.size.width * v.x as f32,
                                    bounds.top() + bounds.size.height * v.y as f32,
                                )
                            };
                            let mut path = PathBuilder::stroke(px(2.));
                            path.move_to(map(&points[0]));
                            for vertex in &points[1..] {
                                path.line_to(map(vertex));
                            }
                            path.close();
                            if let Ok(path) = path.build() {
                                window.paint_path(path, rgb(0xf5f3ee))
                            }
                            for v in points.iter().step_by(1.max(points.len() / 12)) {
                                window.paint_quad(fill(
                                    Bounds::new(
                                        map(v) - point(px(2.), px(2.)),
                                        size(px(4.), px(4.)),
                                    ),
                                    rgb(0xf5f3ee),
                                ));
                            }
                        }
                    },
                )
                .size_full(),
            )
    }
}

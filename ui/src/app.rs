mod commands;
use crate::{
    api::{Client, Request, artifact},
    controls::Controls,
    model::*,
    platform::{self, Upload},
    viewer::{Mode, Viewer},
};
use gpui::{Context, Task, Window};
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
    time::Duration,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Default)]
pub enum Tab {
    #[default]
    Note,
    Look,
    Review,
}
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Sheet {
    Import,
    Reference,
    Trim,
    Jobs,
    Export,
    Plan(String),
}
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Action {
    Connect,
    Projects,
    Open(String),
    Create,
    Demo,
    Refresh,
    Dismiss,
    Sheet(Sheet),
    Close,
    Tab(Tab),
    ToggleTools,
    Field(&'static str),
    Set(&'static str, String),
    Pick,
    Import,
    Pin(String),
    Role(String),
    SaveLook,
    Shot(String),
    Select(String),
    Lock,
    Edit(&'static str),
    Cut(u32),
    Detect,
    Save,
    Reset,
    Anchor,
    Clear(bool),
    ToggleTake(String),
    Take(String),
    Review(bool, bool),
    Plan(&'static str),
    Authorize(String),
    Matte(bool),
    Cancel(String),
    Export,
    Download(String),
    Step(i32),
    Seek(u32),
    Play,
    Mode(Mode),
    Zoom,
    Tool(bool),
}
#[derive(Default)]
pub struct Import {
    pub files: Vec<Upload>,
    pub kind: String,
    pub color: String,
    pub rate: String,
    pub flatten: String,
    pub audio: String,
}
#[derive(Default)]
pub struct Workspace {
    pub current: String,
    pub checked: BTreeSet<String>,
    pub checked_takes: BTreeSet<String>,
    pub take: String,
    pub waiting: String,
    pub note: Note,
    pub dirty: bool,
    pub tab: Tab,
    pub hidden: bool,
    pub reason: String,
    pub look: Look,
    pub drafts: HashMap<String, Note>,
    pub cuts: BTreeSet<u32>,
    pub trim_start: u32,
    pub trim_end: u32,
}
pub struct Room {
    pub client: Client,
    pub caps: Caps,
    pub recent: Option<Vec<Recent>>,
    pub project: Project,
    pub work: Workspace,
    pub controls: Controls,
    pub viewer: Viewer,
    pub sheet: Option<Sheet>,
    pub import: Import,
    pub name: String,
    pub key: String,
    pub size: String,
    pub rate: String,
    pub busy: String,
    pub error: String,
    pub offline: bool,
    watch: Option<Task<()>>,
    generation: u64,
}
#[derive(Default)]
enum After {
    #[default]
    Refresh,
    Created,
    Saved(Vec<String>),
    Plan,
    Run(String, bool),
    Reviewed,
    Edited,
    Export,
}

impl Room {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let room = Self {
            client: Client {
                executor: cx.background_executor().clone(),
                key: Arc::from(""),
            },
            caps: Caps::default(),
            recent: None,
            project: Project::default(),
            work: Workspace::default(),
            controls: Controls::new(window, cx),
            viewer: Viewer::default(),
            sheet: None,
            import: Import::default(),
            name: String::new(),
            key: String::new(),
            size: "1920×1080".into(),
            rate: "24".into(),
            busy: String::new(),
            error: String::new(),
            offline: false,
            watch: None,
            generation: 0,
        };
        #[cfg(target_family = "wasm")]
        {
            let mut room = room;
            platform::listen(cx);
            room.connect(true, cx);
            room
        }
        #[cfg(target_os = "linux")]
        room
    }
    pub fn shot(&self) -> Option<&Shot> {
        self.project
            .shots
            .iter()
            .find(|s| s.id == self.work.current)
    }
    pub fn group(&self) -> Vec<&Shot> {
        self.project
            .shots
            .iter()
            .filter(|s| {
                if self.work.checked.is_empty() {
                    s.id == self.work.current
                } else {
                    self.work.checked.contains(&s.id)
                }
            })
            .collect()
    }
    pub fn mask(&self) -> Option<&Mask> {
        if self.work.dirty {
            return None;
        }
        self.project.mask(self.shot()?)
    }
    pub fn take(&self) -> Option<&Take> {
        self.project.versions.get(&self.work.take).filter(|v| {
            self.work.tab == Tab::Review
                && v.shot == self.work.current
                && self.shot().is_some_and(|s| s.revision == v.revision)
        })
    }
    fn connect(&mut self, restore: bool, cx: &mut Context<Self>) {
        let mut client = self.client.clone();
        if !restore && !self.key.is_empty() {
            client.key = Arc::from(self.key.trim());
            self.key.clear()
        }
        self.busy = "Connecting…".into();
        cx.spawn(async move |this, cx| {
            let result = async {
                if !restore {
                    client.get::<Value>("session").await?;
                }
                #[cfg(target_family = "wasm")]
                {
                    client.key = Arc::from("");
                }
                Ok::<_, anyhow::Error>((
                    client.get::<Caps>("capabilities").await?,
                    client.get::<Vec<Recent>>("projects").await?,
                ))
            }
            .await;
            let _ = this.update(cx, |room, cx| {
                room.busy.clear();
                match result {
                    Ok((caps, recent)) => {
                        room.client = client;
                        room.recent = Some(recent);
                        room.caps = caps;
                        #[cfg(target_family = "wasm")]
                        if !platform::hash().is_empty() {
                            room.open(platform::hash(), cx);
                            cx.notify();
                            return;
                        }
                        room.load_covers(cx);
                    }
                    Err(e) if !restore || !e.to_string().starts_with("403") => {
                        room.error = e.to_string()
                    }
                    Err(_) => (),
                }
                cx.notify()
            });
        })
        .detach();
    }
    fn load_covers(&mut self, cx: &mut Context<Self>) {
        let Some(recent) = &self.recent else { return };
        let ids = recent
            .iter()
            .take(3)
            .map(|p| p.id.clone())
            .collect::<Vec<_>>();
        let client = self.client.clone();
        self.watch = Some(cx.spawn(async move |this, cx| {
            for id in ids {
                let Ok(cover) = client.get::<Cover>(format!("projects/{id}")).await else {
                    continue;
                };
                let _ = this.update(cx, |room, cx| {
                    let Some(item) = room
                        .recent
                        .as_mut()
                        .and_then(|list| list.iter_mut().find(|p| p.id == id))
                    else {
                        return;
                    };
                    let path = cover.path(&id);
                    item.cover = Some(cover);
                    if let Some(path) = path {
                        room.queue_cover(path, cx)
                    }
                    cx.notify()
                });
            }
        }));
    }
    fn open(&mut self, id: String, cx: &mut Context<Self>) {
        if !id.is_empty() && (id.len() != 32 || !id.bytes().all(|c| c.is_ascii_hexdigit())) {
            self.error = "Invalid project link".into();
            return;
        }
        self.generation += 1;
        self.watch = None;
        self.viewer.reset();
        self.sheet = None;
        self.project = Project::default();
        self.work = Workspace::default();
        self.offline = false;
        #[cfg(target_family = "wasm")]
        platform::navigate(&id);
        if id.is_empty() {
            self.connect(true, cx);
            return;
        }
        let client = self.client.clone();
        self.busy = "Opening project…".into();
        let generation = self.generation;
        self.watch = Some(cx.spawn(async move |this, cx| {
            let mut cursor = 0;
            let mut idle = 0;
            let mut first = true;
            loop {
                let update = async {
                    let next = client.events(&id, cursor).await?;
                    if !first && next == cursor && idle < 3 {
                        idle += 1;
                        return Ok(None);
                    }
                    let p = client.get::<Project>(format!("projects/{id}")).await?;
                    let caps = client.get::<Caps>("capabilities").await?;
                    cursor = next;
                    idle = 0;
                    Ok::<_, anyhow::Error>(Some((p, caps)))
                }
                .await;
                if this
                    .update(cx, |room, cx| {
                        if generation != room.generation {
                            return false;
                        }
                        if first {
                            room.busy.clear();
                        }
                        match update {
                            Ok(Some((p, caps))) => {
                                room.caps = caps;
                                room.offline = false;
                                room.apply(p, cx);
                            }
                            Ok(None) => return true,
                            Err(e) => {
                                room.offline = true;
                                if first {
                                    room.error = e.to_string();
                                    cx.notify();
                                    return false;
                                }
                            }
                        }
                        cx.notify();
                        true
                    })
                    .ok()
                    != Some(true)
                {
                    break;
                }
                first = false;
                client.executor.timer(Duration::from_millis(1500)).await;
            }
        }));
    }
    fn choose(&mut self, id: String) {
        if self.work.dirty
            && let Some(s) = self.shot()
        {
            self.work
                .drafts
                .insert(s.revision.clone(), std::mem::take(&mut self.work.note));
        }
        self.work.current = id;
        self.work.dirty = false;
        self.work.take.clear();
        self.work.waiting.clear();
        self.work.reason.clear();
        self.viewer.stop();
        self.viewer.frame = 0;
        self.viewer.mode = Mode::Parent;
        self.viewer.pan = (0., 0.);
        if let Some(s) = self
            .project
            .shots
            .iter()
            .find(|s| s.id == self.work.current)
        {
            if let Some(n) = self.work.drafts.remove(&s.revision) {
                self.work.note = n;
                self.work.dirty = true;
            } else {
                self.work.note = s
                    .note
                    .as_ref()
                    .and_then(|k| self.project.notes.get(k))
                    .cloned()
                    .unwrap_or_else(|| Note::empty(s));
            }
        }
        self.pin_take();
    }
    fn pin_take(&mut self) {
        if self.work.tab != Tab::Review || self.take().is_some() {
            return;
        }
        let Some(s) = self.shot() else { return };
        if let Some(v) = self
            .project
            .versions
            .values()
            .filter(|v| {
                v.shot == s.id
                    && v.revision == s.revision
                    && (self.work.waiting.is_empty() || v.plan == self.work.waiting)
            })
            .max_by_key(|v| &v.created)
        {
            self.work.take = v.id.clone();
            self.work.waiting.clear();
            self.viewer.mode = Mode::Take;
        }
    }
    fn apply(&mut self, p: Project, cx: &mut Context<Self>) {
        if p.revision < self.project.revision {
            return;
        }
        let initial = self.project.id.is_empty();
        if initial || p.looks.len() != self.project.looks.len() {
            self.work.look = p.looks.last().cloned().unwrap_or_default();
        }
        let current = p
            .shots
            .iter()
            .find(|s| s.id == self.work.current)
            .or_else(|| p.shots.first());
        let change = current
            .filter(|new| self.shot().is_none_or(|s| s.revision != new.revision))
            .map(|s| s.id.clone());
        if self.work.dirty
            && self.shot().is_some_and(|old| {
                current.is_none_or(|s| s.revision != old.revision || old.note != s.note)
            })
        {
            if change.is_some() {
                self.error =
                    "The shot was recut. Its draft cannot be applied to a different cut.".into();
            } else if self.busy.is_empty() {
                self.error =
                    "The saved note changed. Check this draft before saving over it.".into();
            }
        }
        self.work
            .checked
            .retain(|id| p.shots.iter().any(|s| &s.id == id));
        self.project = p;
        if let Some(id) = change {
            self.work.dirty = false;
            self.choose(id)
        } else if !self.work.dirty
            && let Some(s) = self.shot()
        {
            self.work.note = s
                .note
                .as_ref()
                .and_then(|id| self.project.notes.get(id))
                .cloned()
                .unwrap_or_else(|| Note::empty(s));
        }
        self.pin_take();
        self.sync_view(cx);
    }
    fn submit(&mut self, path: &str, data: Value, after: After, cx: &mut Context<Self>) {
        let p = &self.project;
        let request = Request::post(&p.id, (!p.id.is_empty()).then_some(p.revision), path, data);
        let client = self.client.clone();
        let project = p.id.clone();
        let generation = self.generation;
        self.busy = "Saving…".into();
        self.viewer.stop();
        cx.spawn(async move |this, cx| {
            let result = client.submit(request).await;
            let refreshed = if project.is_empty() {
                None
            } else {
                Some(client.get::<Project>(format!("projects/{project}")).await)
            };
            let _ = this.update(cx, |room, cx| {
                if generation != room.generation {
                    return;
                }
                room.busy.clear();
                match result {
                    Err(e) => room.error = e.to_string(),
                    Ok(r) => {
                        if !r.conflicts.is_empty() {
                            room.error = r
                                .conflicts
                                .iter()
                                .map(|(k, v)| format!("{}: {v}", short(k)))
                                .collect::<Vec<_>>()
                                .join(" · ");
                        }
                        if let Some(Ok(p)) = &refreshed
                            && p.revision < r.revision
                        {
                            room.error =
                                "Refresh before continuing: newer revision expected".into();
                        }
                        room.sheet = None;
                        match after {
                            After::Created => {
                                room.name.clear();
                                room.open(r.resource_id, cx)
                            }
                            After::Saved(revisions) => {
                                for rev in revisions {
                                    room.work.drafts.remove(&rev);
                                    if room.shot().is_some_and(|s| s.revision == rev) {
                                        room.work.dirty = false;
                                    }
                                }
                            }
                            After::Plan => room.sheet = Some(Sheet::Plan(r.resource_id)),
                            After::Run(id, true) => {
                                room.work.tab = Tab::Review;
                                room.work.take.clear();
                                room.work.waiting = id;
                            }
                            After::Reviewed => {
                                room.work.checked_takes.clear();
                                room.work.reason.clear()
                            }
                            After::Edited => {
                                room.viewer.frame = 0;
                                room.work.checked.clear();
                                room.work.take.clear();
                            }
                            After::Export => room.sheet = Some(Sheet::Export),
                            _ => (),
                        }
                    }
                }
                if let Some(new) = refreshed {
                    match new {
                        Ok(p) => room.apply(p, cx),
                        Err(e) => room.error = format!("Refresh failed: {e}"),
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }
    pub fn drop_files(&mut self, files: Vec<Upload>, cx: &mut Context<Self>) {
        if self.project.id.is_empty() || files.is_empty() || !self.busy.is_empty() {
            return;
        }
        if self.sheet.is_none() {
            self.act(Action::Sheet(Sheet::Import), cx);
        }
        self.set_files(files);
        cx.notify();
    }

    pub fn set_files(&mut self, mut files: Vec<Upload>) {
        if !self.busy.is_empty() || !matches!(self.sheet, Some(Sheet::Import | Sheet::Reference)) {
            return;
        }
        #[cfg(target_os = "linux")]
        if files.iter().any(|path| !path.is_file()) {
            self.import.files.clear();
            self.error = "Choose individual media files, not folders or missing paths.".into();
            return;
        }
        self.error.clear();
        files.sort_by_cached_key(|f| platform::details(f).map(|p| p.0).unwrap_or_default());
        self.import.files = files;
    }
    fn upload(&mut self, cx: &mut Context<Self>) {
        let v = &mut self.import;
        let audio = if v.kind != "video" || v.audio.is_empty() {
            None
        } else {
            let Ok(n) = v.audio.parse::<u32>() else {
                self.error = "Enter a stream index".into();
                return;
            };
            Some(n)
        };
        let color = if v.kind == "video" {
            v.color.as_str()
        } else {
            "srgb"
        };
        let opts = json!({"kind":v.kind,"color":color,"png_rate":(v.kind=="sequence").then_some(&v.rate),"flatten":(matches!(v.kind.as_str(),"sequence"|"reference")&&!v.flatten.is_empty()).then_some(&v.flatten),"audio_stream":audio});
        let client = self.client.clone();
        let id = self.project.id.clone();
        let files = v.files.clone();
        self.busy = "Uploading…".into();
        cx.spawn(async move |this, cx| {
            let result = client
                .upload(&id, files, opts, |msg| {
                    let _ = this.update(cx, |room, cx| {
                        room.busy = msg;
                        cx.notify()
                    });
                })
                .await;
            let _ = this.update(cx, |room, cx| {
                room.busy.clear();
                match result {
                    Ok(()) => {
                        room.sheet = None;
                        room.import = Import::default();
                    }
                    Err(e) => room.error = e.to_string(),
                }
                cx.notify()
            });
        })
        .detach();
    }
    pub fn act(&mut self, a: Action, cx: &mut Context<Self>) {
        use Action::*;
        if !self.busy.is_empty() {
            return;
        }
        self.error.clear();
        let p = &self.project;
        match a {
            Connect => self.connect(false, cx),
            Projects => self.open(String::new(), cx),
            Open(id) => self.open(id, cx),
            Refresh => {
                if p.id.is_empty() {
                    self.connect(true, cx)
                } else {
                    self.viewer.retry();
                }
            }
            Dismiss => (),
            Create => {
                let size: Vec<_> = self
                    .size
                    .split('×')
                    .filter_map(|s| s.parse::<u32>().ok())
                    .collect();
                self.submit(
                    "projects",
                    json!({"name":self.name,"rate":self.rate,"size":size}),
                    After::Created,
                    cx,
                )
            }
            Demo => self.submit(&p.route("demo"), Value::Null, After::Refresh, cx),
            Sheet(sheet) => {
                self.viewer.stop();
                match sheet {
                    crate::app::Sheet::Import | crate::app::Sheet::Reference => {
                        self.import = crate::app::Import {
                            kind: if sheet == crate::app::Sheet::Reference {
                                "reference"
                            } else {
                                "video"
                            }
                            .into(),
                            color: "tags".into(),
                            rate: p.rate.clone(),
                            ..Default::default()
                        }
                    }
                    crate::app::Sheet::Trim => {
                        if let Some(s) = self.shot() {
                            let (start, end) = (s.start, s.end);
                            self.work.cuts = p.sources[&s.source]
                                .cuts
                                .iter()
                                .copied()
                                .filter(|i| *i > start && *i < end)
                                .collect();
                            self.work.trim_start = start;
                            self.work.trim_end = end;
                        }
                    }
                    _ => (),
                }
                self.sheet = Some(sheet)
            }
            Close => self.sheet = None,
            Tab(t) => {
                self.viewer.stop();
                self.work.tab = t;
                self.viewer.mode = if self.take().is_some() {
                    crate::viewer::Mode::Take
                } else {
                    crate::viewer::Mode::Parent
                };
                self.pin_take()
            }
            ToggleTools => self.work.hidden = !self.work.hidden,
            Field(_) => (),
            Set(f, value) => self.set(f, value),
            Pick => platform::choose(cx),
            Import => self.upload(cx),
            Pin(id) => {
                let r = &mut self.work.look.references;
                if r.iter().any(|v| v.id == id) {
                    r.retain(|v| v.id != id)
                } else if r.len() < 3 {
                    r.push(Reference {
                        id,
                        role: "overall".into(),
                    })
                }
            }
            Role(id) => {
                if let Some(r) = self.work.look.references.iter_mut().find(|r| r.id == id) {
                    r.role = match r.role.as_str() {
                        "overall" => "palette",
                        "palette" => "lighting",
                        "lighting" => "texture",
                        _ => "overall",
                    }
                    .into()
                }
            }
            SaveLook => self.submit(
                &p.route("look-bibles"),
                json!(self.work.look),
                After::Refresh,
                cx,
            ),
            Shot(id) => self.choose(id),
            Select(id) => toggle(&mut self.work.checked, id),
            Cut(n) => toggle(&mut self.work.cuts, n),
            ToggleTake(id) => toggle(&mut self.work.checked_takes, id),
            Take(id) => {
                self.viewer.stop();
                self.work.take = id;
                self.viewer.mode = crate::viewer::Mode::Take;
            }
            Cancel(id) => self.submit(
                &format!("jobs/{id}/cancel"),
                Value::Null,
                After::Refresh,
                cx,
            ),
            Authorize(id) => {
                let b = &p.plans[&id];
                if let Some(limit) = b.quote.upper
                    && !b.plan.blocked
                {
                    self.submit(
                        &format!("plans/{id}/authorizations"),
                        json!({"plan_sha":b.plan.sha,"quote_sha":b.quote.sha,"spend_limit":limit}),
                        After::Run(id, b.plan.stage != "tracking"),
                        cx,
                    )
                }
            }
            Export => self.submit(&p.route("exports"), Value::Null, After::Export, cx),
            Download(key) => platform::download(self.client.clone(), artifact(&p.id, &key), cx),
            Play => self.play(cx),
            Step(i) => self.seek(self.viewer.frame.saturating_add_signed(i)),
            Seek(i) => self.seek(i),
            Mode(m) => {
                self.viewer.stop();
                self.viewer.mode = m
            }
            Zoom => {
                self.viewer.zoom = if self.viewer.zoom == 1. { 2. } else { 1. };
                self.viewer.pan = (0., 0.)
            }
            Tool(rect) => self.viewer.rectangle = rect,
            other => self.shot_action(other, cx),
        }
        self.sync_view(cx);
        cx.notify();
    }
}
fn toggle<T: Ord>(set: &mut BTreeSet<T>, v: T) {
    if !set.remove(&v) {
        set.insert(v);
    }
}

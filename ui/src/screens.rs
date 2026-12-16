mod inspector;
mod sheets;
use crate::{
    app::{Action as A, Room, Sheet, Tab},
    controls::*,
    model::{Shot, money},
    viewer::Mode,
};
use gpui::*;

impl Render for Room {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.tick(window, cx);
        self.controls.start(window, cx, self.sheet.is_some());
        let ui = Ui {
            room: self,
            cx,
            inactive: self.sheet.is_some(),
            scroll: [None; 2],
        };
        let width = f32::from(window.viewport_size().width);
        let mut root = col()
            .size_full()
            .relative()
            .gap_0()
            .bg(rgb(STAGE))
            .text_color(rgb(INK))
            .font_family("IBM Plex Sans")
            .text_size(px(14.))
            .line_height(px(20.))
            .track_focus(self.controls.root.as_ref().unwrap())
            .on_key_down(cx.listener(Self::key_down));
        // The modal occludes the workspace hitbox, so only the top layer gets drops.
        let media_target = |element: Div| {
            #[cfg(target_os = "linux")]
            if !self.project.id.is_empty()
                && matches!(self.sheet, None | Some(Sheet::Import | Sheet::Reference))
            {
                return element.on_drop(cx.listener(|room, paths: &ExternalPaths, _, cx| {
                    room.drop_files(paths.paths().to_vec(), cx);
                }));
            }
            element
        };
        if self.sheet.is_none() {
            root = media_target(root);
            root = root.child(ui.notice());
        }
        if self.project.id.is_empty() {
            root = root.child(ui.projects(width))
        } else {
            root = root.child(ui.workspace(width))
        }
        if let Some(sheet) = &self.sheet {
            let ui = Ui {
                room: self,
                cx,
                inactive: false,
                scroll: [None; 2],
            };
            let overlay = div()
                .absolute()
                .inset_0()
                .flex()
                .items_center()
                .justify_center()
                .bg(rgba(0x000000a0))
                .p(px(12.))
                .occlude();
            root = root.child(
                media_target(overlay).child(
                    col()
                        .w_full()
                        .max_w(px(580.))
                        .max_h_full()
                        .rounded(px(9.))
                        .border_1()
                        .border_color(rgb(RULE))
                        .p(px(20.))
                        .bg(rgb(PANEL))
                        .id("modal")
                        .role(Role::Dialog)
                        .child(ui.notice())
                        .child(ui.sheet(sheet)),
                ),
            );
        }
        self.controls.finish(window, cx);
        root
    }
}
impl Ui<'_> {
    fn notice(&self) -> Stateful<Div> {
        let r = self.room;
        let status = if !r.busy.is_empty() {
            r.busy.as_str()
        } else if r.offline {
            "Connection lost · reconnecting"
        } else {
            ""
        };
        #[cfg(target_family = "wasm")]
        crate::platform::announce(status, &r.error);
        if r.error.is_empty() && status.is_empty() {
            return div().id("notice");
        }
        let mut bar = row()
            .flex_shrink_0()
            .px(px(16.))
            .py(px(6.))
            .bg(rgb(INSET))
            .id("notice");
        if !r.error.is_empty() {
            bar = bar
                .role(Role::Alert)
                .child(div().flex_1().text_color(rgb(ERROR)).child(r.error.clone()))
                .child(self.button("Retry view", A::Refresh))
                .child(self.button("Dismiss", A::Dismiss));
        } else {
            bar = bar
                .role(Role::Status)
                .child(mono(status.to_owned()).text_color(rgb(AMBER)))
        }
        bar
    }
    fn projects(&self, width: f32) -> Div {
        let r = self.room;
        if let Some(recent) = &r.recent {
            let mobile = r.controls.mobile;
            let pad = if mobile { 16. } else { 32. };
            let list_ui = self.within(&r.controls.recent);
            let card_ui = list_ui.within(&r.controls.covers);
            let mut list = col()
                .gap(px(16.))
                .flex_1()
                .min_h_0()
                .id("recent")
                .track_scroll(&r.controls.recent)
                .overflow_y_scroll();
            if !recent.is_empty() {
                let cell_width = if mobile {
                    width - 2. * pad
                } else {
                    (width - 2. * pad - 32.) / 3.
                };
                let mut covers = row()
                    .flex_shrink_0()
                    .gap(px(16.))
                    .id("covers")
                    .track_scroll(&r.controls.covers)
                    .overflow_x_scroll();
                for p in recent.iter().take(3) {
                    let mut still = div()
                        .w_full()
                        .h(px((cell_width * 0.5625).min(255.)))
                        .bg(rgb(STAGE))
                        .flex()
                        .items_center()
                        .justify_center();
                    let mut details = short_project(&p.id);
                    if let Some(info) = &p.cover {
                        details = format!(
                            "{}×{}  ·  {} fps  ·  {} shots",
                            info.size[0],
                            info.size[1],
                            info.rate,
                            info.shots.len()
                        );
                        if let Some(image) = info.path(&p.id).and_then(|path| r.viewer.thumb(&path))
                        {
                            still = still.child(img(image).size_full().object_fit(ObjectFit::Cover))
                        } else if info.shots.is_empty() {
                            still = still.child(mono("No media"))
                        }
                    }
                    let id = p.id.clone();
                    let card = col()
                        .flex_shrink_0()
                        .w(px(cell_width))
                        .rounded(px(7.))
                        .bg(rgb(PANEL))
                        .border_1()
                        .border_color(rgb(RULE))
                        .overflow_hidden()
                        .child(
                            still.cursor_pointer().on_mouse_down(
                                MouseButton::Left,
                                self.cx
                                    .listener(move |r, _, _, cx| r.act(A::Open(id.clone()), cx)),
                            ),
                        )
                        .child(
                            col()
                                .p(px(12.))
                                .child(card_ui.button(p.name.clone(), A::Open(p.id.clone())))
                                .child(mono(details).truncate()),
                        );
                    covers = covers.child(card);
                }
                list = list.child(covers);
                if recent.len() > 3 {
                    list = list.child(section("Earlier projects"));
                    for p in recent.iter().skip(3) {
                        list = list.child(
                            row().child(mono(short_project(&p.id))).child(
                                div()
                                    .flex_1()
                                    .child(list_ui.button(p.name.clone(), A::Open(p.id.clone()))),
                            ),
                        )
                    }
                }
            } else {
                list = list.child(sub(
                    "Create a project to import footage or try a synthetic clip.",
                ))
            }
            let mut fields = if mobile { col() } else { row().items_end() };
            fields = fields
                .child(self.text("Project name", &r.name))
                .child(
                    row()
                        .flex_1()
                        .min_h(px(if mobile { 67. } else { 55. }))
                        .child(self.select(
                            "Canvas",
                            &r.size,
                            choice(&[
                                "1920×1080",
                                "1080×1920",
                                "1280×720",
                                "854×480",
                                "832×480",
                                "1080×1080",
                            ]),
                        ))
                        .child(
                            self.select(
                                "Rate",
                                &r.rate,
                                r.caps
                                    .rates
                                    .iter()
                                    .map(|v| (v.clone(), v.clone()))
                                    .collect(),
                            ),
                        ),
                )
                .child(self.btn("Create project", A::Create, !r.name.trim().is_empty(), true));
            let new = col()
                .flex_shrink_0()
                .gap(px(16.))
                .rounded(px(9.))
                .p(px(20.))
                .bg(rgb(PANEL))
                .border_1()
                .border_color(rgb(RULE))
                .child(section("New project"))
                .child(fields);
            return col()
                .flex_1()
                .min_h_0()
                .gap(px(20.))
                .p(px(pad))
                .child(
                    row()
                        .child(heading("Baton"))
                        .child(section("Projects"))
                        .child(space())
                        .child(mono(format!("{} local", recent.len()))),
                )
                .child(list)
                .child(new);
        }
        let mut screen = col()
            .size_full()
            .items_center()
            .justify_center()
            .p(px(16.))
            .gap(px(18.));
        let brand = row()
            .gap(px(12.))
            .child(div().w(px(6.)).h(px(26.)).rounded(px(2.)).bg(rgb(AMBER)))
            .child(heading("Baton"))
            .child(space())
            .child(mono("LOCAL  /  SDR"));
        let mut panel = col()
            .max_w(px(440.))
            .w_full()
            .gap(px(16.))
            .rounded(px(9.))
            .border_1()
            .border_color(rgb(RULE))
            .p(px(24.))
            .bg(rgb(PANEL))
            .child(brand);
        panel=panel.child(heading("Screening room")).child(sub("Enter the key from the owner file named at startup. Your media stays on this computer."))
                .child(self.text("Owner key",&r.key)).child(self.btn("Connect",A::Connect,!r.key.trim().is_empty(),true));
        screen = screen
            .child(panel)
            .child(mono("BATON   /   FINISHING PILOT"));
        screen
    }
    fn workspace(&self, width: f32) -> Div {
        let r = self.room;
        let p = &r.project;
        let mobile = r.controls.mobile;
        let active = p.jobs.iter().filter(|j| j.active()).count();
        let failed = p.jobs.iter().filter(|j| j.error.is_some()).count();
        let mut top = row()
            .flex_wrap()
            .flex_shrink_0()
            .gap(px(12.))
            .min_h(px(56.))
            .py(px(8.))
            .px(px(if mobile { 12. } else { 20. }))
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(RULE))
            .child(self.button("Baton", A::Projects))
            .child(section(p.name.clone()).max_w(px(width * 0.35)).truncate())
            .child(mono(format!("{} fps", p.rate)))
            .child(space());
        if !mobile {
            top = top
                .child(mono(format!(
                    "{}×{}   ·   r{}",
                    p.size[0], p.size[1], p.revision
                )))
                .child(sub(if r.caps.worker {
                    "Local"
                } else {
                    "Worker offline"
                }))
                .child(mono(money(p.budget.spent)))
        }
        top = top
            .child(self.button(
                if active + failed == 0 {
                    "Jobs".into()
                } else {
                    format!("Jobs  {active} active · {failed} failed")
                },
                A::Sheet(Sheet::Jobs),
            ))
            .child(mono(format!("{} / {}", p.ready(), p.shots.len())))
            .child(self.btn(
                "Export",
                A::Sheet(Sheet::Export),
                true,
                p.ready() > 0 && p.ready() == p.shots.len(),
            ));
        let mut main = col().flex_1().min_h_0().gap_0().child(top);
        let Some(s) = r.shot() else {
            let mut empty = col()
                .flex_1()
                .items_center()
                .justify_center()
                .gap(px(16.))
                .p(px(16.))
                .child(mono("01   /   MEDIA").text_color(rgb(AMBER)))
                .child(heading("Start your cut"))
                .child(sub(
                    "Drop a video or PNG sequence here. Picture and audio stay linked.",
                ))
                .child(
                    row()
                        .flex_wrap()
                        .child(self.btn("Import media", A::Sheet(Sheet::Import), true, true))
                        .child(self.btn(
                            "Try synthetic clip",
                            A::Demo,
                            r.caps.worker && active == 0,
                            false,
                        )),
                );
            if !r.caps.worker {
                empty = empty
                    .child(line("Worker offline · waiting to reconnect").text_color(rgb(ERROR)))
            }
            for j in p.jobs.iter().take(3) {
                empty = empty.child(mono(format!(
                    "{}   /   {}",
                    j.kind,
                    j.error.as_ref().map_or(&j.stage, |e| &e.message)
                )))
            }
            return main.child(empty);
        };
        let compact = self.within(&r.controls.compact);
        let tools_ui = if mobile { &compact } else { self };
        let monitor = col()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .p(px(if mobile { 8. } else { 16. }))
            .child(r.monitor(self.cx))
            .child(tools_ui.transport(s));
        let tools = !r.work.hidden;
        if mobile {
            let mut content = col()
                .gap_0()
                .id("compact")
                .track_scroll(&r.controls.compact)
                .overflow_y_scroll()
                .flex_1()
                .child(monitor.flex_none().h(px(if tools { 360. } else { 480. })))
                .child(compact.strip(s, width));
            if tools {
                content = content.child(compact.inspector(s).min_h(px(620.)))
            }
            main = main.child(content)
        } else {
            let mut mid = div().flex().flex_1().min_h_0().child(monitor);
            if tools {
                mid = mid.child(
                    self.inspector(s)
                        .w(px(if width < 1350. { 300. } else { 336. }))
                        .flex_shrink_0(),
                )
            }
            main = main.child(mid).child(self.strip(s, width));
        }
        main
    }
    fn transport(&self, s: &Shot) -> Div {
        let r = self.room;
        let v = &r.viewer;
        let f = v.frame;
        let mut bar = row()
            .gap(px(5.))
            .flex_wrap()
            .child(self.btn("−1", A::Step(-1), f > 0, false))
            .child(self.btn(
                if v.playing() { "Pause" } else { "Play" },
                A::Play,
                v.mode != Mode::Wipe,
                true,
            ))
            .child(self.btn("+1", A::Step(1), f + 1 < s.len(), false))
            .child(div().w(px(65.)).child(self.field("Frame", f, Kind::Number)))
            .child(mono(format!("/ {}   {}", s.len(), r.project.timecode(f))))
            .child(space());
        for (m, text) in [
            (Mode::Original, "Original"),
            (Mode::Parent, "Parent"),
            (Mode::Take, "Take"),
            (Mode::Wipe, "Wipe"),
        ] {
            if matches!(m, Mode::Take | Mode::Wipe) && r.take().is_none() {
                continue;
            }
            bar = bar.child(self.btn(text, A::Mode(m), true, m == v.mode));
        }
        bar = bar
            .child(self.button(if v.zoom == 1. { "2×" } else { "Fit" }, A::Zoom))
            .child(self.button(
                if r.work.hidden {
                    "Show tools"
                } else {
                    "Hide tools"
                },
                A::ToggleTools,
            ));
        let mut controls = col().flex_shrink_0().gap(px(4.)).child(bar);
        if v.mode == Mode::Wipe {
            controls = controls.child(self.slider("Wipe position", v.wipe as f64, 0., 100., 1.))
        }
        if s.len() > 1 {
            controls =
                controls.child(self.slider("Position", f as f64, 0., (s.len() - 1) as f64, 1.))
        }
        controls
    }
    fn strip(&self, s: &Shot, width: f32) -> Div {
        let r = self.room;
        let p = &r.project;
        let index = p
            .shots
            .iter()
            .position(|v| v.id == s.id)
            .unwrap_or_default();
        let total = p.shots.iter().map(Shot::len).sum();
        let free = !s.locked;
        let mut strip = col()
            .flex_shrink_0()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(RULE))
            .p(px(8.));
        if !r.work.hidden {
            strip = strip.child(
                row()
                    .flex_wrap()
                    .child(mono(format!(
                        "{}  ·  {} selected",
                        p.timecode(total),
                        r.work.checked.len()
                    )))
                    .child(space())
                    .child(self.button(if free { "Lock" } else { "Unlock" }, A::Lock))
                    .child(self.btn(
                        "Earlier",
                        A::Edit("earlier"),
                        free && index > 0 && !p.shots[index - 1].locked,
                        false,
                    ))
                    .child(self.btn(
                        "Later",
                        A::Edit("later"),
                        free && p.shots.get(index + 1).is_some_and(|s| !s.locked),
                        false,
                    ))
                    .child(self.btn("Split", A::Edit("split"), free && r.viewer.frame > 0, false))
                    .child(self.btn("Trim / cuts", A::Sheet(Sheet::Trim), free, false))
                    .child(self.button("Repeat source", A::Edit("insert")))
                    .child(self.button("Import", A::Sheet(Sheet::Import))),
            );
        }
        let strip_ui = self.within(&r.controls.strip);
        let mut cells = row()
            .id("strip")
            .track_scroll(&r.controls.strip)
            .overflow_x_scroll();
        for (i, shot) in p.shots.iter().enumerate() {
            let on = s.id == shot.id;
            let id = shot.id.clone();
            let count = shot.len();
            let label = format!(
                "{:02}   ·   {}f{}",
                i + 1,
                count,
                if shot.locked {
                    "    Locked"
                } else if shot.selection.is_some() {
                    "    Ready"
                } else {
                    ""
                }
            );
            let mut cell = col()
                .relative()
                .gap_0()
                .overflow_hidden()
                .flex_shrink_0()
                .w(px(((width - 40.) / 4.).max(200.)))
                .bg(rgb(STAGE))
                .rounded(px(5.))
                .border_1()
                .border_color(rgb(if on { AMBER } else { RULE }));
            let mut still = div()
                .w_full()
                .h(px(if r.work.hidden { 26. } else { 52. }))
                .overflow_hidden();
            if let Some(image) = r.viewer.thumb(&Room::thumbnail_path(p, shot, shot.start)) {
                still = still.child(img(image).size_full().object_fit(ObjectFit::Cover))
            }
            if !self.inactive {
                let key = id.clone();
                still = still.cursor_pointer().on_mouse_down(
                    MouseButton::Left,
                    self.cx
                        .listener(move |r, _, _, cx| r.act(A::Shot(key.clone()), cx)),
                );
            }
            if on {
                still = still.relative().child(
                    div()
                        .absolute()
                        .left(relative(r.viewer.frame as f32 / count as f32))
                        .top_0()
                        .h_full()
                        .w(px(2.))
                        .bg(rgb(AMBER))
                        .child(div().ml(-px(3.)).w(px(8.)).h(px(5.)).bg(rgb(AMBER))),
                )
            }
            cell = cell.child(still).child(
                row()
                    .child(strip_ui.check(
                        format!("Select shot {}", i + 1),
                        A::Select(id.clone()),
                        r.work.checked.contains(&id),
                    ))
                    .child(div().flex_1().child(strip_ui.button(label, A::Shot(id)))),
            );
            cells = cells.child(cell);
        }
        strip.child(cells)
    }
}

fn short_project(id: &str) -> String {
    crate::model::short(id).to_owned()
}

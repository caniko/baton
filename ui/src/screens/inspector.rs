use super::*;
use crate::{api::artifact, model::short};
impl Ui<'_> {
    pub(super) fn inspector(&self, s: &Shot) -> Div {
        self.within(&self.room.controls.trays[self.room.work.tab as usize])
            .tray(s, self)
    }

    fn tray(&self, s: &Shot, fixed: &Ui<'_>) -> Div {
        let r = self.room;
        let p = &r.project;
        let work = &r.work;
        let mut tabs = row().flex_shrink_0().gap(px(4.));
        for (tab, label) in [
            (Tab::Note, "Note"),
            (Tab::Look, "Look Bible"),
            (Tab::Review, "Review"),
        ] {
            tabs = tabs.child(fixed.btn(label, A::Tab(tab), true, work.tab == tab));
        }
        let mut body = col()
            .gap(px(12.))
            .id(("tray", work.tab as usize))
            .track_scroll(&r.controls.trays[work.tab as usize])
            .overflow_y_scroll()
            .min_h_0()
            .flex_1()
            .pr(px(2.));
        let src = &p.sources[&s.source];
        body = body.child(
            mono(format!(
                "{}   ·   {}–{} / {}",
                src.name, s.start, s.end, src.count
            ))
            .truncate(),
        );
        if s.locked {
            body =
                body.child(sub("Locked · unlock in the shot strip to edit").text_color(rgb(AMBER)))
        }
        let mut tray = col()
            .bg(rgb(PANEL))
            .border_l_1()
            .border_color(rgb(RULE))
            .p(px(12.))
            .gap(px(12.))
            .child(tabs);
        let mut footer = col().flex_shrink_0();
        match work.tab {
            Tab::Note => {
                let n = &work.note;
                body = body
                    .child(self.text("Revision note", &n.text))
                    .child(self.select(
                        "Operation",
                        &n.primitive,
                        vec![
                            ("deterministic".into(), "Grade".into()),
                            ("localized_edit".into(), "Localized edit".into()),
                            ("global_restyle".into(), "Global restyle".into()),
                        ],
                    ))
                    .child(
                        row()
                            .child(self.field("In", n.start, Kind::Number))
                            .child(self.field("Out", n.end, Kind::Number))
                            .child(self.btn(
                                format!("Anchor {}", n.anchor),
                                A::Anchor,
                                (n.start..n.end).contains(&r.viewer.frame),
                                false,
                            )),
                    )
                    .child(sub("Out is exclusive · set anchor at playhead"));
                let assets = |kind: &str| {
                    std::iter::once((String::new(), "None".into()))
                        .chain(
                            p.assets
                                .iter()
                                .filter(|(_, a)| a.kind == kind)
                                .map(|(id, a)| (id.clone(), a.name.clone())),
                        )
                        .collect()
                };
                match n.primitive.as_str() {
                    "deterministic" => {
                        let g = &n.grade;
                        for (name, value, min, max) in [
                            ("Exposure", g.exposure, -5., 5.),
                            ("Contrast", g.contrast, 0., 3.),
                            ("Warmth", g.warmth, -1., 1.),
                            ("Pivot", g.pivot, 0., 1.),
                        ] {
                            body = body.child(self.slider(name, value, min, max, 0.01));
                        }
                        body = body
                            .child(self.select(
                                "LUT",
                                g.lut.as_deref().unwrap_or(""),
                                assets("lut"),
                            ))
                            .child(self.slider("Strength", g.strength, 0., 1., 0.01));
                    }
                    "localized_edit" => {
                        body = body
                            .child(
                                row()
                                    .child(self.btn(
                                        "Lasso",
                                        A::Tool(false),
                                        true,
                                        !r.viewer.rectangle,
                                    ))
                                    .child(self.btn(
                                        "Rectangle",
                                        A::Tool(true),
                                        true,
                                        r.viewer.rectangle,
                                    ))
                                    .child(mono(format!("{} anchors", n.anchors.len()))),
                            )
                            .child(sub(
                                "Pause on Parent inside the range. Draw inside the picture.",
                            ))
                            .child(
                                row()
                                    .child(self.field("Feather", n.feather, Kind::Number))
                                    .child(self.field("Dilation", n.dilation, Kind::Number)),
                            )
                            .child(
                                row()
                                    .flex_wrap()
                                    .child(self.button("Clear anchor", A::Clear(false)))
                                    .child(self.button("Reset regions", A::Clear(true))),
                            );
                        if let Some(m) = r.mask() {
                            let review = p
                                .reviews
                                .iter()
                                .rev()
                                .find(|v| v.mask.as_ref() == Some(&m.id));
                            body = body.child(sub(format!(
                                "{} · Green: matte · Amber: support · {} missing · {}",
                                if m.tracking.is_some() {
                                    "SAM 2.1"
                                } else {
                                    "Manual"
                                },
                                m.missing,
                                review.map_or("Unreviewed", |v| if v.accept {
                                    "Accepted"
                                } else {
                                    "Rejected"
                                })
                            )));
                            if !m.blocked.is_empty() {
                                body = body.child(
                                    line("Correct uncertain frames before approval")
                                        .text_color(rgb(ERROR)),
                                )
                            }
                            let mut frames = m
                                .anchors
                                .keys()
                                .copied()
                                .chain(m.blocked.iter().copied())
                                .chain(m.alerts.keys().copied())
                                .collect::<std::collections::BTreeSet<_>>();
                            if m.tracking.is_some() {
                                frames.extend([n.start, (n.start + n.end) / 2, n.end - 1]);
                                body = body.child(section("Check tracking"));
                            }
                            let mut jumps = row().flex_wrap();
                            for f in frames {
                                jumps = jumps.child(self.button(
                                    format!(
                                        "{f}{}",
                                        if m.alerts.contains_key(&f) || m.blocked.contains(&f) {
                                            " !"
                                        } else {
                                            ""
                                        }
                                    ),
                                    A::Seek(f),
                                ));
                            }
                            body = body.child(jumps);
                            if let Some(alerts) = m.alerts.get(&r.viewer.frame) {
                                body = body.child(sub(alerts.join(" · ")).text_color(rgb(ERROR)))
                            }
                            if r.caps.tracking {
                                body = body.child(
                                    self.btn(
                                        if m.tracking.is_some() {
                                            "Track again"
                                        } else {
                                            "Plan tracking"
                                        },
                                        A::Plan("tracking"),
                                        !s.locked
                                            && r.caps.worker
                                            && !p
                                                .jobs
                                                .iter()
                                                .any(|j| j.active() && j.kind == "tracking"),
                                        false,
                                    ),
                                )
                            } else {
                                body = body.child(sub("Tracking unavailable on this worker"))
                            }
                            body = body.child(
                                row()
                                    .flex_wrap()
                                    .child(self.btn(
                                        "Reject matte",
                                        A::Matte(false),
                                        !s.locked,
                                        false,
                                    ))
                                    .child(self.btn(
                                        "Accept matte",
                                        A::Matte(true),
                                        !s.locked && m.missing == 0 && m.blocked.is_empty(),
                                        false,
                                    )),
                            );
                        }
                    }
                    _ => body = body.child(sub(
                        "Pin a Look Bible. Restyling requires qualified depth and edge controls.",
                    )),
                }
                if n.primitive != "deterministic" {
                    body = body.child(
                        sub("Picture generation is unavailable in this pilot.")
                            .text_color(rgb(AMBER)),
                    )
                }
                let parents = std::iter::once((String::new(), "Original".into()))
                    .chain(
                        p.versions
                            .values()
                            .filter(|v| v.revision == s.revision && !v.canceled)
                            .map(|v| (v.id.clone(), format!("{} · {}", v.stage, short(&v.id)))),
                    )
                    .collect();
                body = body
                    .child(self.select(
                        "Reference",
                        n.reference.as_deref().unwrap_or(""),
                        assets("reference"),
                    ))
                    .child(self.select("Parent take", n.parent.as_deref().unwrap_or(""), parents));
                let group = r.group();
                let targets = group.iter().filter(|s| !s.locked).count();
                let linked = !n.anchors.is_empty() || n.parent.is_some();
                let save = targets > 0
                    && !n.text.trim().is_empty()
                    && (!linked
                        || (targets == 1 && group.iter().any(|v| v.id == s.id && !s.locked)));
                if linked && !save {
                    body = body.child(sub("Save a region or parent on its own shot."))
                }
                if work.dirty {
                    body = body.child(self.button("Discard changes", A::Reset))
                }
                let plan = !work.dirty
                    && targets > 0
                    && group.iter().all(|v| {
                        v.locked || (v.note.is_some() && !work.drafts.contains_key(&v.revision))
                    });
                footer = footer
                    .child(fixed.btn(
                        if group.len() > 1 {
                            format!("Save note · {targets} unlocked")
                        } else {
                            "Save note".into()
                        },
                        A::Save,
                        save,
                        !plan,
                    ))
                    .child(fixed.btn("Review plan", A::Plan("preview"), plan, plan));
            }
            Tab::Look => {
                let look = &work.look;
                body = body
                    .child(section(format!("Look Bible · r{}", p.looks.len())))
                    .child(sub(
                        "Pin up to three distinct stills. Select a role to change it.",
                    ));
                for (id, a) in &p.assets {
                    if let Some(key) = &a.image {
                        let pinned = look.references.iter().find(|v| &v.id == id);
                        if let Some(image) = r.viewer.thumb(&artifact(&p.id, key)) {
                            body = body.child(
                                img(image)
                                    .w_full()
                                    .h(px(100.))
                                    .object_fit(ObjectFit::Contain),
                            )
                        }
                        let mut item = row()
                            .child(div().flex_1().truncate().child(a.name.clone()))
                            .child(self.btn(
                                if pinned.is_some() { "Unpin" } else { "Pin" },
                                A::Pin(id.clone()),
                                pinned.is_some() || look.references.len() < 3,
                                false,
                            ));
                        if let Some(pin) = pinned {
                            item = item.child(self.button(pin.role.clone(), A::Role(id.clone())))
                        }
                        body = body.child(item);
                    }
                }
                body = body
                    .child(self.button("Import reference", A::Sheet(Sheet::Reference)))
                    .child(self.text("Visual intent", &look.intent))
                    .child(self.text("Preserve", &look.preserve));
                footer = footer.child(fixed.btn(
                    "Pin revision",
                    A::SaveLook,
                    !look.references.is_empty()
                        && !look.intent.is_empty()
                        && !look.preserve.is_empty(),
                    true,
                ));
            }
            Tab::Review => {
                let mut takes = p
                    .versions
                    .values()
                    .filter(|v| v.shot == s.id)
                    .collect::<Vec<_>>();
                takes.sort_by_key(|v| std::cmp::Reverse(&v.created));
                if takes.is_empty() {
                    body = body.child(sub("No takes yet. Save a note and review its plan."))
                }
                for v in takes {
                    let status = v.status(p, s);
                    let id = v.id.clone();
                    let ok = !matches!(status, "Canceled" | "Stale");
                    let mut t = row();
                    if ok {
                        t = t.child(self.check(
                            format!("Select {}", short(&id)),
                            A::ToggleTake(id.clone()),
                            work.checked_takes.contains(&id),
                        ))
                    }
                    body = body.child(t.child(self.btn(
                        format!("{} {} · {status}", v.stage, short(&id)),
                        A::Take(id.clone()),
                        s.revision == v.revision,
                        work.take == id,
                    )));
                }
                if let Some(v) = r.take() {
                    let enabled = !s.locked
                        && !matches!(v.status(p, s), "Canceled" | "Stale")
                        && r.viewer.ready()
                        && !r.viewer.playing()
                        && matches!(r.viewer.mode, Mode::Take | Mode::Wipe);
                    body = body
                        .child(mono(format!(
                            "{}×{} · artifact {}",
                            v.view[0],
                            v.view[1],
                            short(&v.artifact)
                        )))
                        .child(self.text("Reason", &work.reason))
                        .child(
                            row()
                                .child(self.btn("Reject", A::Review(false, false), enabled, false))
                                .child(self.btn(
                                    format!("Accept {}", v.stage),
                                    A::Review(true, false),
                                    enabled,
                                    true,
                                )),
                        );
                }
                if !work.checked_takes.is_empty() {
                    body = body
                        .child(mono(
                            work.checked_takes
                                .iter()
                                .map(|id| short(id))
                                .collect::<Vec<_>>()
                                .join(" · "),
                        ))
                        .child(
                            row()
                                .flex_wrap()
                                .child(self.button("Reject checked", A::Review(false, true)))
                                .child(self.button("Accept checked", A::Review(true, true))),
                        )
                }
                for (id, b) in p
                    .plans
                    .iter()
                    .filter(|(id, _)| !p.authorizations.contains_key(*id))
                {
                    body = body.child(self.button(
                        format!("{} plan · {}", b.plan.stage, short(id)),
                        A::Sheet(Sheet::Plan(id.clone())),
                    ));
                }
                let count = r
                    .group()
                    .iter()
                    .filter(|s| s.preview.is_some() && !s.locked)
                    .count();
                footer = footer
                    .child(fixed.btn(
                        format!("Finish accepted · {count}"),
                        A::Plan("final"),
                        count > 0,
                        false,
                    ))
                    .child(fixed.btn(
                        "Choose unchanged original",
                        A::Edit("original"),
                        !s.locked,
                        false,
                    ));
            }
        }
        tray = tray.child(body).child(footer);
        tray
    }
}

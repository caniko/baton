use crate::app::{Action, Room};
use gpui::*;
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
};
#[cfg(target_os = "linux")]
mod editing;

pub const STAGE: u32 = 0x101113;
pub const PANEL: u32 = 0x1b1c1e;
pub const INSET: u32 = 0x26272a;
pub const RULE: u32 = 0x393a3d;
pub const INK: u32 = 0xf5f3ee;
pub const MUTED: u32 = 0xbcbbb7;
pub const AMBER: u32 = 0xf2b561;
pub const ERROR: u32 = 0xffad99;
pub fn row() -> Div {
    div().flex().flex_row().items_center().gap(px(8.))
}
pub fn col() -> Div {
    div().flex().flex_col().gap(px(8.))
}
pub fn line(t: impl Into<SharedString>) -> Div {
    div().flex_shrink_0().child(t.into())
}
pub fn sub(t: impl Into<SharedString>) -> Div {
    line(t).text_size(px(13.)).text_color(rgb(MUTED))
}
pub fn mono(t: impl Into<SharedString>) -> Div {
    sub(t).font_family("IBM Plex Mono")
}
pub fn heading(t: impl Into<SharedString>) -> Div {
    line(t)
        .font_family("Space Grotesk")
        .font_weight(FontWeight::BOLD)
        .text_size(px(28.))
        .line_height(px(32.))
}
pub fn section(t: impl Into<SharedString>) -> Div {
    line(t)
        .font_weight(FontWeight::SEMIBOLD)
        .text_size(px(18.))
        .line_height(px(24.))
}
pub fn space() -> Div {
    div().flex_1()
}
pub fn choice(options: &[&str]) -> Vec<(String, String)> {
    options
        .iter()
        .map(|x| (x.to_string(), x.to_string()))
        .collect()
}

#[derive(Clone)]
pub enum Kind {
    Button,
    Checked(bool),
    Text,
    Number,
    Options(Vec<(String, String)>),
    Slider(f64, f64, f64),
}
#[derive(Clone)]
pub struct Control {
    pub id: usize,
    pub action: Action,
    pub label: String,
    pub value: String,
    pub kind: Kind,
    pub disabled: bool,
    pub focus: FocusHandle,
}
impl Control {
    pub fn activate(&self, dir: i32) -> Option<Action> {
        if self.disabled {
            return None;
        }
        let Action::Field(field) = self.action else {
            return Some(self.action.clone());
        };
        let value = match &self.kind {
            Kind::Options(items) => {
                if items.is_empty() {
                    return None;
                }
                let i = items
                    .iter()
                    .position(|(id, _)| id == &self.value)
                    .unwrap_or_default() as i32;
                items
                    .get((i + dir).rem_euclid(items.len() as i32) as usize)?
                    .0
                    .clone()
            }
            Kind::Slider(lo, hi, step) => slider_value(
                (self.value.parse::<f64>().ok()? + step * dir as f64).clamp(*lo, *hi),
                *step,
            ),
            _ => return None,
        };
        Some(Action::Set(field, value))
    }
}
fn slider_value(n: f64, step: f64) -> String {
    if step == 1. {
        format!("{n:.0}")
    } else {
        format!("{n:.2}")
    }
}
#[derive(Default)]
pub struct Controls {
    pub root: Option<FocusHandle>,
    handles: RefCell<HashMap<Action, (usize, FocusHandle)>>,
    next_id: Cell<usize>,
    pub list: RefCell<Vec<Control>>,
    pub reveal: Option<usize>,
    pub recent: ScrollHandle,
    pub covers: ScrollHandle,
    pub compact: ScrollHandle,
    pub strip: ScrollHandle,
    pub trays: [ScrollHandle; 3],
    pub sheet: ScrollHandle,
    #[cfg(target_os = "linux")]
    pub edit: editing::Editor,
    #[cfg(target_os = "linux")]
    focused: Option<FocusHandle>,
    pub mobile: bool,
    pub modal: bool,
    pub returned: Option<FocusHandle>,
}
impl Controls {
    pub fn new(window: &mut Window, cx: &mut Context<Room>) -> Self {
        let root = cx.focus_handle();
        window.focus(&root, cx);
        Self {
            root: Some(root),
            ..Default::default()
        }
    }
    pub fn start(&mut self, window: &mut Window, cx: &mut Context<Room>, modal: bool) {
        if self.modal != modal {
            if modal {
                self.returned = window.focused(cx);
                if let Some(root) = &self.root {
                    window.focus(root, cx)
                }
            } else if let Some(f) = self.returned.take() {
                window.focus(&f, cx)
            }
            self.modal = modal;
        }
        self.mobile = window.viewport_size().width <= px(780.);
        #[cfg(target_os = "linux")]
        {
            let focus = window.focused(cx);
            if self.focused != focus {
                self.reveal = self
                    .list
                    .borrow()
                    .iter()
                    .find(|c| Some(&c.focus) == focus.as_ref())
                    .map(|c| c.id);
                if let Some(c) = self.list.borrow().iter().find(|c| {
                    Some(&c.focus) == focus.as_ref() && matches!(c.kind, Kind::Text | Kind::Number)
                }) {
                    self.edit.begin(c);
                } else {
                    self.edit = editing::Editor::default()
                }
                self.focused = focus;
            }
        }
        self.list.borrow_mut().clear();
        #[cfg(target_family = "wasm")]
        crate::platform::begin(modal);
    }
    pub fn finish(&mut self, window: &mut Window, cx: &mut Context<Room>) {
        self.reveal = None;
        let controls = self.list.borrow();
        // Keep the keyboard route alive when a focused command disappears.
        if let Some(root) = &self.root
            && !root.is_focused(window)
            && !controls
                .iter()
                .any(|c| !c.disabled && c.focus.is_focused(window))
        {
            window.focus(root, cx);
        }
        #[cfg(target_os = "linux")]
        if let Some(c) = controls
            .iter()
            .find(|c| c.focus.is_focused(window) && matches!(c.kind, Kind::Text | Kind::Number))
            && self.edit.sync(c)
        {
            window.refresh()
        }
        if !self.modal && self.handles.borrow().len() > controls.len() + 32 {
            self.handles
                .borrow_mut()
                .retain(|a, _| controls.iter().any(|c| &c.action == a));
        }
        #[cfg(target_family = "wasm")]
        crate::platform::finish(&controls);
    }
}

pub struct Ui<'a> {
    pub room: &'a Room,
    pub cx: &'a Context<'a, Room>,
    pub inactive: bool,
    pub scroll: [Option<&'a ScrollHandle>; 2],
}

// Reveal the focused control in its own scroller, then in the compact viewport.
// Only do this on focus changes so manual scrolling never snaps back.
fn reveal(mut bounds: Bounds<Pixels>, parents: &[Option<ScrollHandle>; 2], window: &mut Window) {
    for parent in parents.iter().flatten() {
        let view = parent.bounds();
        let old = parent.offset();
        let max = parent.max_offset();
        let dx =
            (view.left() - bounds.left()).max(px(0.)) + (view.right() - bounds.right()).min(px(0.));
        let dy =
            (view.top() - bounds.top()).max(px(0.)) + (view.bottom() - bounds.bottom()).min(px(0.));
        let offset = point(
            (old.x + dx).clamp(-max.x, px(0.)),
            (old.y + dy).clamp(-max.y, px(0.)),
        );
        if offset != old {
            parent.set_offset(offset);
            bounds.origin += offset - old;
            window.request_animation_frame();
        }
    }
}

impl<'a> Ui<'a> {
    pub fn within(&self, parent: &'a ScrollHandle) -> Self {
        Self {
            scroll: [Some(parent), self.scroll[0]],
            ..*self
        }
    }
    pub fn button(&self, label: impl Into<String>, action: Action) -> Div {
        self.btn(label, action, true, false)
    }
    pub fn btn(
        &self,
        label: impl Into<String>,
        action: Action,
        enabled: bool,
        primary: bool,
    ) -> Div {
        self.control(
            label.into(),
            action,
            Kind::Button,
            String::new(),
            enabled,
            primary,
        )
    }
    pub fn check(&self, label: impl Into<String>, action: Action, on: bool) -> Div {
        self.control(
            label.into(),
            action,
            Kind::Checked(on),
            String::new(),
            true,
            false,
        )
    }
    pub fn field(&self, name: &'static str, value: impl ToString, kind: Kind) -> Div {
        let input = self.control(
            name.into(),
            Action::Field(name),
            kind,
            value.to_string(),
            true,
            false,
        );
        col()
            .gap(px(3.))
            .flex_1()
            .min_h(px(if self.room.controls.mobile { 67. } else { 55. }))
            .max_h(px(if self.room.controls.mobile { 67. } else { 55. }))
            .min_w_0()
            .child(sub(name))
            .child(input)
    }
    pub fn text(&self, name: &'static str, value: &str) -> Div {
        self.field(name, value, Kind::Text)
    }
    pub fn select(&self, name: &'static str, value: &str, items: Vec<(String, String)>) -> Div {
        self.field(name, value, Kind::Options(items))
    }
    pub fn slider(&self, name: &'static str, value: f64, lo: f64, hi: f64, step: f64) -> Div {
        self.control(
            name.into(),
            Action::Field(name),
            Kind::Slider(lo, hi, step),
            value.to_string(),
            true,
            false,
        )
    }
    fn control(
        &self,
        label: String,
        action: Action,
        kind: Kind,
        value: String,
        enabled: bool,
        primary: bool,
    ) -> Div {
        let ctrls = &self.room.controls;
        let cx = self.cx;
        let disabled = !enabled || !self.room.busy.is_empty();
        let (id, focus) = ctrls
            .handles
            .borrow_mut()
            .entry(action.clone())
            .or_insert_with(|| {
                let id = ctrls.next_id.get();
                ctrls.next_id.set(id + 1);
                (id, cx.focus_handle().tab_stop(true))
            })
            .clone();
        let h = if ctrls.mobile { 44. } else { 32. };
        let mut base = row()
            .relative()
            .flex_shrink_0()
            .h(px(h))
            .min_w(px(28.))
            .justify_center()
            .rounded(px(5.))
            .px(px(9.))
            .border_1()
            .border_color(rgb(if primary { AMBER } else { 0x595a5c }))
            .bg(rgb(if primary { AMBER } else { INSET }))
            .text_color(rgb(if primary { STAGE } else { INK }))
            .whitespace_nowrap()
            .overflow_hidden();
        let role = match &kind {
            Kind::Button => {
                base = base.child(label.clone());
                Role::Button
            }
            Kind::Checked(checked) => {
                base = base.px(px(6.)).child(
                    div()
                        .size(px(14.))
                        .rounded(px(3.))
                        .border_1()
                        .border_color(rgb(if *checked { AMBER } else { MUTED }))
                        .bg(rgb(if *checked { AMBER } else { STAGE })),
                );
                Role::CheckBox
            }
            Kind::Text | Kind::Number => {
                let pw = label == "Owner key";
                let display = |s: &str| {
                    if pw {
                        "•".repeat(s.chars().count())
                    } else {
                        s.to_owned()
                    }
                };
                base = base.justify_start();
                #[cfg(target_os = "linux")]
                if ctrls.focused.as_ref() == Some(&focus) {
                    let (before, selected, after) = ctrls.edit.parts();
                    base = base
                        .gap_0()
                        .child(line(display(before)).flex_shrink(1.).truncate())
                        .child(
                            line(display(selected))
                                .min_w(px(2.))
                                .h(px(18.))
                                .text_color(rgb(STAGE))
                                .bg(rgb(AMBER)),
                        )
                        .child(line(display(after)).truncate());
                } else {
                    base = base.child(line(display(&value)).truncate());
                }
                #[cfg(target_family = "wasm")]
                {
                    base = base.child(line(display(&value)).truncate());
                }
                if pw {
                    Role::PasswordInput
                } else {
                    Role::TextInput
                }
            }
            Kind::Options(items) => {
                let text = items
                    .iter()
                    .find(|(k, _)| k == &value)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default();
                base = base
                    .justify_between()
                    .child(div().truncate().child(text))
                    .child(sub("↓"));
                Role::ComboBox
            }
            Kind::Slider(lo, hi, step) => {
                let num = value.parse::<f64>().unwrap_or_default();
                let fraction = ((num - lo) / (hi - lo)).clamp(0., 1.) as f32;
                base = base
                    .justify_between()
                    .child(sub(label.clone()))
                    .child(
                        mono(if *step >= 1. {
                            value.clone()
                        } else {
                            format!("{num:.2}")
                        })
                        .text_color(rgb(INK)),
                    )
                    .child(
                        div()
                            .absolute()
                            .bottom_0()
                            .left_0()
                            .w(relative(fraction))
                            .h(px(2.))
                            .bg(rgb(AMBER)),
                    );
                Role::Slider
            }
        };
        if disabled {
            base = base.opacity(0.52)
        }
        if self.inactive {
            return base;
        }
        let c = Control {
            id,
            label: label.clone(),
            action,
            kind,
            value,
            disabled,
            focus: focus.clone(),
        };
        #[cfg(target_family = "wasm")]
        let order = ctrls.list.borrow().len();
        ctrls.list.borrow_mut().push(c.clone());
        #[cfg(target_os = "linux")]
        let view = cx.entity();
        let hook = c.clone();
        #[cfg(target_os = "linux")]
        let area = std::rc::Rc::new(std::cell::Cell::new(Bounds::default()));
        #[cfg(target_os = "linux")]
        let measured = area.clone();
        let parents = (ctrls.reveal == Some(id)).then(|| self.scroll.map(|p| p.cloned()));
        let mut node = base
            .id(("control", c.id))
            .role(role)
            .aria_label(label)
            .aria_disabled(disabled)
            .child(
                canvas(
                    move |bounds, window, _| {
                        if let Some(parents) = &parents {
                            reveal(bounds, parents, window);
                        }
                    },
                    move |bounds, _, window, cx| {
                        #[cfg(target_os = "linux")]
                        measured.set(bounds);
                        #[cfg(target_family = "wasm")]
                        let _ = cx;
                        #[cfg(target_family = "wasm")]
                        crate::platform::attach(order, &hook, bounds, window.content_mask().bounds);
                        #[cfg(target_os = "linux")]
                        if hook.focus.is_focused(window)
                            && matches!(hook.kind, Kind::Text | Kind::Number)
                        {
                            window.handle_input(
                                &hook.focus,
                                ElementInputHandler::new(bounds, view),
                                cx,
                            );
                        }
                    },
                )
                .absolute()
                .inset_0(),
            );
        match c.kind {
            Kind::Checked(on) => node = node.aria_toggled(on.into()),
            Kind::Slider(lo, hi, step) => {
                node = node
                    .aria_min_numeric_value(lo)
                    .aria_max_numeric_value(hi)
                    .aria_numeric_value(c.value.parse().unwrap_or_default())
                    .aria_numeric_value_step(step)
            }
            _ if c.label != "Owner key" => node = node.aria_value(c.value.clone()),
            _ => (),
        }
        if disabled {
            return div().flex().flex_col().flex_shrink_0().child(node);
        }
        let active = c.clone();
        node = node
            .track_focus(&focus)
            .cursor_pointer()
            .hover(|s| s.border_color(rgb(INK)))
            .focus(|s| s.border_2().border_color(rgb(AMBER)));
        #[cfg(target_os = "linux")]
        if let Kind::Slider(lo, hi, step) = c.kind
            && let Action::Field(name) = c.action
        {
            let view_slider = cx.entity();
            let set = move |p: Point<Pixels>, _: &mut Window, cx: &mut App| {
                let bounds: Bounds<Pixels> = area.get();
                if bounds.size.width > px(0.) {
                    let ratio = f64::from((p.x - bounds.left()) / bounds.size.width).clamp(0., 1.);
                    let n = (lo + ((hi - lo) * ratio / step).round() * step).clamp(lo, hi);
                    view_slider.update(cx, |room, cx| {
                        room.act(Action::Set(name, slider_value(n, step)), cx)
                    });
                }
            };
            let drag = set.clone();
            node = node
                .on_mouse_down(MouseButton::Left, move |e, w, cx| set(e.position, w, cx))
                .on_mouse_move(move |e, w, cx| {
                    if e.pressed_button == Some(MouseButton::Left) {
                        drag(e.position, w, cx)
                    }
                });
        }
        let element = node.on_click(cx.listener(move |room, _, window, cx| {
            window.focus(&active.focus, cx);
            #[cfg(target_os = "linux")]
            {
                room.controls.edit.begin(&active);
                cx.notify()
            }
            if !matches!(active.kind, Kind::Slider(..))
                && let Some(a) = active.activate(1)
            {
                room.act(a, cx)
            }
        }));
        div().flex_shrink_0().flex().flex_col().child(element)
    }
}
impl Room {
    pub fn key_down(&mut self, e: &KeyDownEvent, w: &mut Window, cx: &mut Context<Self>) {
        let k = &e.keystroke;
        #[cfg(target_os = "linux")]
        if k.modifiers.control && k.key == "o" && !self.project.id.is_empty() {
            use crate::app::Sheet;
            match self.sheet {
                None => self.act(Action::Sheet(Sheet::Import), cx),
                Some(Sheet::Import | Sheet::Reference) => self.act(Action::Pick, cx),
                _ => return,
            }
            cx.stop_propagation();
            return;
        }
        if k.key == "tab" {
            if k.modifiers.shift {
                w.focus_prev(cx)
            } else {
                w.focus_next(cx)
            }
            cx.stop_propagation();
            cx.notify();
            return;
        }
        if k.key == "escape" {
            if self.sheet.is_some() {
                self.act(Action::Close, cx)
            } else if let Some(root) = &self.controls.root {
                w.focus(root, cx)
            }
            return;
        }
        let control = self
            .controls
            .list
            .borrow()
            .iter()
            .find(|c| c.focus.is_focused(w))
            .cloned();
        if let Some(c) = control {
            if matches!(c.kind, Kind::Text | Kind::Number) {
                #[cfg(target_os = "linux")]
                self.edit_key(c, k, w, cx);
                return;
            }
            let dir = match k.key.as_str() {
                "enter" | "space" => 1,
                "left" | "down" if matches!(c.kind, Kind::Options(_) | Kind::Slider(..)) => -1,
                "right" | "up" if matches!(c.kind, Kind::Options(_) | Kind::Slider(..)) => 1,
                _ => 0,
            };
            if dir != 0
                && let Some(a) = c.activate(dir)
            {
                self.act(a, cx);
                return;
            }
        }
        if self.sheet.is_none() && self.shot().is_some() {
            let step = if k.modifiers.shift { 10 } else { 1 };
            match k.key.as_str() {
                "left" => self.act(Action::Step(-step), cx),
                "right" => self.act(Action::Step(step), cx),
                "space" => self.act(Action::Play, cx),
                _ => (),
            }
        }
    }
}

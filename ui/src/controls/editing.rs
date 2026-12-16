use super::*;
use std::ops::Range;

#[derive(Default)]
pub struct Editor {
    name: &'static str,
    text: String,
    selection: Range<usize>,
    marked: Option<Range<usize>>,
}
fn bytes(s: &str, i: usize) -> usize {
    let mut units = 0;
    for (pos, c) in s.char_indices() {
        units += c.len_utf16();
        if units > i {
            return pos;
        }
    }
    s.len()
}
impl Editor {
    pub fn begin(&mut self, c: &Control) {
        let Action::Field(name) = c.action else {
            *self = Self::default();
            return;
        };
        let n = c.value.encode_utf16().count();
        *self = Self {
            name,
            text: c.value.clone(),
            selection: if matches!(c.kind, Kind::Number) {
                0..n
            } else {
                n..n
            },
            marked: None,
        };
    }
    pub fn sync(&mut self, c: &Control) -> bool {
        if self.name == c.label
            && (self.text == c.value || self.text.is_empty() && matches!(c.kind, Kind::Number))
        {
            return false;
        }
        self.begin(c);
        true
    }
    fn range(&self, r: Range<usize>) -> Range<usize> {
        bytes(&self.text, r.start)..bytes(&self.text, r.end)
    }
    pub fn parts(&self) -> (&str, &str, &str) {
        let r = self.range(self.selection.clone());
        (
            &self.text[..r.start],
            &self.text[r.clone()],
            &self.text[r.end..],
        )
    }
}
impl Room {
    fn editor(&mut self, w: &Window) -> &mut Editor {
        if let Some(c) = self
            .controls
            .list
            .borrow()
            .iter()
            .find(|c| c.focus.is_focused(w))
            && self.controls.edit.name != c.label
        {
            self.controls.edit.begin(c)
        }
        &mut self.controls.edit
    }
    pub(super) fn edit_key(
        &mut self,
        c: Control,
        k: &Keystroke,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let edit = self.editor(w);
        let n = edit.text.encode_utf16().count();
        let sel = &mut edit.selection;
        let at = sel.start;
        let pos = bytes(&edit.text, at);
        let left = at.saturating_sub(
            edit.text[..pos]
                .chars()
                .next_back()
                .map_or(0, char::len_utf16),
        );
        let right = at + edit.text[pos..].chars().next().map_or(0, char::len_utf16);
        match k.key.as_str() {
            "a" if k.modifiers.control => *sel = 0..n,
            "v" if k.modifiers.control => {
                if let Some(item) = cx.read_from_clipboard() {
                    self.paste(item, w, cx)
                }
            }
            "c" | "x" if k.modifiers.control && c.label != "Owner key" => {
                let r = sel.clone();
                cx.write_to_clipboard(ClipboardItem::new_string(edit.text[edit.range(r)].into()));
                if k.key == "x" {
                    self.replace_text_in_range(None, "", w, cx)
                }
            }
            "left" => *sel = left..left,
            "right" => *sel = right..right,
            "home" => *sel = 0..0,
            "end" => *sel = n..n,
            "backspace" | "delete" => {
                if sel.start == sel.end {
                    *sel = if k.key == "backspace" {
                        left..at
                    } else {
                        at..right
                    }
                }
                self.replace_text_in_range(None, "", w, cx)
            }
            "enter" => match c.label.as_str() {
                "Owner key" => self.act(Action::Connect, cx),
                "Project name" => self.act(Action::Create, cx),
                _ => w.focus_next(cx),
            },
            _ => return,
        }
        cx.stop_propagation();
        cx.notify();
    }
}
impl EntityInputHandler for Room {
    fn text_for_range(
        &mut self,
        r: Range<usize>,
        _: &mut Option<Range<usize>>,
        w: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<String> {
        let e = self.editor(w);
        if e.name == "Owner key" {
            return None;
        }
        Some(e.text.get(e.range(r))?.into())
    }
    fn selected_text_range(
        &mut self,
        _: bool,
        w: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.editor(w).selection.clone(),
            reversed: false,
        })
    }
    fn marked_text_range(&self, _: &mut Window, _: &mut Context<Self>) -> Option<Range<usize>> {
        self.controls.edit.marked.clone()
    }
    fn unmark_text(&mut self, _: &mut Window, _: &mut Context<Self>) {
        self.controls.edit.marked = None;
    }
    fn replace_text_in_range(
        &mut self,
        r: Option<Range<usize>>,
        s: &str,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let e = self.editor(w);
        let r = r.or(e.marked.take()).unwrap_or_else(|| e.selection.clone());
        let end = r.start + s.encode_utf16().count();
        e.text.replace_range(e.range(r), s);
        e.selection = end..end;
        let action = Action::Set(e.name, e.text.clone());
        self.act(action, cx);
    }
    fn replace_and_mark_text_in_range(
        &mut self,
        r: Option<Range<usize>>,
        s: &str,
        selection: Option<Range<usize>>,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.replace_text_in_range(r, s, w, cx);
        let e = &mut self.controls.edit;
        let end = e.selection.end;
        let a = end - s.encode_utf16().count();
        if !s.is_empty() {
            e.marked = Some(a..end)
        }
        if let Some(r) = selection {
            e.selection = a + r.start..a + r.end
        }
    }
    fn bounds_for_range(
        &mut self,
        _: Range<usize>,
        b: Bounds<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        Some(b)
    }
    fn character_index_for_point(
        &mut self,
        _: Point<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<usize> {
        None
    }
}

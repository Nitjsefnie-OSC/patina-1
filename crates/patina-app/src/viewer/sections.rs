//! Going through a stack: the slide on screen is one section of a series
//! through the same tissue, and the control under it opens the others, with the
//! view and the display settings kept.

use patina_catalog::stacks::{self, Stack};

use super::*;

impl State {
    /// The stack the open slide is a section of, and where in it.
    pub(super) fn stack(&self) -> Option<(&'static Stack, usize)> {
        stacks::find(self.slide.as_ref()?.uri.as_deref()?)
    }

    pub(super) fn stack_json(&self) -> Value {
        let Some((s, place)) = self.stack() else {
            return Value::Null;
        };
        serde_json::json!({
            "name": s.name,
            "section": s.number(place),
            "place": place + 1,
            "sections": s.len(),
            "first": s.number(0),
            "last": s.number(s.len() - 1),
        })
    }

    /// Why the open slide has no section before it (`next` false) or after
    /// it to go to.
    pub(super) fn why_no_section(&self, next: bool) -> Option<String> {
        let Some((s, place)) = self.stack() else {
            return Some("The open slide is not a section of a stack".into());
        };
        match next {
            false if place == 0 => Some("This is the first section of the stack".into()),
            true if place + 1 == s.len() => Some("This is the last section of the stack".into()),
            _ => None,
        }
    }

    /// `catalog.section`: open another section of the open slide's stack,
    /// by its number or by how many to move.
    pub(super) fn go_to_section(&mut self, args: &Value) -> Result<Value, String> {
        let (s, here) = self
            .stack()
            .ok_or("the open slide is not a section of a stack")?;
        let to = match (args["number"].as_u64(), args["step"].as_i64()) {
            (Some(_), Some(_)) => return Err("give number or step, not both".into()),
            (Some(n), None) => u32::try_from(n)
                .ok()
                .and_then(|n| s.place(n))
                .ok_or_else(|| {
                    let (a, b) = (s.number(0), s.number(s.len() - 1));
                    let gaps = if s.has_gaps() { ", with gaps" } else { "" };
                    format!(
                        "{} has no section {n}: they run from {a} to {b}{gaps}",
                        s.name
                    )
                })?,
            (None, Some(d)) => {
                (here as i64).saturating_add(d).clamp(0, s.len() as i64 - 1) as usize
            }
            (None, None) => return Err("give number or step".into()),
        };
        if to != here {
            self.open_section(&s.url(to))?;
        }
        Ok(self.state_json())
    }

    fn open_section(&mut self, url: &str) -> Result<(), String> {
        let was = self.slide.as_ref().map(|o| {
            let size = (o.info().width(), o.info().height());
            // An automatic range is kept too, so that the sections can be
            // compared.
            let ranged = o.displays_edited || o.stats.is_some();
            (size, o.viewport, o.displays.clone(), ranged)
        });
        self.notice = None;
        self.open_from_catalog(url);
        self.take_error()?;
        let (Some(s), Some((size, viewport, displays, ranged))) = (&mut self.slide, was) else {
            return Ok(());
        };
        if size == (s.info().width(), s.info().height()) {
            s.viewport = viewport;
        }
        if ranged && displays.len() == s.displays.len() && !displays.is_empty() {
            s.set_displays(displays);
            s.displays_edited = true;
        }
        Ok(())
    }
}

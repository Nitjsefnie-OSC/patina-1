//! Shared by `gated` and `gated_synapse`: a small web server to stand in for
//! a publisher's site, and driving the window that connects an account.

use std::io::{Read, Write};
use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use patina_app::{Source, ViewerApp};
use serde_json::Value;

pub fn serve(answer: impl Fn(&str, &str) -> Vec<u8> + Send + Sync + 'static) -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let answer = Arc::new(answer);
    std::thread::spawn(move || {
        for s in listener.incoming() {
            let Ok(mut s) = s else { continue };
            let answer = answer.clone();
            std::thread::spawn(move || {
                let mut req = Vec::new();
                let mut b = [0u8; 1024];
                while !req.windows(4).any(|w| w == b"\r\n\r\n") {
                    match s.read(&mut b) {
                        Ok(n) if n > 0 => req.extend_from_slice(&b[..n]),
                        _ => return,
                    }
                }
                let req = String::from_utf8_lossy(&req).into_owned();
                let path = req.split(' ').nth(1).unwrap_or_default().to_owned();
                let _ = s.write_all(&answer(&path, &req));
            });
        }
    });
    url
}

pub fn header(req: &str, name: &str) -> String {
    req.lines()
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.trim().to_owned())
        .unwrap_or_default()
}

pub fn reply(status: &str, headers: &str, body: &[u8]) -> Vec<u8> {
    let mut out = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n",
        body.len()
    )
    .into_bytes();
    out.extend_from_slice(body);
    out
}

pub fn settle(h: &mut Harness<'_, ViewerApp>) {
    for _ in 0..6_000 {
        h.step();
        if h.state().is_settled() && !h.state().automation_busy() {
            h.run_steps(4);
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("viewer did not settle: {}", h.state().state_json());
}

/// Step until the window says `text`.
pub fn wait_for(h: &mut Harness<'_, ViewerApp>, text: &str) {
    for _ in 0..2_000 {
        h.step();
        if h.query_all_by_label_contains(text).next().is_some() {
            h.run_steps(2);
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("the window never said {text:?}");
}

pub fn call(h: &mut Harness<'_, ViewerApp>, id: &str, args: Value) -> Result<Value, String> {
    h.state_mut().invoke(id, &args, Source::Agent)
}

pub fn shot(h: &mut Harness<'_, ViewerApp>, name: &str) {
    if let Some(out) = std::env::var_os("PATINA_SCREENSHOT_DIR").map(std::path::PathBuf::from) {
        std::fs::create_dir_all(&out).unwrap();
        h.render().unwrap().save(out.join(name)).unwrap();
    }
}

pub fn paste(h: &mut Harness<'_, ViewerApp>, text: &str) {
    h.get_by_label("Access token").focus();
    h.run_steps(2);
    h.event(egui::Event::Paste(text.to_owned()));
    h.run_steps(2);
    h.get_by_label("Connect").click();
}

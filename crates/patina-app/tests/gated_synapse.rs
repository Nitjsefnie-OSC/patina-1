//! A dataset on Synapse, against a stand-in for it: connecting an account in
//! the window, what each refusal says, streaming a slide, and where the
//! token goes. `gated` does the same for Hugging Face.
//!
//! The dataset is a real entry, with every file standing in for the same small
//! slide. One test, because the account and the stand-in's address are the whole
//! program's. The settings folder is not the person's own, so the keychain
//! is left alone. `PATINA_SCREENSHOT_DIR` saves the card in each state.

mod common;
#[path = "common/site.rs"]
mod site;

use std::sync::{Arc, Mutex};

use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use patina_app::{StartOptions, ViewerApp};
use patina_slide::accounts::Site;
use serde_json::json;
use site::{call, header, paste, reply, serve, settle, shot, wait_for};

const TOKEN: &str = "standInSynapseToken";

/// What the account may do, and what the servers were asked.
#[derive(Default)]
struct World {
    allowed: bool,
    /// Signed addresses given out before this one have run out.
    signed: u32,
    /// Path and `authorization` of each request to Synapse.
    synapse: Vec<(String, String)>,
    /// `authorization` of each request to the file host.
    files: Vec<String>,
}

type Shared = Arc<Mutex<World>>;

/// Synapse, which knows accounts, and the file host it gives addresses on.
fn stand_in(slide: Vec<u8>, w: &Shared) -> String {
    let size = slide.len();
    // New each run, so that the disk cache holds nothing of it.
    let etag = format!(
        "ETag: \"{}\"\r\n",
        std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos()
    );
    let seen = w.clone();
    let files = serve(move |path, req| {
        let mut w = seen.lock().unwrap();
        w.files.push(header(req, "authorization"));
        if path != format!("/blob?signed={}", w.signed) {
            return reply("403 Forbidden", "", b"expired");
        }
        let range = header(req, "range");
        let Some((from, to)) = range.strip_prefix("bytes=").and_then(|r| r.split_once('-')) else {
            return reply("200 OK", &etag, &slide);
        };
        let from: usize = from.parse().unwrap();
        let to = to.parse().unwrap_or(size - 1).min(size - 1);
        reply(
            "206 Partial Content",
            &format!("{etag}Content-Range: bytes {from}-{to}/{size}\r\n"),
            &slide[from..=to],
        )
    });
    let seen = w.clone();
    serve(move |path, req| {
        let mut w = seen.lock().unwrap();
        let auth = header(req, "authorization");
        w.synapse.push((path.to_owned(), auth.clone()));
        if !auth.is_empty() && auth != format!("Bearer {TOKEN}") {
            return reply("401 Unauthorized", "", br#"{"reason":"invalid token"}"#);
        }
        let file = path.starts_with("/repo/v1/entity/syn")
            && path.ends_with("/version/1/file?redirect=false");
        match path {
            "/repo/v1/userProfile" => {
                let name = if auth.is_empty() {
                    "anonymous"
                } else {
                    "reader-1"
                };
                let profile = json!({"userName": name}).to_string();
                reply("200 OK", "", profile.as_bytes())
            }
            _ if file && (auth.is_empty() || !w.allowed) => reply(
                "403 Forbidden",
                "",
                br#"{"reason":"You lack DOWNLOAD access to the requested entity."}"#,
            ),
            _ if file => {
                let to = format!("{files}/blob?signed={}", w.signed);
                reply("200 OK", "", to.as_bytes())
            }
            _ => reply("404 Not Found", "", br#"{"reason":"does not exist"}"#),
        }
    })
}

/// A stack's middle section opens, and the control under it goes to the
/// others with the view kept.
fn a_stack_is_gone_through(h: &mut Harness<'_, ViewerApp>) {
    let at = |h: &Harness<'_, ViewerApp>| h.state().state_json()["stack"]["section"].clone();
    assert!(h.state().state_json()["stack"].is_null());
    let e = call(h, "catalog.next-section", json!({})).unwrap_err();
    assert!(e.contains("not a section of a stack"), "{e}");

    let slide = json!({"id": "htan-em-stacks", "slide": "HTA9_1_35_3DEM_1263"});
    call(h, "catalog.open", slide).unwrap();
    settle(h);
    call(h, "go.viewer", json!({})).unwrap();
    settle(h);
    shot(h, "synapse-4-stack.png");
    wait_for(h, "Section 1,263 of 2,525");
    let st = h.state().state_json();
    assert_eq!(st["stack"]["name"], "HTA9_1_35", "{st}");
    call(h, "view.set", json!({"center": [200, 120], "zoom": 6.0})).unwrap();
    settle(h);
    let view = |h: &Harness<'_, ViewerApp>| {
        let st = h.state().state_json();
        (st["center"].clone(), st["zoom"].clone())
    };
    let before = view(h);

    h.get_by_label("Next section").click();
    settle(h);
    assert_eq!(at(h), 1264);
    assert_eq!(view(h), before, "the place and zoom stay");
    h.key_press(egui::Key::OpenBracket);
    settle(h);
    assert_eq!(at(h), 1263);

    let e = call(h, "catalog.section", json!({"number": 2526})).unwrap_err();
    assert!(e.contains("run from 1 to 2525"), "{e}");
    assert!(call(h, "catalog.section", json!({})).is_err());
    call(h, "catalog.section", json!({"number": 2520})).unwrap();
    call(h, "catalog.section", json!({"step": 40})).unwrap();
    settle(h);
    assert_eq!(at(h), 2525);
    assert!(
        h.get_by_label("Next section")
            .accesskit_node()
            .is_disabled()
    );
    let e = call(h, "catalog.next-section", json!({})).unwrap_err();
    assert!(e.contains("last section"), "{e}");
}

#[test]
fn a_person_connects_their_synapse_account() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config");
    std::fs::create_dir_all(&config).unwrap();
    let file = dir.path().join("slide.tif");
    let mut page = patina_phi::synth::Page::grey(512, 256, Vec::new());
    page.tile = Some(256);
    patina_phi::synth::write_tiff(&file, &[page]).unwrap();
    let slide = std::fs::read(&file).unwrap();
    let w = Shared::default();
    patina_slide::synapse::use_endpoint(&stand_in(slide, &w));

    let options = StartOptions {
        config_dir: Some(config.clone()),
        ..Default::default()
    };
    let mut h = Harness::builder()
        .with_size(egui::vec2(1280.0, 800.0))
        .with_pixels_per_point(1.0)
        .wgpu_setup(common::shared_gpu())
        .build_eframe(move |cc| ViewerApp::new(cc, options));
    settle(&mut h);

    // The list of slides needs no account; the slides do.
    call(&mut h, "catalog.browse", json!({"id": "htan-em-overviews"})).unwrap();
    wait_for(&mut h, "needs your own Synapse account");
    wait_for(&mut h, "HTA9_1_22_FULLmap");
    h.get_by_label("See a file on Synapse");
    h.get_by_label("Create a token");
    shot(&mut h, "synapse-1-no-account.png");
    let open = |h: &Harness<'_, ViewerApp>| {
        h.query_all_by_label("Open")
            .any(|n| !n.accesskit_node().is_disabled())
    };
    assert!(!open(&h), "Open waits for access");
    let said = call(&mut h, "catalog.access", json!({"id": "htan-em-overviews"})).unwrap();
    assert_eq!(said["access"], "no-token", "{said}");
    let e = call(
        &mut h,
        "catalog.add-to-project",
        json!({"id": "htan-em-overviews"}),
    )
    .unwrap_err();
    assert!(e.contains("synapse.org/Synapse:syn31805074.1"), "{e}");

    // A mistyped token is not kept.
    paste(&mut h, "wrong");
    wait_for(&mut h, "does not accept the token");
    assert!(patina_app::own_account::current(Site::Synapse).is_none());

    // The right one, on an account that may not have the file.
    paste(&mut h, TOKEN);
    wait_for(&mut h, "may not download this dataset");
    wait_for(&mut h, "Connected as reader-1, until you close Patina.");
    shot(&mut h, "synapse-2-refused.png");
    assert!(!open(&h));

    w.lock().unwrap().allowed = true;
    h.get_by_label("Check again").click();
    wait_for(&mut h, "You have access to this dataset.");
    shot(&mut h, "synapse-3-access.png");
    assert!(open(&h));
    assert!(patina_app::own_account::current(Site::HuggingFace).is_none());

    // Agents learn that there is access, not whose it is.
    let said = call(&mut h, "catalog.access", json!({"id": "htan-em-overviews"})).unwrap();
    assert_eq!(said["access"], "granted", "{said}");
    assert!(!said.to_string().contains("reader-1"), "{said}");

    // It streams, and a signed address that ran out is asked for again.
    let source =
        patina_slide::HttpSource::open("synapse://syn31778960.1/HTA9_1_22_FULLmap.ome.tif")
            .unwrap();
    w.lock().unwrap().signed += 1;
    use patina_slide::ByteSource as _;
    let head = source.read_at(0, 2).unwrap();
    assert!(head == b"II" || head == b"MM");
    let added = call(
        &mut h,
        "catalog.add-to-project",
        json!({"id": "htan-em-overviews", "slides": ["HTA9_1_22_FULLmap"]}),
    )
    .unwrap();
    assert_eq!(added["added"], 1, "{added}");
    call(
        &mut h,
        "catalog.open",
        json!({"id": "htan-em-overviews", "slide": "HTA9_1_22_FULLmap"}),
    )
    .unwrap();
    settle(&mut h);
    let st = h.state().state_json();
    assert_eq!(st["width"], 512, "{st}");
    assert!(!st.to_string().contains("signed="), "{st}");

    a_stack_is_gone_through(&mut h);

    // The token went to Synapse alone, and into no file.
    let w = w.lock().unwrap();
    assert!(!w.files.is_empty());
    assert!(w.files.iter().all(String::is_empty), "{:?}", w.files);
    assert!(w.synapse.iter().any(|(_, a)| a.contains(TOKEN)));
    let mut dirs = vec![dir.path().to_path_buf()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(d).unwrap().flatten() {
            if e.path().is_dir() {
                dirs.push(e.path());
            } else if let Ok(b) = std::fs::read(e.path()) {
                for secret in [TOKEN, "signed="] {
                    assert!(
                        !b.windows(secret.len()).any(|x| x == secret.as_bytes()),
                        "{secret} in {}",
                        e.path().display()
                    );
                }
            }
        }
    }
}

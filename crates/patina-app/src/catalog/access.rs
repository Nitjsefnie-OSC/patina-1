//! Datasets whose publisher asks each person to accept terms first: the card
//! on the dataset's page where the person connects their own account, and
//! what the commands say while access is missing.

use std::collections::BTreeMap;
use std::sync::mpsc::{Receiver, channel};

use patina_api::{Value, json};
use patina_catalog::Entry;
use patina_slide::accounts::{Access, Site, Token};

use crate::own_account::{self, From};

/// What a check found.
struct Found {
    access: Access,
    /// The account's name and where its token came from.
    account: Option<(String, From)>,
}

/// The person's account and what it can read.
#[derive(Default)]
pub struct AccessPanel {
    /// The token being pasted. Cleared as soon as it is sent.
    typed: String,
    /// What was asked about ([`Entry::account`]), and the answer to come.
    asking: Option<(What, Receiver<Found>)>,
    /// What the last check of each found.
    known: BTreeMap<What, Access>,
    accounts: BTreeMap<Site, (String, From)>,
}

/// Where a dataset is, and what is asked there.
type What = (Site, String);

/// What is said of a source that wants a sign-in Patina does not have.
const UNSUPPORTED: &str = "Its source asks for a sign-in that Patina does not support yet.";

/// Ask whether the person's token can read `what`. Goes to the network.
fn look((site, what): &What) -> Found {
    let Some((token, from)) = own_account::current(*site) else {
        return Found {
            access: Access::NoToken,
            account: None,
        };
    };
    match site.who(&token) {
        Ok(name) => Found {
            access: site.check_access(what, Some(&token)),
            account: Some((name, from)),
        },
        Err(access) => Found {
            access,
            account: None,
        },
    }
}

impl AccessPanel {
    /// Whether the dataset's files can be read, as far as is known.
    pub fn granted(&self, e: &Entry) -> bool {
        !e.needs_account()
            || e.account()
                .is_some_and(|w| self.known.get(&w) == Some(&Access::Granted))
    }

    fn ask(&mut self, what: &What, how: impl FnOnce(&What) -> Found + Send + 'static) {
        let (tx, rx) = channel();
        let of = what.clone();
        std::thread::spawn(move || {
            let _ = tx.send(how(&of));
        });
        self.asking = Some((what.clone(), rx));
    }

    fn poll(&mut self) {
        let Some((what, rx)) = &self.asking else {
            return;
        };
        let found = match rx.try_recv() {
            Ok(f) => f,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Found {
                access: Access::Unknown("the check stopped".into()),
                account: None,
            },
        };
        self.known.insert(what.clone(), found.access);
        match found.account {
            Some(a) => self.accounts.insert(what.0, a),
            None => self.accounts.remove(&what.0),
        };
        self.asking = None;
    }

    /// Try the pasted token, and keep it only if the site knows it.
    fn connect(&mut self, what: &What) {
        let typed = std::mem::take(&mut self.typed);
        let Some(token) = Token::new(&typed) else {
            return;
        };
        self.known.clear();
        self.ask(what, move |(site, what)| match site.who(&token) {
            Ok(name) => {
                let access = site.check_access(what, Some(&token));
                Found {
                    access,
                    account: Some((name, own_account::connect(*site, token))),
                }
            }
            Err(access) => Found {
                access,
                account: None,
            },
        });
    }

    fn disconnect(&mut self, what: &What) {
        self.known.clear();
        self.accounts.remove(&what.0);
        self.ask(what, |what| {
            own_account::disconnect(what.0);
            look(what)
        });
    }
}

/// The card on a dataset's page: whether the person has access, and the
/// steps to it.
pub fn card(ui: &mut egui::Ui, panel: &mut AccessPanel, e: &Entry) {
    let Some(what) = e.account() else {
        ui.label(UNSUPPORTED);
        return;
    };
    let site = what.0;
    panel.poll();
    if panel.asking.is_none() && !panel.known.contains_key(&what) {
        panel.ask(&what, look);
    }
    if panel.asking.is_some() {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(200));
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label("Checking your access to this dataset…");
        });
        return;
    }
    let access = panel.known.get(&what).cloned().unwrap_or(Access::NoToken);
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        if access == Access::Granted {
            ui.horizontal_wrapped(|ui| {
                ui.label(site.message(&access));
                account_line(ui, panel, &what);
            });
            return;
        }
        ui.label(egui::RichText::new("Needs access").strong());
        ui.label(site.message(&access));
        let connected = panel.accounts.contains_key(&site);
        ui.horizontal_wrapped(|ui| {
            ui.hyperlink_to(
                match site {
                    Site::HuggingFace => "Read and accept the terms",
                    Site::Synapse => "See a file on Synapse",
                },
                e.terms_url(),
            );
            if !connected || access == Access::TokenTooNarrow {
                ui.label("·");
                ui.hyperlink_to("Create a token", site.new_token_page());
            }
            if connected || matches!(access, Access::Unknown(_)) {
                if ui.button("Check again").clicked() {
                    panel.known.remove(&what);
                }
                account_line(ui, panel, &what);
            }
        });
        if !connected || access == Access::TokenTooNarrow {
            ui.horizontal_wrapped(|ui| {
                let l = ui.label("Access token");
                let field = ui
                    .add(
                        egui::TextEdit::singleline(&mut panel.typed)
                            .password(true)
                            .hint_text(match site {
                                Site::HuggingFace => "hf_…",
                                Site::Synapse => "Allows View and Download",
                            })
                            .desired_width(280.0_f32.min(ui.available_width())),
                    )
                    .labelled_by(l.id);
                let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let ready = !panel.typed.trim().is_empty();
                let pressed = ui
                    .add_enabled(ready, egui::Button::new("Connect"))
                    .clicked();
                if ready && (pressed || enter) {
                    panel.connect(&what);
                }
            });
        }
        ui.label(
            egui::RichText::new(format!(
                "{}Patina sends the token only to {}, and keeps it in this computer's keychain, or until you close Patina if there is none.",
                match site {
                    Site::HuggingFace => "Hugging Face may give your username and email address to the dataset's owners when you accept. ",
                    Site::Synapse => "",
                },
                site.name()
            ))
            .small()
            .weak(),
        );
    });
}

/// "Connected as …" with Disconnect.
fn account_line(ui: &mut egui::Ui, panel: &mut AccessPanel, what: &What) {
    let site = what.0;
    let Some((name, from)) = panel.accounts.get(&site).cloned() else {
        return;
    };
    ui.label(
        egui::RichText::new(match from {
            From::Keychain => format!("Connected as {name}."),
            From::Session => format!("Connected as {name}, until you close Patina."),
            From::Environment => {
                format!(
                    "Connected as {name}, with the token in {}.",
                    site.variable()
                )
            }
        })
        .weak(),
    );
    if from != From::Environment
        && ui
            .button("Disconnect")
            .on_hover_text(format!(
                "Forget the token on this computer. To cancel it, delete it on {}.",
                site.name()
            ))
            .clicked()
    {
        panel.disconnect(what);
    }
}

/// `catalog.access`: whether the person can read the dataset. Says neither
/// who they are nor anything of the token.
pub fn access_json(e: &Entry) -> Value {
    if !e.needs_account() {
        return json!({"id": e.id, "needs_account": false, "access": "granted"});
    }
    let Some(what) = e.account() else {
        return json!({"id": e.id, "needs_account": true, "access": "unsupported", "message": UNSUPPORTED});
    };
    let access = look(&what).access;
    let next = match what.0 {
        Site::HuggingFace => {
            "The person does this themselves: they accept the terms on terms_url, then connect their account on the dataset's page in the Data catalog window (catalog.browse with this id). Do not accept terms for them, and do not ask for their token."
        }
        Site::Synapse => {
            "The person does this themselves: they make a free account on Synapse, then connect it on the dataset's page in the Data catalog window (catalog.browse with this id). Do not make the account for them, and do not ask for their token."
        }
    };
    json!({
        "id": e.id,
        "needs_account": true,
        "access": access.key(),
        "message": what.0.message(&access),
        "terms_url": e.terms_url(),
        "next": (access != Access::Granted).then_some(next),
    })
}

/// Nothing, or why the dataset's slides cannot be read or go where asked.
/// `server`: they are going to a server, and whether each person connects
/// their own account there.
pub fn need_access(e: &Entry, server: Option<bool>) -> Result<(), String> {
    if !e.needs_account() {
        return Ok(());
    }
    if let Some(why) = server.and_then(|own_accounts| e.server_refusal(own_accounts)) {
        return Err(why);
    }
    let Some(what) = e.account() else {
        return Err(format!("{}: {UNSUPPORTED}", e.id));
    };
    match look(&what).access {
        Access::Granted => Ok(()),
        a => Err(format!(
            "{}: {} {}",
            e.id,
            what.0.message(&a),
            e.terms_url()
        )),
    }
}

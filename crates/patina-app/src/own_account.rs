//! The person's own accounts at the places that ask for one: Hugging Face and
//! Synapse ([`Site`]).
//!
//! Patina keeps an access token, never a password. It lives in the operating
//! system's credential store (the Mac's keychain); where there is none, it is
//! held until Patina closes and is written nowhere. `HF_TOKEN` and
//! `SYNAPSE_AUTH_TOKEN` are read when no token was connected here, as each
//! place's own tools do.
//!
//! Only programs one person runs for themselves call [`start`]: the desktop
//! app and `patina catalog`. A server never does.

use std::sync::{Mutex, MutexGuard, PoisonError};

use patina_slide::accounts::{Site, Token};

/// What the credential store calls the token, beside [`Site::home`].
const KEPT_AS: &str = "access token";

/// Where the token in use came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum From {
    /// The credential store.
    Keychain,
    /// Connected now, with nowhere to keep it.
    Session,
    /// [`Site::variable`].
    Environment,
}

struct Held {
    /// The store has been asked.
    asked: bool,
    token: Option<(Token, From)>,
}

struct State {
    /// Whether to use the credential store: only with the person's own
    /// settings folder, so that tests leave it alone.
    keychain: bool,
    /// In the order of [`Site::ALL`].
    held: [Held; Site::ALL.len()],
}

static STATE: Mutex<State> = Mutex::new(State {
    keychain: false,
    held: [const {
        Held {
            asked: false,
            token: None,
        }
    }; Site::ALL.len()],
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Read datasets that need an account with this person's tokens from now on.
pub fn start(keychain: bool) {
    state().keychain |= keychain;
    for site in Site::ALL {
        site.use_account(move || current(site).map(|(t, _)| t));
    }
}

/// The token in use and where it came from. The first call may wait for the
/// credential store, so not from the window's own thread.
pub fn current(site: Site) -> Option<(Token, From)> {
    let mut s = state();
    let keychain = s.keychain;
    let held = &mut s.held[site as usize];
    if !held.asked {
        held.asked = true;
        if keychain
            && let Some(t) =
                crate::keychain::load(site.home(), KEPT_AS).and_then(|t| Token::new(&t))
        {
            held.token = Some((t, From::Keychain));
        }
    }
    held.token.clone().or_else(|| {
        let t = Token::new(&std::env::var(site.variable()).ok()?)?;
        Some((t, From::Environment))
    })
}

/// Use `token` from now on, and keep it if there is somewhere safe to.
pub fn connect(site: Site, token: Token) -> From {
    let mut s = state();
    let from = if s.keychain && crate::keychain::save(site.home(), KEPT_AS, token.secret()) {
        From::Keychain
    } else {
        From::Session
    };
    s.held[site as usize] = Held {
        asked: true,
        token: Some((token, from)),
    };
    from
}

/// Forget the token, here and in the credential store.
pub fn disconnect(site: Site) {
    let mut s = state();
    if s.keychain {
        crate::keychain::delete(site.home(), KEPT_AS);
    }
    s.held[site as usize] = Held {
        asked: true,
        token: None,
    };
}

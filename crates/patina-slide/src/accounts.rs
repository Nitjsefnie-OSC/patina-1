//! The places whose files a person reads with their own account: Hugging Face
//! ([`crate::hf`]) and Synapse ([`crate::synapse`]).
//!
//! Both work alike. An access token proves who is asking, the place answers
//! with a signed address for the file, and the bytes come from there. The
//! token goes to the place it belongs to and nowhere else.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use patina_core::{PatinaError, Result};

pub use crate::hf::{Access, Account, Place, Token};
use crate::stream::{Fetcher, HttpFetcher};
use crate::{hf, synapse};

/// A place where a person has an account of their own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Site {
    HuggingFace,
    Synapse,
}

impl Site {
    pub const ALL: [Self; 2] = [Self::HuggingFace, Self::Synapse];

    /// The place a file's address belongs to, if it needs an account.
    pub fn of(url: &str) -> Option<Self> {
        if hf::is_hf_url(url) {
            Some(Self::HuggingFace)
        } else if synapse::is_synapse_url(url) {
            Some(Self::Synapse)
        } else {
            None
        }
    }

    /// Its name, for people.
    pub fn name(self) -> &'static str {
        match self {
            Self::HuggingFace => "Hugging Face",
            Self::Synapse => "Synapse",
        }
    }

    /// Its site, which also names its token in the credential store.
    pub fn home(self) -> &'static str {
        match self {
            Self::HuggingFace => "https://huggingface.co",
            Self::Synapse => "https://www.synapse.org",
        }
    }

    /// The environment variable its own tools read a token from.
    pub fn variable(self) -> &'static str {
        match self {
            Self::HuggingFace => "HF_TOKEN",
            Self::Synapse => "SYNAPSE_AUTH_TOKEN",
        }
    }

    /// The page where a person makes a token.
    pub fn new_token_page(self) -> &'static str {
        match self {
            Self::HuggingFace => hf::NEW_TOKEN_PAGE,
            Self::Synapse => synapse::NEW_TOKEN_PAGE,
        }
    }

    /// Read its files with the token `account` gives, from now on. For
    /// programs one person runs for themselves, never for a server.
    pub fn use_account(self, account: impl Fn() -> Option<Token> + Send + Sync + 'static) {
        match self {
            Self::HuggingFace => hf::use_account(account),
            Self::Synapse => synapse::use_account(account),
        }
    }

    /// The person's token, if this program has one.
    pub fn token(self) -> Option<Token> {
        match self {
            Self::HuggingFace => hf::token(),
            Self::Synapse => synapse::token(),
        }
    }

    /// The name of the account `token` belongs to.
    pub fn who(self, token: &Token) -> std::result::Result<String, Access> {
        match self {
            Self::HuggingFace => hf::who(token),
            Self::Synapse => synapse::who(token),
        }
    }

    /// Whether `token` (none: nobody signed in) can read `what`: a dataset
    /// repository on Hugging Face, a file's address on Synapse.
    pub fn check_access(self, what: &str, token: Option<&Token>) -> Access {
        match self {
            Self::HuggingFace => hf::check_access(what, token),
            Self::Synapse => synapse::check_access(what, token),
        }
    }

    /// What `access` means here, and what the person can do about it.
    pub fn message(self, access: &Access) -> String {
        match self {
            Self::HuggingFace => access.message(),
            Self::Synapse => synapse::message(access),
        }
    }

    /// Ask for a file, as the person using this program.
    pub fn locate(self, url: &str) -> Result<Place> {
        self.locate_as(url, self.token())
    }

    fn locate_as(self, url: &str, token: Option<Token>) -> Result<Place> {
        match self {
            Self::HuggingFace => hf::locate_as(url, token),
            Self::Synapse => synapse::locate_as(url, token.as_ref()),
        }
    }

    /// When to ask for a new address: well before the last one runs out,
    /// which also notices access that was taken back.
    fn ask_again(self) -> Duration {
        match self {
            // About an hour.
            Self::HuggingFace => Duration::from_secs(20 * 60),
            // 15 minutes.
            Self::Synapse => Duration::from_secs(10 * 60),
        }
    }
}

/// Range reads of one file, asking for a new address before the last one
/// runs out.
pub(crate) struct AccountFetcher {
    site: Site,
    url: String,
    /// Whose token to use; `None`: that of the person using this program.
    account: Option<Account>,
    at: Mutex<Option<(Instant, Arc<HttpFetcher>)>>,
    etag: Mutex<Option<String>>,
}

impl AccountFetcher {
    pub(crate) fn new(site: Site, url: &str, account: Option<Account>) -> Self {
        Self {
            site,
            url: url.to_owned(),
            account,
            at: Mutex::new(None),
            etag: Mutex::new(None),
        }
    }

    /// The fetcher in use, or a new one when it is `spent` or too old.
    fn fetcher(&self, spent: Option<&Arc<HttpFetcher>>) -> Result<Arc<HttpFetcher>> {
        let mut at = self
            .at
            .lock()
            .map_err(|_| PatinaError::Backend("stream lock poisoned".into()))?;
        if let Some((since, f)) = &*at
            && since.elapsed() < self.site.ask_again()
            && spent.is_none_or(|s| !Arc::ptr_eq(s, f))
        {
            return Ok(f.clone());
        }
        let place = match &self.account {
            Some(account) => self.site.locate_as(&self.url, account())?,
            None => self.site.locate(&self.url)?,
        };
        let etag = self.etag.lock().ok().and_then(|e| e.clone());
        let f = Arc::new(
            HttpFetcher::new(&place.address)
                .named(&self.url)
                .with(place.authorization, etag),
        );
        *at = Some((Instant::now(), f.clone()));
        Ok(f)
    }
}

/// Whether a file host's refusal can mean that the signed address ran out:
/// Amazon answers 403, Google 400.
fn ran_out(e: &PatinaError) -> bool {
    let e = e.to_string();
    ["HTTP 400", "HTTP 401", "HTTP 403"]
        .iter()
        .any(|c| e.contains(c))
}

impl Fetcher for AccountFetcher {
    fn head(&self) -> Result<(u64, Option<String>)> {
        let (len, etag) = self.fetcher(None)?.head()?;
        if let Ok(mut e) = self.etag.lock() {
            // A date standing in for a missing ETag is not one to send.
            *e = etag.clone().filter(|e| !e.starts_with("modified "));
        }
        Ok((len, etag))
    }

    fn range(&self, start: u64, end: u64) -> Result<Vec<u8>> {
        let f = self.fetcher(None)?;
        match f.range(start, end) {
            // The address ran out early: once more with a new one.
            Err(e) if ran_out(&e) => self.fetcher(Some(&f))?.range(start, end),
            r => r,
        }
    }
}

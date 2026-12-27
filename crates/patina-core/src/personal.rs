//! Shapes of text that can point to a patient: dates, accession numbers,
//! MRN-like digit runs, phone numbers, e-mail addresses and US social
//! security numbers.
//!
//! The PHI check (`patina-phi`) compiles [`PATTERNS`] with its own engine
//! and adds a site's patterns. [`looks_like`] answers for one short text
//! anywhere, the browser included: a name a file or a person gave a channel
//! or a label, before an agent reads it. A name written in letters alone
//! (`Doe`) has no shape to find, so neither replaces a person's look.

use std::borrow::Cow;
use std::sync::LazyLock;

use regex_lite::Regex;

/// Each shape's kind and pattern. A group narrows the hit to the
/// identifier.
pub const PATTERNS: [(&str, &str); 8] = [
    // 2024-03-05, 2024/3/5, 20240305 (with a plausible year and month).
    (
        "date",
        r"(?x)\b(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?)?\b
           |\b(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\b",
    ),
    // 03/05/2024, 3-5-24, 05.03.2024.
    (
        "date",
        r"\b(?:0?[1-9]|[12]\d|3[01])[-/.](?:0?[1-9]|[12]\d|3[01])[-/.](?:(?:19|20)\d{2}|\d{2})\b",
    ),
    // 5 Mar 2024, March 5, 2024, 05-MAR-2024.
    (
        "date",
        r"(?ix)\b(?:\d{1,2}[\s\-]?)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?[\s\-]?(?:\d{1,2},?[\s\-]?)?(?:19|20)\d{2}\b",
    ),
    // Surgical-pathology accession numbers: S24-01234, SP-24-1234,
    // CS2401234, AB24-123456.
    (
        "accession",
        r"(?i)\b[A-Z]{1,4}-?\d{2}-\d{3,7}\b|\b[A-Z]{1,3}\d{2}-?\d{4,7}\b|\b[A-Z]{2,4}-\d{2}-\d{3,7}\b",
    ),
    // US social security numbers.
    ("ssn", r"\b\d{3}-\d{2}-\d{4}\b"),
    // Phone numbers: (617) 555-0134, 617-555-0134, +1 617 555 0134.
    (
        "phone",
        r"(?:\+\d{1,3}[\s.-]?)?\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b",
    ),
    ("email", r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    // Medical record numbers: a run of 6 to 10 digits standing alone (with
    // an optional MRN prefix).
    (
        "mrn",
        r"(?i)\bMRN[:#\s]*\d{4,12}\b|(?:^|[^\d.,])(\d{6,10})(?:$|[^\d.,])",
    ),
];

static COMPILED: LazyLock<Vec<(&str, Regex)>> = LazyLock::new(|| {
    PATTERNS
        .iter()
        .map(|(kind, re)| (*kind, Regex::new(re).expect("a pattern that parses")))
        .collect()
});

/// A number of the Gene Expression Omnibus: of a sample (`GSM9529929`) or a
/// series (`GSE311609`). They have no zero in front.
static GEO: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bGS(?:M[1-9]\d{2,7}|E[1-9]\d{2,5})\b").expect("a pattern that parses")
});

/// `text` with the numbers of the Gene Expression Omnibus crossed out by as
/// many letters, for the search with [`PATTERNS`]. They are public, and have
/// the shape of accession numbers. All else in the text stays, and so does a
/// number that goes on after a dash, dot or slash (`GSE24-01234`).
pub fn without_public_numbers(text: &str) -> Cow<'_, str> {
    let mut out = Cow::Borrowed(text);
    for m in GEO.find_iter(text) {
        let mut next = text[m.end()..].chars();
        let goes_on = next.next().is_some_and(|c| "-./".contains(c))
            && next.next().is_some_and(|c| c.is_ascii_digit());
        if !goes_on {
            out.to_mut().replace_range(m.range(), &"x".repeat(m.len()));
        }
    }
    out
}

/// What kind of patient detail a text may hold, in words (`a date`).
pub fn looks_like(text: &str) -> Option<&'static str> {
    // `_` joins words in names but is a word character to `\b`.
    let text = text.replace('_', " ");
    let text = without_public_numbers(&text);
    let (kind, _) = COMPILED.iter().find(|(_, re)| re.is_match(&text))?;
    Some(match *kind {
        "date" => "a date",
        "accession" => "an accession number",
        "ssn" => "a social security number",
        "phone" => "a phone number",
        "email" => "an e-mail address",
        _ => "a record number",
    })
}

/// The same for a channel's name. A marker's repeat number is not an
/// accession number, though `KI67-001` has the shape of one.
pub fn in_channel_name(name: &str) -> Option<&'static str> {
    let repeat = name.rsplit_once('-').is_some_and(|(marker, n)| {
        n.len() <= 3
            && n.chars().all(|c| c.is_ascii_digit())
            && crate::mapping::marker_id(marker).is_some()
    });
    if repeat { None } else { looks_like(name) }
}

/// The same for what a file records about an antibody. Catalog numbers
/// (`MA513473`) have the shape of accession and record numbers.
pub fn in_antibody(text: &str) -> Option<&'static str> {
    looks_like(text).filter(|k| !["an accession number", "a record number"].contains(k))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_names_pass_and_identifiers_do_not() {
        for n in [
            "06_CD68_Argo535",
            "KI67-001",
            "CD8-002",
            "CD320NKP46",
            "PD-L1 (AF555)",
            "",
        ] {
            assert_eq!(in_channel_name(n), None, "{n}");
        }
        assert_eq!(
            in_channel_name("CD8_S24-01234"),
            Some("an accession number")
        );
        assert_eq!(in_channel_name("S24-012"), Some("an accession number"));
        assert_eq!(in_channel_name("CD3 2024-03-05"), Some("a date"));
        assert_eq!(
            in_channel_name("PanCK MRN 0012345"),
            Some("a record number")
        );
        assert_eq!(in_antibody("Invitrogen MA513473"), None);
        assert_eq!(in_antibody("lot 03/05/2024"), Some("a date"));
    }

    #[test]
    fn numbers_of_the_gene_expression_omnibus_are_public() {
        for n in ["GSM9529929", "GSE311609", "GSM10116353_P22_cells.csv"] {
            assert_eq!(looks_like(n), None, "{n}");
        }
        let accession = Some("an accession number");
        for n in [
            // Beside one, all else is still found.
            "GSM9529929_S24-01234",
            "S24-01234 GSM9529929",
            // Not numbers it gives out.
            "GSE24-01234",
            "GSM24-01234",
            "GSM0012345",
            "GSE3116091",
            "GS2401234",
            "gsm9529929",
        ] {
            assert_eq!(looks_like(n), accession, "{n}");
        }
        assert_eq!(looks_like("GSM9529929_20240305"), Some("a date"));
        assert_eq!(looks_like("GSM9529929 12345678"), Some("a record number"));
        assert_eq!(without_public_numbers("é GSM9529929 b"), "é xxxxxxxxxx b");
    }
}

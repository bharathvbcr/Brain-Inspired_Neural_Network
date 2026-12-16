//! Compiled SOTA reference registry backed by `benchmarks/sota_registry.json`.
//!
//! Uses a strict, zero-dependency JSON parser so `binn-suite` adds no external
//! crates (preserving GC2 and offline `--locked` builds).

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use crate::contract::DomainId;

/// Embedded canonical SOTA registry JSON compiled into the binary.
pub const EMBEDDED_SOTA_REGISTRY_JSON: &str = include_str!("../../benchmarks/sota_registry.json");

/// Strongly typed identifier for an entry in [`SotaRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SotaEntryId(pub &'static str);

impl SotaEntryId {
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for SotaEntryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// One literature or instrument reference entry in [`SotaRegistry`].
#[derive(Clone, Debug, PartialEq)]
pub struct SotaEntry {
    pub id: String,
    pub domain: DomainId,
    pub method: String,
    pub metric_name: String,
    pub metric_value: f64,
    pub metric_sd: Option<f64>,
    pub citation: String,
    pub protocol_tags: Vec<String>,
    pub locality: String,
    pub source_constant: Option<String>,
}

/// Compiled registry of SOTA reference points across all six BINN priority domains.
#[derive(Clone, Debug)]
pub struct SotaRegistry {
    pub schema_version: u64,
    pub description: String,
    entries: Vec<SotaEntry>,
    index_by_id: BTreeMap<String, usize>,
}

impl SotaRegistry {
    /// Load the compile-time embedded `benchmarks/sota_registry.json`.
    pub fn load_embedded() -> Result<Self, String> {
        Self::load_from_str(EMBEDDED_SOTA_REGISTRY_JSON)
    }

    /// Load a registry from a JSON file on disk.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::load_from_str(&text)
    }

    /// Parse and validate a registry from a JSON string.
    pub fn load_from_str(json: &str) -> Result<Self, String> {
        let root = JsonParser::new(json).parse_root()?;
        let obj = root
            .as_object()
            .ok_or_else(|| "sota_registry root must be a JSON object".to_string())?;

        let schema_version =
            obj.get("schema_version")
                .and_then(JsonValue::as_f64)
                .ok_or_else(|| "missing numeric schema_version".to_string())? as u64;
        let description = obj
            .get("description")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "missing string description".to_string())?
            .to_string();
        let raw_entries = obj
            .get("entries")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "missing array entries".to_string())?;

        let mut entries = Vec::with_capacity(raw_entries.len());
        let mut index_by_id = BTreeMap::new();

        for (idx, item) in raw_entries.iter().enumerate() {
            let map = item
                .as_object()
                .ok_or_else(|| format!("entry[{idx}] must be a JSON object"))?;
            let id = req_str(map, "id", idx)?;
            let domain_str = req_str(map, "domain", idx)?;
            let domain = DomainId::from_str_id(&domain_str).ok_or_else(|| {
                format!("entry[{idx}] (`{id}`) has unknown domain `{domain_str}`")
            })?;
            let method = req_str(map, "method", idx)?;
            let metric_name = req_str(map, "metric_name", idx)?;
            let metric_value = map
                .get("metric_value")
                .and_then(JsonValue::as_f64)
                .ok_or_else(|| format!("entry[{idx}] (`{id}`) missing numeric metric_value"))?;
            if !metric_value.is_finite() {
                return Err(format!("entry[{idx}] (`{id}`) has non-finite metric_value"));
            }
            let metric_sd = match map.get("metric_sd") {
                None | Some(JsonValue::Null) => None,
                Some(JsonValue::Number(v)) if v.is_finite() => Some(*v),
                Some(_) => {
                    return Err(format!(
                        "entry[{idx}] (`{id}`) metric_sd must be a finite number or null"
                    ));
                }
            };
            let citation = req_str(map, "citation", idx)?;
            if citation.trim().is_empty() {
                return Err(format!("entry[{idx}] (`{id}`) has empty citation"));
            }
            let raw_tags = map
                .get("protocol_tags")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| format!("entry[{idx}] (`{id}`) missing array protocol_tags"))?;
            let mut protocol_tags = Vec::with_capacity(raw_tags.len());
            for tag in raw_tags {
                let s = tag.as_str().ok_or_else(|| {
                    format!("entry[{idx}] (`{id}`) protocol_tags must be strings")
                })?;
                protocol_tags.push(s.to_string());
            }
            if protocol_tags.is_empty() {
                return Err(format!("entry[{idx}] (`{id}`) must have >= 1 protocol_tag"));
            }
            let locality = req_str(map, "locality", idx)?;
            let source_constant = match map.get("source_constant") {
                None | Some(JsonValue::Null) => None,
                Some(JsonValue::String(s)) => Some(s.clone()),
                Some(_) => {
                    return Err(format!(
                        "entry[{idx}] (`{id}`) source_constant must be string or null"
                    ));
                }
            };

            if index_by_id.insert(id.clone(), entries.len()).is_some() {
                return Err(format!("duplicate SOTA entry id `{id}`"));
            }
            entries.push(SotaEntry {
                id,
                domain,
                method,
                metric_name,
                metric_value,
                metric_sd,
                citation,
                protocol_tags,
                locality,
                source_constant,
            });
        }

        // Enforce that all six priority domains are covered.
        for domain in DomainId::ALL {
            if !entries.iter().any(|e| e.domain == domain) {
                return Err(format!(
                    "sota_registry missing entries for required domain `{}`",
                    domain.as_str()
                ));
            }
        }

        Ok(Self {
            schema_version,
            description,
            entries,
            index_by_id,
        })
    }

    /// Look up a SOTA entry by its compile-time [`SotaEntryId`].
    pub fn get(&self, id: SotaEntryId) -> Option<&SotaEntry> {
        self.index_by_id.get(id.as_str()).map(|&i| &self.entries[i])
    }

    /// Look up a SOTA entry by runtime string ID.
    pub fn get_str(&self, id: &str) -> Option<&SotaEntry> {
        self.index_by_id.get(id).map(|&i| &self.entries[i])
    }

    /// Look up a SOTA entry by its `source_constant` tag (e.g. `paper_figures::FIELD_FRONTIER_LO`).
    pub fn by_source_constant(&self, constant_name: &str) -> Option<&SotaEntry> {
        self.entries
            .iter()
            .find(|e| e.source_constant.as_deref() == Some(constant_name))
    }

    /// Return all entries registered for a given domain.
    pub fn for_domain(&self, domain: DomainId) -> Vec<&SotaEntry> {
        self.entries.iter().filter(|e| e.domain == domain).collect()
    }

    /// All entries in registry order.
    pub fn entries(&self) -> &[SotaEntry] {
        &self.entries
    }
}

fn req_str(map: &BTreeMap<String, JsonValue>, key: &str, idx: usize) -> Result<String, String> {
    map.get(key)
        .and_then(JsonValue::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("entry[{idx}] missing string field `{key}`"))
}

// --- Minimal strict stdlib-only JSON parser ---------------------------------

#[derive(Debug, Clone)]
enum JsonValue {
    Null,
    Bool,
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(m) => Some(m),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn parse_root(mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let val = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!("trailing JSON bytes at offset {}", self.pos));
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool),
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(format!(
                "unexpected byte `{}` at offset {}",
                c as char, self.pos
            )),
            None => Err("unexpected EOF in JSON".to_string()),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected string key at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected `:` at offset {}", self.pos));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(format!("expected `,` or `}}` at offset {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            let val = self.parse_value()?;
            arr.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => return Err(format!("expected `,` or `]` at offset {}", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err("unterminated escape sequence".to_string());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("short unicode escape".to_string());
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| "invalid utf8 in unicode escape".to_string())?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| format!("invalid hex escape `{hex}`"))?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| format!("invalid unicode scalar {code:#x}"))?;
                            out.push(ch);
                            self.pos += 4;
                        }
                        other => {
                            return Err(format!("unsupported escape `\\{}`", other as char));
                        }
                    }
                }
                other => {
                    // Preserve multi-byte UTF-8 sequences cleanly.
                    let start = self.pos - 1;
                    if other < 0x80 {
                        out.push(other as char);
                    } else {
                        let tail = std::str::from_utf8(&self.bytes[start..])
                            .map_err(|_| format!("invalid utf8 at offset {start}"))?;
                        let ch = tail
                            .chars()
                            .next()
                            .ok_or_else(|| "unexpected utf8 eof".to_string())?;
                        out.push(ch);
                        self.pos = start + ch.len_utf8();
                    }
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid utf8 in number".to_string())?;
        let val: f64 = slice
            .parse()
            .map_err(|_| format!("invalid JSON number `{slice}` at offset {start}"))?;
        Ok(JsonValue::Number(val))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_sota_registry_loads_and_covers_all_six_domains() {
        let reg = SotaRegistry::load_embedded().expect("embedded SOTA registry must parse");
        assert_eq!(reg.schema_version, 1);
        for domain in DomainId::ALL {
            assert!(
                !reg.for_domain(domain).is_empty(),
                "domain {} must have >= 1 SOTA entry",
                domain.as_str()
            );
        }
        assert!(reg.get(SotaEntryId("shd_dcls_frontier_lo")).is_some());
        assert!(reg.get(SotaEntryId("shd_ref_etlp")).is_some());
    }
}

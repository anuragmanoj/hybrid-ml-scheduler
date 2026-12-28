//! Zero-dependency RFC 8259 JSON codec and versioned v1 scheduler wire schemas.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::domain::{
    Device, DeviceId, DeviceKind, Edge, Limits, Observation, PolicyKind, PolicyParams, RunMode,
    SchedulerError, Task, TaskId, Workload, MAX_OBSERVATIONS,
};
use crate::sim::{ActualDurations, SimResult};

const MAX_JSON_DEPTH: usize = 64;
/// Maximum number of elements allowed in a single JSON array or object during parsing.
pub const MAX_JSON_CONTAINER_ITEMS: usize = 100_000;

/// Preserves integer precision for `u64` timestamps and byte limits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JsonNum {
    UInt(u64),
    Int(i64),
    Float(f64),
}

impl JsonNum {
    pub fn as_u64(self, field: &str) -> Result<u64, SchedulerError> {
        match self {
            Self::UInt(v) => Ok(v),
            Self::Int(v) if v >= 0 => Ok(v as u64),
            _ => Err(SchedulerError::InvalidInput(format!(
                "field '{field}' must be a non-negative integer"
            ))),
        }
    }

    pub fn as_f64(self, field: &str) -> Result<f64, SchedulerError> {
        let v = match self {
            Self::UInt(n) => n as f64,
            Self::Int(n) => n as f64,
            Self::Float(n) => n,
        };
        if !v.is_finite() {
            return Err(SchedulerError::InvalidInput(format!(
                "field '{field}' must be a finite number"
            )));
        }
        Ok(v)
    }
}

/// Minimal owned JSON tree.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(JsonNum),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> SchedulerError {
        SchedulerError::InvalidInput(format!(
            "json parse error at byte {}: {}",
            self.pos,
            msg.into()
        ))
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), SchedulerError> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(self.err(format!("expected '{}'", expected as char))),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, SchedulerError> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err("maximum JSON nesting depth exceeded"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(JsonValue::Number),
            Some(_) => Err(self.err("unexpected token")),
            None => Err(self.err("unexpected end of input")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, SchedulerError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, SchedulerError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("truncated unicode escape"));
        }
        let raw = &self.bytes[self.pos..self.pos + 4];
        if !raw.iter().all(u8::is_ascii_hexdigit) {
            return Err(self.err("invalid hex escape"));
        }
        let s = std::str::from_utf8(raw).map_err(|_| self.err("invalid unicode escape"))?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| self.err("invalid hex escape"))
    }

    fn parse_string(&mut self) -> Result<String, SchedulerError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| self.err("unterminated escape"))?;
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
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(self.err("unpaired high surrogate"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid low surrogate"));
                            }
                            let cp = 0x10000
                                + (((code - 0xD800) as u32) << 10)
                                + ((low - 0xDC00) as u32);
                            out.push(char::from_u32(cp).ok_or_else(|| self.err("bad codepoint"))?);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("unpaired low surrogate"));
                        } else {
                            out.push(
                                char::from_u32(code as u32)
                                    .ok_or_else(|| self.err("invalid codepoint"))?,
                            );
                        }
                    }
                    _ => return Err(self.err("unsupported escape sequence")),
                }
            } else if b < 0x20 {
                return Err(self.err("unescaped control character in string"));
            } else {
                let ch = self.input[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("utf-8 error"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number(&mut self) -> Result<JsonNum, SchedulerError> {
        let start = self.pos;
        let negative = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("leading zero in number"));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice =
            std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| self.err("utf-8"))?;
        if is_float {
            let v = slice
                .parse::<f64>()
                .map_err(|_| self.err("invalid float literal"))?;
            if !v.is_finite() {
                return Err(self.err("non-finite float literal"));
            }
            Ok(JsonNum::Float(v))
        } else if negative {
            let v = slice
                .parse::<i64>()
                .map_err(|_| self.err("integer out of i64 range"))?;
            Ok(JsonNum::Int(v))
        } else {
            let v = slice
                .parse::<u64>()
                .map_err(|_| self.err("integer out of u64 range"))?;
            Ok(JsonNum::UInt(v))
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, SchedulerError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            if items.len() >= MAX_JSON_CONTAINER_ITEMS {
                return Err(self.err(format!(
                    "JSON array exceeds max element count {MAX_JSON_CONTAINER_ITEMS}"
                )));
            }
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, SchedulerError> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            if map.len() >= MAX_JSON_CONTAINER_ITEMS {
                return Err(self.err(format!(
                    "JSON object exceeds max entry count {MAX_JSON_CONTAINER_ITEMS}"
                )));
            }
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected object key string"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value(depth)?;
            if map.insert(key.clone(), val).is_some() {
                return Err(self.err(format!("duplicate object key {key:?}")));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }
}

/// Parses a single strict RFC 8259 JSON document with an explicit byte limit,
/// rejecting duplicate keys and trailing data.
pub fn parse_json_with_limit(input: &str, max_bytes: usize) -> Result<JsonValue, SchedulerError> {
    if input.len() > max_bytes {
        return Err(SchedulerError::InvalidInput(format!(
            "input payload {} bytes exceeds limit {max_bytes}",
            input.len()
        )));
    }
    let mut parser = Parser::new(input);
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.err("trailing characters after JSON value"));
    }
    Ok(value)
}

/// Parses a single strict RFC 8259 JSON document up to the default input byte limit,
/// rejecting duplicate keys and trailing data.
pub fn parse_json(input: &str) -> Result<JsonValue, SchedulerError> {
    parse_json_with_limit(input, Limits::default().max_input_bytes)
}

/// Escapes a string literal according to RFC 8259.
pub fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Serializes a `JsonValue` into compact JSON, rejecting non-finite floats.
pub fn to_json_string(value: &JsonValue) -> Result<String, SchedulerError> {
    fn encode(out: &mut String, value: &JsonValue) -> Result<(), SchedulerError> {
        match value {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Number(JsonNum::UInt(v)) => {
                let _ = write!(out, "{v}");
            }
            JsonValue::Number(JsonNum::Int(v)) => {
                let _ = write!(out, "{v}");
            }
            JsonValue::Number(JsonNum::Float(v)) => {
                if !v.is_finite() {
                    return Err(SchedulerError::Internal(
                        "attempted to serialize non-finite float".to_string(),
                    ));
                }
                let _ = write!(out, "{v}");
            }
            JsonValue::String(s) => write_json_string(out, s),
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    encode(out, item)?;
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_string(out, k);
                    out.push(':');
                    encode(out, v)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
    let mut out = String::new();
    encode(&mut out, value)?;
    Ok(out)
}

/// Decoded JSON v1 scheduling request.
#[derive(Clone, Debug)]
pub struct ScheduleRequest {
    pub version: u64,
    pub mode: RunMode,
    pub policy: PolicyKind,
    pub seed: u64,
    pub workload: Workload,
    pub params: PolicyParams,
    pub actual_durations: Option<ActualDurations>,
    pub observations: Vec<Observation>,
}

fn check_allowed_keys(
    obj: &BTreeMap<String, JsonValue>,
    allowed: &[&str],
    ctx: &str,
) -> Result<(), SchedulerError> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(SchedulerError::InvalidInput(format!(
                "unknown field {key:?} in {ctx}"
            )));
        }
    }
    Ok(())
}

fn req_obj<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, SchedulerError> {
    match obj.get(key) {
        Some(JsonValue::Object(m)) => Ok(m),
        Some(_) => Err(SchedulerError::InvalidInput(format!(
            "field '{key}' in {ctx} must be an object"
        ))),
        None => Err(SchedulerError::InvalidInput(format!(
            "missing required field '{key}' in {ctx}"
        ))),
    }
}

fn req_arr<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<&'a [JsonValue], SchedulerError> {
    match obj.get(key) {
        Some(JsonValue::Array(a)) => Ok(a),
        Some(_) => Err(SchedulerError::InvalidInput(format!(
            "field '{key}' in {ctx} must be an array"
        ))),
        None => Err(SchedulerError::InvalidInput(format!(
            "missing required field '{key}' in {ctx}"
        ))),
    }
}

fn req_str<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<&'a str, SchedulerError> {
    match obj.get(key) {
        Some(JsonValue::String(s)) => Ok(s),
        Some(_) => Err(SchedulerError::InvalidInput(format!(
            "field '{key}' in {ctx} must be a string"
        ))),
        None => Err(SchedulerError::InvalidInput(format!(
            "missing required field '{key}' in {ctx}"
        ))),
    }
}

fn req_u64(obj: &BTreeMap<String, JsonValue>, key: &str, ctx: &str) -> Result<u64, SchedulerError> {
    match obj.get(key) {
        Some(JsonValue::Number(n)) => n.as_u64(key),
        Some(_) => Err(SchedulerError::InvalidInput(format!(
            "field '{key}' in {ctx} must be a non-negative integer"
        ))),
        None => Err(SchedulerError::InvalidInput(format!(
            "missing required field '{key}' in {ctx}"
        ))),
    }
}

fn decode_device(val: &JsonValue) -> Result<Device, SchedulerError> {
    let obj = match val {
        JsonValue::Object(m) => m,
        _ => {
            return Err(SchedulerError::InvalidInput(
                "device entry must be an object".into(),
            ))
        }
    };
    check_allowed_keys(
        obj,
        &["id", "kind", "memory_bytes", "available_us"],
        "device",
    )?;
    Ok(Device {
        id: DeviceId(req_str(obj, "id", "device")?.to_string()),
        kind: req_str(obj, "kind", "device")?.parse::<DeviceKind>()?,
        memory_bytes: req_u64(obj, "memory_bytes", "device")?,
        available_us: req_u64(obj, "available_us", "device")?,
    })
}

fn decode_task(val: &JsonValue, limits: &Limits) -> Result<Task, SchedulerError> {
    let obj = match val {
        JsonValue::Object(m) => m,
        _ => {
            return Err(SchedulerError::InvalidInput(
                "task entry must be an object".into(),
            ))
        }
    };
    check_allowed_keys(
        obj,
        &[
            "id",
            "arrival_us",
            "memory_bytes",
            "eligible",
            "est_duration_us",
            "features",
            "parents",
        ],
        "task",
    )?;
    let eligible = req_arr(obj, "eligible", "task")?
        .iter()
        .map(|v| match v {
            JsonValue::String(s) => Ok(DeviceId(s.clone())),
            _ => Err(SchedulerError::InvalidInput(
                "eligible entry must be a string".into(),
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut est_duration_us = BTreeMap::new();
    for (k, v) in req_obj(obj, "est_duration_us", "task")? {
        let dur = match v {
            JsonValue::Number(n) => n.as_u64("est_duration_us")?,
            _ => {
                return Err(SchedulerError::InvalidInput(
                    "est_duration_us value must be an integer".into(),
                ))
            }
        };
        est_duration_us.insert(DeviceId(k.clone()), dur);
    }
    let raw_features = req_arr(obj, "features", "task")?;
    if raw_features.len() > limits.max_features {
        return Err(SchedulerError::InvalidInput(format!(
            "task feature count {} exceeds limit {}",
            raw_features.len(),
            limits.max_features
        )));
    }
    let features = raw_features
        .iter()
        .map(|v| match v {
            JsonValue::Number(n) => n.as_f64("features"),
            _ => Err(SchedulerError::InvalidInput(
                "feature entry must be a number".into(),
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let parents = req_arr(obj, "parents", "task")?
        .iter()
        .map(|v| match v {
            JsonValue::String(s) => Ok(TaskId(s.clone())),
            _ => Err(SchedulerError::InvalidInput(
                "parent entry must be a string".into(),
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Task {
        id: TaskId(req_str(obj, "id", "task")?.to_string()),
        arrival_us: req_u64(obj, "arrival_us", "task")?,
        memory_bytes: req_u64(obj, "memory_bytes", "task")?,
        eligible,
        est_duration_us,
        features,
        parents,
    })
}

fn decode_edge(val: &JsonValue) -> Result<Edge, SchedulerError> {
    let obj = match val {
        JsonValue::Object(m) => m,
        _ => {
            return Err(SchedulerError::InvalidInput(
                "edge entry must be an object".into(),
            ))
        }
    };
    check_allowed_keys(obj, &["parent", "child", "transfer_us"], "edge")?;
    Ok(Edge {
        parent: TaskId(req_str(obj, "parent", "edge")?.to_string()),
        child: TaskId(req_str(obj, "child", "edge")?.to_string()),
        transfer_us: req_u64(obj, "transfer_us", "edge")?,
    })
}

fn decode_params(val: &JsonValue) -> Result<PolicyParams, SchedulerError> {
    let obj = match val {
        JsonValue::Object(m) => m,
        _ => {
            return Err(SchedulerError::InvalidInput(
                "params must be an object".into(),
            ))
        }
    };
    check_allowed_keys(
        obj,
        &[
            "rls_alpha",
            "rls_lambda",
            "bandit_alpha",
            "bandit_beta",
            "reward_horizon_us",
        ],
        "params",
    )?;
    let mut p = PolicyParams::default();
    if let Some(JsonValue::Number(n)) = obj.get("rls_alpha") {
        p.rls_alpha = n.as_f64("rls_alpha")?;
    } else if obj.contains_key("rls_alpha") {
        return Err(SchedulerError::InvalidInput(
            "rls_alpha must be a number".into(),
        ));
    }
    if let Some(JsonValue::Number(n)) = obj.get("rls_lambda") {
        p.rls_lambda = n.as_f64("rls_lambda")?;
    } else if obj.contains_key("rls_lambda") {
        return Err(SchedulerError::InvalidInput(
            "rls_lambda must be a number".into(),
        ));
    }
    if let Some(JsonValue::Number(n)) = obj.get("bandit_alpha") {
        p.bandit_alpha = n.as_f64("bandit_alpha")?;
    } else if obj.contains_key("bandit_alpha") {
        return Err(SchedulerError::InvalidInput(
            "bandit_alpha must be a number".into(),
        ));
    }
    if let Some(JsonValue::Number(n)) = obj.get("bandit_beta") {
        p.bandit_beta = n.as_f64("bandit_beta")?;
    } else if obj.contains_key("bandit_beta") {
        return Err(SchedulerError::InvalidInput(
            "bandit_beta must be a number".into(),
        ));
    }
    if let Some(JsonValue::Number(n)) = obj.get("reward_horizon_us") {
        p.reward_horizon_us = n.as_u64("reward_horizon_us")?;
    } else if obj.contains_key("reward_horizon_us") {
        return Err(SchedulerError::InvalidInput(
            "reward_horizon_us must be an integer".into(),
        ));
    }
    Ok(p)
}

fn decode_observation(val: &JsonValue) -> Result<Observation, SchedulerError> {
    let obj = match val {
        JsonValue::Object(m) => m,
        _ => {
            return Err(SchedulerError::InvalidInput(
                "observation entry must be an object".into(),
            ))
        }
    };
    check_allowed_keys(
        obj,
        &["task_id", "device_id", "actual_us", "completed_us"],
        "observation",
    )?;
    Ok(Observation {
        task_id: TaskId(req_str(obj, "task_id", "observation")?.to_string()),
        device_id: DeviceId(req_str(obj, "device_id", "observation")?.to_string()),
        actual_us: req_u64(obj, "actual_us", "observation")?,
        completed_us: req_u64(obj, "completed_us", "observation")?,
    })
}

fn decode_actuals(val: &JsonValue) -> Result<ActualDurations, SchedulerError> {
    let obj = match val {
        JsonValue::Object(m) => m,
        _ => {
            return Err(SchedulerError::InvalidInput(
                "actual_durations must be an object".into(),
            ))
        }
    };
    let mut out = BTreeMap::new();
    for (task_key, inner) in obj {
        let dev_obj = match inner {
            JsonValue::Object(m) => m,
            _ => {
                return Err(SchedulerError::InvalidInput(
                    "actual_durations entry must be an object".into(),
                ))
            }
        };
        let mut dev_map = BTreeMap::new();
        for (dev_key, dur_val) in dev_obj {
            let dur = match dur_val {
                JsonValue::Number(n) => n.as_u64("actual_durations")?,
                _ => {
                    return Err(SchedulerError::InvalidInput(
                        "actual_durations value must be an integer".into(),
                    ))
                }
            };
            dev_map.insert(DeviceId(dev_key.clone()), dur);
        }
        out.insert(TaskId(task_key.clone()), dev_map);
    }
    Ok(out)
}

/// Decodes and structurally validates a JSON v1 scheduling request.
pub fn decode_request(raw: &str, limits: &Limits) -> Result<ScheduleRequest, SchedulerError> {
    if raw.len() > limits.max_input_bytes {
        return Err(SchedulerError::InvalidInput(format!(
            "input payload {} bytes exceeds limit {}",
            raw.len(),
            limits.max_input_bytes
        )));
    }
    let root = match parse_json_with_limit(raw, limits.max_input_bytes)? {
        JsonValue::Object(m) => m,
        _ => {
            return Err(SchedulerError::InvalidInput(
                "request root must be an object".into(),
            ))
        }
    };
    check_allowed_keys(
        &root,
        &[
            "version",
            "mode",
            "policy",
            "seed",
            "devices",
            "tasks",
            "edges",
            "params",
            "actual_durations",
            "observations",
        ],
        "request",
    )?;
    let version = req_u64(&root, "version", "request")?;
    if version != 1 {
        return Err(SchedulerError::InvalidInput(format!(
            "unsupported schema version {version}; expected 1"
        )));
    }
    let mode = req_str(&root, "mode", "request")?.parse::<RunMode>()?;
    let policy = req_str(&root, "policy", "request")?.parse::<PolicyKind>()?;
    let seed = req_u64(&root, "seed", "request")?;
    let raw_devices = req_arr(&root, "devices", "request")?;
    if raw_devices.len() > limits.max_devices {
        return Err(SchedulerError::InvalidInput(format!(
            "device count {} exceeds limit {}",
            raw_devices.len(),
            limits.max_devices
        )));
    }
    let devices = raw_devices
        .iter()
        .map(decode_device)
        .collect::<Result<Vec<_>, _>>()?;
    let raw_tasks = req_arr(&root, "tasks", "request")?;
    if raw_tasks.len() > limits.max_tasks {
        return Err(SchedulerError::InvalidInput(format!(
            "task count {} exceeds limit {}",
            raw_tasks.len(),
            limits.max_tasks
        )));
    }
    let tasks = raw_tasks
        .iter()
        .map(|v| decode_task(v, limits))
        .collect::<Result<Vec<_>, _>>()?;
    let raw_edges = req_arr(&root, "edges", "request")?;
    if raw_edges.len() > limits.max_edges {
        return Err(SchedulerError::InvalidInput(format!(
            "edge count {} exceeds limit {}",
            raw_edges.len(),
            limits.max_edges
        )));
    }
    let edges = raw_edges
        .iter()
        .map(decode_edge)
        .collect::<Result<Vec<_>, _>>()?;
    let params = match root.get("params") {
        Some(v) => decode_params(v)?,
        None => PolicyParams::default(),
    };
    let actual_durations = match root.get("actual_durations") {
        Some(v) => {
            if mode == RunMode::Plan {
                return Err(SchedulerError::InvalidInput(
                    "actual_durations is not permitted in plan mode".into(),
                ));
            }
            Some(decode_actuals(v)?)
        }
        None => None,
    };
    let observations = match root.get("observations") {
        Some(JsonValue::Array(arr)) => {
            if arr.len() > MAX_OBSERVATIONS {
                return Err(SchedulerError::InvalidInput(format!(
                    "observation count {} exceeds limit {MAX_OBSERVATIONS}",
                    arr.len()
                )));
            }
            arr.iter()
                .map(decode_observation)
                .collect::<Result<Vec<_>, _>>()?
        }
        Some(_) => {
            return Err(SchedulerError::InvalidInput(
                "observations must be an array".into(),
            ))
        }
        None => Vec::new(),
    };

    Ok(ScheduleRequest {
        version,
        mode,
        policy,
        seed,
        workload: Workload {
            devices,
            tasks,
            edges,
        },
        params,
        actual_durations,
        observations,
    })
}

/// Encodes a successful JSON v1 scheduler response.
pub fn encode_success_response(
    mode: RunMode,
    workload: &Workload,
    result: &SimResult,
) -> Result<String, SchedulerError> {
    let assignments = result
        .schedule
        .assignments
        .iter()
        .map(|a| {
            JsonValue::Object(BTreeMap::from([
                ("task_id".into(), JsonValue::String(a.task_id.0.clone())),
                ("device_id".into(), JsonValue::String(a.device_id.0.clone())),
                (
                    "start_us".into(),
                    JsonValue::Number(JsonNum::UInt(a.start_us)),
                ),
                (
                    "finish_us".into(),
                    JsonValue::Number(JsonNum::UInt(a.finish_us)),
                ),
            ]))
        })
        .collect();
    let mae = match result.metrics.prediction_mae_us {
        Some(v) if v.is_finite() => JsonValue::Number(JsonNum::Float(v)),
        _ => JsonValue::Null,
    };
    let metrics = JsonValue::Object(BTreeMap::from([
        (
            "task_count".into(),
            JsonValue::Number(JsonNum::UInt(workload.tasks.len() as u64)),
        ),
        (
            "device_count".into(),
            JsonValue::Number(JsonNum::UInt(workload.devices.len() as u64)),
        ),
        (
            "edge_count".into(),
            JsonValue::Number(JsonNum::UInt(workload.edges.len() as u64)),
        ),
        ("schedule_verified".into(), JsonValue::Bool(true)),
        (
            "rls_updates".into(),
            JsonValue::Number(JsonNum::UInt(result.metrics.rls_updates)),
        ),
        (
            "rls_rejected".into(),
            JsonValue::Number(JsonNum::UInt(result.metrics.rls_rejected)),
        ),
        (
            "bandit_updates".into(),
            JsonValue::Number(JsonNum::UInt(result.metrics.bandit_updates)),
        ),
        (
            "bandit_rejected".into(),
            JsonValue::Number(JsonNum::UInt(result.metrics.bandit_rejected)),
        ),
        ("prediction_mae_us".into(), mae),
    ]));
    let mut root = BTreeMap::from([
        ("version".into(), JsonValue::Number(JsonNum::UInt(1))),
        ("status".into(), JsonValue::String("ok".into())),
        ("mode".into(), JsonValue::String(mode.to_string())),
        (
            "policy".into(),
            JsonValue::String(result.schedule.policy.to_string()),
        ),
        (
            "seed".into(),
            JsonValue::Number(JsonNum::UInt(result.schedule.seed)),
        ),
        (
            "makespan_us".into(),
            JsonValue::Number(JsonNum::UInt(result.schedule.makespan_us)),
        ),
        ("assignments".into(), JsonValue::Array(assignments)),
        ("metrics".into(), metrics),
    ]);
    if mode == RunMode::Simulate && !result.observations.is_empty() {
        let obs = result
            .observations
            .iter()
            .map(|o| {
                JsonValue::Object(BTreeMap::from([
                    ("task_id".into(), JsonValue::String(o.task_id.0.clone())),
                    ("device_id".into(), JsonValue::String(o.device_id.0.clone())),
                    (
                        "actual_us".into(),
                        JsonValue::Number(JsonNum::UInt(o.actual_us)),
                    ),
                    (
                        "completed_us".into(),
                        JsonValue::Number(JsonNum::UInt(o.completed_us)),
                    ),
                ]))
            })
            .collect();
        root.insert("observations".into(), JsonValue::Array(obs));
    }
    to_json_string(&JsonValue::Object(root))
}

/// Encodes a structured JSON v1 error response.
pub fn encode_error_response(err: &SchedulerError) -> String {
    let payload = JsonValue::Object(BTreeMap::from([
        ("version".into(), JsonValue::Number(JsonNum::UInt(1))),
        ("status".into(), JsonValue::String("error".into())),
        (
            "error".into(),
            JsonValue::Object(BTreeMap::from([
                ("code".into(), JsonValue::String(err.code().into())),
                ("message".into(), JsonValue::String(err.to_string())),
            ])),
        ),
    ]));
    to_json_string(&payload).unwrap_or_else(|_| {
        "{\"version\":1,\"status\":\"error\",\"error\":{\"code\":\"internal_error\",\"message\":\"failed to encode error\"}}".to_string()
    })
}

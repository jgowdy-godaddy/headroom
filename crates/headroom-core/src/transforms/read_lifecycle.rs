//! Read lifecycle dedup — Rust port of
//! `headroom.transforms.read_lifecycle`.
//!
//! A **lossless** conversation-level pre-pass. It walks the parsed
//! `messages[]`, finds file `Read` tool outputs whose content is provably
//! wrong-now or duplicated-in-context, and replaces those outputs with a
//! compact marker. Fresh Reads are never touched.
//!
//! Two rules, mirroring the Python manager exactly:
//!
//! - **STALE**: a `Read` of a file that was later `Edit`/`Write`-ed. The
//!   content in context is factually wrong (the file changed after the
//!   read), and the current state is still in-context via the later
//!   mutation, so dropping the stale bytes loses no information.
//! - **SUPERSEDED**: a `Read` of a file that was later re-`Read` with a
//!   range that fully covers it. The content is redundant — the later
//!   read carries the same (or newer) bytes.
//!
//! `STALE` takes precedence over `SUPERSEDED` when both apply.
//!
//! # Defaults (match `ReadLifecycleConfig`)
//!
//! - `enabled = true`
//! - `compress_stale = true`
//! - `compress_superseded = false` (busts the Anthropic prompt-cache
//!   prefix; left off by default)
//! - `min_size_bytes = 512` (skip tiny Read outputs)
//!
//! # Marker format (literal parity — the model reads these)
//!
//! ```text
//! [Read content stale: {path} was modified after this read. Retrieve original: hash={h}]
//! [Read content superseded: {path} was re-read later. Retrieve original: hash={h}]
//! ```
//!
//! `{h}` is `sha256(content)[:24]` (hex), matching the Python no-CCR-store
//! path. The marker is self-sufficient: it does not require a CCR
//! retrieval loop because the live state is still present in context (the
//! later Edit or re-Read). An optional [`CcrStore`](crate::ccr::CcrStore)
//! may be supplied to stash the original bytes for retrieval, but the
//! marker hash is independent of it — it is always the sha256 prefix so
//! output is byte-identical to the Python default.
//!
//! # Formats
//!
//! Handles both wire shapes Python handles:
//! - **OpenAI**: assistant `tool_calls[]`, results in `role == "tool"`
//!   messages keyed by `tool_call_id` (string content).
//! - **Anthropic**: assistant `content[]` `tool_use` blocks, results in
//!   `user` `content[]` `tool_result` blocks keyed by `tool_use_id`
//!   (string content). List-form `tool_result.content` is left untouched,
//!   exactly as Python does (it only rewrites string content).

use std::collections::HashMap;

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ccr::CcrStore;

/// Read tool names (`_READ_TOOL_NAMES` in `headroom/config.py`).
const READ_TOOL_NAMES: [&str; 2] = ["Read", "read"];
/// Mutating tool names (`_MUTATING_TOOL_NAMES` = Edit|edit|Write|write).
const MUTATING_TOOL_NAMES: [&str; 4] = ["Edit", "edit", "Write", "write"];
/// Default line limit assumed for a partial read with no explicit limit,
/// used only in superseded range-coverage math (Python `read_limit or 2000`).
const DEFAULT_READ_LIMIT: i64 = 2000;

/// Configuration for the Read lifecycle pre-pass.
///
/// Field defaults mirror Python `ReadLifecycleConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadLifecycleConfig {
    /// Master switch. When `false`, [`apply`] returns the input unchanged.
    pub enabled: bool,
    /// Replace Reads of files later Edited/Written (STALE).
    pub compress_stale: bool,
    /// Replace Reads of files later re-Read (SUPERSEDED). Off by default
    /// because it invalidates the Anthropic prompt-cache prefix.
    pub compress_superseded: bool,
    /// Skip Read outputs smaller than this many UTF-8 bytes.
    pub min_size_bytes: usize,
}

impl Default for ReadLifecycleConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            compress_stale: true,
            compress_superseded: false,
            min_size_bytes: 512,
        }
    }
}

/// Lifecycle state of a single Read output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadState {
    /// Latest read, no subsequent edit/cover — left untouched.
    Fresh,
    /// File was edited after this read — content is wrong.
    Stale,
    /// File was re-read after this read — content is redundant.
    Superseded,
}

impl ReadState {
    /// The `read_lifecycle:{state}` transform-label suffix (matches the
    /// Python `ReadState` string values).
    fn label(self) -> &'static str {
        match self {
            ReadState::Fresh => "fresh",
            ReadState::Stale => "stale",
            ReadState::Superseded => "superseded",
        }
    }
}

/// A single file operation observed in the conversation.
#[derive(Debug, Clone)]
struct FileOperation {
    msg_index: usize,
    tool_call_id: String,
    operation: Operation,
    read_offset: Option<i64>,
    read_limit: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operation {
    Read,
    Edit,
}

/// Classification of a single Read output.
#[derive(Debug, Clone)]
struct ReadClassification {
    tool_call_id: String,
    file_path: String,
    state: ReadState,
}

/// Output of the lifecycle pre-pass — mirrors Python `ReadLifecycleResult`.
#[derive(Debug, Clone, Default)]
pub struct ReadLifecycleResult {
    /// The (possibly rewritten) messages.
    pub messages: Vec<Value>,
    /// Total Reads classified.
    pub reads_total: usize,
    /// Reads classified STALE.
    pub reads_stale: usize,
    /// Reads classified SUPERSEDED.
    pub reads_superseded: usize,
    /// Reads classified FRESH (includes frozen-prefix reclassifications).
    pub reads_fresh: usize,
    /// UTF-8 byte size of replaced content before rewriting.
    pub bytes_before: usize,
    /// UTF-8 byte size of the markers written in their place.
    pub bytes_after: usize,
    /// `read_lifecycle:{state}` labels, in message-iteration order.
    pub transforms_applied: Vec<String>,
    /// Hashes embedded in markers (and stashed in the CCR store, if any).
    pub ccr_hashes: Vec<String>,
}

/// Tool metadata for one tool call: name + parsed file args.
struct ToolMeta {
    tool_call_id: String,
    name: String,
    file_path: Option<String>,
    offset: Option<i64>,
    limit: Option<i64>,
}

/// Apply the Read lifecycle pre-pass.
///
/// `messages` is the parsed conversation array (each element a JSON
/// object with `role`/`content` etc.). `frozen_message_count` is the
/// number of leading messages in the provider's prefix cache; stale or
/// superseded Reads at an index `< frozen_message_count` are reclassified
/// FRESH (left untouched) so the cache prefix is not invalidated.
///
/// When `store` is `Some`, the original content of each replaced read is
/// stashed under the marker hash for later retrieval. The marker hash is
/// always `sha256(content)[:24]` regardless, so output bytes match the
/// Python default path.
pub fn apply(
    messages: &[Value],
    config: &ReadLifecycleConfig,
    frozen_message_count: usize,
    store: Option<&dyn CcrStore>,
) -> ReadLifecycleResult {
    if !config.enabled {
        return ReadLifecycleResult {
            messages: messages.to_vec(),
            ..Default::default()
        };
    }

    // Phase 1: tool metadata + file operation index.
    let tool_metadata = build_tool_metadata(messages);
    let file_ops = build_file_operation_index(messages, &tool_metadata);

    // Phase 2: classify each Read.
    let mut classifications = classify_reads(&file_ops, config, messages);

    if classifications.is_empty() {
        return ReadLifecycleResult {
            messages: messages.to_vec(),
            ..Default::default()
        };
    }

    // Phase 3: skip replacements in the frozen prefix (reclassify FRESH).
    if frozen_message_count > 0 {
        for (msg_index, c) in &mut classifications {
            if *msg_index < frozen_message_count && c.state != ReadState::Fresh {
                c.state = ReadState::Fresh;
            }
        }
    }

    // Phase 4: replace stale/superseded content.
    apply_lifecycle(messages, classifications, config, store)
}

/// Build `tool_call_id → ToolMeta`, preserving first-seen insertion order.
///
/// Scans assistant messages, OpenAI `tool_calls` first then Anthropic
/// `tool_use` content blocks (matching the Python iteration). A later
/// entry with the same id overwrites the earlier one's metadata but keeps
/// its original position — Python dict semantics.
fn build_tool_metadata(messages: &[Value]) -> Vec<ToolMeta> {
    let mut order: Vec<String> = Vec::new();
    let mut by_id: HashMap<String, ToolMeta> = HashMap::new();

    macro_rules! upsert {
        ($meta:expr) => {{
            let meta = $meta;
            if !by_id.contains_key(&meta.tool_call_id) {
                order.push(meta.tool_call_id.clone());
            }
            by_id.insert(meta.tool_call_id.clone(), meta);
        }};
    }

    for msg in messages {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }

        // OpenAI format: tool_calls array.
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let Some(tc_obj) = tc.as_object() else {
                    continue;
                };
                let tc_id = tc_obj.get("id").and_then(Value::as_str).unwrap_or("");
                let func = tc_obj.get("function");
                let name = func
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if tc_id.is_empty() || name.is_empty() {
                    continue;
                }
                // Parse the JSON-string arguments. On any parse failure
                // (Python: JSONDecodeError | TypeError) leave args empty.
                let args: Value = func
                    .and_then(|f| f.get("arguments"))
                    .and_then(Value::as_str)
                    .and_then(|s| serde_json::from_str(s).ok())
                    .unwrap_or(Value::Null);
                let (file_path, offset, limit) = extract_file_args(&args);
                upsert!(ToolMeta {
                    tool_call_id: tc_id.to_string(),
                    name: name.to_string(),
                    file_path,
                    offset,
                    limit,
                });
            }
        }

        // Anthropic format: content blocks with type == "tool_use".
        if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
            for block in blocks {
                let Some(b) = block.as_object() else {
                    continue;
                };
                if b.get("type").and_then(Value::as_str) != Some("tool_use") {
                    continue;
                }
                let tc_id = b.get("id").and_then(Value::as_str).unwrap_or("");
                let name = b.get("name").and_then(Value::as_str).unwrap_or("");
                if tc_id.is_empty() || name.is_empty() {
                    continue;
                }
                let (file_path, offset, limit) = match b.get("input") {
                    Some(inp @ Value::Object(_)) => extract_file_args(inp),
                    _ => (None, None, None),
                };
                upsert!(ToolMeta {
                    tool_call_id: tc_id.to_string(),
                    name: name.to_string(),
                    file_path,
                    offset,
                    limit,
                });
            }
        }
    }

    order
        .into_iter()
        .map(|id| by_id.remove(&id).expect("id was inserted into order"))
        .collect()
}

/// Extract `(file_path, offset, limit)` from a tool-args object.
///
/// Mirrors Python `args.get("file_path") or args.get("path")`: an empty
/// string or missing/null `file_path` falls through to `path` (Python
/// falsy-or). Offsets/limits are read as integers when present.
fn extract_file_args(args: &Value) -> (Option<String>, Option<i64>, Option<i64>) {
    let pick = |key: &str| -> Option<String> {
        args.get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    let file_path = pick("file_path").or_else(|| pick("path"));
    let offset = args.get("offset").and_then(Value::as_i64);
    let limit = args.get("limit").and_then(Value::as_i64);
    (file_path, offset, limit)
}

/// Build `file_path → [FileOperation]`, in `tool_metadata` order.
///
/// Returns an ordered list of `(file_path, ops)` pairs so downstream
/// classification iterates files in the same order Python's dict does.
fn build_file_operation_index(
    messages: &[Value],
    tool_metadata: &[ToolMeta],
) -> Vec<(String, Vec<FileOperation>)> {
    let mut order: Vec<String> = Vec::new();
    let mut by_path: HashMap<String, Vec<FileOperation>> = HashMap::new();

    for meta in tool_metadata {
        let Some(file_path) = meta.file_path.as_deref() else {
            continue;
        };

        let operation = if READ_TOOL_NAMES.contains(&meta.name.as_str()) {
            Operation::Read
        } else if MUTATING_TOOL_NAMES.contains(&meta.name.as_str()) {
            Operation::Edit
        } else {
            continue;
        };

        let Some(msg_idx) = find_tool_call_msg_index(messages, &meta.tool_call_id) else {
            continue;
        };

        let (read_offset, read_limit) = match operation {
            Operation::Read => (meta.offset, meta.limit),
            Operation::Edit => (None, None),
        };

        let op = FileOperation {
            msg_index: msg_idx,
            tool_call_id: meta.tool_call_id.clone(),
            operation,
            read_offset,
            read_limit,
        };

        if !by_path.contains_key(file_path) {
            order.push(file_path.to_string());
        }
        by_path
            .get_mut(file_path)
            .map(|v| v.push(op.clone()))
            .unwrap_or_else(|| {
                by_path.insert(file_path.to_string(), vec![op]);
            });
    }

    order
        .into_iter()
        .map(|p| {
            let ops = by_path.remove(&p).expect("path was inserted into order");
            (p, ops)
        })
        .collect()
}

/// Find the index of the first message containing `tool_call_id`.
///
/// Matches Python `_find_tool_call_msg_index`: scans assistant messages,
/// OpenAI `tool_calls[].id` then Anthropic `tool_use` block ids.
fn find_tool_call_msg_index(messages: &[Value], tool_call_id: &str) -> Option<usize> {
    for (i, msg) in messages.iter().enumerate() {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }

        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                if tc.get("id").and_then(Value::as_str) == Some(tool_call_id) {
                    return Some(i);
                }
            }
        }

        if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
            for block in blocks {
                let is_match = block.get("type").and_then(Value::as_str) == Some("tool_use")
                    && block.get("id").and_then(Value::as_str) == Some(tool_call_id);
                if is_match {
                    return Some(i);
                }
            }
        }
    }
    None
}

/// Does `later` read fully cover the line range of `earlier`?
///
/// Mirrors Python `_read_covers`.
fn read_covers(later: &FileOperation, earlier: &FileOperation) -> bool {
    // Full-file read (no offset/limit) supersedes anything.
    if later.read_offset.is_none() && later.read_limit.is_none() {
        return true;
    }
    // A partial read cannot cover an earlier full-file read.
    if earlier.read_offset.is_none() && earlier.read_limit.is_none() {
        return false;
    }
    // Both partial — check range containment.
    let later_start = later.read_offset.unwrap_or(0);
    let later_end = later_start + later.read_limit.unwrap_or(DEFAULT_READ_LIMIT);
    let earlier_start = earlier.read_offset.unwrap_or(0);
    let earlier_end = earlier_start + earlier.read_limit.unwrap_or(DEFAULT_READ_LIMIT);
    later_start <= earlier_start && later_end >= earlier_end
}

/// Classify each Read as fresh, stale, or superseded.
///
/// Returns `(msg_index, classification)` pairs in file/op order (matching
/// Python's nested-loop append order). `content_size` is unused by the
/// classifier (Python tracks it but never populates it from results), so
/// it is not carried here.
fn classify_reads(
    file_ops: &[(String, Vec<FileOperation>)],
    config: &ReadLifecycleConfig,
    _messages: &[Value],
) -> Vec<(usize, ReadClassification)> {
    let mut classifications = Vec::new();

    for (file_path, ops) in file_ops {
        let reads: Vec<&FileOperation> = ops
            .iter()
            .filter(|o| o.operation == Operation::Read)
            .collect();
        let edits: Vec<&FileOperation> = ops
            .iter()
            .filter(|o| o.operation == Operation::Edit)
            .collect();

        if reads.is_empty() {
            continue;
        }

        for read_op in &reads {
            // STALE: any edit/write AFTER this read.
            let is_stale =
                config.compress_stale && edits.iter().any(|e| e.msg_index > read_op.msg_index);

            // SUPERSEDED: any later read whose range fully covers this one.
            let is_superseded = config.compress_superseded
                && reads
                    .iter()
                    .any(|r| r.msg_index > read_op.msg_index && read_covers(r, read_op));

            let state = if is_stale {
                ReadState::Stale
            } else if is_superseded {
                ReadState::Superseded
            } else {
                ReadState::Fresh
            };

            classifications.push((
                read_op.msg_index,
                ReadClassification {
                    tool_call_id: read_op.tool_call_id.clone(),
                    file_path: file_path.clone(),
                    state,
                },
            ));
        }
    }

    classifications
}

/// Replace stale/superseded Read content with markers.
fn apply_lifecycle(
    messages: &[Value],
    classifications: Vec<(usize, ReadClassification)>,
    config: &ReadLifecycleConfig,
    store: Option<&dyn CcrStore>,
) -> ReadLifecycleResult {
    let reads_total = classifications.len();
    let mut reads_stale = 0;
    let mut reads_superseded = 0;
    let mut reads_fresh = 0;
    for (_, c) in &classifications {
        match c.state {
            ReadState::Stale => reads_stale += 1,
            ReadState::Superseded => reads_superseded += 1,
            ReadState::Fresh => reads_fresh += 1,
        }
    }

    // Lookup: tool_call_id → classification, for non-fresh reads only.
    let replacements: HashMap<&str, &ReadClassification> = classifications
        .iter()
        .filter(|(_, c)| c.state != ReadState::Fresh)
        .map(|(_, c)| (c.tool_call_id.as_str(), c))
        .collect();

    if replacements.is_empty() {
        return ReadLifecycleResult {
            messages: messages.to_vec(),
            reads_total,
            reads_fresh,
            ..Default::default()
        };
    }

    let mut result_messages: Vec<Value> = Vec::with_capacity(messages.len());
    let mut transforms: Vec<String> = Vec::new();
    let mut ccr_hashes: Vec<String> = Vec::new();
    let mut bytes_before = 0usize;
    let mut bytes_after = 0usize;

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");

        // OpenAI format: role == "tool" with tool_call_id (string content).
        if role == "tool" {
            let tc_id = msg
                .get("tool_call_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            if let Some(classification) = replacements.get(tc_id) {
                if let Some(content) = msg.get("content").and_then(Value::as_str) {
                    if let Some((marker, ccr_hash)) =
                        replace_content(content, classification, config, store)
                    {
                        let mut new_msg = msg.clone();
                        set_content(&mut new_msg, Value::String(marker.clone()));
                        result_messages.push(new_msg);
                        transforms.push(format!("read_lifecycle:{}", classification.state.label()));
                        ccr_hashes.push(ccr_hash);
                        bytes_before += content.len();
                        bytes_after += marker.len();
                        continue;
                    }
                }
            }
        }

        // Anthropic format: content blocks list.
        //
        // NOTE (parity quirk): Python's `_process_anthropic_blocks` never
        // updates `bytes_before`/`bytes_after` — only the OpenAI
        // `role == "tool"` branch does. So Anthropic-format replacements
        // report zero byte deltas even though content was replaced. We
        // preserve this bug for byte-exact parity; the markers themselves
        // (which the model reads) are unaffected.
        if msg.get("content").and_then(Value::as_array).is_some() {
            if let Some(new_blocks) = process_anthropic_blocks(
                msg.get("content").and_then(Value::as_array).unwrap(),
                &replacements,
                config,
                store,
                &mut transforms,
                &mut ccr_hashes,
            ) {
                let mut new_msg = msg.clone();
                set_content(&mut new_msg, Value::Array(new_blocks));
                result_messages.push(new_msg);
                continue;
            }
        }

        result_messages.push(msg.clone());
    }

    ReadLifecycleResult {
        messages: result_messages,
        reads_total,
        reads_stale,
        reads_superseded,
        reads_fresh,
        bytes_before,
        bytes_after,
        transforms_applied: transforms,
        ccr_hashes,
    }
}

/// Set/replace the `content` key on a message object in place, preserving
/// existing key order (mirrors Python `{**msg, "content": ...}`: existing
/// `content` is updated in place; if absent it is appended).
fn set_content(msg: &mut Value, content: Value) {
    if let Some(obj) = msg.as_object_mut() {
        obj.insert("content".to_string(), content);
    }
}

/// Process Anthropic content blocks, returning `Some(new_blocks)` when at
/// least one block was replaced, else `None` (caller keeps the original
/// message untouched).
fn process_anthropic_blocks(
    content_blocks: &[Value],
    replacements: &HashMap<&str, &ReadClassification>,
    config: &ReadLifecycleConfig,
    store: Option<&dyn CcrStore>,
    transforms: &mut Vec<String>,
    ccr_hashes: &mut Vec<String>,
) -> Option<Vec<Value>> {
    let mut new_blocks: Vec<Value> = Vec::with_capacity(content_blocks.len());
    let mut any_replaced = false;

    for block in content_blocks {
        let is_tool_result = block.get("type").and_then(Value::as_str) == Some("tool_result");
        if !is_tool_result {
            new_blocks.push(block.clone());
            continue;
        }

        let tc_id = block
            .get("tool_use_id")
            .and_then(Value::as_str)
            .unwrap_or("");
        let classification = replacements.get(tc_id);
        let tool_content = block.get("content").and_then(Value::as_str);

        if let (Some(classification), Some(content)) = (classification, tool_content) {
            if let Some((marker, ccr_hash)) =
                replace_content(content, classification, config, store)
            {
                let mut new_block = block.clone();
                if let Some(obj) = new_block.as_object_mut() {
                    obj.insert("content".to_string(), Value::String(marker.clone()));
                }
                new_blocks.push(new_block);
                transforms.push(format!("read_lifecycle:{}", classification.state.label()));
                ccr_hashes.push(ccr_hash);
                // Byte counters intentionally NOT updated here — Python
                // parity quirk (see caller note).
                any_replaced = true;
                continue;
            }
        }

        new_blocks.push(block.clone());
    }

    if any_replaced {
        Some(new_blocks)
    } else {
        None
    }
}

/// Build the replacement marker for a stale/superseded Read.
///
/// Returns `Some((marker, hash))` when replaced, `None` when the content
/// is below `min_size_bytes` (left untouched). The hash is always
/// `sha256(content)[:24]`; when a CCR store is supplied the original
/// content is also stashed under that hash for retrieval.
fn replace_content(
    content: &str,
    classification: &ReadClassification,
    config: &ReadLifecycleConfig,
    store: Option<&dyn CcrStore>,
) -> Option<(String, String)> {
    // UTF-8 byte length; `str::len()` is already the byte count.
    if content.len() < config.min_size_bytes {
        return None;
    }

    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    let digest = hasher.finalize();
    let hex = digest.iter().fold(String::with_capacity(64), |mut acc, b| {
        use std::fmt::Write as _;
        let _ = write!(acc, "{b:02x}");
        acc
    });
    let ccr_hash = hex[..24].to_string();

    if let Some(store) = store {
        store.put(&ccr_hash, content);
    }

    let file_display = if classification.file_path.is_empty() {
        "unknown"
    } else {
        classification.file_path.as_str()
    };

    let marker = match classification.state {
        ReadState::Stale => format!(
            "[Read content stale: {file_display} was modified after this read. \
             Retrieve original: hash={ccr_hash}]"
        ),
        // Fresh never reaches here (filtered out of `replacements`).
        ReadState::Superseded | ReadState::Fresh => format!(
            "[Read content superseded: {file_display} was re-read later. \
             Retrieve original: hash={ccr_hash}]"
        ),
    };

    Some((marker, ccr_hash))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccr::InMemoryCcrStore;
    use serde_json::json;

    fn big(prefix: &str) -> String {
        format!("{prefix} {}", "x".repeat(600))
    }

    #[test]
    fn disabled_returns_input_unchanged() {
        let msgs = vec![json!({"role": "user", "content": "hi"})];
        let cfg = ReadLifecycleConfig {
            enabled: false,
            ..Default::default()
        };
        let out = apply(&msgs, &cfg, 0, None);
        assert_eq!(out.messages, msgs);
        assert_eq!(out.reads_total, 0);
        assert!(out.transforms_applied.is_empty());
    }

    #[test]
    fn default_config_matches_python_defaults() {
        let cfg = ReadLifecycleConfig::default();
        assert!(cfg.enabled);
        assert!(cfg.compress_stale);
        assert!(!cfg.compress_superseded);
        assert_eq!(cfg.min_size_bytes, 512);
    }

    #[test]
    fn full_read_covers_anything() {
        let later = FileOperation {
            msg_index: 2,
            tool_call_id: "b".into(),
            operation: Operation::Read,
            read_offset: None,
            read_limit: None,
        };
        let earlier = FileOperation {
            msg_index: 0,
            tool_call_id: "a".into(),
            operation: Operation::Read,
            read_offset: Some(100),
            read_limit: Some(50),
        };
        assert!(read_covers(&later, &earlier));
    }

    #[test]
    fn partial_cannot_cover_full() {
        let later = FileOperation {
            msg_index: 2,
            tool_call_id: "b".into(),
            operation: Operation::Read,
            read_offset: Some(0),
            read_limit: Some(10),
        };
        let earlier = FileOperation {
            msg_index: 0,
            tool_call_id: "a".into(),
            operation: Operation::Read,
            read_offset: None,
            read_limit: None,
        };
        assert!(!read_covers(&later, &earlier));
    }

    #[test]
    fn partial_superset_covers_partial_subset() {
        let later = FileOperation {
            msg_index: 2,
            tool_call_id: "b".into(),
            operation: Operation::Read,
            read_offset: Some(0),
            read_limit: Some(500),
        };
        let earlier = FileOperation {
            msg_index: 0,
            tool_call_id: "a".into(),
            operation: Operation::Read,
            read_offset: Some(100),
            read_limit: Some(50),
        };
        assert!(read_covers(&later, &earlier));

        // Disjoint partials do not cover.
        let disjoint = FileOperation {
            msg_index: 2,
            tool_call_id: "c".into(),
            operation: Operation::Read,
            read_offset: Some(200),
            read_limit: Some(50),
        };
        assert!(!read_covers(&disjoint, &earlier));
    }

    #[test]
    fn marker_hash_is_sha256_prefix_without_store() {
        let content = big("hello world contents");
        let msgs = vec![
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/a.py"}}
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": content}
            ]}),
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "t2", "name": "Edit", "input": {"file_path": "/a.py"}}
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t2", "content": "edited"}
            ]}),
        ];
        let out = apply(&msgs, &ReadLifecycleConfig::default(), 0, None);
        assert_eq!(out.reads_stale, 1);
        assert_eq!(out.transforms_applied, vec!["read_lifecycle:stale"]);

        let mut h = Sha256::new();
        h.update(content.as_bytes());
        let want: String = h
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()[..24]
            .to_string();
        assert_eq!(out.ccr_hashes, vec![want.clone()]);

        let block = &out.messages[1]["content"][0]["content"];
        assert_eq!(
            block.as_str().unwrap(),
            format!(
                "[Read content stale: /a.py was modified after this read. \
                 Retrieve original: hash={want}]"
            )
        );
    }

    #[test]
    fn ccr_store_receives_original_under_marker_hash() {
        let content = big("stashable content");
        let msgs = vec![
            json!({"role": "assistant", "tool_calls": [
                {"id": "t1", "type": "function",
                 "function": {"name": "Read", "arguments": "{\"file_path\": \"/a.py\"}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "t1", "content": content}),
            json!({"role": "assistant", "tool_calls": [
                {"id": "t2", "type": "function",
                 "function": {"name": "Edit", "arguments": "{\"file_path\": \"/a.py\"}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "t2", "content": "edited"}),
        ];
        let store = InMemoryCcrStore::new();
        let out = apply(&msgs, &ReadLifecycleConfig::default(), 0, Some(&store));
        assert_eq!(out.ccr_hashes.len(), 1);
        let hash = &out.ccr_hashes[0];
        // OpenAI branch updates byte counters.
        assert_eq!(out.bytes_before, content.len());
        // The original content is retrievable under the marker hash.
        assert_eq!(store.get(hash).as_deref(), Some(content.as_str()));
    }

    #[test]
    fn below_min_size_is_not_replaced() {
        let msgs = vec![
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/a.py"}}
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "tiny"}
            ]}),
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "t2", "name": "Edit", "input": {"file_path": "/a.py"}}
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t2", "content": "edited"}
            ]}),
        ];
        let out = apply(&msgs, &ReadLifecycleConfig::default(), 0, None);
        // Classified stale, but content below min_size -> not rewritten.
        assert_eq!(out.reads_stale, 1);
        assert!(out.transforms_applied.is_empty());
        assert_eq!(out.messages, msgs);
    }

    #[test]
    fn frozen_prefix_reclassifies_stale_to_fresh() {
        let content = big("frozen contents");
        let msgs = vec![
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/a.py"}}
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": content}
            ]}),
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": "t2", "name": "Edit", "input": {"file_path": "/a.py"}}
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t2", "content": "edited"}
            ]}),
        ];
        // Read is at index 0; frozen=2 means it sits in the frozen prefix.
        let out = apply(&msgs, &ReadLifecycleConfig::default(), 2, None);
        assert_eq!(out.reads_fresh, 1);
        assert_eq!(out.reads_stale, 0);
        assert!(out.transforms_applied.is_empty());
        assert_eq!(out.messages, msgs);
    }
}

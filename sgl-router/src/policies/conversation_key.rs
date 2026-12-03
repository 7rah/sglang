// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Conversation key for `--dp-rank-policy conversation_hash`.
//!
//! A multi-turn chat resends its whole history every turn, so the part that
//! opens it, the system prompt and the first user turn, stays the same for the
//! life of the conversation and differs between conversations. Hashing it gives
//! each conversation a stable DP rank, which keeps its prefix cache warm, while
//! different conversations spread evenly over the ranks. The cached-prefix rule
//! cannot do that: every chat shares the template and usually the system
//! prompt, so the first rank to cache them would win every request.
//!
//! Only text is hashed. Markers that clients move from turn to turn, such as
//! Anthropic `cache_control`, would otherwise change the key mid-conversation.
//! A body without a user turn (completions, `/generate`) has no key.

use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Chat Completions and Messages send `messages` (Messages puts `system` on
/// top); Responses sends `instructions` and `input`. Turn contents stay raw
/// until needed, so a long history is scanned once and never materialized.
#[derive(Deserialize)]
struct Body<'a> {
    #[serde(borrow, default)]
    system: Option<&'a RawValue>,
    #[serde(borrow, default)]
    instructions: Option<&'a RawValue>,
    #[serde(borrow, default)]
    messages: Option<Vec<Turn<'a>>>,
    #[serde(borrow, default)]
    input: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct Turn<'a> {
    #[serde(default)]
    role: Option<String>,
    #[serde(borrow, default)]
    content: Option<&'a RawValue>,
}

/// `conv:` and 32 hex digits, or `None` when the body opens no conversation.
pub fn conversation_key(body: &[u8]) -> Option<String> {
    let body: Body = serde_json::from_slice(body).ok()?;
    let mut hasher = Sha256::new();
    let turns = match (body.messages, body.input) {
        (Some(messages), _) => {
            feed(&mut hasher, "system", body.system);
            messages
        }
        (None, Some(input)) => {
            feed(&mut hasher, "system", body.instructions);
            match serde_json::from_str::<Value>(input.get()).ok()? {
                Value::String(_) => vec![Turn {
                    role: Some("user".to_owned()),
                    content: Some(input),
                }],
                Value::Array(_) => serde_json::from_str(input.get()).ok()?,
                _ => return None,
            }
        }
        (None, None) => return None,
    };
    for turn in turns {
        let role = turn.role.as_deref().unwrap_or("item");
        feed(&mut hasher, role, turn.content);
        if role == "user" {
            let digest = hasher.finalize();
            let hex: String = digest[..16].iter().map(|b| format!("{b:02x}")).collect();
            return Some(format!("conv:{hex}"));
        }
    }
    None
}

/// Hashes the labelled text of `raw`, length-prefixed so parts cannot run together.
fn feed(hasher: &mut Sha256, label: &str, raw: Option<&RawValue>) {
    let mut text = String::new();
    if let Some(value) = raw.and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok()) {
        text_of(&value, &mut text);
    }
    for part in [label.as_bytes(), text.as_bytes()] {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
}

/// The text a content value carries: strings, `text` fields and nested
/// `content`, in order, one block per line, so `"x"` and `[{"type": "text",
/// "text": "x"}]` agree. Other blocks (images, files) count by their JSON
/// without `cache_control`.
fn text_of(value: &Value, out: &mut String) {
    match value {
        Value::String(text) => out.push_str(text),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                }
                text_of(item, out);
            }
        }
        Value::Object(map) => {
            if let Some(Value::String(text)) = map.get("text") {
                out.push_str(text);
            } else if let Some(content) = map.get("content") {
                text_of(content, out);
            } else {
                let mut block = map.clone();
                block.remove("cache_control");
                out.push_str(&Value::Object(block).to_string());
            }
        }
        Value::Null => {}
        other => out.push_str(&other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn key(body: Value) -> Option<String> {
        conversation_key(&serde_json::to_vec(&body).unwrap())
    }

    #[test]
    fn later_turns_keep_the_key() {
        let first = json!({"model": "m", "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Plan a trip."}
        ]});
        let third = json!({"model": "m", "stream": true, "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Plan a trip."},
            {"role": "assistant", "content": "Where to?"},
            {"role": "user", "content": "Japan."},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function",
                "function": {"name": "search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "results"}
        ]});
        let key_first = key(first).unwrap();
        assert!(key_first.starts_with("conv:") && key_first.len() == 37);
        assert_eq!(Some(key_first), key(third));
    }

    #[test]
    fn the_opening_tells_conversations_apart() {
        let open = |system: &str, user: &str| {
            key(json!({"messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ]}))
        };
        assert_ne!(open("S", "task 1"), open("S", "task 2"));
        assert_ne!(open("S1", "task"), open("S2", "task"));
        // Parts are length-prefixed, so moving text between them changes the key.
        assert_ne!(open("ab", "c"), open("a", "bc"));
    }

    #[test]
    fn a_moved_cache_control_keeps_the_key() {
        let system = json!([{"type": "text", "text": "S", "cache_control": {"type": "ephemeral"}}]);
        let first = json!({"system": system, "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "Fix the bug.", "cache_control": {"type": "ephemeral"}}
            ]}
        ]});
        let second = json!({"system": system, "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Fix the bug."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
            {"role": "user", "content": [
                {"type": "text", "text": "Thanks", "cache_control": {"type": "ephemeral"}}
            ]}
        ]});
        assert_eq!(key(first), key(second));
    }

    #[test]
    fn images_count_without_cache_control() {
        let with_image = |marker: bool| {
            let mut image = json!({"type": "image", "source": {"type": "base64", "data": "AAAA"}});
            if marker {
                image["cache_control"] = json!({"type": "ephemeral"});
            }
            key(
                json!({"messages": [{"role": "user", "content": [image, {"type": "text", "text": "What is this?"}]}]}),
            )
        };
        assert_eq!(with_image(true), with_image(false));
        assert_ne!(
            with_image(false),
            key(json!({"messages": [{"role": "user", "content": "What is this?"}]}))
        );
    }

    #[test]
    fn a_string_and_a_single_text_block_agree() {
        let string = json!({"messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "Hi"}
        ]});
        let blocks = json!({"messages": [
            {"role": "system", "content": [{"type": "text", "text": "S"}]},
            {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
        ]});
        assert_eq!(key(string), key(blocks));
    }

    #[test]
    fn responses_input_as_text_or_items_agree() {
        let text = json!({"instructions": "I", "input": "Hello"});
        let items = json!({"instructions": "I", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
            {"type": "function_call", "name": "f", "arguments": "{}"}
        ]});
        assert!(key(text.clone()).is_some());
        assert_eq!(key(text), key(items));
    }

    #[test]
    fn no_user_turn_no_key() {
        assert_eq!(key(json!({"prompt": "x"})), None);
        assert_eq!(key(json!({"text": "x", "input_ids": [1, 2]})), None);
        assert_eq!(
            key(json!({"messages": [{"role": "system", "content": "S"}]})),
            None
        );
        assert_eq!(key(json!({"input": 7})), None);
        assert_eq!(conversation_key(b"not json"), None);
    }
}

//! Dual-Horizon Reasoning Hygiene and portable thinking normalization (`#12`).
//!
//! Keeps intra-turn `reasoning_content` verbatim across active tool loops while
//! folding raw thinking chains out of cross-turn Zone 2 prompts once a turn seals.
//!
//! Time complexity: `O(U_active)` for active-turn verbatim passback; `O(1)` for sealed folds.
//! Space complexity: `O(U_active)` in projected view; original deltas remain untouched in `SessionLedger`.

use alloc::format;
use alloc::string::{String, ToString};

use crate::context::zones::ContextError;
use crate::ledger::{StepId, TurnId};

/// Cryptographic signature domain governing opaque thinking token round-trips.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SignatureDomain {
    #[default]
    None,
    AnthropicSigned,
    GeminiThought,
}

/// Normalized intra-turn reasoning block projected from ledger records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortableThinking {
    pub origin_domain: SignatureDomain,
    pub text: String,
    pub opaque_signature: Option<String>,
    pub redacted: bool,
}

/// Projection output for a single assistant step after applying Dual-Horizon Hygiene.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectedReasoning {
    /// Verbatim intra-turn passback (matching signature domain keeps signature; mismatch strips signature).
    Verbatim {
        text: String,
        opaque_signature: Option<String>,
    },
    /// Turn-sealed cross-turn projection: raw thinking removed from active prompt window.
    Folded { folded_char_count: usize },
}

/// Applies Dual-Horizon Reasoning Hygiene to one assistant step.
pub fn project_reasoning(
    thinking: Option<&PortableThinking>,
    turn_is_open: bool,
    fold_sealed_reasoning: bool,
    target_domain: SignatureDomain,
    require_intra_turn_reasoning: bool,
    turn_id: TurnId,
    step_id: StepId,
) -> Result<ProjectedReasoning, ContextError> {
    if !turn_is_open && fold_sealed_reasoning {
        let folded_char_count = thinking.map_or(0, |t| t.text.chars().count());
        return Ok(ProjectedReasoning::Folded { folded_char_count });
    }

    let Some(block) = thinking else {
        if require_intra_turn_reasoning {
            return Err(ContextError::MissingIntraTurnReasoning { turn_id, step_id });
        }
        return Ok(ProjectedReasoning::Verbatim {
            text: String::new(),
            opaque_signature: None,
        });
    };

    if block.origin_domain == target_domain {
        return Ok(ProjectedReasoning::Verbatim {
            text: block.text.clone(),
            opaque_signature: block.opaque_signature.clone(),
        });
    }

    if block.redacted && block.text.is_empty() {
        return Err(ContextError::IncompatibleRedactedThinking { turn_id });
    }

    let portable_text = if block.text.is_empty() || block.text.starts_with("<thinking>") {
        block.text.clone()
    } else {
        format!("<thinking>\n{}\n</thinking>", block.text)
    };

    Ok(ProjectedReasoning::Verbatim {
        text: portable_text,
        opaque_signature: None,
    })
}

/// Normalizes inline `<think>...</think>` tags emitted by local or hosted inference servers
/// into a [`PortableThinking`] block plus stripped visible text.
#[must_use]
pub fn normalize_inline_think_tags(
    raw: &str,
    origin_domain: SignatureDomain,
) -> (Option<PortableThinking>, String) {
    let Some(start) = raw.find("<think>") else {
        return (None, raw.to_string());
    };
    let after_open = &raw[start + "<think>".len()..];
    let Some(rel_end) = after_open.find("</think>") else {
        return (None, raw.to_string());
    };

    let thought = after_open[..rel_end].trim();
    let tail = &after_open[rel_end + "</think>".len()..];
    let mut visible = String::with_capacity(start + tail.len());
    visible.push_str(raw[..start].trim_end());
    let tail_trimmed = tail.trim_start();
    if !visible.is_empty() && !tail_trimmed.is_empty() {
        visible.push('\n');
    }
    visible.push_str(tail_trimmed);

    let thinking = PortableThinking {
        origin_domain,
        text: thought.to_string(),
        opaque_signature: None,
        redacted: false,
    };
    (Some(thinking), visible)
}

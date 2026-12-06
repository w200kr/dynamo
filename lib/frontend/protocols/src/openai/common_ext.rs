// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use derive_builder::Builder;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use validator::Validate;

use crate::worker::GuidedDecodingOptions;

/// Common extensions for OpenAI API requests that are not part of the standard OpenAI spec
/// but are commonly needed across different request types.
#[derive(ToSchema, Serialize, Deserialize, Builder, Validate, Debug, Clone, Default)]
pub struct CommonExt {
    /// If true, the model will ignore the end of string token and generate to max_tokens.
    /// This field can also be specified in nvext, but the root-level value takes precedence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub ignore_eos: Option<bool>,

    /// The minimum number of tokens to generate.
    /// This is a common parameter needed across different request types.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub min_tokens: Option<u32>,

    /// Integer that controls the number of top tokens to consider. Set to -1 or 0 to consider all
    /// tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub top_k: Option<i32>,

    /// Relative probability floor
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub min_p: Option<f32>,

    /// How much to penalize tokens based on how frequently they occur in the text.
    /// A value of 1 means no penalty, while values larger than 1 discourage and values smaller encourage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub repetition_penalty: Option<f32>,

    /// include_stop_str_in_output
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub include_stop_str_in_output: Option<bool>,

    /// Guided Decoding Options
    /// If specified, the output will be a JSON object. Can be a string, an object, or null.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_json: Option<serde_json::Value>,

    /// If specified, the output will follow the regex pattern. Can be a string or null.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_regex: Option<String>,

    /// If specified, the output will follow the context-free grammar. Can be a string or null.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_grammar: Option<String>,

    /// If specified, the output will be exactly one of the choices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_choice: Option<Vec<String>>,

    /// If specified, the backend to use for guided decoding, can be backends like xgrammar or custom guided decoding backend
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_decoding_backend: Option<String>,

    /// If specified, the output will follow the whitespace pattern. Can be a string or null.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_whitespace_pattern: Option<String>,

    /// Whether to skip special tokens in the decoded output.
    /// When true, special tokens (like EOS, BOS, PAD) are removed from the output text.
    /// When false, special tokens are included in the output text.
    /// Defaults to false if not specified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub skip_special_tokens: Option<bool>,

    /// Number of log probabilities to return per prompt token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub prompt_logprobs: Option<u32>,

    /// If true, append the assistant generation prompt after the last message.
    /// Defaults to true when omitted, matching vLLM 0.27.1 and the Python
    /// frontend (HuggingFace Transformers defaults this flag to false).
    /// Incompatible with `continue_final_message`. Chat-only: runtime-rejected
    /// on `/v1/completions`. Hidden from the shared OpenAPI schema so
    /// completions does not advertise these fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(ignore)]
    #[builder(default, setter(strip_option))]
    pub add_generation_prompt: Option<bool>,

    /// If true, leave the last message open so the model continues that turn
    /// instead of starting a new one. Any final message role can be continued.
    /// Incompatible with omitted or `true` `add_generation_prompt` (vLLM 0.27.1
    /// finalizes the omitted field to true). Chat-only: runtime-rejected on
    /// `/v1/completions`. Hidden from the shared OpenAPI schema so completions
    /// does not advertise these fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(ignore)]
    #[builder(default, setter(strip_option))]
    pub continue_final_message: Option<bool>,
}

/// Schema-only view of common extensions for the chat endpoint.
///
/// The runtime type remains `CommonExt`. Its shared schema omits these two
/// fields because completions rejects them; the chat request must expose them.
#[derive(ToSchema)]
#[allow(dead_code)]
pub(crate) struct ChatCommonExt {
    #[serde(flatten)]
    common: CommonExt,
    /// Append the assistant generation prompt after the last message.
    /// Defaults to true when omitted or null. Incompatible with
    /// `continue_final_message=true`; set this explicitly to false to continue.
    #[schema(default = true)]
    add_generation_prompt: Option<bool>,
    /// Continue the final message rather than starting a new assistant turn.
    /// Any final message role can be continued. Requires an explicit
    /// `add_generation_prompt=false`; omission or null defaults that flag to true.
    continue_final_message: Option<bool>,
}

pub(crate) fn extract_guided_decoding_options(
    request: &impl CommonExtProvider,
) -> anyhow::Result<Option<GuidedDecodingOptions>> {
    let guided_whitespace_pattern = request.get_guided_whitespace_pattern();
    GuidedDecodingOptions::from_optional(
        request.get_guided_json(),
        request.get_guided_regex(),
        request.get_guided_choice(),
        request.get_guided_grammar(),
        request.get_guided_decoding_backend(),
        guided_whitespace_pattern.clone(),
        None,
    )
}

/// Request key of vLLM's nested guided-decoding object.
pub const STRUCTURED_OUTPUTS_FIELD: &str = "structured_outputs";

/// Error text for a folded `structured_outputs` constraint colliding with
/// `response_format`, mirroring vLLM's single-constraint rejection
/// (`StructuredOutputsParams::__post_init__`, vllm/sampling_params.py).
const RESPONSE_FORMAT_CONFLICT: &str = "You can only use one kind of structured outputs constraint but multiple are specified: \
     `structured_outputs` and `response_format`";

/// Fold vLLM's nested `structured_outputs` object into the legacy `guided_*`
/// fields of `CommonExt`.
///
/// vLLM's OpenAI server reads guided decoding only from `structured_outputs`
/// (it ignores top-level `guided_*`), while this frontend reads only the
/// top-level fields and keeps `structured_outputs` among the unknown fields.
/// Without this fold the nested constraint never reaches the engine: the
/// request is rejected as unsupported, or answered unconstrained when
/// `DYN_IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS` is set.
///
/// Rules, following vLLM's server:
/// - `json`, `regex`, `choice`, `grammar` and `json_object: true` (as the
///   `{"type": "object"}` schema the frontend uses for that response format)
///   become the matching `guided_*` constraint. When any of them is present,
///   the top-level `guided_json`/`guided_regex`/`guided_choice`/`guided_grammar`
///   and `guided_whitespace_pattern` are replaced, since vLLM ignores them.
/// - `whitespace_pattern` becomes `guided_whitespace_pattern` together with a
///   constraint. On its own it is no constraint (vLLM rejects it), so it stays
///   unknown and keeps its previous handling.
/// - `response_format` is composed the way vLLM 0.33's server composes it
///   before its single-constraint check (`structured_outputs_from_response_format`
///   in vllm/entrypoints/generate/base/protocol.py): `json_object` beside a
///   nested `json` constraint is a conflict (400), while `json_schema` replaces
///   the nested `json` outright (response_format wins). Other folded constraint
///   kinds (`regex`, `choice`, `grammar`) keep two constraints next to either
///   response format, which the existing guided-decoding validation rejects —
///   the same verdict vLLM gives. A nested `json_object: true` is the same
///   constraint as `response_format: json_object` (vLLM sets one field), so
///   that pair stays a single constraint.
/// - Keys this frontend cannot express (`structural_tag`, `disable_*: true`,
///   `json_object: false`, a second spelling of the JSON constraint) and values
///   of the wrong type stay in `extra` under `structured_outputs`, keeping their
///   previous handling. `null` values and `disable_*: false` are no-ops.
pub fn fold_structured_outputs(
    common: &mut CommonExt,
    extra: &mut std::collections::HashMap<String, serde_json::Value>,
    response_format: Option<&dynamo_protocols::types::ResponseFormat>,
) -> anyhow::Result<()> {
    use serde_json::Value;

    let Some(value) = extra.remove(STRUCTURED_OUTPUTS_FIELD) else {
        return Ok(());
    };
    let Value::Object(mut nested) = value else {
        extra.insert(STRUCTURED_OUTPUTS_FIELD.to_string(), value);
        return Ok(());
    };
    nested.retain(|_, value| !value.is_null());
    for key in ["disable_any_whitespace", "disable_additional_properties"] {
        if nested.get(key) == Some(&Value::Bool(false)) {
            nested.remove(key);
        }
    }

    fn take_string(nested: &mut serde_json::Map<String, Value>, key: &str) -> Option<String> {
        match nested.get(key) {
            Some(Value::String(_)) => match nested.remove(key) {
                Some(Value::String(text)) => Some(text),
                _ => None,
            },
            _ => None,
        }
    }

    let mut json = match nested.get("json") {
        Some(Value::Object(_)) | Some(Value::String(_)) => nested.remove("json"),
        _ => None,
    };
    // Whether `json` came from the `json_object: true` spelling: vLLM keeps one
    // `json_object` field, so that spelling and `response_format: json_object`
    // are the same constraint, not two.
    let mut json_is_json_object = false;
    if json.is_none() && nested.get("json_object") == Some(&Value::Bool(true)) {
        nested.remove("json_object");
        json = Some(serde_json::json!({"type": "object"}));
        json_is_json_object = true;
    }
    let regex = take_string(&mut nested, "regex");
    let grammar = take_string(&mut nested, "grammar");
    let choice = match nested.get("choice") {
        Some(Value::Array(items)) if !items.is_empty() && items.iter().all(Value::is_string) => {
            match nested.remove("choice") {
                Some(Value::Array(items)) => Some(
                    items
                        .into_iter()
                        .filter_map(|item| match item {
                            Value::String(text) => Some(text),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                ),
                _ => None,
            }
        }
        _ => None,
    };
    let whitespace_pattern = take_string(&mut nested, "whitespace_pattern");

    // Compose `response_format` over the nested constraint the way vLLM 0.33
    // does (its merge runs before `StructuredOutputsParams::__post_init__`):
    // `json_object` next to a folded `json` constraint is two constraints
    // (vLLM rejects), `json_schema` replaces the nested `json` (vLLM keeps one
    // `json` field, so response_format wins). `json_object: true` and
    // `response_format: json_object` are one constraint. `regex`, `choice` and
    // `grammar` keep their second constraint either way and are rejected by
    // the existing guided-decoding validation, so they need no action here.
    use dynamo_protocols::types::ResponseFormat;
    match response_format {
        Some(ResponseFormat::JsonObject) if json.is_some() && !json_is_json_object => {
            anyhow::bail!("{}", RESPONSE_FORMAT_CONFLICT);
        }
        Some(ResponseFormat::JsonSchema { json_schema }) if !json_schema.schema.is_null() => {
            if json.is_some() && json_is_json_object {
                anyhow::bail!("{}", RESPONSE_FORMAT_CONFLICT);
            }
            if json.is_some() {
                json = Some(json_schema.schema.clone());
            }
        }
        _ => {}
    }

    if json.is_some() || regex.is_some() || choice.is_some() || grammar.is_some() {
        common.guided_json = json;
        common.guided_regex = regex;
        common.guided_choice = choice;
        common.guided_grammar = grammar;
        common.guided_whitespace_pattern = whitespace_pattern;
    } else if let Some(pattern) = whitespace_pattern {
        nested.insert("whitespace_pattern".to_string(), Value::String(pattern));
    }

    if !nested.is_empty() {
        extra.insert(STRUCTURED_OUTPUTS_FIELD.to_string(), Value::Object(nested));
    }

    Ok(())
}

impl CommonExt {
    pub fn builder() -> CommonExtBuilder {
        CommonExtBuilder::default()
    }
}

/// Trait for types that provide CommonExt fields
pub trait CommonExtProvider {
    /// Get a reference to the CommonExt struct if available
    fn common_ext(&self) -> Option<&CommonExt>;

    /// Guided Decoding Options
    fn get_guided_json(&self) -> Option<serde_json::Value>;
    fn get_guided_regex(&self) -> Option<String>;
    fn get_guided_grammar(&self) -> Option<String>;
    fn get_guided_choice(&self) -> Option<Vec<String>>;
    fn get_guided_decoding_backend(&self) -> Option<String>;
    #[allow(unused)] // Not used
    fn get_guided_whitespace_pattern(&self) -> Option<String>;

    /// Other sampling Options
    fn get_top_k(&self) -> Option<i32>;
    fn get_min_p(&self) -> Option<f32>;
    fn get_repetition_penalty(&self) -> Option<f32>;
    fn get_include_stop_str_in_output(&self) -> Option<bool>;

    /// Output Options
    fn get_skip_special_tokens(&self) -> Option<bool>;

    /// Number of prompt logprobs to request from the engine.
    fn get_prompt_logprobs_count(&self) -> Option<u32> {
        None
    }

    /// Whether to continue the last message instead of starting a new turn.
    fn get_continue_final_message(&self) -> Option<bool> {
        self.common_ext()
            .and_then(|common| common.continue_final_message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json;

    #[test]
    fn test_validation_min_tokens() {
        // Test that min_tokens with 0 is valid
        let common_ext = CommonExt {
            ignore_eos: None,
            min_tokens: Some(0), // Should be valid (min = 0)
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            include_stop_str_in_output: None,
            guided_json: None,
            guided_regex: None,
            guided_grammar: None,
            guided_choice: None,
            guided_decoding_backend: None,
            guided_whitespace_pattern: None,
            skip_special_tokens: None,
            prompt_logprobs: None,
            add_generation_prompt: None,
            continue_final_message: None,
        };
        assert!(common_ext.validate().is_ok());
    }

    #[test]
    fn test_skip_special_tokens_serialization() {
        // Test that skip_special_tokens can be serialized and deserialized
        let common_ext = CommonExt::builder()
            .skip_special_tokens(true)
            .build()
            .unwrap();

        let json = serde_json::to_string(&common_ext).unwrap();
        let deserialized: CommonExt = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.skip_special_tokens, Some(true));

        // Test with false value
        let common_ext = CommonExt::builder()
            .skip_special_tokens(false)
            .build()
            .unwrap();

        let json = serde_json::to_string(&common_ext).unwrap();
        let deserialized: CommonExt = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.skip_special_tokens, Some(false));

        // Test that None is not serialized (skip_serializing_if = "Option::is_none")
        let common_ext = CommonExt::builder().build().unwrap();
        let json = serde_json::to_string(&common_ext).unwrap();
        assert!(!json.contains("skip_special_tokens"));
    }

    // --- structured_outputs fold ---

    use std::collections::HashMap;

    use crate::openai::chat_completions::NvCreateChatCompletionRequest;
    use crate::openai::completions::NvCreateCompletionRequest;
    use crate::openai::validate::validate_no_unsupported_fields;

    fn fold_value(
        common: &mut CommonExt,
        nested: serde_json::Value,
    ) -> HashMap<String, serde_json::Value> {
        let mut extra = HashMap::from([(STRUCTURED_OUTPUTS_FIELD.to_string(), nested)]);
        fold_structured_outputs(common, &mut extra, None).unwrap();
        extra
    }

    fn try_chat(body: serde_json::Value) -> anyhow::Result<NvCreateChatCompletionRequest> {
        let mut request: NvCreateChatCompletionRequest = serde_json::from_value(body).unwrap();
        fold_structured_outputs(
            &mut request.common,
            &mut request.unsupported_fields,
            request.inner.response_format.as_ref(),
        )?;
        Ok(request)
    }

    fn chat(body: serde_json::Value) -> NvCreateChatCompletionRequest {
        try_chat(body).unwrap()
    }

    #[test]
    fn structured_outputs_each_constraint_folds_into_guided_fields() {
        let mut common = CommonExt::default();
        assert!(fold_value(&mut common, serde_json::json!({"choice": ["yes", "no"]})).is_empty());
        assert_eq!(
            common.guided_choice,
            Some(vec!["yes".to_string(), "no".to_string()])
        );

        let mut common = CommonExt::default();
        assert!(fold_value(&mut common, serde_json::json!({"regex": "[0-9]{3}"})).is_empty());
        assert_eq!(common.guided_regex.as_deref(), Some("[0-9]{3}"));

        let schema =
            serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}});
        let mut common = CommonExt::default();
        assert!(fold_value(&mut common, serde_json::json!({"json": schema.clone()})).is_empty());
        assert_eq!(common.guided_json, Some(schema));

        let mut common = CommonExt::default();
        assert!(
            fold_value(
                &mut common,
                serde_json::json!({"grammar": "root ::= \"a\""})
            )
            .is_empty()
        );
        assert_eq!(common.guided_grammar.as_deref(), Some("root ::= \"a\""));

        let mut common = CommonExt::default();
        assert!(fold_value(&mut common, serde_json::json!({"json_object": true})).is_empty());
        assert_eq!(
            common.guided_json,
            Some(serde_json::json!({"type": "object"}))
        );

        let mut common = CommonExt::default();
        let extra = fold_value(
            &mut common,
            serde_json::json!({"regex": "a+", "whitespace_pattern": " ?", "disable_any_whitespace": false, "grammar": null}),
        );
        assert!(extra.is_empty());
        assert_eq!(common.guided_regex.as_deref(), Some("a+"));
        assert_eq!(common.guided_whitespace_pattern.as_deref(), Some(" ?"));
        assert_eq!(common.guided_grammar, None);
    }

    #[test]
    fn structured_outputs_replaces_top_level_guided_fields_like_vllm() {
        // vLLM's server ignores top-level guided_*; a nested constraint wins.
        let request = chat(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "guided_choice": ["a", "b"], "guided_whitespace_pattern": "x",
            "structured_outputs": {"regex": "[0-9]+"}
        }));
        assert_eq!(request.common.guided_regex.as_deref(), Some("[0-9]+"));
        assert_eq!(request.common.guided_choice, None);
        assert_eq!(request.common.guided_whitespace_pattern, None);
        let options = extract_guided_decoding_options(&request).unwrap().unwrap();
        assert_eq!(options.regex.as_deref(), Some("[0-9]+"));
        assert!(options.choice.is_none());
    }

    #[test]
    fn structured_outputs_chat_choice_reaches_guided_options_and_is_not_unsupported() {
        let request = chat(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "structured_outputs": {"choice": ["positive", "negative"]}
        }));
        let options = extract_guided_decoding_options(&request).unwrap().unwrap();
        assert_eq!(
            options.choice,
            Some(vec!["positive".to_string(), "negative".to_string()])
        );
        assert!(
            !request
                .unsupported_fields
                .contains_key(STRUCTURED_OUTPUTS_FIELD)
        );
        validate_no_unsupported_fields(&request.unsupported_fields).unwrap();
    }

    #[test]
    fn structured_outputs_completions_regex_reaches_guided_options() {
        let mut request: NvCreateCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "prompt": "x", "structured_outputs": {"regex": "[a-z]+"}
        }))
        .unwrap();
        // `/v1/completions` keeps response_format among the unknown fields, so
        // the production call passes None here too.
        fold_structured_outputs(&mut request.common, &mut request.unsupported_fields, None)
            .unwrap();
        let options = extract_guided_decoding_options(&request).unwrap().unwrap();
        assert_eq!(options.regex.as_deref(), Some("[a-z]+"));
        assert!(request.unsupported_fields.is_empty());
    }

    #[test]
    fn structured_outputs_with_response_format_conflicts_like_vllm() {
        // vLLM 0.33 merges response_format into structured_outputs and rejects two constraints.
        let request = chat(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"},
            "structured_outputs": {"choice": ["a", "b"]}
        }));
        assert!(extract_guided_decoding_options(&request).is_err());
    }

    #[test]
    fn structured_outputs_json_with_json_object_response_format_conflicts_like_vllm() {
        // vLLM 0.33: response_format.json_object sets json_object beside the
        // nested `json` -> two constraints -> 400. The folded guided_json used
        // to shadow response_format and dodge this check.
        let error = try_chat(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"},
            "structured_outputs": {
                "json": {"type": "object", "properties": {"n": {"type": "integer"}}}
            }
        }))
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("one kind of structured outputs constraint")
        );
    }

    #[test]
    fn structured_outputs_json_with_json_schema_response_format_prefers_response_format_like_vllm()
    {
        // vLLM 0.33: response_format.json_schema replaces the nested `json`.
        let rf_schema =
            serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}});
        let request = chat(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "r", "schema": rf_schema.clone()}
            },
            "structured_outputs": {
                "json": {"type": "object", "properties": {"n": {"type": "integer"}}}
            }
        }));
        let options = extract_guided_decoding_options(&request).unwrap().unwrap();
        assert_eq!(options.json, Some(rf_schema));
        assert!(request.unsupported_fields.is_empty());
    }

    #[test]
    fn structured_outputs_other_constraints_with_response_format_match_vllm() {
        // regex/choice/grammar stay two constraints next to either response
        // format (rejected by the existing validation, like vLLM's two-kind
        // check); json_object:true and response_format:json_object are one
        // constraint (vLLM sets a single field).
        let rf_json_schema = serde_json::json!({
            "type": "json_schema",
            "json_schema": {"name": "r", "schema": {"type": "object"}}
        });
        let rf_json_object = serde_json::json!({"type": "json_object"});
        let pairs = [
            (
                serde_json::json!({"regex": "[0-9]+"}),
                rf_json_object.clone(),
            ),
            (
                serde_json::json!({"regex": "[0-9]+"}),
                rf_json_schema.clone(),
            ),
            (
                serde_json::json!({"choice": ["a", "b"]}),
                rf_json_object.clone(),
            ),
            (
                serde_json::json!({"choice": ["a", "b"]}),
                rf_json_schema.clone(),
            ),
            (
                serde_json::json!({"grammar": "root ::= \"a\""}),
                rf_json_object.clone(),
            ),
            (
                serde_json::json!({"grammar": "root ::= \"a\""}),
                rf_json_schema,
            ),
        ];
        for (nested, response_format) in pairs {
            let request = chat(serde_json::json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
                "response_format": response_format,
                "structured_outputs": nested
            }));
            assert!(
                extract_guided_decoding_options(&request).is_err(),
                "expected a conflict for structured_outputs {nested:?}"
            );
        }

        let request = chat(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"},
            "structured_outputs": {"json_object": true}
        }));
        let options = extract_guided_decoding_options(&request).unwrap().unwrap();
        assert_eq!(options.json, Some(serde_json::json!({"type": "object"})));
    }

    // Controls: unchanged behavior.

    #[test]
    fn structured_outputs_control_legacy_guided_fields_untouched_without_nested_object() {
        let request = chat(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "guided_choice": ["a", "b"]
        }));
        assert_eq!(
            request.common.guided_choice,
            Some(vec!["a".to_string(), "b".to_string()])
        );
        assert!(request.unsupported_fields.is_empty());
    }

    #[test]
    fn structured_outputs_control_inexpressible_keys_keep_previous_handling() {
        // structural_tag, disable_*: true, wrong types and empty choice stay unknown fields,
        // and do not displace an existing top-level constraint.
        let mut common = CommonExt {
            guided_choice: Some(vec!["a".to_string()]),
            ..Default::default()
        };
        let extra = fold_value(
            &mut common,
            serde_json::json!({
                "structural_tag": "{}", "disable_any_whitespace": true,
                "regex": 5, "choice": [], "json_object": false
            }),
        );
        let left = extra[STRUCTURED_OUTPUTS_FIELD].as_object().unwrap();
        let mut keys: Vec<_> = left.keys().cloned().collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "choice",
                "disable_any_whitespace",
                "json_object",
                "regex",
                "structural_tag"
            ]
        );
        assert_eq!(common.guided_choice, Some(vec!["a".to_string()]));
        assert_eq!(common.guided_regex, None);

        // whitespace_pattern without a constraint is no constraint: left alone too.
        let mut common = CommonExt {
            guided_regex: Some("a+".to_string()),
            ..Default::default()
        };
        let extra = fold_value(&mut common, serde_json::json!({"whitespace_pattern": " "}));
        assert_eq!(
            extra[STRUCTURED_OUTPUTS_FIELD],
            serde_json::json!({"whitespace_pattern": " "})
        );
        assert_eq!(common.guided_regex.as_deref(), Some("a+"));
        assert_eq!(common.guided_whitespace_pattern, None);

        let mut common = CommonExt::default();
        let extra = fold_value(&mut common, serde_json::json!("not-an-object"));
        assert_eq!(
            extra[STRUCTURED_OUTPUTS_FIELD],
            serde_json::json!("not-an-object")
        );
    }

    #[test]
    fn structured_outputs_control_response_format_alone_unchanged() {
        let request = chat(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"}
        }));
        let options = extract_guided_decoding_options(&request).unwrap().unwrap();
        assert_eq!(options.json, Some(serde_json::json!({"type": "object"})));
    }
}

# n8n Universal Chat Model

Production-oriented n8n community Chat Model node that connects **AI Agent** (V1, V2, and V3) and LangChain chains to **Google Gemini (Native)**, **Anthropic Claude**, and **OpenAI-compatible / local LLM APIs** (Ollama, LM Studio, vLLM, DeepSeek, OpenRouter, LocalAI, and enterprise AI gateways).

Built for real-world agentic workflows: multi-tool sequential and parallel function calling, streaming, native structured outputs, adaptive & extended thinking, server-side tools (search, fetch, code execution), normalized error handling with selective retries, and end-to-end token and request telemetry.

---

## Table of Contents

- [Compatibility](#compatibility)
- [Installation](#installation)
- [Supported Providers & Credentials](#supported-providers--credentials)
  - [1. Google Gemini (Native)](#1-google-gemini-native)
  - [2. Anthropic (Claude)](#2-anthropic-claude)
  - [3. OpenAI Compatible / Local LLM / DeepSeek](#3-openai-compatible--local-llm--deepseek)
- [Shared Options (All Providers)](#shared-options-all-providers)
- [Structured Output Promotion in AI Agent](#structured-output-promotion-in-ai-agent)
- [Token Usage & Request Diagnostics](#token-usage--request-diagnostics)
- [Usage Reporter (Optional Telemetry Tool)](#usage-reporter-optional-telemetry-tool)
- [Execution Settings, Retries & Error Handling](#execution-settings-retries--error-handling)
- [Development & Testing](#development--testing)
- [License](#license)

---

## Compatibility

| Requirement | Supported Version |
| --- | --- |
| **n8n (target & validated)** | `2.32.6` |
| **`n8n-workflow` peer runtime** | `>=2.32.1 <3.0.0` |
| **Node.js** | `>=22.22 <25` |
| **n8n AI Agent** | V1, V2, and V3 |
| **n8n AI package** | `@n8n/n8n-nodes-langchain` `2.32.4` (`@langchain/core` `1.2.0` interoperability) |

The node lazy-loads all `@langchain/*` adapters and includes hot-reload/deduplication fallbacks so community-node updates in production n8n containers do not fail on stale module caches.

---

## Installation

### Via n8n Community Nodes UI

1. In n8n, go to **Settings → Community Nodes**.
2. Click **Install a community node**.
3. Enter `n8n-nodes-universal-chatmodel` and confirm installation.

### Via npm (Self-Hosted / Docker)

```bash
npm install n8n-nodes-universal-chatmodel
```

---

## Supported Providers & Credentials

Each provider exposes its own dedicated options under **Options** without interfering with other providers. Model dropdowns load dynamically from the configured endpoint and preserve your currently selected model across credential switches or transient API failures.

### 1. Google Gemini (Native)

* **Credential:** **Google Gemini API** (`googleGeminiApi` — API key from Google AI Studio).
* **Model selection:** Dynamic model list via `/v1beta/models` + optional **Custom Model ID** override.

**Options:**

| Option | Description |
| --- | --- |
| **Temperature / Top P / Top K / Max Output Tokens** | Standard sampling and output length controls (omitted from requests unless configured). |
| **Response MIME Type** | `text/plain` or `application/json`. |
| **Structured Output Schema (JSON)** | JSON Schema sent via Gemini's modern `responseJsonSchema` field (preserving keywords such as `additionalProperties`) and automatically forcing `application/json`. Validated before sending a request. |
| **Thinking Level (Gemini 3+)** | Reasoning depth: `MINIMAL`, `LOW`, `MEDIUM`, or `HIGH`. Do not combine with Thinking Budget. |
| **Thinking Budget (Gemini 2.5)** | Integer token budget (`-1` = dynamic, `0` = disabled where supported). Do not combine with Thinking Level. |
| **Include Thoughts** | Opt-in (`false` by default). Requests thought summaries from Gemini and exposes `thoughts` in model and AI Agent outputs. |
| **Include Gemini Request Details in Output** | Opt-in (`false` by default). Exposes `geminiRequests` with every exact request body, response (or streaming `responseChunks`), and per-request `usageMetadata`. Also enables `tokenUsage` in the AI Agent output. |
| **Model Request Timeout** | Per-request timeout in ms (default `60000`, `0` disables). Treated as a retryable transient failure when **Retry On Fail** is enabled. |
| **Recover Empty Final Responses** | Enabled by default. Performs one safe continuation request (with `functionCallingConfig: NONE`) if Gemini returns a terminal `STOP` with no text and no tool calls, aggregating billed usage across both requests. |
| **Service Tier** | `standard`, `flex` (cost-optimized), or `priority` (latency-optimized), sent as top-level `service_tier`. |
| **Safety Settings** | Custom harm category thresholds (`HATE_SPEECH`, `HARASSMENT`, `SEXUALLY_EXPLICIT`, `DANGEROUS_CONTENT`). |
| **Server-Side Tools** | **Google Search Grounding** and **Python Code Execution** (automatically sets `toolConfig.includeServerSideToolInvocations: true` when combined with AI Agent function calling). |

---

### 2. Anthropic (Claude)

* **Credential:** Uses n8n's built-in **Anthropic API** credential (`anthropicApi` — API Key + Base URL `url`), avoiding credential registration conflicts.
* **AI Gateways & Vertex AI Model Garden:** Set the **Base URL** on the `anthropicApi` credential (or via **Base URL Override** in **Options**) to point to an AI gateway such as `agentgateway`, LiteLLM, or Portkey that translates `/v1/messages` to Anthropic or GCP Vertex AI Model Garden (with GCP Service Account auth handled at the gateway). Both runtime calls and dynamic model listing (`GET /v1/models`) respect `creds.url` and `creds.baseUrl`.
* **Model selection:** Dynamic model list via `/v1/models` + optional **Custom Model ID** override.

**Options:**

| Option | Description |
| --- | --- |
| **Temperature / Max Output Tokens / Top P / Top K** | Sampling controls (`temperature` `0.0–1.0`, `maxTokens` `1–128000`, default `8192`). Automatically validated against Anthropic's thinking constraints. |
| **Structured Output Schema (JSON)** | Native Anthropic structured outputs via `output_config.format` (`type: "json_schema"`). Validated as JSON before sending; recursively defaults `additionalProperties: false` on object schemas when omitted without stripping valid keywords like `enum`. Compatible with tools and thinking. |
| **Thinking Mode** | Optional reasoning mode: **`Adaptive (Claude 4.6+ / 5+)`** (`thinking: { type: "adaptive" }`), **`Manual Budget (Extended Thinking)`** (`thinking: { type: "enabled", budget_tokens }`), or **`Disabled`** (`thinking: { type: "disabled" }`). Leave unset to use the model default. Legacy saved workflows using `thinking: true` remain fully supported. |
| **Thinking / Output Effort** | Sets `output_config.effort` to `low`, `medium`, `high`, `xhigh`, or `max`. Works paired with **Adaptive Thinking** or standalone on supported Claude models. |
| **Thinking Budget (Tokens)** | Reasoning token budget for **Manual Budget** mode (minimum `1024`, strictly less than **Max Output Tokens**). Cannot be combined with **Adaptive** or **Disabled** modes. |
| **Include Thoughts** | Opt-in (`false` by default). When enabled with thinking active, sends `display: "summarized"` and exposes `thoughts` in the Chat Model and AI Agent outputs. When disabled, thinking blocks remain hidden from public outputs and request diagnostics (while preserving signatures internally across tool-call turns). |
| **Include Anthropic Request Details in Output** | Opt-in (`false` by default). Exposes `anthropicRequests` with every exact request payload, response (or streaming `responseChunks`), and per-request raw `usageMetadata` (with thinking blocks/deltas redacted unless **Include Thoughts** is enabled). Also enables `tokenUsage` in the AI Agent output. |
| **Prompt Caching** | Optional automatic caching via top-level `cache_control`: `Disabled`, `Automatic (5-Minute TTL)` (`ttl: "5m"`), or `Automatic (1-Hour TTL)` (`ttl: "1h"`). Automatically caches growing prompt prefixes across multi-turn AI Agent calls on Anthropic and Vertex AI. |
| **Model Request Timeout** | Per-request timeout in ms (default `60000`, `0` disables). Applies to both standard and streaming calls and is treated as a retryable transient failure when **Retry On Fail** is enabled. |
| **Base URL Override** | Optional per-node override for custom proxies or AI gateways (takes precedence over credential Base URL). |
| **Custom Headers (JSON)** | Optional JSON object of additional HTTP headers sent on every Anthropic / AI Gateway request (e.g., tenant/team routing headers, gateway auth headers, or `anthropic-beta` flags such as `context-1m-2025-08-07`). |
| **Server-Side Tools** | **Web Search** (`web_search_20250305`, with **Max Uses** and **Allowed Domains**), **Web Fetch** (`web_fetch_20250910`, with **Max Uses**), and **Python Code Execution** (`code_execution_20250825`). |

---

### 3. OpenAI Compatible / Local LLM / DeepSeek

* **Credential:** **OpenAI Compatible / Local LLM API** (`openAiCompatibleApi` — optional, defaults to `http://localhost:11434/v1` and API Key `"not-needed"`).
* **Model selection:** Queries `/v1/models` (with automatic Ollama `/api/tags` fallback) + optional **Custom Model ID (Override)**.

**Options:**

| Option | Description |
| --- | --- |
| **Temperature / Max Tokens / Frequency Penalty / Presence Penalty / Seed** | Standard OpenAI-compatible sampling and determinism controls. |
| **Reasoning Effort** | `none`, `low`, `medium`, or `high` for reasoning models (e.g., OpenAI o-series, DeepSeek-R1). |
| **JSON Mode** | Sets `response_format: { type: "json_object" }`. |
| **Custom Headers (JSON)** | Additional HTTP headers serialized as JSON (e.g., OpenRouter `HTTP-Referer`/`X-Title` or custom gateway headers). |

---

## Shared Options (All Providers)

Every provider includes the following options inside **Options**:

* **System Message:** Additional system instructions appended after any system messages provided by the parent node (AI Agent or chain).
* **Include Token Usage in Output:** Opt-in (`false` by default). Exposes `tokenUsage`, raw `usageMetadata`, provider metadata (`gemini` or `anthropic`), `modelCalls`, and `modelResponses` on compatible parent-node / AI Agent outputs.
* **Include Intermediate Steps in Output:** Opt-in (`false` by default). When enabled, includes compact tool execution steps in compatible AI Agent outputs while always stripping internal LangChain `messageLog` objects and provider signatures.
* **Include Server-Side Tool Details in Output:** Enabled by default (`true`). Exposes structured `grounding` (`queries`, `sources`) and `codeExecutions` (`language`, `code`, `outcome`, `output`) on compatible parent-node outputs.
* **Usage Reporter:** Optional AI Tool connector for centralized usage/cost logging (see below).

---

## Structured Output Promotion in AI Agent

When the model returns a JSON object (via **Structured Output Schema (JSON)** in Gemini or Anthropic, or JSON Mode in OpenAI-compatible endpoints):

* LangChain and the AI Agent continue receiving text as a string internally for full compatibility.
* The parsed JSON fields are promoted directly to top-level fields on the AI Agent output item (while safely guarding against prototype pollution).
* If the schema does not define an `output` key, the AI Agent's existing `output` contract (used by Chat Trigger and downstream nodes) is preserved alongside the promoted fields.

---

## Token Usage & Request Diagnostics

### Clean Output by Default

All token counts, raw provider payloads, and thoughts are always captured internally for the Chat Model sub-node trace and **Usage Reporter**, while public **AI Agent** output stays clean unless you explicitly enable visibility options.

### Normalized `tokenUsage`

When **Include Token Usage in Output** (or **Include Request Details in Output**) is enabled, the AI Agent output includes an aggregated `tokenUsage` object across all model calls (including multi-iteration tool loops in Agent V1, V2, and V3):

```json
{
  "tokenUsage": {
    "inputTokens": 320,
    "inputUncachedTokens": 240,
    "outputTokens": 64,
    "cachedTokens": 80,
    "toolUsePromptTokens": 0,
    "thoughtsTokens": 36,
    "totalTokens": 420
  },
  "usageMetadata": { "...raw provider usage object..." },
  "modelCalls": 2,
  "modelResponses": [ "...per-call breakdown..." ]
}
```

* **Gemini:** Maps `promptTokenCount`, `cachedContentTokenCount`, `candidatesTokenCount`, `toolUsePromptTokenCount`, `thoughtsTokenCount`, `totalTokenCount`, and per-modality details, plus `gemini.clientTiming`.
* **Anthropic:** Captures raw Anthropic `usage` across both standard and streaming (`message_start` + `message_delta`) calls, accurately aggregating `input_tokens + cache_creation_input_tokens + cache_read_input_tokens`, separating `output_tokens_details.thinking_tokens` into `thoughtsTokens`, and preserving `cache_creation`, `server_tool_use`, `service_tier`, `inference_geo`, and `anthropic.clientTiming`.

### Per-Request Diagnostics (`geminiRequests` / `anthropicRequests`)

To inspect exactly what was sent to the provider on each call (system prompts, conversation history, tool schemas, tool outputs, structured output schema, thinking/effort settings, and per-call token consumption):

* Enable **Include Gemini Request Details in Output** (Gemini) or **Include Anthropic Request Details in Output** (Anthropic).
* Each entry in `geminiRequests` or `anthropicRequests` contains:
  * `call`: 1-based model call index within the AI Agent run.
  * `requestNumber`: 1-based HTTP request index within that call (for example, `2` if empty-response recovery ran).
  * `model`: target model identifier.
  * `request`: exact JSON payload sent to the provider (without API keys).
  * `response` *(non-streaming)* or `responseChunks` *(streaming)*: provider response payload, with thinking summaries omitted unless **Include Thoughts** is enabled.
  * `usageMetadata`: raw provider usage for that specific request.

> **Privacy note:** Request details are off by default because full request payloads can contain system prompts, conversation history, tool definitions, and tool results, and increase execution payload size.

---

## Usage Reporter (Optional Telemetry Tool)

Enable **Usage Reporter → Enable Usage Reporter** inside **Options** to reveal an optional **Usage Reporter** AI Tool input on the node (for example, a **Call n8n Workflow Tool** writing to a database or analytics pipeline).

After every successful model call, the connected tool receives:

| Field | Description |
| --- | --- |
| `model` | Resolved model ID. |
| `input_token`, `input_uncached_token`, `cached_token` | Input token totals and cache breakdown. |
| `output_token`, `thoughts_token`, `tool_token`, `overhead_token`, `total_token` | Output, reasoning, tool prompt, overhead (`thoughts + tool`), and total tokens. |
| `model_calls` | Always `1` per model invocation. |
| `input_text` | Either a fixed label (default `"RAG"`) or only the latest human message (**Actual User Input**), excluding system prompts and tool history. |
| `output_text` | Generated text (or serialized tool calls for tool-only turns), configurable via **Include Output Text**. |
| `workflow_id`, `workflow_name`, `execution_id`, `node` | n8n execution metadata (`node` defaults to the Chat Model node name unless **Node Label** is set). |
| `dump` | JSON string with provider, model, `tokenUsage`, raw `usageMetadata`, and provider metadata (`gemini` / `anthropic`). |

Additional guardrails:

* **Maximum Wait** (default `1000` ms, `0` = wait indefinitely): bounds how long a slow telemetry tool can delay the parent node while letting the started report finish in the background.
* **Fail Workflow if Reporter Fails** (default `false`): keeps reporting non-blocking unless strict failure is explicitly enabled, and never retries the already-completed LLM call.

---

## Execution Settings, Retries & Error Handling

Modern n8n editors hide several common execution settings on language-model sub-nodes; this node exposes native-compatible settings in the **Settings** tab:

* **Always Output Data**
* **Execute Once**
* **Retry On Fail** (**Max Tries** `2–5`, **Wait Between Tries (ms)** `0–5000`)
* **On Error** (`Stop Workflow`, `Continue`, `Continue (Using Error Output)`)

**Smart Retry & Error Normalization:**

* Retries only transient failures (`HTTP 408`, `429`, `500`, `502`, `503`, `504`, Anthropic `529 overloaded_error`, timeouts, DNS/socket/connection resets) and respects `Retry-After` / `retry-after-ms` headers.
* Never retries permanent errors (invalid credentials, invalid JSON schema, bad request, aborts) and never duplicates partial streaming output after the first chunk has been emitted.
* Normalizes errors with category, status code, request ID, actionable hints, and automatic redaction of API keys, Bearer tokens, and secrets.

---

## Development & Testing

```bash
# Install dependencies (clean lockfile install)
npm ci

# Compile TypeScript and copy node assets to dist/
npm run build

# Build and run the full test suite (Node.js built-in test runner)
npm test

# Verify release manifest and package artifacts
npm run verify:package
```

---

## License

[MIT](./LICENSE)

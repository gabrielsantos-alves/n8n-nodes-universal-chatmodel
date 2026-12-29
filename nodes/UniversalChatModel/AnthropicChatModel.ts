import { AsyncLocalStorage } from 'node:async_hooks';
import { ChatAnthropic, tools } from '@langchain/anthropic';
import type { BaseMessage } from '@langchain/core/messages';
import type { ChatGenerationChunk, ChatResult } from '@langchain/core/outputs';
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';

export interface AnthropicServerToolsOptions {
  enableWebSearch?: boolean;
  webSearchMaxUses?: number;
  webSearchAllowedDomains?: string[];
  webSearchBlockedDomains?: string[];
  // Compatibility aliases
  maxUses?: number;
  allowedDomains?: string[];
  blockedDomains?: string[];
  enableWebFetch?: boolean;
  webFetchMaxUses?: number;
  enableCodeExecution?: boolean;
}

export type AnthropicWebSearchOptions = AnthropicServerToolsOptions;

export interface AnthropicCacheControlOption {
  type: 'ephemeral';
  ttl?: '5m' | '1h';
}

export interface AnthropicUsageMetadata {
  input_tokens?: number;
  output_tokens?: number;
  cache_creation_input_tokens?: number | null;
  cache_read_input_tokens?: number | null;
  cache_creation?: Record<string, unknown> | null;
  output_tokens_details?: {
    thinking_tokens?: number;
    [key: string]: unknown;
  } | null;
  server_tool_use?: Record<string, unknown> | null;
  service_tier?: string | null;
  inference_geo?: string | null;
  [key: string]: unknown;
}

export interface AnthropicRequestDetail {
  model: string;
  request: Record<string, unknown>;
  response?: unknown;
  responseChunks?: unknown[];
  usageMetadata?: AnthropicUsageMetadata;
}

export interface AnthropicResponseMetadata {
  id?: string;
  model?: string;
  stop_reason?: string | null;
  stop_sequence?: string | null;
  service_tier?: string | null;
  inference_geo?: string | null;
  server_tool_use?: Record<string, unknown> | null;
  usage?: AnthropicUsageMetadata;
  tokenUsage?: {
    input?: number;
    inputUncached?: number;
    cacheCreation?: number;
    cacheRead?: number;
    output?: number;
    thoughts?: number;
    total?: number;
  };
  clientTiming?: {
    providerRequestMs: number;
    metadataCaptureMs: number;
    adapterOverheadMs: number;
    totalAdapterMs: number;
  };
  requestDetails?: AnthropicRequestDetail[];
  [key: string]: unknown;
}

interface AnthropicCaptureContext {
  response?: AnthropicResponseMetadata;
  requestDetails: AnthropicRequestDetail[];
  providerRequestMs: number;
  metadataCaptureMs: number;
  adapterTotalMs: number;
}

const anthropicCapture = new AsyncLocalStorage<AnthropicCaptureContext>();

import {
  augmentAnthropicMessage,
  parsePayload,
} from './AnthropicMessageAugmenter';

export { augmentAnthropicMessage };

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === 'object'
    ? (value as Record<string, unknown>)
    : undefined;
}

function jsonSnapshot<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

function createCaptureContext(): AnthropicCaptureContext {
  return {
    requestDetails: [],
    providerRequestMs: 0,
    metadataCaptureMs: 0,
    adapterTotalMs: 0,
  };
}

function requestTimeoutError(timeoutMs: number, cause?: unknown): Error {
  const error = new Error(
    `Anthropic model request timed out after ${timeoutMs} ms.`,
    cause === undefined ? undefined : { cause },
  );
  error.name = 'ModelRequestTimeoutError';
  Object.assign(error, {
    code: 'ETIMEDOUT',
    timeoutMs,
  });
  return error;
}

function timedRequestOptions(
  requestOptions: unknown,
  timeoutMs: number,
): {
  options: Record<string, unknown>;
  didTimeout: () => boolean;
  cleanup: () => void;
} {
  const options = asRecord(requestOptions) ?? {};
  if (timeoutMs <= 0) {
    return {
      options,
      didTimeout: () => false,
      cleanup: () => undefined,
    };
  }

  const controller = new AbortController();
  const parentSignal = options.signal as AbortSignal | undefined;
  let timedOut = false;
  const abortFromParent = () => controller.abort(parentSignal?.reason);

  if (parentSignal?.aborted) abortFromParent();
  else parentSignal?.addEventListener('abort', abortFromParent, { once: true });

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort(requestTimeoutError(timeoutMs));
  }, timeoutMs);

  return {
    options: {
      ...options,
      signal: controller.signal,
    },
    didTimeout: () => timedOut,
    cleanup: () => {
      clearTimeout(timer);
      parentSignal?.removeEventListener('abort', abortFromParent);
    },
  };
}

function numberOrZero(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : 0;
}

function mergeAnthropicUsage(
  existing: AnthropicUsageMetadata | undefined,
  incoming: AnthropicUsageMetadata | undefined,
): AnthropicUsageMetadata | undefined {
  if (!incoming) return existing ? structuredClone(existing) : undefined;
  if (!existing) return structuredClone(incoming);

  const merged: AnthropicUsageMetadata = structuredClone(existing);
  for (const [key, value] of Object.entries(incoming)) {
    if (value !== undefined && value !== null) {
      merged[key] = structuredClone(value);
    }
  }
  return merged;
}

export function summarizeAnthropicUsage(usage: AnthropicUsageMetadata): {
  input: number;
  inputUncached: number;
  cacheCreation: number;
  cacheRead: number;
  output: number;
  thoughts: number;
  total: number;
} {
  const baseInput = numberOrZero(usage.input_tokens);
  const cacheCreation = numberOrZero(usage.cache_creation_input_tokens);
  const cacheRead = numberOrZero(usage.cache_read_input_tokens);
  const input = baseInput + cacheCreation + cacheRead;
  const inputUncached = Math.max(input - cacheRead, 0);
  const rawOutput = numberOrZero(usage.output_tokens);
  const thoughts = numberOrZero(usage.output_tokens_details?.thinking_tokens);
  const output = Math.max(rawOutput - thoughts, 0);
  const total = input + rawOutput;

  return {
    input,
    inputUncached,
    cacheCreation,
    cacheRead,
    output,
    thoughts,
    total,
  };
}

export function formatAnthropicUsage(usage: AnthropicUsageMetadata): string {
  const summary = summarizeAnthropicUsage(usage);
  const fields: Array<[string, number | undefined]> = [
    ['Input', summary.input],
    ['Cache Read', summary.cacheRead > 0 ? summary.cacheRead : undefined],
    [
      'Cache Creation',
      summary.cacheCreation > 0 ? summary.cacheCreation : undefined,
    ],
    ['Output', summary.output],
    ['Thoughts', summary.thoughts > 0 ? summary.thoughts : undefined],
    ['Total', summary.total],
  ];

  return `Token Usage — ${fields
    .filter(([, value]) => value !== undefined)
    .map(([label, value]) => `${label}: ${value}`)
    .join(' | ')}`;
}

function sanitizeDiagnosticResponse(
  payload: unknown,
  includeThoughts: boolean,
): unknown {
  const cloned = jsonSnapshot(payload);
  if (includeThoughts) return cloned;

  const record = asRecord(cloned);
  if (record && Array.isArray(record.content)) {
    record.content = record.content.filter((block) => {
      const blockRecord = asRecord(block);
      return (
        blockRecord?.type !== 'thinking' &&
        blockRecord?.type !== 'redacted_thinking'
      );
    });
  }
  return cloned;
}

function sanitizeDiagnosticStreamEvent(
  event: unknown,
  includeThoughts: boolean,
): unknown | undefined {
  const cloned = jsonSnapshot(event);
  if (includeThoughts) return cloned;

  const record = asRecord(cloned);
  if (!record) return cloned;

  if (record.type === 'content_block_start') {
    const blockType = asRecord(record.content_block)?.type;
    if (blockType === 'thinking' || blockType === 'redacted_thinking') {
      return undefined;
    }
  }
  if (record.type === 'content_block_delta') {
    const deltaType = asRecord(record.delta)?.type;
    if (deltaType === 'thinking_delta' || deltaType === 'signature_delta') {
      return undefined;
    }
  }
  return cloned;
}

function textFromAnthropicContent(content: unknown): string {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';

  return content
    .map((block) => {
      if (typeof block === 'string') return block;
      const record = asRecord(block);
      if (!record || record.type !== 'text') return '';
      return typeof record.text === 'string' ? record.text : '';
    })
    .join('');
}

function captureNonStreamingResponse(
  context: AnthropicCaptureContext,
  payload: unknown,
): void {
  const record = asRecord(payload);
  if (!record) return;

  const usage = asRecord(record.usage) as AnthropicUsageMetadata | undefined;
  const mergedUsage = mergeAnthropicUsage(context.response?.usage, usage);
  if (mergedUsage && context.requestDetails.length > 0) {
    context.requestDetails[context.requestDetails.length - 1].usageMetadata =
      structuredClone(mergedUsage);
  }

  const serviceTier =
    typeof usage?.service_tier === 'string'
      ? usage.service_tier
      : typeof record.service_tier === 'string'
        ? record.service_tier
        : context.response?.service_tier;
  const inferenceGeo =
    typeof usage?.inference_geo === 'string'
      ? usage.inference_geo
      : context.response?.inference_geo;
  const serverToolUse =
    asRecord(usage?.server_tool_use) ?? context.response?.server_tool_use;

  context.response = {
    ...(context.response ?? {}),
    ...(typeof record.id === 'string' ? { id: record.id } : {}),
    ...(typeof record.model === 'string' ? { model: record.model } : {}),
    ...(record.stop_reason !== undefined
      ? { stop_reason: record.stop_reason as string | null }
      : {}),
    ...(record.stop_sequence !== undefined
      ? { stop_sequence: record.stop_sequence as string | null }
      : {}),
    ...(serviceTier !== undefined ? { service_tier: serviceTier } : {}),
    ...(inferenceGeo !== undefined ? { inference_geo: inferenceGeo } : {}),
    ...(serverToolUse !== undefined ? { server_tool_use: structuredClone(serverToolUse) } : {}),
    ...(mergedUsage ? { usage: mergedUsage } : {}),
  };
}

function captureStreamEvent(
  context: AnthropicCaptureContext,
  event: unknown,
): void {
  const record = asRecord(event);
  if (!record) return;

  if (record.type === 'message_start') {
    const message = asRecord(record.message);
    if (!message) return;
    captureNonStreamingResponse(context, message);
  } else if (record.type === 'message_delta') {
    const delta = asRecord(record.delta);
    const usage = asRecord(record.usage) as AnthropicUsageMetadata | undefined;
    const mergedUsage = mergeAnthropicUsage(context.response?.usage, usage);
    if (mergedUsage && context.requestDetails.length > 0) {
      context.requestDetails[context.requestDetails.length - 1].usageMetadata =
        structuredClone(mergedUsage);
    }

    const serviceTier =
      typeof mergedUsage?.service_tier === 'string'
        ? mergedUsage.service_tier
        : context.response?.service_tier;
    const inferenceGeo =
      typeof mergedUsage?.inference_geo === 'string'
        ? mergedUsage.inference_geo
        : context.response?.inference_geo;
    const serverToolUse =
      asRecord(mergedUsage?.server_tool_use) ?? context.response?.server_tool_use;

    context.response = {
      ...(context.response ?? {}),
      ...(delta?.stop_reason !== undefined
        ? { stop_reason: delta.stop_reason as string | null }
        : {}),
      ...(delta?.stop_sequence !== undefined
        ? { stop_sequence: delta.stop_sequence as string | null }
        : {}),
      ...(serviceTier !== undefined ? { service_tier: serviceTier } : {}),
      ...(inferenceGeo !== undefined ? { inference_geo: inferenceGeo } : {}),
      ...(serverToolUse !== undefined
        ? { server_tool_use: structuredClone(serverToolUse) }
        : {}),
      ...(mergedUsage ? { usage: mergedUsage } : {}),
    };
  }
}

function finalizeResponseMetadata(
  context: AnthropicCaptureContext,
): AnthropicResponseMetadata | undefined {
  if (!context.response && context.requestDetails.length === 0) {
    return undefined;
  }

  const base = context.response ? structuredClone(context.response) : {};
  const usage = base.usage;
  const summary = usage ? summarizeAnthropicUsage(usage) : undefined;

  return {
    ...base,
    ...(summary ? { tokenUsage: summary } : {}),
    ...(context.requestDetails.length > 0
      ? { requestDetails: structuredClone(context.requestDetails) }
      : {}),
    ...(context.adapterTotalMs > 0
      ? {
          clientTiming: {
            providerRequestMs: context.providerRequestMs,
            metadataCaptureMs: context.metadataCaptureMs,
            adapterOverheadMs: Math.max(
              context.adapterTotalMs -
                context.providerRequestMs -
                context.metadataCaptureMs,
              0,
            ),
            totalAdapterMs: context.adapterTotalMs,
          },
        }
      : {}),
  };
}

function attachAnthropicMetadataToMessage(
  message: any,
  metadata: AnthropicResponseMetadata,
  overwriteUsageMetadata: boolean,
): void {
  if (!message || typeof message !== 'object') return;

  if (overwriteUsageMetadata && metadata.usage) {
    const summary = summarizeAnthropicUsage(metadata.usage);
    const existingUsage = asRecord(message.usage_metadata) ?? {};
    const existingInputDetails = asRecord(existingUsage.input_token_details) ?? {};
    const existingOutputDetails = asRecord(existingUsage.output_token_details) ?? {};
    message.usage_metadata = {
      ...existingUsage,
      input_tokens: summary.input,
      output_tokens: summary.output + summary.thoughts,
      total_tokens: summary.total,
      input_token_details: {
        ...existingInputDetails,
        cache_creation: summary.cacheCreation,
        cache_read: summary.cacheRead,
      },
      output_token_details: {
        ...existingOutputDetails,
        text: summary.output,
        reasoning: summary.thoughts,
      },
    };
  }

  const cloned = structuredClone(metadata);
  message.response_metadata = {
    ...(message.response_metadata ?? {}),
    anthropic: cloned,
  };
  message.additional_kwargs = {
    ...(message.additional_kwargs ?? {}),
    anthropic: structuredClone(cloned),
  };
}

export class AnthropicChatModel extends ChatAnthropic {
  readonly serverToolsOptions?: AnthropicServerToolsOptions;
  private readonly includeThoughts: boolean;
  private readonly includeRequestDetailsInOutput: boolean;
  private readonly requestTimeoutMs: number;
  private readonly defaultCacheControl?: AnthropicCacheControlOption;
  private readonly onUsage?: (metadata: AnthropicUsageMetadata) => void;

  constructor(
    fields: any,
    serverToolsOptions?: AnthropicServerToolsOptions,
    onUsage?: (metadata: AnthropicUsageMetadata) => void,
  ) {
    const {
      includeThoughts,
      includeRequestDetailsInOutput,
      requestTimeoutMs,
      cacheControl,
      ...chatAnthropicFields
    } = fields ?? {};
    const configuredTimeout = Number(requestTimeoutMs ?? 60_000);
    const resolvedTimeoutMs = Number.isFinite(configuredTimeout)
      ? Math.max(0, Math.min(900_000, Math.trunc(configuredTimeout)))
      : 60_000;

    // Ensure the underlying Anthropic SDK timeout does not prematurely abort
    // requests when the user disables the limit (0) or requests >10 minutes.
    if (resolvedTimeoutMs === 0 || resolvedTimeoutMs > 600_000) {
      const existingClientOptions = asRecord(chatAnthropicFields.clientOptions) ?? {};
      if (existingClientOptions.timeout === undefined) {
        chatAnthropicFields.clientOptions = {
          ...existingClientOptions,
          timeout: resolvedTimeoutMs === 0 ? 3_600_000 : resolvedTimeoutMs,
        };
      }
    }

    super(chatAnthropicFields);
    this.serverToolsOptions = serverToolsOptions;
    this.includeThoughts = includeThoughts === true;
    this.includeRequestDetailsInOutput = includeRequestDetailsInOutput === true;
    this.requestTimeoutMs = resolvedTimeoutMs;
    this.defaultCacheControl =
      cacheControl &&
      typeof cacheControl === 'object' &&
      cacheControl.type === 'ephemeral'
        ? {
            type: 'ephemeral',
            ...(cacheControl.ttl === '5m' || cacheControl.ttl === '1h'
              ? { ttl: cacheControl.ttl }
              : {}),
          }
        : undefined;
    this.onUsage = onUsage;
  }

  // Backward compatibility getter
  get webSearchOptions(): AnthropicServerToolsOptions | undefined {
    if (!this.serverToolsOptions) return undefined;
    return {
      ...this.serverToolsOptions,
      maxUses: this.serverToolsOptions.webSearchMaxUses ?? this.serverToolsOptions.maxUses,
      allowedDomains: this.serverToolsOptions.webSearchAllowedDomains ?? this.serverToolsOptions.allowedDomains,
      blockedDomains: this.serverToolsOptions.webSearchBlockedDomains ?? this.serverToolsOptions.blockedDomains,
    };
  }

  override invocationParams(options?: any): any {
    const params = super.invocationParams(options);
    if (this.defaultCacheControl && params.cache_control === undefined) {
      params.cache_control = structuredClone(this.defaultCacheControl);
    }
    if (!this.serverToolsOptions) return params;

    params.tools = Array.isArray(params.tools) ? [...params.tools] : [];

    // 1. Web Search
    if (this.serverToolsOptions.enableWebSearch) {
      const hasWebSearch = params.tools.some(
        (t: any) => t && (t.type === 'web_search_20250305' || t.name === 'web_search'),
      );
      if (!hasWebSearch) {
        const maxUses = this.serverToolsOptions.webSearchMaxUses ?? this.serverToolsOptions.maxUses;
        const allowedDomains = this.serverToolsOptions.webSearchAllowedDomains ?? this.serverToolsOptions.allowedDomains;
        const blockedDomains = this.serverToolsOptions.webSearchBlockedDomains ?? this.serverToolsOptions.blockedDomains;

        if (typeof tools?.webSearch_20250305 === 'function') {
          params.tools.push(
            tools.webSearch_20250305({
              maxUses,
              allowedDomains,
              blockedDomains,
            }) as any,
          );
        } else {
          params.tools.push({
            type: 'web_search_20250305',
            name: 'web_search',
            max_uses: maxUses,
            allowed_domains: allowedDomains,
            blocked_domains: blockedDomains,
          } as any);
        }
      }
    }

    // 2. Web Fetch
    if (this.serverToolsOptions.enableWebFetch) {
      const hasWebFetch = params.tools.some(
        (t: any) => t && (t.type === 'web_fetch_20250910' || t.name === 'web_fetch'),
      );
      if (!hasWebFetch) {
        if (typeof tools?.webFetch_20250910 === 'function') {
          params.tools.push(
            tools.webFetch_20250910({
              maxUses: this.serverToolsOptions.webFetchMaxUses,
            }) as any,
          );
        } else {
          params.tools.push({
            type: 'web_fetch_20250910',
            name: 'web_fetch',
            max_uses: this.serverToolsOptions.webFetchMaxUses,
          } as any);
        }
      }
    }

    // 3. Code Execution
    if (this.serverToolsOptions.enableCodeExecution) {
      const hasCodeExecution = params.tools.some(
        (t: any) => t && (t.type === 'code_execution_20250825' || t.name === 'code_execution'),
      );
      if (!hasCodeExecution) {
        if (typeof tools?.codeExecution_20250825 === 'function') {
          params.tools.push(tools.codeExecution_20250825() as any);
        } else {
          params.tools.push({
            type: 'code_execution_20250825',
            name: 'code_execution',
          } as any);
        }
      }
    }

    return params;
  }

  override async completionWithRetry(request: any, options?: any): Promise<any> {
    const context = anthropicCapture.getStore();
    const requestDetail: AnthropicRequestDetail | undefined =
      this.includeRequestDetailsInOutput && context
        ? {
            model: String(request?.model ?? this.model),
            request: jsonSnapshot({
              ...(request ?? {}),
              ...(this.invocationKwargs ?? {}),
            }),
          }
        : undefined;
    if (requestDetail) context!.requestDetails.push(requestDetail);

    const timed = timedRequestOptions(options, this.requestTimeoutMs);
    const startedAt = Date.now();
    try {
      const response = await super.completionWithRetry(request, timed.options);
      if (context) {
        context.providerRequestMs += Date.now() - startedAt;
        const captureStartedAt = Date.now();
        if (requestDetail) {
          requestDetail.response = sanitizeDiagnosticResponse(
            response,
            this.includeThoughts,
          );
        }
        captureNonStreamingResponse(context, response);
        context.metadataCaptureMs += Date.now() - captureStartedAt;
      }

      return response;
    } catch (error) {
      if (timed.didTimeout()) {
        throw requestTimeoutError(this.requestTimeoutMs, error);
      }
      throw error;
    } finally {
      timed.cleanup();
    }
  }

  override async createStreamWithRetry(request: any, options?: any): Promise<any> {
    const context = anthropicCapture.getStore();
    const requestDetail: AnthropicRequestDetail | undefined =
      this.includeRequestDetailsInOutput && context
        ? {
            model: String(request?.model ?? this.model),
            request: jsonSnapshot({
              ...(request ?? {}),
              ...(this.invocationKwargs ?? {}),
              stream: true,
            }),
            responseChunks: [],
          }
        : undefined;
    if (requestDetail) context!.requestDetails.push(requestDetail);

    const requestTimeoutMs = this.requestTimeoutMs;
    const timed = timedRequestOptions(options, requestTimeoutMs);
    const startedAt = Date.now();
    let rawStream: any;
    try {
      rawStream = await super.createStreamWithRetry(request, timed.options);
    } catch (error) {
      timed.cleanup();
      if (timed.didTimeout()) {
        throw requestTimeoutError(requestTimeoutMs, error);
      }
      throw error;
    }

    if (!rawStream || typeof rawStream[Symbol.asyncIterator] !== 'function') {
      timed.cleanup();
      return rawStream;
    }

    const includeThoughts = this.includeThoughts;
    return {
      controller: rawStream.controller,
      async *[Symbol.asyncIterator]() {
        try {
          for await (const event of rawStream) {
            const captureStartedAt = Date.now();
            if (context) {
              if (requestDetail?.responseChunks) {
                const diagnosticEvent = sanitizeDiagnosticStreamEvent(
                  event,
                  includeThoughts,
                );
                if (diagnosticEvent !== undefined) {
                  requestDetail.responseChunks.push(diagnosticEvent);
                }
              }
              captureStreamEvent(context, event);
              context.metadataCaptureMs += Date.now() - captureStartedAt;
            }
            yield event;
          }
          if (context) context.providerRequestMs += Date.now() - startedAt;
        } catch (error) {
          if (timed.didTimeout()) {
            throw requestTimeoutError(requestTimeoutMs, error);
          }
          throw error;
        } finally {
          timed.cleanup();
        }
      },
    };
  }

  override async _generate(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    const context = createCaptureContext();
    const adapterStartedAt = Date.now();
    const result = await anthropicCapture.run(context, () =>
      super._generate(messages, options, runManager),
    );
    context.adapterTotalMs += Date.now() - adapterStartedAt;

    const anthropicMeta = finalizeResponseMetadata(context);

    for (const generation of result.generations) {
      if (generation.message) {
        augmentAnthropicMessage(generation.message);
        if (anthropicMeta) {
          attachAnthropicMetadataToMessage(
            generation.message,
            anthropicMeta,
            true,
          );
        }
        if (
          (!generation.text || generation.text.length === 0) &&
          Array.isArray(generation.message.content)
        ) {
          const extractedText = textFromAnthropicContent(
            generation.message.content,
          );
          if (extractedText.length > 0) {
            generation.text = extractedText;
          }
        }
      }
    }

    if (anthropicMeta) {
      result.llmOutput = {
        ...(result.llmOutput ?? {}),
        anthropic: structuredClone(anthropicMeta),
      };
      if (anthropicMeta.usage) {
        this.onUsage?.(structuredClone(anthropicMeta.usage));
      }
    }

    return result;
  }

  override async *_streamResponseChunks(
    messages: BaseMessage[],
    options: any,
    runManager?: CallbackManagerForLLMRun,
  ): AsyncGenerator<ChatGenerationChunk> {
    const existingContext = anthropicCapture.getStore();
    const ownsContext = !existingContext;
    const context = existingContext ?? createCaptureContext();
    const adapterStartedAt = Date.now();

    const accumulatedSources: Array<{ title?: string; url?: string }> = [];
    const accumulatedQueries = new Set<string>();
    const accumulatedCodeExecutions: Array<{ language?: string; code?: string }> = [];
    const seenUrls = new Set<string>();
    const blockByIndex = new Map<number, { type?: string; name?: string; input?: string }>();

    const addSource = (url?: string, title?: string) => {
      if (!url && !title) return;
      const key = url ?? title ?? '';
      if (seenUrls.has(key)) return;
      seenUrls.add(key);
      accumulatedSources.push({ ...(title ? { title } : {}), ...(url ? { url } : {}) });
    };

    const iterator = anthropicCapture.run(context, () =>
      super._streamResponseChunks(messages, options ?? ({} as any), runManager),
    );

    let pending: ChatGenerationChunk | undefined;

    while (true) {
      const next = await anthropicCapture.run(context, () => iterator.next());
      if (next.done) break;
      const chunk = next.value;

      if (Array.isArray(chunk.message?.content)) {
        for (const block of chunk.message.content) {
          if (!block || typeof block !== 'object') continue;

          // Prevent "undefined" token leakage when @langchain/anthropic emits
          // citation blocks as type: 'text' without a 'text' property.
          if ((block as any).type === 'text' && (block as any).text === undefined) {
            (block as any).text = '';
          }

          if (Array.isArray((block as any).citations)) {
            for (const citation of (block as any).citations) {
              if (citation && typeof citation === 'object') {
                addSource(citation.url ?? citation.uri, citation.title ?? citation.document_title);
              }
            }
          }

          if ((block as any).type === 'web_search_tool_result') {
            let items = (block as any).content;
            if (typeof items === 'string') {
              try {
                items = JSON.parse(items);
              } catch {}
            }
            if (Array.isArray(items)) {
              for (const item of items) {
                if (item && typeof item === 'object') {
                  addSource(item.url ?? item.uri, item.title ?? item.name);
                }
              }
            }
          }

          const index = typeof (block as any).index === 'number' ? (block as any).index : undefined;
          let type = (block as any).type;
          let name = (block as any).name;
          let input = (block as any).input;

          if (index !== undefined) {
            const recorded = blockByIndex.get(index) ?? {};
            if (type && !type.includes('delta')) recorded.type = type;
            if (name) recorded.name = name;
            if (typeof input === 'string') {
              recorded.input = (recorded.input ?? '') + input;
            } else if (input && typeof input === 'object') {
              recorded.input = JSON.stringify(input);
            }
            blockByIndex.set(index, recorded);

            type = recorded.type ?? type;
            name = recorded.name ?? name;
            input = recorded.input ?? input;
          }

          if ((type === 'tool_use' || type === 'server_tool_use') && typeof name === 'string') {
            const parsed = parsePayload(input);
            if (name.includes('web_search')) {
              const q = typeof parsed?.query === 'string'
                ? parsed.query
                : typeof input === 'string' && !input.startsWith('{')
                  ? input
                  : undefined;
              if (q?.trim()) accumulatedQueries.add(q.trim());
              if (Array.isArray(parsed?.queries)) {
                for (const item of parsed.queries) {
                  if (typeof item === 'string' && item.trim()) accumulatedQueries.add(item.trim());
                }
              }
            } else if (name.includes('web_fetch')) {
              const u = typeof parsed?.url === 'string' ? parsed.url.trim() : undefined;
              const t = typeof parsed?.title === 'string' ? parsed.title.trim() : undefined;
              if (u || t) addSource(u, t);
            } else if (name.includes('code_execution')) {
              const code = typeof parsed?.code === 'string'
                ? parsed.code
                : typeof input === 'string' && !input.startsWith('{')
                  ? input
                  : undefined;
              if (code && !accumulatedCodeExecutions.some((c) => c.code === code)) {
                accumulatedCodeExecutions.push({
                  language: parsed?.language ?? 'python',
                  code,
                });
              }
            }
          }
        }
      }

      const msg = chunk.message as any;
      if (Array.isArray(msg?.tool_call_chunks)) {
        for (const tc of msg.tool_call_chunks) {
          if (tc && typeof tc.name === 'string' && tc.name.includes('web_search')) {
            const parsed = parsePayload(tc.args);
            if (typeof parsed?.query === 'string' && parsed.query.trim()) {
              accumulatedQueries.add(parsed.query.trim());
            }
          }
        }
      }

      if (accumulatedQueries.size > 0 || accumulatedSources.length > 0) {
        const grounding: Record<string, any> = {};
        if (accumulatedQueries.size > 0) grounding.queries = Array.from(accumulatedQueries);
        if (accumulatedSources.length > 0) grounding.sources = structuredClone(accumulatedSources);
        if (msg) {
          msg.response_metadata = {
            ...(msg.response_metadata ?? {}),
            grounding,
          };
        }
      }

      if (accumulatedCodeExecutions.length > 0 && msg) {
        msg.response_metadata = {
          ...(msg.response_metadata ?? {}),
          codeExecutions: structuredClone(accumulatedCodeExecutions),
        };
      }

      if (pending) {
        yield pending;
      }
      pending = chunk;
    }

    if (ownsContext) {
      context.adapterTotalMs += Date.now() - adapterStartedAt;
    }

    if (pending) {
      if (pending.message) {
        augmentAnthropicMessage(pending.message);
        if (ownsContext) {
          const anthropicMeta = finalizeResponseMetadata(context);
          if (anthropicMeta) {
            attachAnthropicMetadataToMessage(
              pending.message,
              anthropicMeta,
              false,
            );
            if (anthropicMeta.usage) {
              this.onUsage?.(structuredClone(anthropicMeta.usage));
            }
          }
        }
      }
      yield pending;
    }
  }
}

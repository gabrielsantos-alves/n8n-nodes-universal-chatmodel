const test = require('node:test');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

const {
  GeminiChatModel,
  formatGeminiUsage,
} = require('../dist/nodes/UniversalChatModel/GeminiChatModel.js');
const {
  AnthropicChatModel,
  augmentAnthropicMessage,
} = require('../dist/nodes/UniversalChatModel/AnthropicChatModel.js');
const {
  applyModelRetry,
  getModelExecutionSettings,
  UniversalChatModel,
} = require('../dist/nodes/UniversalChatModel/UniversalChatModel.node.js');
const {
  normalizeModelError,
} = require('../dist/nodes/UniversalChatModel/ModelError.js');
const {
  parseStructuredOutput,
} = require('../dist/nodes/UniversalChatModel/StructuredOutput.js');
const {
  installAgentOutputBridge,
  recordAgentModelMetadata,
} = require('../dist/nodes/UniversalChatModel/AgentOutputBridge.js');
const {
  extractObservableToolCalls,
  observableGenerationText,
} = require('../dist/nodes/UniversalChatModel/UniversalChatModelTracing.js');
const {
  AIMessage: N8n2326AIMessage,
  HumanMessage: N8n2326HumanMessage,
  ToolMessage: N8n2326ToolMessage,
  isAIMessage: isN8n2326AIMessage,
} = require('langchain-core-n8n-2326/messages');
const {
  DynamicStructuredTool: N8n2326DynamicStructuredTool,
} = require('langchain-core-n8n-2326/tools');
const {
  AIMessage,
  AIMessageChunk,
  HumanMessage,
  SystemMessage,
} = require('@langchain/core/messages');
const {
  ChatGenerationChunk,
} = require('@langchain/core/outputs');
const { z } = require('zod');

async function readFetchJson(request, init) {
  if (request && typeof request.clone === 'function') {
    return JSON.parse(await request.clone().text());
  }
  const body = init?.body;
  if (typeof body === 'string') return JSON.parse(body);
  if (body instanceof Uint8Array) {
    return JSON.parse(new TextDecoder().decode(body));
  }
  throw new Error('The mocked request did not contain a readable JSON body.');
}

const usageMetadata = {
  promptTokenCount: 100,
  cachedContentTokenCount: 60,
  candidatesTokenCount: 20,
  toolUsePromptTokenCount: 7,
  thoughtsTokenCount: 13,
  totalTokenCount: 140,
  promptTokensDetails: [{ modality: 'TEXT', tokenCount: 100 }],
  cacheTokensDetails: [{ modality: 'TEXT', tokenCount: 60 }],
  candidatesTokensDetails: [{ modality: 'TEXT', tokenCount: 20 }],
  toolUsePromptTokensDetails: [{ modality: 'TEXT', tokenCount: 7 }],
};

function makeGeminiResponse() {
  return {
    candidates: [
      {
        content: {
          role: 'model',
          parts: [
            { text: 'Resumo do raciocínio', thought: true },
            { text: 'Resposta final', thoughtSignature: 'signature' },
          ],
        },
        finishReason: 'STOP',
        index: 0,
      },
    ],
    usageMetadata,
    modelVersion: 'gemini-test-001',
    responseId: 'response-test',
  };
}

test('package targets the runtime dependency set used by n8n 2.32.6', () => {
  const packageJson = JSON.parse(
    readFileSync(join(__dirname, '..', 'package.json'), 'utf8'),
  );

  assert.equal(packageJson.engines.node, '>=22.22 <25');
  assert.equal(packageJson.peerDependencies['n8n-workflow'], '>=2.32.1 <3.0.0');
  assert.equal(packageJson.devDependencies['n8n-workflow'], '2.32.1');
  assert.equal(
    packageJson.devDependencies['langchain-core-n8n-2326'],
    'npm:@langchain/core@1.2.0',
  );
  assert.equal(packageJson.dependencies['@langchain/core'], '1.2.4');
  assert.equal(packageJson.dependencies['@anthropic-ai/sdk'], '^0.115.0');
  assert.equal(packageJson.dependencies['@langchain/anthropic'], '1.5.3');
  assert.equal(packageJson.dependencies['@google/generative-ai'], '0.24.0');
  assert.equal(packageJson.dependencies['@langchain/google-genai'], '2.1.24');
  assert.equal(packageJson.dependencies['@langchain/openai'], '1.5.5');
  assert.equal(packageJson.dependencies.langsmith, '0.14.0');
});

test('AnthropicMessageAugmenter is isolated and pure without importing langchain anthropic directly', () => {
  const { augmentAnthropicMessage: pureAugment } = require('../dist/nodes/UniversalChatModel/AnthropicMessageAugmenter.js');
  const message = {
    content: [
      {
        type: 'tool_use',
        name: 'web_search',
        input: { query: 'n8n community nodes' },
      },
    ],
  };
  pureAugment(message);
  assert.deepEqual(message.response_metadata?.grounding?.queries, ['n8n community nodes']);
});

test('AgentOutputBridge module resolution fallback recovers when npm deduplicates nested zod during hot update', () => {
  const fs = require('node:fs');
  const os = require('node:os');
  const path = require('node:path');
  const Module = require('node:module');

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ucm-hot-update-'));
  try {
    const nestedPkgDir = path.join(tmp, 'node_modules', '@langchain', 'core', 'node_modules', 'fake-zod');
    const hoistedPkgDir = path.join(tmp, 'node_modules', 'fake-zod');
    fs.mkdirSync(path.join(nestedPkgDir, 'v4', 'core'), { recursive: true });
    fs.writeFileSync(
      path.join(nestedPkgDir, 'package.json'),
      JSON.stringify({ name: 'fake-zod', exports: { './v4/core': './v4/core/index.cjs' } }),
    );
    fs.writeFileSync(path.join(nestedPkgDir, 'v4', 'core', 'index.cjs'), 'module.exports = { ok: true };');

    const parentMod = {
      filename: path.join(tmp, 'node_modules', '@langchain', 'core', 'index.js'),
      paths: [
        path.join(tmp, 'node_modules', '@langchain', 'core', 'node_modules'),
        path.join(tmp, 'node_modules'),
      ],
    };

    const firstResolved = Module._resolveFilename('fake-zod/v4/core', parentMod);
    assert.equal(firstResolved, path.join(nestedPkgDir, 'v4', 'core', 'index.cjs'));

    // Simulate npm hot-update moving fake-zod from nested @langchain/core/node_modules to top-level node_modules
    fs.renameSync(nestedPkgDir, hoistedPkgDir);

    const secondResolved = Module._resolveFilename('fake-zod/v4/core', parentMod);
    assert.equal(secondResolved, path.join(hoistedPkgDir, 'v4', 'core', 'index.cjs'));
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('AgentOutputBridge recovers when stale Module._pathCache points to deleted langsmith .cjs after hot update', () => {
  const fs = require('node:fs');
  const os = require('node:os');
  const path = require('node:path');
  const Module = require('node:module');

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ucm-langsmith-hot-update-'));
  try {
    const nestedDir = path.join(tmp, 'node_modules', '@langchain', 'core', 'node_modules', 'fake-langsmith');
    const hoistedDir = path.join(tmp, 'node_modules', 'fake-langsmith');
    fs.mkdirSync(nestedDir, { recursive: true });
    fs.writeFileSync(
      path.join(nestedDir, 'package.json'),
      JSON.stringify({
        name: 'fake-langsmith',
        type: 'module',
        exports: { './run_trees': { require: './run_trees.cjs' } },
      }),
    );
    fs.writeFileSync(path.join(nestedDir, 'run_trees.cjs'), 'module.exports = { version: "0.8.11" };');

    const parentMod = {
      filename: path.join(tmp, 'node_modules', '@langchain', 'core', 'dist', 'tracers', 'base.cjs'),
      paths: [
        path.join(tmp, 'node_modules', '@langchain', 'core', 'node_modules'),
        path.join(tmp, 'node_modules'),
      ],
    };

    const firstResolved = Module._resolveFilename('fake-langsmith/run_trees', parentMod);
    assert.equal(firstResolved, path.join(nestedDir, 'run_trees.cjs'));

    // Replace nested .cjs package with hoisted .js CJS package (langsmith 0.8.x -> 0.14.0)
    // WITHOUT clearing Module._pathCache manually, simulating n8n's unloadAll().
    fs.rmSync(nestedDir, { recursive: true, force: true });
    fs.mkdirSync(hoistedDir, { recursive: true });
    fs.writeFileSync(
      path.join(hoistedDir, 'package.json'),
      JSON.stringify({
        name: 'fake-langsmith',
        type: 'commonjs',
        exports: { './run_trees': { require: './run_trees.js' } },
      }),
    );
    fs.writeFileSync(path.join(hoistedDir, 'run_trees.js'), 'module.exports = { version: "0.14.0" };');

    const secondResolved = Module._resolveFilename('fake-langsmith/run_trees', parentMod);
    assert.equal(secondResolved, path.join(hoistedDir, 'run_trees.js'));
    assert.deepEqual(require(secondResolved), { version: '0.14.0' });
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('switching credentials does not trigger n8n mainAuthField parameter reset and preserves selected model', async () => {
  const { NodeHelpers } = require('n8n-workflow');
  const node = new UniversalChatModel();
  const description = node.description;

  // Verify n8n's findAlternativeAuthField() does NOT classify `provider` as mainNodeAuthField
  // (all provider values must NOT be covered solely by credentials[].displayOptions.show).
  const providerProp = description.properties.find((p) => p.name === 'provider');
  const shownProviderValues = new Set();
  for (const cred of description.credentials) {
    for (const val of cred.displayOptions?.show?.provider ?? []) {
      shownProviderValues.add(String(val));
    }
  }
  const allProviderValuesCoveredByShow = providerProp.options.every((opt) =>
    shownProviderValues.has(String(opt.value)),
  );
  assert.equal(allProviderValuesCoveredByShow, false);

  // Verify each provider still displays ONLY its matching credential via NodeHelpers.displayParameter
  const visibleCredsFor = (provider) =>
    description.credentials
      .filter((cred) =>
        NodeHelpers.displayParameter(
          { provider },
          cred,
          { typeVersion: 1 },
          description,
        ),
      )
      .map((cred) => cred.name);

  assert.deepEqual(visibleCredsFor('gemini'), ['googleGeminiApi']);
  assert.deepEqual(visibleCredsFor('anthropic'), ['anthropicApi']);
  assert.deepEqual(visibleCredsFor('openai_compatible'), ['openAiCompatibleApi']);

  // Also verify saved legacy workflows with omitted default `provider` never show openAiCompatibleApi
  const visibleWhenProviderOmitted = description.credentials
    .filter((cred) =>
      NodeHelpers.displayParameter({}, cred, { typeVersion: 1 }, description),
    )
    .map((cred) => cred.name);
  assert.deepEqual(visibleWhenProviderOmitted, []);

  // Verify dynamic loadOptions methods keep the currently selected model on credential swap
  const geminiOptions = await node.methods.loadOptions.getGeminiModels.call({
    getCredentials: async () => ({ apiKey: 'test-key' }),
    getCurrentNodeParameter: (name) => (name === 'geminiModel' ? 'gemini-2.5-pro-custom' : undefined),
    helpers: {
      httpRequest: async () => {
        throw new Error('temporary network error');
      },
    },
  });
  assert.equal(
    geminiOptions.some((opt) => opt.value === 'gemini-2.5-pro-custom'),
    true,
  );

  const anthropicOptions = await node.methods.loadOptions.getAnthropicModels.call({
    getCredentials: async () => ({ apiKey: 'test-key' }),
    getCurrentNodeParameter: (name) => (name === 'anthropicModel' ? 'claude-custom-model' : undefined),
    helpers: {
      httpRequest: async () => ({ data: [{ id: 'claude-sonnet-5-5', display_name: 'Claude Sonnet 5.5' }] }),
    },
  });
  assert.equal(
    anthropicOptions.some((opt) => opt.value === 'claude-custom-model'),
    true,
  );

  const openAiOptions = await node.methods.loadOptions.getOpenAiModels.call({
    getCredentials: async () => ({ baseUrl: 'http://localhost:11434/v1', apiKey: 'new-key' }),
    getCurrentNodeParameter: (name) => (name === 'openaiModel' ? 'my-custom-vllm-model' : undefined),
    helpers: {
      httpRequest: async () => ({ data: [{ id: 'gpt-4o' }] }),
    },
  });
  assert.equal(
    openAiOptions.some((opt) => opt.value === 'my-custom-vllm-model'),
    true,
  );
});

test('Gemini generation controls are optional collection entries', () => {
  const description = new UniversalChatModel().description;
  const options = description.properties.find((property) => property.name === 'geminiOptions');

  assert.equal(options.type, 'collection');
  assert.deepEqual(options.default, {});
  assert.deepEqual(
    options.options.map((option) => option.name),
    [
      'temperature',
      'topP',
      'topK',
      'maxOutputTokens',
      'responseMimeType',
      'responseSchema',
      'thinkingLevel',
      'thinkingBudget',
      'includeThoughts',
      'includeRequestDetailsInOutput',
      'requestTimeoutMs',
      'recoverEmptyResponses',
      'serviceTier',
      'safetySettings',
      'serverSideTools',
      'systemMessage',
      'includeTokenUsageInAgentOutput',
      'includeIntermediateStepsInOutput',
      'includeServerToolDetailsInOutput',
      'usageReporter',
    ],
  );
  assert.equal(
    description.properties.some((property) =>
      /^gemini(Temperature|TopP|TopK|MaxTokens|ResponseMimeType)$/.test(property.name),
    ),
    false,
  );
  const responseSchema = options.options.find((option) => option.name === 'responseSchema');
  assert.deepEqual(JSON.parse(responseSchema.default), {
    type: 'object',
    properties: {
      message: { type: 'string' },
    },
    additionalProperties: false,
    required: ['message'],
  });
  assert.equal(
    description.properties.some((property) => property.name === 'geminiApiKey'),
    false,
  );
  assert.equal(
    description.properties.some((property) =>
      ['baseUrl', 'openaiApiKey'].includes(property.name),
    ),
    false,
  );
  const credentials = Object.fromEntries(
    description.credentials.map((credential) => [credential.name, credential]),
  );
  assert.equal(credentials.googleGeminiApi.required, true);
  assert.equal(credentials.anthropicApi.required, true);
  assert.equal(credentials.openAiCompatibleApi.required, false);
});

test('Usage Reporter is an optional AI Tool input with configurable privacy controls', () => {
  const description = new UniversalChatModel().description;
  assert.equal(
    description.inputs,
    '={{ (($parameter.provider === "gemini" && $parameter.geminiOptions && (($parameter.geminiOptions.usageReporter && $parameter.geminiOptions.usageReporter.settings && $parameter.geminiOptions.usageReporter.settings.enabled) || $parameter.geminiOptions.enableUsageReporter)) || ($parameter.provider === "anthropic" && $parameter.anthropicOptions && (($parameter.anthropicOptions.usageReporter && $parameter.anthropicOptions.usageReporter.settings && $parameter.anthropicOptions.usageReporter.settings.enabled) || $parameter.anthropicOptions.enableUsageReporter)) || ($parameter.provider === "openai_compatible" && $parameter.openaiOptions && (($parameter.openaiOptions.usageReporter && $parameter.openaiOptions.usageReporter.settings && $parameter.openaiOptions.usageReporter.settings.enabled) || $parameter.openaiOptions.enableUsageReporter)) || $parameter.enableUsageReporter) ? [{ type: "ai_tool", displayName: "Usage Reporter", required: false, maxConnections: 1 }] : [] }}',
  );

  const geminiOptions = description.properties.find(
    (property) => property.name === 'geminiOptions',
  );
  const anthropicOptions = description.properties.find(
    (property) => property.name === 'anthropicOptions',
  );
  const openaiOptions = description.properties.find(
    (property) => property.name === 'openaiOptions',
  );
  const reportingNames = [
    'systemMessage',
    'includeTokenUsageInAgentOutput',
    'includeIntermediateStepsInOutput',
    'usageReporter',
  ];

  for (const options of [geminiOptions, anthropicOptions, openaiOptions]) {
    const nested = Object.fromEntries(
      options.options.map((option) => [option.name, option]),
    );
    assert.deepEqual(
      options.options
        .map((option) => option.name)
        .filter((name) => reportingNames.includes(name)),
      reportingNames,
    );
    assert.equal(nested.systemMessage.default, '');
    assert.equal(
      nested.includeTokenUsageInAgentOutput.displayName,
      'Include Token Usage in Output',
    );
    assert.equal(nested.includeTokenUsageInAgentOutput.default, false);
    assert.equal(
      nested.includeIntermediateStepsInOutput.displayName,
      'Include Intermediate Steps in Output',
    );
    assert.equal(nested.includeIntermediateStepsInOutput.default, false);
    assert.equal(nested.usageReporter.type, 'fixedCollection');
    const reporterValues = Object.fromEntries(
      nested.usageReporter.options[0].values.map((option) => [
        option.name,
        option,
      ]),
    );
    assert.deepEqual(Object.keys(reporterValues), [
      'enabled',
      'nodeLabel',
      'inputTextMode',
      'inputTextLabel',
      'includeOutputText',
      'reporterMaxWaitMs',
      'failOnReporterError',
    ]);
    assert.equal(reporterValues.enabled.default, false);
    assert.deepEqual(reporterValues.nodeLabel.displayOptions.show, {
      enabled: [true],
    });
    assert.equal(reporterValues.inputTextMode.default, 'label');
    assert.equal(
      reporterValues.inputTextMode.options.find(
        (option) => option.value === 'prompt',
      ).name,
      'Actual User Input',
    );
    assert.equal(reporterValues.inputTextLabel.default, 'RAG');
    assert.equal(reporterValues.reporterMaxWaitMs.default, 1000);
  }

  assert.deepEqual(
    description.properties
      .map((property) => property.name)
      .filter((name) =>
        [
          'systemMessage',
          'includeTokenUsageInAgentOutput',
          'includeIntermediateStepsInOutput',
          'enableUsageReporter',
          'usageReportingOptions',
        ].includes(name),
      ),
    [],
  );
});

test('model execution controls are available in the Settings tab', () => {
  const description = new UniversalChatModel().description;
  const settings = Object.fromEntries(
    description.properties
      .filter((property) => property.isNodeSetting)
      .map((property) => [property.name, property]),
  );

  assert.deepEqual(
    Object.keys(settings),
    [
      'alwaysOutputData',
      'executeOnce',
      'retryOnFail',
      'maxTries',
      'waitBetweenTries',
      'onError',
    ],
  );
  assert.equal(settings.alwaysOutputData.displayName, 'Always Output Data');
  assert.equal(settings.executeOnce.displayName, 'Execute Once');
  assert.equal(settings.retryOnFail.displayName, 'Retry On Fail');
  assert.equal(settings.maxTries.default, 3);
  assert.equal(settings.maxTries.typeOptions.minValue, 2);
  assert.equal(settings.maxTries.typeOptions.maxValue, 5);
  assert.deepEqual(settings.maxTries.displayOptions.show, {
    retryOnFail: [true],
  });
  assert.equal(settings.waitBetweenTries.default, 1000);
  assert.equal(settings.waitBetweenTries.typeOptions.minValue, 0);
  assert.equal(settings.waitBetweenTries.typeOptions.maxValue, 5000);
  assert.deepEqual(settings.waitBetweenTries.displayOptions.show, {
    retryOnFail: [true],
  });
  assert.equal(settings.onError.displayName, 'On Error');
  assert.equal(settings.onError.default, 'stopWorkflow');
  assert.deepEqual(
    settings.onError.options.map((option) => ({
      name: option.name,
      value: option.value,
    })),
    [
      { name: 'Stop Workflow', value: 'stopWorkflow' },
      { name: 'Continue', value: 'continueRegularOutput' },
      {
        name: 'Continue (Using Error Output)',
        value: 'continueErrorOutput',
      },
    ],
  );
});

test('n8n 2.32.6 exposes the model execution settings hidden for subnodes', () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-core-2.32.1',
    'load-node.cjs',
  );
  const output = execFileSync(process.execPath, [fixture], {
    encoding: 'utf8',
  });

  assert.deepEqual(JSON.parse(output), [
    'alwaysOutputData',
    'executeOnce',
    'retryOnFail',
    'maxTries',
    'waitBetweenTries',
    'onError',
  ]);
});

test('native node fields resolve all execution settings used by the runtime', () => {
  const parameters = {};
  const context = {
    getNodeParameter(_name, _itemIndex, fallback) {
      return fallback;
    },
    getNode() {
      return {
        parameters,
        alwaysOutputData: true,
        executeOnce: true,
        retryOnFail: true,
        maxTries: 5,
        waitBetweenTries: 250,
        onError: 'continueRegularOutput',
      };
    },
  };

  assert.deepEqual(getModelExecutionSettings(context, 0), {
    alwaysOutputData: true,
    executeOnce: true,
    retryOnFail: true,
    maxTries: 5,
    waitBetweenTries: 250,
    onError: 'continueRegularOutput',
  });
});

test('Retry On Fail retries Gemini calls using Max Tries', async () => {
  const originalFetch = global.fetch;
  let calls = 0;
  global.fetch = async () => {
    calls += 1;
    if (calls < 3) {
      return new Response(
        JSON.stringify({ error: { code: 503, message: 'temporarily unavailable' } }),
        {
          status: 503,
          headers: { 'content-type': 'application/json' },
        },
      );
    }

    return new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {},
    modelRetryOnFail: true,
    modelMaxTries: 3,
    modelWaitBetweenTries: 0,
  };
  const outputs = [];
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData(connectionType, index, data) {
      outputs.push({ connectionType, index, data });
    },
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const response = await supplied.response.invoke('teste de retry');

    assert.equal(calls, 3);
    assert.equal(response.text, 'Resposta final');
    assert.equal(outputs.length, 1);
  } finally {
    global.fetch = originalFetch;
  }
});

test('native n8n 2.32.6 retry settings drive model API retries', async () => {
  const originalFetch = global.fetch;
  let calls = 0;
  global.fetch = async () => {
    calls += 1;
    if (calls === 1) {
      return new Response(
        JSON.stringify({ error: { code: 503, message: 'temporarily unavailable' } }),
        {
          status: 503,
          headers: { 'content-type': 'application/json' },
        },
      );
    }

    return new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {},
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return {
        name: 'Universal Chat Model',
        parameters,
        retryOnFail: true,
        maxTries: 2,
        waitBetweenTries: 0,
      };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const response = await supplied.response.invoke('retry nativo');

    assert.equal(calls, 2);
    assert.equal(response.text, 'Resposta final');
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini error mapper classifies API, transport, tool, schema, and safety failures', () => {
  const cases = [
    [
      {
        name: 'RequestError',
        statusCode: 401,
        data: {
          error: {
            code: 401,
            status: 'UNAUTHENTICATED',
            message: 'API key not valid',
          },
        },
      },
      'authentication',
      false,
    ],
    [
      {
        name: 'RequestError',
        statusCode: 403,
        data: {
          error: {
            code: 403,
            status: 'PERMISSION_DENIED',
            message: 'Permission denied',
          },
        },
      },
      'permission',
      false,
    ],
    [
      {
        name: 'RequestError',
        statusCode: 404,
        data: {
          error: {
            code: 404,
            status: 'NOT_FOUND',
            message: 'Model gemini-missing was not found',
          },
        },
      },
      'model_not_found',
      false,
    ],
    [
      {
        name: 'RequestError',
        statusCode: 429,
        headers: { 'retry-after': '2' },
        data: {
          error: {
            code: 429,
            status: 'RESOURCE_EXHAUSTED',
            message: 'Project quota exceeded for requests per minute',
          },
        },
      },
      'quota',
      true,
    ],
    [
      {
        name: 'RequestError',
        statusCode: 503,
        data: {
          error: {
            code: 503,
            status: 'UNAVAILABLE',
            message: 'The service is temporarily unavailable',
          },
        },
      },
      'server',
      true,
    ],
    [
      {
        name: 'RequestError',
        statusCode: 504,
        data: {
          error: {
            code: 504,
            status: 'DEADLINE_EXCEEDED',
            message: 'Deadline exceeded',
          },
        },
      },
      'timeout',
      true,
    ],
    [
      {
        name: 'RequestError',
        statusCode: 400,
        data: {
          error: {
            code: 400,
            status: 'INVALID_ARGUMENT',
            message:
              'Function call search in content block 2 is missing a thought_signature',
          },
        },
      },
      'tool_protocol',
      false,
    ],
    [
      {
        name: 'InvalidToolError',
        message:
          'properties: should be non-empty for OBJECT type in function declaration',
      },
      'tool_schema',
      false,
    ],
    [
      {
        name: 'MalformedOutputError',
        message: 'Cannot parse structured output as JSON',
      },
      'structured_output',
      false,
    ],
    [
      {
        name: 'PromptBlockedError',
        message: 'Prompt was blocked: SAFETY',
      },
      'safety',
      false,
    ],
    [
      {
        name: 'TypeError',
        message: 'fetch failed',
        cause: {
          name: 'Error',
          code: 'ENOTFOUND',
          message: 'getaddrinfo ENOTFOUND invalid.example',
        },
      },
      'dns',
      true,
    ],
    [
      {
        name: 'TypeError',
        code: 'ERR_INVALID_URL',
        message: 'Invalid URL',
      },
      'invalid_url',
      false,
    ],
  ];

  for (const [error, category, retryable] of cases) {
    const details = normalizeModelError(error, 'gemini');
    assert.equal(details.category, category, JSON.stringify(error));
    assert.equal(details.retryable, retryable, JSON.stringify(error));
  }

  const quota = normalizeModelError(cases[3][0], 'gemini');
  assert.equal(quota.retryAfterMs, 2_000);
});

test('Gemini error mapper preserves safe API details and redacts credentials', () => {
  const details = normalizeModelError(
    {
      name: 'RequestError',
      statusCode: 400,
      url: 'https://generativelanguage.googleapis.com/v1beta/models/test?key=FAKE_TEST_KEY',
      headers: {
        'x-goog-request-id': 'request-123',
        authorization: 'Bearer should-not-appear',
      },
      data: {
        error: {
          code: 400,
          status: 'INVALID_ARGUMENT',
          message:
            'Bad request using Bearer secret-token and key=FAKE_TEST_KEY',
          details: [
            {
              reason: 'INVALID_SCHEMA',
              apiKey: 'secret-key',
            },
          ],
        },
      },
    },
    'gemini',
  );

  assert.equal(details.statusCode, 400);
  assert.equal(details.status, 'INVALID_ARGUMENT');
  assert.equal(details.requestId, 'request-123');
  assert.match(details.endpoint, /%5BREDACTED%5D|\[REDACTED\]/);
  assert.doesNotMatch(JSON.stringify(details), /secret-token|secret-key|AIza/);
  assert.equal(details.apiDetails[0].reason, 'INVALID_SCHEMA');
  assert.equal(details.apiDetails[0].apiKey, '[REDACTED]');
});

test('Retry On Fail does not retry a non-transient Gemini request error', async () => {
  const originalFetch = global.fetch;
  let calls = 0;
  global.fetch = async () => {
    calls += 1;
    return new Response(
      JSON.stringify({
        error: {
          code: 400,
          status: 'INVALID_ARGUMENT',
          message: 'Invalid generation config',
        },
      }),
      {
        status: 400,
        headers: {
          'content-type': 'application/json',
          'x-goog-request-id': 'request-no-retry',
        },
      },
    );
  };

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {},
    modelRetryOnFail: true,
    modelMaxTries: 5,
    modelWaitBetweenTries: 0,
  };
  const outputs = [];
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData(connectionType, index, data) {
      outputs.push({ connectionType, index, data });
    },
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    await assert.rejects(
      () => supplied.response.invoke('invalid request'),
      (error) => {
        assert.equal(error.normalizedModelError.category, 'invalid_request');
        assert.equal(error.normalizedModelError.statusCode, 400);
        assert.equal(error.normalizedModelError.status, 'INVALID_ARGUMENT');
        assert.equal(error.normalizedModelError.retryable, false);
        assert.equal(error.normalizedModelError.attempts, 1);
        return true;
      },
    );
    assert.equal(calls, 1);
    assert.equal(
      outputs[0].data.context.modelError.category,
      'invalid_request',
    );
    assert.equal(outputs[0].data.context.modelError.status, 'INVALID_ARGUMENT');
  } finally {
    global.fetch = originalFetch;
  }
});

test('Retry On Fail also retries OpenAI-compatible model calls', async () => {
  const originalFetch = global.fetch;
  let calls = 0;
  const requestUrls = [];
  global.fetch = async (request) => {
    calls += 1;
    requestUrls.push(
      typeof request === 'string' ? request : request.url,
    );
    if (calls === 1) {
      return new Response(
        JSON.stringify({ error: { message: 'temporarily unavailable' } }),
        {
          status: 503,
          headers: { 'content-type': 'application/json' },
        },
      );
    }

    return new Response(
      JSON.stringify({
        id: 'chatcmpl-test',
        object: 'chat.completion',
        created: 1,
        model: 'test-model',
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content: 'Resposta OpenAI' },
            finish_reason: 'stop',
            logprobs: null,
          },
        ],
        usage: {
          prompt_tokens: 4,
          completion_tokens: 2,
          total_tokens: 6,
        },
      }),
      {
        status: 200,
        headers: { 'content-type': 'application/json' },
      },
    );
  };

  const parameters = {
    provider: 'openai_compatible',
    baseUrl: 'https://legacy-override.invalid/v1',
    openaiApiKey: 'legacy-override-must-be-ignored',
    openaiModel: 'test-model',
    openaiOptions: {},
    modelRetryOnFail: true,
    modelMaxTries: 2,
    modelWaitBetweenTries: 0,
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return {
        baseUrl: 'https://example.test/v1',
        apiKey: 'test',
      };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const response = await supplied.response.invoke('teste OpenAI');

    assert.equal(calls, 2);
    assert.equal(response.text, 'Resposta OpenAI');
    assert.equal(
      requestUrls.every((url) =>
        url.startsWith('https://example.test/v1/'),
      ),
      true,
    );
  } finally {
    global.fetch = originalFetch;
  }
});

test('streaming does not retry when only Always Output Data is enabled', async () => {
  const originalFetch = global.fetch;
  let calls = 0;
  global.fetch = async () => {
    calls += 1;
    return new Response(
      JSON.stringify({ error: { code: 503, message: 'temporarily unavailable' } }),
      {
        status: 503,
        headers: { 'content-type': 'application/json' },
      },
    );
  };

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {},
    modelAlwaysOutputData: true,
    modelRetryOnFail: false,
    modelMaxTries: 3,
    modelWaitBetweenTries: 0,
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    await assert.rejects(async () => {
      const stream = await supplied.response.stream('falha sem retry');
      for await (const _chunk of stream) {
        // Drain the stream so transport errors surface.
      }
    });
    assert.equal(calls, 1);
  } finally {
    global.fetch = originalFetch;
  }
});

function executionSettings(overrides = {}) {
  return {
    alwaysOutputData: false,
    executeOnce: false,
    retryOnFail: false,
    maxTries: 1,
    waitBetweenTries: 0,
    onError: 'stopWorkflow',
    ...overrides,
  };
}

test('Always Output Data creates one blank generation when the model returns none', async () => {
  const model = {
    async _generate() {
      return { generations: [] };
    },
  };
  const wrapped = applyModelRetry(
    model,
    executionSettings({ alwaysOutputData: true }),
    'gemini',
  );

  const result = await wrapped._generate([], {});
  assert.equal(result.generations.length, 1);
  assert.equal(result.generations[0].text, '');
  assert.equal(result.generations[0].message.text, '');
});

test('Always Output Data does not hide a model failure', async () => {
  let calls = 0;
  const model = {
    async _generate() {
      calls += 1;
      throw {
        name: 'RequestError',
        statusCode: 400,
        data: {
          error: {
            code: 400,
            status: 'INVALID_ARGUMENT',
            message: 'Bad request',
          },
        },
      };
    },
  };
  const wrapped = applyModelRetry(
    model,
    executionSettings({ alwaysOutputData: true }),
    'gemini',
  );

  await assert.rejects(
    () => wrapped._generate([], {}),
    (error) => {
      assert.equal(error.normalizedModelError.category, 'invalid_request');
      return true;
    },
  );
  assert.equal(calls, 1);
});

test('On Error modes stop, continue regularly, or preserve the error path', async () => {
  const makeModel = () => ({
    async _generate() {
      throw {
        name: 'RequestError',
        statusCode: 503,
        data: {
          error: {
            code: 503,
            status: 'UNAVAILABLE',
            message: 'Provider unavailable',
          },
        },
      };
    },
  });

  const stopped = applyModelRetry(
    makeModel(),
    executionSettings({ onError: 'stopWorkflow' }),
    'gemini',
  );
  await assert.rejects(
    () => stopped._generate([], {}),
    (error) => {
      assert.equal(error.normalizedModelError.category, 'server');
      return true;
    },
  );

  const continued = applyModelRetry(
    makeModel(),
    executionSettings({ onError: 'continueRegularOutput' }),
    'gemini',
  );
  const regularResult = await continued._generate([], {});
  const regularMessage = regularResult.generations[0].message;
  assert.match(regularMessage.text, /HTTP 503.*UNAVAILABLE/i);
  assert.equal(
    regularMessage.response_metadata.universalChatModelError.category,
    'server',
  );
  assert.equal(
    regularMessage.response_metadata.universalChatModelError.retryable,
    true,
  );

  const errorOutput = applyModelRetry(
    makeModel(),
    executionSettings({ onError: 'continueErrorOutput' }),
    'gemini',
  );
  await assert.rejects(
    () => errorOutput._generate([], {}),
    (error) => {
      assert.equal(error.normalizedModelError.category, 'server');
      return true;
    },
  );
});

test('Retry On Fail retries transient transport errors but not configuration errors', async () => {
  let transientCalls = 0;
  const transientModel = {
    async _generate() {
      transientCalls += 1;
      if (transientCalls < 3) {
        const error = new TypeError('fetch failed');
        error.cause = Object.assign(new Error('connection reset'), {
          code: 'ECONNRESET',
        });
        throw error;
      }
      return {
        generations: [{ text: 'ok', message: new AIMessage('ok') }],
      };
    },
  };
  const retried = applyModelRetry(
    transientModel,
    executionSettings({
      retryOnFail: true,
      maxTries: 3,
    }),
    'gemini',
  );
  const successful = await retried._generate([], {});
  assert.equal(successful.generations[0].text, 'ok');
  assert.equal(transientCalls, 3);

  let configurationCalls = 0;
  const configurationModel = {
    async _generate() {
      configurationCalls += 1;
      throw {
        name: 'ConfigurationError',
        message: 'Invalid model configuration',
      };
    },
  };
  const notRetried = applyModelRetry(
    configurationModel,
    executionSettings({
      retryOnFail: true,
      maxTries: 5,
    }),
    'gemini',
  );
  await assert.rejects(() => notRetried._generate([], {}));
  assert.equal(configurationCalls, 1);
});

test('Abort errors are never retried or converted into regular output', async () => {
  let calls = 0;
  const model = {
    async _generate() {
      calls += 1;
      const error = new Error('The operation was aborted');
      error.name = 'AbortError';
      throw error;
    },
  };
  const wrapped = applyModelRetry(
    model,
    executionSettings({
      retryOnFail: true,
      maxTries: 5,
      onError: 'continueRegularOutput',
    }),
    'gemini',
  );

  await assert.rejects(
    () => wrapped._generate([], {}),
    (error) => {
      assert.equal(error.name, 'AbortError');
      return true;
    },
  );
  assert.equal(calls, 1);
});

test('streaming retries before the first chunk and never duplicates a partial response', async () => {
  let attemptsBeforeChunk = 0;
  const retryableStreamModel = {
    async _generate() {
      return { generations: [] };
    },
    async *_streamResponseChunks() {
      attemptsBeforeChunk += 1;
      if (attemptsBeforeChunk === 1) {
        throw {
          name: 'RequestError',
          statusCode: 503,
          message: 'Unavailable',
        };
      }
      yield new ChatGenerationChunk({
        text: 'ok',
        message: new AIMessageChunk('ok'),
      });
    },
  };
  const retriedStream = applyModelRetry(
    retryableStreamModel,
    executionSettings({ retryOnFail: true, maxTries: 2 }),
    'gemini',
  );
  const retryChunks = [];
  for await (const chunk of retriedStream._streamResponseChunks([], {})) {
    retryChunks.push(chunk.text);
  }
  assert.deepEqual(retryChunks, ['ok']);
  assert.equal(attemptsBeforeChunk, 2);

  let partialAttempts = 0;
  const partialStreamModel = {
    async _generate() {
      return { generations: [] };
    },
    async *_streamResponseChunks() {
      partialAttempts += 1;
      yield new ChatGenerationChunk({
        text: 'partial',
        message: new AIMessageChunk('partial'),
      });
      throw {
        name: 'RequestError',
        statusCode: 503,
        message: 'Unavailable after partial output',
      };
    },
  };
  const partialStream = applyModelRetry(
    partialStreamModel,
    executionSettings({ retryOnFail: true, maxTries: 3 }),
    'gemini',
  );
  const partialChunks = [];
  await assert.rejects(async () => {
    for await (const chunk of partialStream._streamResponseChunks([], {})) {
      partialChunks.push(chunk.text);
    }
  });
  assert.deepEqual(partialChunks, ['partial']);
  assert.equal(partialAttempts, 1);
});

test('On Error Continue returns a model error message for custom and native n8n settings', async () => {
  const originalFetch = global.fetch;
  let calls = 0;
  global.fetch = async () => {
    calls += 1;
    return new Response(
      JSON.stringify({ error: { code: 503, message: 'temporarily unavailable' } }),
      {
        status: 503,
        headers: { 'content-type': 'application/json' },
      },
    );
  };

  const makeContext = (useNativeSetting) => {
    const parameters = {
      provider: 'gemini',
      geminiModel: 'gemini-2.5-flash',
      geminiOptions: {},
      modelOnError: useNativeSetting
        ? 'stopWorkflow'
        : 'continueRegularOutput',
    };
    return {
      getNodeParameter(name, _itemIndex, fallback) {
        return parameters[name] ?? fallback;
      },
      async getCredentials() {
        return { apiKey: 'test' };
      },
      getNode() {
        return {
          name: 'Universal Chat Model',
          parameters,
          ...(useNativeSetting
            ? { onError: 'continueRegularOutput' }
            : {}),
        };
      },
      addInputData() {
        return { index: 0 };
      },
      addOutputData() {},
      getNextRunIndex() {
        return 0;
      },
      logAiEvent() {},
    };
  };

  try {
    const custom = await new UniversalChatModel().supplyData.call(
      makeContext(false),
      0,
    );
    const customResponse = await custom.response.invoke('continue custom');
    assert.match(customResponse.text, /temporarily unavailable/i);
    assert.equal(
      customResponse.response_metadata.onError,
      'continueRegularOutput',
    );
    assert.deepEqual(
      {
        category:
          customResponse.response_metadata.universalChatModelError.category,
        statusCode:
          customResponse.response_metadata.universalChatModelError.statusCode,
        status: customResponse.response_metadata.universalChatModelError.status,
        retryable:
          customResponse.response_metadata.universalChatModelError.retryable,
        attempts:
          customResponse.response_metadata.universalChatModelError.attempts,
      },
      {
        category: 'server',
        statusCode: 503,
        status: 'UNAVAILABLE',
        retryable: true,
        attempts: 1,
      },
    );

    const native = await new UniversalChatModel().supplyData.call(
      makeContext(true),
      0,
    );
    const nativeResponse = await native.response.invoke('continue nativo');
    assert.match(nativeResponse.text, /temporarily unavailable/i);
    assert.equal(
      nativeResponse.response_metadata.onError,
      'continueRegularOutput',
    );
    assert.equal(calls, 2);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Execute Once resolves provider parameters from the first input item', async () => {
  const requestedIndexes = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {},
  };
  const context = {
    getNodeParameter(name, itemIndex, fallback) {
      requestedIndexes.push({ name, itemIndex });
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { parameters, executeOnce: true };
    },
    logAiEvent() {},
  };

  await new UniversalChatModel().supplyData.call(context, 4);

  assert.equal(
    requestedIndexes
      .filter(({ name }) => ['provider', 'geminiModel', 'geminiOptions'].includes(name))
      .every(({ itemIndex }) => itemIndex === 0),
    true,
  );
});

test('legacy top-level model execution settings remain readable', async () => {
  const requestedIndexes = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {},
  };
  const context = {
    getNodeParameter(name, itemIndex, fallback) {
      requestedIndexes.push({ name, itemIndex });
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return {
        parameters,
        modelExecuteOnce: true,
        modelRetryOnFail: true,
        modelMaxTries: 4,
        modelWaitBetweenTries: 25,
      };
    },
    logAiEvent() {},
  };

  await new UniversalChatModel().supplyData.call(context, 3);

  assert.equal(
    requestedIndexes
      .filter(({ name }) =>
        ['provider', 'geminiModel', 'geminiOptions'].includes(name),
      )
      .every(({ itemIndex }) => itemIndex === 0),
    true,
  );
});

test('Existing workflows keep their legacy Gemini parameter values', async () => {
  const node = new UniversalChatModel();
  const legacyParameters = {
    provider: 'gemini',
    geminiTemperature: 0.4,
    geminiTopP: 0.7,
    geminiTopK: 12,
    geminiMaxTokens: 2048,
    geminiResponseMimeType: 'application/json',
    thinkingMode: 'budget',
    thinkingBudget: 512,
    includeThoughts: true,
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      if (name === 'provider') return 'gemini';
      if (name === 'geminiModel') return 'gemini-2.5-flash';
      if (name === 'geminiOptions') return {};
      return fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { parameters: legacyParameters };
    },
    logAiEvent() {},
  };

  const supplied = await node.supplyData.call(context, 0);
  const config = supplied.response.invocationParams({}).generationConfig;

  assert.equal(config.temperature, 0.4);
  assert.equal(config.topP, 0.7);
  assert.equal(config.topK, 12);
  assert.equal(config.maxOutputTokens, 2048);
  assert.equal(config.responseMimeType, 'application/json');
  assert.deepEqual(config.thinkingConfig, {
    thinkingBudget: 512,
    includeThoughts: true,
  });
});

test('Gemini request omits optional generation controls unless configured', () => {
  const defaultModel = new GeminiChatModel({
    apiKey: 'test',
    model: 'gemini-2.5-flash',
  });
  const defaultConfig = defaultModel.invocationParams({}).generationConfig;

  assert.equal(defaultConfig.temperature, undefined);
  assert.equal(defaultConfig.topP, undefined);
  assert.equal(defaultConfig.topK, undefined);
  assert.equal(defaultConfig.maxOutputTokens, undefined);
  assert.equal(defaultConfig.responseMimeType, undefined);
  assert.equal(defaultConfig.responseJsonSchema, undefined);
  assert.equal(defaultConfig.thinkingConfig, undefined);

  const configuredModel = new GeminiChatModel({
    apiKey: 'test',
    model: 'gemini-3-flash-preview',
    temperature: 0,
    topP: 0.8,
    topK: 20,
    maxOutputTokens: 1024,
    responseMimeType: 'application/json',
    thinkingConfig: { thinkingLevel: 'LOW', includeThoughts: true },
  });
  const configured = configuredModel.invocationParams({}).generationConfig;

  assert.equal(configured.temperature, 0);
  assert.equal(configured.topP, 0.8);
  assert.equal(configured.topK, 20);
  assert.equal(configured.maxOutputTokens, 1024);
  assert.equal(configured.responseMimeType, 'application/json');
  assert.deepEqual(configured.thinkingConfig, {
    thinkingLevel: 'LOW',
    includeThoughts: true,
  });
});

test('node System Message is appended after the parent system prompt', async () => {
  const originalFetch = global.fetch;
  let requestBody;
  global.fetch = async (request, init) => {
    requestBody = await readFetchJson(request, init);
    return new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      systemMessage: 'Instrução adicional do Chat Model',
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    await supplied.response.invoke([
      new SystemMessage('System prompt do AI Agent'),
      new HumanMessage('Olá'),
    ]);

    assert.deepEqual(
      requestBody.systemInstruction.parts.map((part) => part.text),
      [
        'System prompt do AI Agent',
        'Instrução adicional do Chat Model',
      ],
    );
    assert.equal(requestBody.contents[0].parts[0].text, 'Olá');
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini only requests thought summaries when Include Thoughts is enabled', async () => {
  const makeContext = (geminiOptions) => {
    const parameters = {
      provider: 'gemini',
      geminiModel: 'gemini-3.5-flash-lite',
      geminiOptions,
    };
    return {
      getNodeParameter(name, _itemIndex, fallback) {
        return parameters[name] ?? fallback;
      },
      async getCredentials() {
        return { apiKey: 'test' };
      },
      getNode() {
        return { parameters };
      },
      logAiEvent() {},
    };
  };

  const hiddenByDefault = await new UniversalChatModel().supplyData.call(
    makeContext({ thinkingLevel: 'MEDIUM' }),
    0,
  );
  assert.deepEqual(hiddenByDefault.response.invocationParams({}).generationConfig.thinkingConfig, {
    thinkingLevel: 'MEDIUM',
  });

  const disabled = await new UniversalChatModel().supplyData.call(
    makeContext({ thinkingLevel: 'MEDIUM', includeThoughts: false }),
    0,
  );
  assert.deepEqual(disabled.response.invocationParams({}).generationConfig.thinkingConfig, {
    thinkingLevel: 'MEDIUM',
  });

  const enabled = await new UniversalChatModel().supplyData.call(
    makeContext({ thinkingLevel: 'MEDIUM', includeThoughts: true }),
    0,
  );
  assert.deepEqual(enabled.response.invocationParams({}).generationConfig.thinkingConfig, {
    thinkingLevel: 'MEDIUM',
    includeThoughts: true,
  });
});

test('Gemini Structured Output Schema is parsed and forces JSON responses', async () => {
  const schema = {
    type: 'object',
    properties: {
      answer: { type: 'string' },
      confidence: { type: 'number' },
    },
    additionalProperties: false,
    required: ['answer'],
  };
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      responseMimeType: 'text/plain',
      responseSchema: JSON.stringify(schema),
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { parameters };
    },
    logAiEvent() {},
  };

  const supplied = await new UniversalChatModel().supplyData.call(context, 0);
  const config = supplied.response.invocationParams({}).generationConfig;

  assert.equal(config.responseMimeType, 'application/json');
  assert.equal(config.responseSchema, undefined);
  assert.deepEqual(config.responseJsonSchema, schema);
});

test('Gemini Structured Output Schema rejects invalid JSON before making a request', async () => {
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      responseSchema: '{"type":"object"',
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { parameters };
    },
    logAiEvent() {},
  };

  await assert.rejects(
    () => new UniversalChatModel().supplyData.call(context, 0),
    /Invalid JSON in Structured Output Schema/,
  );
});

test('structured output parser accepts objects, JSON strings, and fenced JSON', () => {
  const expected = {
    output: 'Olá',
    abertura_de_chamado: false,
    cpf: '',
    descricao: '',
  };

  assert.deepEqual(parseStructuredOutput(expected), expected);
  assert.deepEqual(
    parseStructuredOutput(JSON.stringify(expected)),
    expected,
  );
  assert.deepEqual(
    parseStructuredOutput(`\`\`\`json\n${JSON.stringify(expected)}\n\`\`\``),
    expected,
  );
  assert.deepEqual(
    parseStructuredOutput(JSON.stringify(JSON.stringify(expected))),
    expected,
  );
  assert.equal(parseStructuredOutput('resposta normal'), undefined);
  assert.equal(parseStructuredOutput('[1,2,3]'), undefined);
});

test('Gemini response preserves thoughts and complete raw usage metadata', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-2.5-flash',
      thinkingConfig: { thinkingBudget: 256, includeThoughts: true },
    });
    const message = await model.invoke('teste');

    assert.equal(Array.isArray(message.content), true);
    assert.equal(message.text, 'Resposta final');
    assert.equal(message.content.length, 1);
    assert.equal(message.content[0].text, 'Resposta final');
    assert.equal(message.content[0].thought, undefined);
    assert.equal(message.response_metadata.thoughts[0].thought, true);
    assert.equal(message.response_metadata.thoughts[0].text, 'Resumo do raciocínio');
    assert.deepEqual(message.response_metadata.gemini.usageMetadata, usageMetadata);
    assert.deepEqual(message.additional_kwargs.gemini.usageMetadata, usageMetadata);
    assert.equal(message.additional_kwargs.thoughts, undefined);
    assert.equal(message.usage_metadata.input_tokens, 100);
    assert.equal(message.usage_metadata.output_tokens, 33);
    assert.equal(message.usage_metadata.input_token_details.cache_read, 60);
    assert.equal(message.usage_metadata.input_token_details.tool_use, 7);
    assert.equal(message.usage_metadata.output_token_details.text, 20);
    assert.equal(message.usage_metadata.output_token_details.reasoning, 13);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini hides thought summaries unless Include Thoughts is enabled', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-2.5-flash',
      thinkingConfig: { thinkingBudget: 256 },
    });
    const message = await model.invoke('teste');

    assert.equal(message.text, 'Resposta final');
    assert.equal(message.content.length, 1);
    assert.equal(message.response_metadata.thoughts, undefined);
    assert.equal(message.response_metadata.gemini.thoughts, undefined);
    assert.equal(message.additional_kwargs.thoughts, undefined);
    assert.equal(message.additional_kwargs.gemini.thoughts, undefined);
    assert.equal(message.usage_metadata.output_token_details.reasoning, 13);
  } finally {
    global.fetch = originalFetch;
  }
});

test('concurrent Gemini requests keep raw thoughts and usage metadata isolated', async () => {
  const originalFetch = global.fetch;
  global.fetch = async (request, init) => {
    const body = await readFetchJson(request, init);
    const prompt = body.contents[0].parts[0].text;
    const isA = prompt === 'request-A';
    await new Promise((resolve) => setTimeout(resolve, isA ? 20 : 5));
    return new Response(
      JSON.stringify({
        candidates: [
          {
            content: {
              role: 'model',
              parts: [
                { text: `Thought ${isA ? 'A' : 'B'}`, thought: true },
                { text: `Response ${isA ? 'A' : 'B'}` },
              ],
            },
            finishReason: 'STOP',
            index: 0,
          },
        ],
        usageMetadata: {
          promptTokenCount: isA ? 10 : 100,
          candidatesTokenCount: isA ? 20 : 200,
          thoughtsTokenCount: isA ? 5 : 50,
          totalTokenCount: isA ? 35 : 350,
        },
        modelVersion: `model-${isA ? 'A' : 'B'}`,
        responseId: `response-${isA ? 'A' : 'B'}`,
      }),
      {
        status: 200,
        headers: { 'content-type': 'application/json' },
      },
    );
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.5-flash-lite',
      thinkingConfig: {
        thinkingLevel: 'MEDIUM',
        includeThoughts: true,
      },
    });
    const [responseA, responseB] = await Promise.all([
      model.invoke('request-A'),
      model.invoke('request-B'),
    ]);

    assert.equal(responseA.text, 'Response A');
    assert.equal(responseA.response_metadata.thoughts[0].text, 'Thought A');
    assert.equal(responseA.response_metadata.gemini.modelVersion, 'model-A');
    assert.equal(responseA.usage_metadata.input_tokens, 10);
    assert.equal(responseA.usage_metadata.output_token_details.reasoning, 5);
    assert.ok(
      responseA.response_metadata.gemini.clientTiming.providerRequestMs >= 15,
    );
    assert.ok(
      responseA.response_metadata.gemini.clientTiming.totalAdapterMs >=
        responseA.response_metadata.gemini.clientTiming.providerRequestMs,
    );

    assert.equal(responseB.text, 'Response B');
    assert.equal(responseB.response_metadata.thoughts[0].text, 'Thought B');
    assert.equal(responseB.response_metadata.gemini.modelVersion, 'model-B');
    assert.equal(responseB.usage_metadata.input_tokens, 100);
    assert.equal(responseB.usage_metadata.output_token_details.reasoning, 50);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini request timeout is retryable and a second attempt can complete', async () => {
  const originalFetch = global.fetch;
  let attempts = 0;
  global.fetch = async (request, init) => {
    attempts += 1;
    if (attempts === 1) {
      return await new Promise((resolve, reject) => {
        const signal = init?.signal ?? request?.signal;
        const abort = () => reject(signal?.reason ?? new Error('aborted'));
        if (signal?.aborted) abort();
        else signal?.addEventListener('abort', abort, { once: true });
      });
    }

    return new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.5-flash-lite',
      requestTimeoutMs: 15,
      maxRetries: 0,
    });
    const retriedModel = applyModelRetry(
      model,
      {
        alwaysOutputData: false,
        executeOnce: false,
        retryOnFail: true,
        maxTries: 2,
        waitBetweenTries: 0,
        onError: 'stopWorkflow',
      },
      'gemini',
    );

    const response = await retriedModel.invoke('teste de timeout');
    assert.equal(response.text, 'Resposta final');
    assert.equal(attempts, 2);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini request timeout reports a detailed timeout error when retry is disabled', async () => {
  const originalFetch = global.fetch;
  global.fetch = async (request, init) =>
    await new Promise((resolve, reject) => {
      const signal = init?.signal ?? request?.signal;
      const abort = () => reject(signal?.reason ?? new Error('aborted'));
      if (signal?.aborted) abort();
      else signal?.addEventListener('abort', abort, { once: true });
    });

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.5-flash-lite',
      requestTimeoutMs: 15,
      maxRetries: 0,
    });

    await assert.rejects(
      () => model.invoke('teste de timeout sem retry'),
      (error) => {
        assert.equal(error.name, 'ModelRequestTimeoutError');
        assert.equal(error.code, 'ETIMEDOUT');
        assert.equal(error.timeoutMs, 15);
        return true;
      },
    );
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini model interoperates with LangChain 1.2 messages from n8n 2.32.6', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-2.5-flash',
      thinkingConfig: { thinkingBudget: 256, includeThoughts: true },
    });
    const n8n2326Message = new N8n2326HumanMessage('mensagem criada pelo LangChain do n8n 2.32.6');
    const response = await model.invoke([n8n2326Message]);

    assert.equal(isN8n2326AIMessage(response), true);
    assert.equal(response.text, 'Resposta final');
    assert.equal(response.content[0].thought, undefined);
    assert.equal(response.response_metadata.thoughts[0].thought, true);
    assert.deepEqual(response.response_metadata.gemini.usageMetadata, usageMetadata);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini binds structured tools created by the LangChain version in n8n 2.32.6', async () => {
  const originalFetch = global.fetch;
  let requestBody;
  global.fetch = async (request, init) => {
    requestBody = await readFetchJson(request, init);
    return new Response(
      JSON.stringify({
        candidates: [
          {
            content: {
              role: 'model',
              parts: [
                {
                  functionCall: {
                    id: 'call-n8n-tool',
                    name: 'lookup_order',
                    args: { orderId: '123' },
                  },
                  thoughtSignature: 'signature-n8n-tool',
                },
              ],
            },
            finishReason: 'STOP',
            index: 0,
          },
        ],
        usageMetadata,
        modelVersion: 'gemini-3.5-flash-lite',
        responseId: 'response-n8n-tool',
      }),
      {
        status: 200,
        headers: { 'content-type': 'application/json' },
      },
    );
  };

  try {
    const tool = new N8n2326DynamicStructuredTool({
      name: 'lookup_order',
      description: 'Look up an order by ID',
      schema: z.object({
        orderId: z.string().describe('Order ID'),
      }),
      func: async ({ orderId }) => ({ orderId, status: 'ok' }),
    });
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.5-flash-lite',
      responseSchema: {
        type: 'object',
        properties: {
          message: { type: 'string' },
        },
        additionalProperties: false,
        required: ['message'],
      },
    }).bindTools([tool]);
    const response = await model.invoke([
      new N8n2326HumanMessage('Consulte o pedido 123'),
    ]);

    assert.equal(response.tool_calls[0].name, 'lookup_order');
    const declaration =
      requestBody.tools[0].functionDeclarations.find(
        (candidate) => candidate.name === 'lookup_order',
      );
    assert.equal(declaration.description, 'Look up an order by ID');
    assert.equal(declaration.parameters.type, 'object');
    assert.equal(declaration.parameters.properties.orderId.type, 'string');
    assert.deepEqual(declaration.parameters.required, ['orderId']);
    assert.equal(
      requestBody.generationConfig.responseMimeType,
      'application/json',
    );
    assert.equal(requestBody.generationConfig.responseSchema, undefined);
    assert.deepEqual(requestBody.generationConfig.responseJsonSchema, {
      type: 'object',
      properties: {
        message: { type: 'string' },
      },
      additionalProperties: false,
      required: ['message'],
    });
  } finally {
    global.fetch = originalFetch;
  }
});

test('tool-call observability normalizes Gemini, LangChain, and OpenAI-compatible shapes', () => {
  const query = 'status:active';
  const generation = {
    text: '',
    message: {
      content: [
        {
          type: 'functionCall',
          functionCall: {
            name: 'example_lookup',
            args: { resourceId: 'resource-1' },
            id: 'call-resource-1',
          },
        },
      ],
      tool_calls: [
        {
          name: 'example_lookup',
          args: { resourceId: 'resource-1' },
          id: 'call-resource-1',
          type: 'tool_call',
        },
      ],
      additional_kwargs: {
        tool_calls: [
          {
            id: 'call-analytics-2',
            type: 'function',
            function: {
              name: 'analytics_lookup',
              arguments: JSON.stringify({
                query,
                datasetId: 'dataset-1',
                id: 'call-analytics-2',
              }),
            },
          },
        ],
      },
    },
  };
  const expected = [
    {
      type: 'functionCall',
      functionCall: {
        name: 'example_lookup',
        args: { resourceId: 'resource-1' },
        id: 'call-resource-1',
      },
    },
    {
      type: 'functionCall',
      functionCall: {
        name: 'analytics_lookup',
        args: {
          query,
          datasetId: 'dataset-1',
          id: 'call-analytics-2',
        },
        id: 'call-analytics-2',
      },
    },
  ];

  assert.deepEqual(extractObservableToolCalls(generation), expected);
  assert.equal(observableGenerationText(generation), JSON.stringify(expected));

  const callbackWithoutToolFields = { text: '', message: { content: '' } };
  assert.deepEqual(
    extractObservableToolCalls(callbackWithoutToolFields, [
      {
        type: 'functionCall',
        functionCall: {
          name: 'FallbackTool',
          args: { query: 'captured directly from Gemini' },
          id: 'fallback-call',
        },
      },
    ]),
    [
      {
        type: 'functionCall',
        functionCall: {
          name: 'FallbackTool',
          args: { query: 'captured directly from Gemini' },
          id: 'fallback-call',
        },
      },
    ],
  );

  assert.deepEqual(
    extractObservableToolCalls({
      text: '',
      message: {
        content: '',
        tool_call_chunks: [
          {
            name: 'StreamingTool',
            args: '{"value":42}',
            id: 'streaming-call',
            type: 'tool_call_chunk',
          },
        ],
      },
    }),
    [
      {
        type: 'functionCall',
        functionCall: {
          name: 'StreamingTool',
          args: { value: 42 },
          id: 'streaming-call',
        },
      },
    ],
  );
});

test('Gemini agent tool loop preserves call IDs and thought signatures across sequential calls', async () => {
  const originalFetch = global.fetch;
  const requestBodies = [];
  const responses = [
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: [
              {
                functionCall: {
                  id: 'call-search-1',
                  name: 'search_catalog',
                  args: { query: 'turbina' },
                },
                thoughtSignature: 'signature-search-1',
              },
            ],
          },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata,
      modelVersion: 'gemini-3.5-flash-lite',
      responseId: 'response-tool-1',
    },
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: [
              {
                functionCall: {
                  id: 'call-stock-2',
                  name: 'check_stock',
                  args: { sku: 'TURB-001' },
                },
                thoughtSignature: 'signature-stock-2',
              },
            ],
          },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata,
      modelVersion: 'gemini-3.5-flash-lite',
      responseId: 'response-tool-2',
    },
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: [{ text: 'Produto localizado e disponível.' }],
          },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata,
      modelVersion: 'gemini-3.5-flash-lite',
      responseId: 'response-final',
    },
  ];

  global.fetch = async (request, init) => {
    requestBodies.push(await readFetchJson(request, init));
    const response = responses[requestBodies.length - 1];
    return new Response(JSON.stringify(response), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.5-flash-lite',
      thinkingConfig: {
        thinkingLevel: 'MEDIUM',
        includeThoughts: true,
      },
    });
    const agentModel = model.bindTools([
      {
        functionDeclarations: [
          {
            name: 'search_catalog',
            description: 'Search the product catalog',
            parameters: {
              type: 'object',
              properties: { query: { type: 'string' } },
              required: ['query'],
            },
          },
          {
            name: 'check_stock',
            description: 'Check product stock',
            parameters: {
              type: 'object',
              properties: { sku: { type: 'string' } },
              required: ['sku'],
            },
          },
        ],
      },
    ]);
    const human = new N8n2326HumanMessage('Encontre uma turbina em estoque');

    const first = await agentModel.invoke([human]);
    assert.equal(first.tool_calls[0].id, 'call-search-1');
    assert.equal(first.tool_calls[0].name, 'search_catalog');
    assert.equal(first.tool_calls[0].thoughtSignature, 'signature-search-1');

    const searchResult = new N8n2326ToolMessage({
      content: JSON.stringify({ sku: 'TURB-001' }),
      tool_call_id: 'call-search-1',
      name: 'search_catalog',
    });
    const second = await agentModel.invoke([human, first, searchResult]);
    assert.equal(second.tool_calls[0].id, 'call-stock-2');
    assert.equal(second.tool_calls[0].name, 'check_stock');
    assert.equal(second.tool_calls[0].thoughtSignature, 'signature-stock-2');

    const stockResult = new N8n2326ToolMessage({
      content: JSON.stringify({ available: true }),
      tool_call_id: 'call-stock-2',
      name: 'check_stock',
    });
    const final = await agentModel.invoke([
      human,
      first,
      searchResult,
      second,
      stockResult,
    ]);

    assert.equal(final.text, 'Produto localizado e disponível.');
    assert.equal(requestBodies.length, 3);

    const secondRequest = requestBodies[1];
    const firstFunctionCall = secondRequest.contents
      .find((content) => content.role === 'model')
      .parts.find((part) => part.functionCall?.name === 'search_catalog');
    assert.equal(firstFunctionCall.thoughtSignature, 'signature-search-1');
    const firstFunctionResponse = secondRequest.contents
      .find((content) =>
        content.parts.some(
          (part) => part.functionResponse?.name === 'search_catalog',
        ),
      )
      .parts.find((part) => part.functionResponse);
    assert.equal(firstFunctionResponse.functionResponse.name, 'search_catalog');

    const finalRequest = requestBodies[2];
    const modelCalls = finalRequest.contents
      .filter((content) => content.role === 'model')
      .flatMap((content) => content.parts)
      .filter((part) => part.functionCall);
    assert.deepEqual(
      modelCalls.map((part) => ({
        name: part.functionCall.name,
        signature: part.thoughtSignature,
      })),
      [
        { name: 'search_catalog', signature: 'signature-search-1' },
        { name: 'check_stock', signature: 'signature-stock-2' },
      ],
    );
    const functionResponses = finalRequest.contents
      .filter((content) => content.role === 'user')
      .flatMap((content) => content.parts)
      .filter((part) => part.functionResponse);
    assert.deepEqual(
      functionResponses.map((part) => ({
        name: part.functionResponse.name,
      })),
      [
        { name: 'search_catalog' },
        { name: 'check_stock' },
      ],
    );
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini preserves a reconstructed AI Agent tool turn instead of collapsing its history', async () => {
  const originalFetch = global.fetch;
  const requestBodies = [];
  const responses = [
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: [
              {
                functionCall: {
                  id: 'call-reconstructed',
                  name: 'lookup_customer',
                  args: { customerId: '42' },
                },
                thoughtSignature: 'signature-reconstructed',
              },
            ],
          },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata,
    },
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: [{ text: 'Cliente localizado.' }],
          },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata,
    },
  ];

  global.fetch = async (request, init) => {
    requestBodies.push(await readFetchJson(request, init));
    return new Response(JSON.stringify(responses[requestBodies.length - 1]), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.5-flash-lite',
      maxRetries: 0,
    }).bindTools([
      {
        functionDeclarations: [
          {
            name: 'lookup_customer',
            description: 'Find a customer',
            parameters: {
              type: 'object',
              properties: { customerId: { type: 'string' } },
              required: ['customerId'],
            },
          },
        ],
      },
    ]);
    const human = new N8n2326HumanMessage('Busque o cliente 42');
    const first = await model.invoke([human]);
    const signatureMap =
      first.additional_kwargs.__gemini_function_call_thought_signatures__;

    // AI Agent V3 can reconstruct an AIMessage from its engine step instead
    // of reusing the exact object returned by the model.
    const reconstructed = new N8n2326AIMessage({
      content: [],
      tool_calls: first.tool_calls.map(({ id, name, args, type }) => ({
        id,
        name,
        args,
        type,
      })),
      additional_kwargs: {
        __gemini_function_call_thought_signatures__: { ...signatureMap },
      },
    });
    const toolResult = new N8n2326ToolMessage({
      content: JSON.stringify({ id: 42, active: true }),
      tool_call_id: first.tool_calls[0].id,
      name: 'lookup_customer',
    });

    const final = await model.invoke([human, reconstructed, toolResult]);
    assert.equal(final.text, 'Cliente localizado.');

    const history = requestBodies[1].contents;
    assert.deepEqual(history.map((entry) => entry.role), [
      'user',
      'model',
      'user',
    ]);
    const functionCall = history[1].parts.find((part) => part.functionCall);
    assert.equal(functionCall.functionCall.name, 'lookup_customer');
    assert.equal(functionCall.thoughtSignature, 'signature-reconstructed');
    const functionResponse = history[2].parts.find(
      (part) => part.functionResponse,
    );
    assert.equal(functionResponse.functionResponse.name, 'lookup_customer');
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini automatically recovers one truly empty STOP response and aggregates billed usage', async () => {
  const originalFetch = global.fetch;
  const requestBodies = [];
  const reportedUsage = [];
  const responses = [
    {
      candidates: [
        {
          content: { role: 'model', parts: [] },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata: {
        promptTokenCount: 17024,
        totalTokenCount: 17024,
        promptTokensDetails: [{ modality: 'TEXT', tokenCount: 17024 }],
      },
      modelVersion: 'gemini-3.6-flash',
      responseId: 'empty-response',
    },
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: [{ text: 'Resposta final recuperada.' }],
          },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata: {
        promptTokenCount: 17062,
        candidatesTokenCount: 8,
        thoughtsTokenCount: 16,
        totalTokenCount: 17086,
        promptTokensDetails: [{ modality: 'TEXT', tokenCount: 17062 }],
        candidatesTokensDetails: [{ modality: 'TEXT', tokenCount: 8 }],
      },
      modelVersion: 'gemini-3.6-flash',
      responseId: 'recovered-response',
    },
  ];

  global.fetch = async (request, init) => {
    requestBodies.push(await readFetchJson(request, init));
    return new Response(JSON.stringify(responses[requestBodies.length - 1]), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  try {
    const model = new GeminiChatModel(
      {
        apiKey: 'test',
        model: 'gemini-3.6-flash',
        includeRequestDetailsInOutput: true,
      },
      (usage) => reportedUsage.push(usage),
    );
    const response = await model.invoke([
      new N8n2326HumanMessage('Conclua a tarefa depois das ferramentas'),
    ]);

    assert.equal(response.text, 'Resposta final recuperada.');
    assert.equal(requestBodies.length, 2);
    const requestDetails = response.response_metadata.gemini.requestDetails;
    assert.equal(requestDetails.length, 2);
    assert.deepEqual(requestDetails.map((detail) => detail.request), requestBodies);
    assert.deepEqual(requestDetails.map((detail) => detail.response.responseId),
      ['empty-response', 'recovered-response']);
    assert.deepEqual(requestDetails.map((detail) => detail.usageMetadata.promptTokenCount),
      [17024, 17062]);
    assert.match(
      JSON.stringify(requestBodies[1]),
      /previous model turn ended with STOP/,
    );
    assert.deepEqual(response.response_metadata.gemini.emptyResponseRecovery, {
      attempted: true,
      providerRequests: 2,
      emptyResponses: 1,
      responseIds: ['empty-response', 'recovered-response'],
    });
    assert.equal(
      response.response_metadata.gemini.usageMetadata.promptTokenCount,
      34086,
    );
    assert.equal(
      response.response_metadata.gemini.usageMetadata.candidatesTokenCount,
      8,
    );
    assert.equal(
      response.response_metadata.gemini.usageMetadata.thoughtsTokenCount,
      16,
    );
    assert.equal(
      response.response_metadata.gemini.usageMetadata.totalTokenCount,
      34110,
    );
    assert.equal(response.usage_metadata.input_tokens, 34086);
    assert.equal(response.usage_metadata.output_tokens, 24);
    assert.equal(response.usage_metadata.total_tokens, 34110);
    assert.equal(reportedUsage.length, 1);
    assert.equal(reportedUsage[0].totalTokenCount, 34110);
    assert.deepEqual(reportedUsage[0].promptTokensDetails, [
      { modality: 'TEXT', tokenCount: 34086 },
    ]);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini never treats a blank structured function call as an empty response', async () => {
  const originalFetch = global.fetch;
  let requests = 0;
  global.fetch = async () => {
    requests += 1;
    return new Response(
      JSON.stringify({
        candidates: [
          {
            content: {
              role: 'model',
              parts: [
                {
                  functionCall: {
                    id: 'call-once',
                    name: 'lookup_order',
                    args: { orderId: '123' },
                  },
                  thoughtSignature: 'signature-call-once',
                },
              ],
            },
            finishReason: 'STOP',
            finishMessage: 'Model generated function call(s).',
            index: 0,
          },
        ],
        usageMetadata,
        modelVersion: 'gemini-3.6-flash',
        responseId: 'tool-response',
      }),
      {
        status: 200,
        headers: { 'content-type': 'application/json' },
      },
    );
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.6-flash',
    }).bindTools([
      {
        functionDeclarations: [
          {
            name: 'lookup_order',
            description: 'Look up an order',
            parameters: {
              type: 'object',
              properties: { orderId: { type: 'string' } },
              required: ['orderId'],
            },
          },
        ],
      },
    ]);
    const response = await model.invoke('Consulte o pedido');

    assert.equal(response.text, '');
    assert.equal(response.tool_calls.length, 1);
    assert.equal(response.tool_calls[0].id, 'call-once');
    assert.equal(requests, 1);
    assert.equal(
      response.response_metadata.gemini.emptyResponseRecovery,
      undefined,
    );
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini raises a detailed error instead of returning blank after recovery also ends empty', async () => {
  const originalFetch = global.fetch;
  let requests = 0;
  global.fetch = async () => {
    requests += 1;
    return new Response(
      JSON.stringify({
        candidates: [
          {
            content: { role: 'model', parts: [] },
            finishReason: 'STOP',
            index: 0,
          },
        ],
        usageMetadata: {
          promptTokenCount: 25,
          totalTokenCount: 25,
        },
        modelVersion: 'gemini-3.6-flash',
        responseId: `empty-${requests}`,
      }),
      {
        status: 200,
        headers: { 'content-type': 'application/json' },
      },
    );
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.6-flash',
    });

    await assert.rejects(
      () => model.invoke('Finalize'),
      (error) => {
        assert.equal(error.name, 'NoCandidatesError');
        assert.match(error.message, /after one automatic recovery attempt/);
        assert.deepEqual(error.finishReasons, ['STOP']);
        assert.equal(error.emptyResponseRecoveryAttempted, true);
        return true;
      },
    );
    assert.equal(requests, 2);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini does not retry an empty response blocked by a candidate safety finish reason', async () => {
  const originalFetch = global.fetch;
  let requests = 0;
  global.fetch = async () => {
    requests += 1;
    return new Response(
      JSON.stringify({
        candidates: [
          {
            content: { role: 'model', parts: [] },
            finishReason: 'SAFETY',
            finishMessage: 'Candidate was blocked by safety filters.',
            index: 0,
          },
        ],
        usageMetadata: {
          promptTokenCount: 12,
          totalTokenCount: 12,
        },
        modelVersion: 'gemini-3.6-flash',
        responseId: 'blocked-response',
      }),
      {
        status: 200,
        headers: { 'content-type': 'application/json' },
      },
    );
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.6-flash',
    });
    await assert.rejects(
      () => model.invoke('Conteudo potencialmente bloqueado'),
      (error) => {
        assert.equal(error.name, 'PromptBlockedError');
        assert.match(error.message, /SAFETY/);
        return true;
      },
    );
    assert.equal(requests, 1);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini completes a multi-tool agent loop when the terminal call is initially empty', async () => {
  const originalFetch = global.fetch;
  const requestBodies = [];
  const toolNames = ['first_tool', 'second_tool', 'third_tool'];
  const responses = [
    ...toolNames.map((name, index) => ({
      candidates: [
        {
          content: {
            role: 'model',
            parts: [
              {
                functionCall: {
                  id: `call-${index + 1}`,
                  name,
                  args: { step: index + 1 },
                },
                thoughtSignature: `signature-${index + 1}`,
              },
            ],
          },
          finishReason: 'STOP',
          finishMessage: 'Model generated function call(s).',
          index: 0,
        },
      ],
      usageMetadata: {
        promptTokenCount: 100 + index,
        candidatesTokenCount: 5,
        totalTokenCount: 105 + index,
      },
      modelVersion: 'gemini-3.6-flash',
      responseId: `tool-${index + 1}`,
    })),
    {
      candidates: [
        {
          content: { role: 'model', parts: [] },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata: {
        promptTokenCount: 17000,
        totalTokenCount: 17000,
      },
      modelVersion: 'gemini-3.6-flash',
      responseId: 'terminal-empty',
    },
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: [{ text: 'Todas as ferramentas foram concluídas.' }],
          },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata: {
        promptTokenCount: 17040,
        candidatesTokenCount: 9,
        totalTokenCount: 17049,
      },
      modelVersion: 'gemini-3.6-flash',
      responseId: 'terminal-recovered',
    },
  ];

  global.fetch = async (request, init) => {
    requestBodies.push(await readFetchJson(request, init));
    return new Response(JSON.stringify(responses[requestBodies.length - 1]), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.6-flash',
    }).bindTools([
      {
        functionDeclarations: toolNames.map((name) => ({
          name,
          description: `Execute ${name}`,
          parameters: {
            type: 'object',
            properties: { step: { type: 'number' } },
            required: ['step'],
          },
        })),
      },
    ]);
    const history = [
      new N8n2326HumanMessage('Execute as três ferramentas e responda'),
    ];
    const emittedToolNames = [];

    for (let index = 0; index < toolNames.length; index += 1) {
      const callMessage = await model.invoke(history);
      assert.equal(callMessage.text, '');
      assert.equal(callMessage.tool_calls.length, 1);
      emittedToolNames.push(callMessage.tool_calls[0].name);
      history.push(callMessage);
      history.push(
        new N8n2326ToolMessage({
          content: JSON.stringify({ ok: true, step: index + 1 }),
          tool_call_id: `call-${index + 1}`,
          name: toolNames[index],
        }),
      );
    }

    const final = await model.invoke(history);
    assert.equal(final.text, 'Todas as ferramentas foram concluídas.');
    assert.deepEqual(emittedToolNames, toolNames);
    assert.equal(requestBodies.length, 5);
    assert.equal(
      final.response_metadata.gemini.emptyResponseRecovery.providerRequests,
      2,
    );
    assert.equal(
      final.response_metadata.gemini.usageMetadata.promptTokenCount,
      34040,
    );

    const recoveryBody = requestBodies[4];
    assert.deepEqual(recoveryBody.toolConfig, {
      functionCallingConfig: { mode: 'NONE' },
    });
    const recoveryCalls = recoveryBody.contents
      .filter((content) => content.role === 'model')
      .flatMap((content) => content.parts)
      .filter((part) => part.functionCall)
      .map((part) => part.functionCall.name);
    assert.deepEqual(recoveryCalls, toolNames);
    assert.match(
      JSON.stringify(recoveryBody),
      /Function calling is disabled for this recovery turn/,
    );
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini agent tool loop preserves parallel calls and matches every tool response', async () => {
  const originalFetch = global.fetch;
  const requestBodies = [];
  const responses = [
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: [
              {
                functionCall: {
                  id: 'call-price',
                  name: 'get_price',
                  args: { sku: 'TURB-001' },
                },
                thoughtSignature: 'signature-parallel',
              },
              {
                functionCall: {
                  id: 'call-delivery',
                  name: 'get_delivery',
                  args: { sku: 'TURB-001' },
                },
              },
            ],
          },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata,
      modelVersion: 'gemini-3.5-flash-lite',
      responseId: 'response-parallel',
    },
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: [{ text: 'Preço e prazo consultados.' }],
          },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata,
      modelVersion: 'gemini-3.5-flash-lite',
      responseId: 'response-parallel-final',
    },
  ];

  global.fetch = async (request, init) => {
    requestBodies.push(await readFetchJson(request, init));
    return new Response(JSON.stringify(responses[requestBodies.length - 1]), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.5-flash-lite',
    }).bindTools([
      {
        functionDeclarations: [
          {
            name: 'get_price',
            description: 'Get a product price',
            parameters: {
              type: 'object',
              properties: { sku: { type: 'string' } },
              required: ['sku'],
            },
          },
          {
            name: 'get_delivery',
            description: 'Get a delivery estimate',
            parameters: {
              type: 'object',
              properties: { sku: { type: 'string' } },
              required: ['sku'],
            },
          },
        ],
      },
    ]);
    const human = new N8n2326HumanMessage('Consulte preço e entrega');
    const calls = await model.invoke([human]);

    assert.deepEqual(
      calls.tool_calls.map((call) => ({
        id: call.id,
        name: call.name,
        signature: call.thoughtSignature,
      })),
      [
        {
          id: 'call-price',
          name: 'get_price',
          signature: 'signature-parallel',
        },
        {
          id: 'call-delivery',
          name: 'get_delivery',
          signature: undefined,
        },
      ],
    );

    const price = new N8n2326ToolMessage({
      content: JSON.stringify({ price: 1000 }),
      tool_call_id: 'call-price',
      name: 'get_price',
    });
    const delivery = new N8n2326ToolMessage({
      content: JSON.stringify({ days: 3 }),
      tool_call_id: 'call-delivery',
      name: 'get_delivery',
    });
    const final = await model.invoke([human, calls, price, delivery]);

    assert.equal(final.text, 'Preço e prazo consultados.');
    const secondRequest = requestBodies[1];
    const modelParts = secondRequest.contents
      .filter((content) => content.role === 'model')
      .flatMap((content) => content.parts);
    assert.equal(
      modelParts.find((part) => part.functionCall?.name === 'get_price')
        .thoughtSignature,
      'signature-parallel',
    );
    assert.deepEqual(
      secondRequest.contents
        .filter((content) => content.role === 'user')
        .flatMap((content) => content.parts)
        .filter((part) => part.functionResponse)
        .map((part) => ({
          name: part.functionResponse.name,
        })),
      [
        { name: 'get_price' },
        { name: 'get_delivery' },
      ],
    );
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini streaming interoperates with n8n 2.32.6 and keeps final usage metadata', async () => {
  const originalFetch = global.fetch;
  const event = `data: ${JSON.stringify(makeGeminiResponse())}\n\n`;
  global.fetch = async () =>
    new Response(event, {
      status: 200,
      headers: { 'content-type': 'text/event-stream' },
    });

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-2.5-flash',
      thinkingConfig: { thinkingBudget: 256, includeThoughts: true },
      includeRequestDetailsInOutput: true,
    });
    const chunks = [];
    const stream = await model.stream([
      new N8n2326HumanMessage('stream criado pelo LangChain do n8n 2.32.6'),
    ]);
    for await (const chunk of stream) {
      chunks.push(chunk);
    }

    const chunkWithUsage = chunks.find((chunk) => chunk.response_metadata?.gemini);
    assert.ok(chunkWithUsage);
    assert.equal(isN8n2326AIMessage(chunkWithUsage), true);
    assert.equal(
      chunks.some((chunk) =>
        Array.isArray(chunk.content)
          ? chunk.content.some((block) => block?.thought === true)
          : false,
      ),
      false,
    );
    assert.equal(chunkWithUsage.response_metadata.thoughts[0].thought, true);
    assert.deepEqual(chunkWithUsage.response_metadata.gemini.usageMetadata, usageMetadata);
    const requestDetails = chunkWithUsage.response_metadata.gemini.requestDetails;
    assert.equal(requestDetails.length, 1);
    assert.equal(requestDetails[0].request.contents[0].parts[0].text,
      'stream criado pelo LangChain do n8n 2.32.6');
    assert.equal(requestDetails[0].responseChunks[0].responseId, 'response-test');
    assert.deepEqual(requestDetails[0].usageMetadata, usageMetadata);
    assert.equal(chunkWithUsage.usage_metadata.input_token_details.tool_use, 7);
    assert.equal(chunkWithUsage.usage_metadata.output_token_details.reasoning, 13);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini streaming recovers an empty STOP before emitting output and preserves aggregate usage', async () => {
  const originalFetch = global.fetch;
  const requestBodies = [];
  const events = [
    {
      candidates: [
        {
          content: { role: 'model', parts: [] },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata: {
        promptTokenCount: 100,
        totalTokenCount: 100,
        promptTokensDetails: [{ modality: 'TEXT', tokenCount: 100 }],
      },
      modelVersion: 'gemini-3.6-flash',
      responseId: 'stream-empty',
    },
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: [{ text: 'Resposta recuperada no stream.' }],
          },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata: {
        promptTokenCount: 120,
        candidatesTokenCount: 7,
        totalTokenCount: 127,
        promptTokensDetails: [{ modality: 'TEXT', tokenCount: 120 }],
        candidatesTokensDetails: [{ modality: 'TEXT', tokenCount: 7 }],
      },
      modelVersion: 'gemini-3.6-flash',
      responseId: 'stream-recovered',
    },
  ];
  global.fetch = async (request, init) => {
    requestBodies.push(await readFetchJson(request, init));
    const event = events[requestBodies.length - 1];
    return new Response(`data: ${JSON.stringify(event)}\n\n`, {
      status: 200,
      headers: { 'content-type': 'text/event-stream' },
    });
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.6-flash',
    });
    const chunks = [];
    const stream = await model.stream('Finalize a tarefa');
    for await (const chunk of stream) chunks.push(chunk);

    assert.equal(requestBodies.length, 2);
    assert.match(
      JSON.stringify(requestBodies[1]),
      /previous model turn ended with STOP/,
    );
    assert.equal(
      chunks
        .map((chunk) =>
          typeof chunk.content === 'string'
            ? chunk.content
            : Array.isArray(chunk.content)
              ? chunk.content.map((block) => block?.text ?? '').join('')
              : '',
        )
        .join(''),
      'Resposta recuperada no stream.',
    );
    const metadataChunk = chunks.find(
      (chunk) => chunk.response_metadata?.gemini?.emptyResponseRecovery,
    );
    assert.ok(metadataChunk);
    assert.deepEqual(
      metadataChunk.response_metadata.gemini.emptyResponseRecovery,
      {
        attempted: true,
        providerRequests: 2,
        emptyResponses: 1,
        responseIds: ['stream-empty', 'stream-recovered'],
      },
    );
    assert.equal(
      metadataChunk.response_metadata.gemini.usageMetadata.promptTokenCount,
      220,
    );
    assert.equal(
      metadataChunk.response_metadata.gemini.usageMetadata.totalTokenCount,
      227,
    );
    assert.equal(metadataChunk.usage_metadata.input_tokens, 220);
    assert.equal(metadataChunk.usage_metadata.output_tokens, 7);
    assert.equal(metadataChunk.usage_metadata.total_tokens, 227);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini token log includes every API token category', () => {
  assert.equal(
    formatGeminiUsage(usageMetadata),
    'Token Usage — Input: 100 | Cache: 60 | Output: 20 | Tool: 7 | Thoughts: 13 | Total: 140',
  );
});

test('n8n tracing marks the chat-model subnode as executed and exposes thoughts and usage', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const inputs = [];
  const outputs = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      thinkingBudget: 256,
      includeThoughts: true,
      includeTokenUsageInAgentOutput: true,
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData(connectionType, data) {
      inputs.push({ connectionType, data });
      return { index: inputs.length - 1 };
    },
    addOutputData(connectionType, index, data) {
      outputs.push({ connectionType, index, data });
    },
    getNextRunIndex() {
      return inputs.length;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    await supplied.response.invoke('teste de tracing');

    assert.equal(inputs.length, 1);
    assert.equal(outputs.length, 1);
    assert.equal(outputs[0].index, 0);

    const trace = outputs[0].data[0][0].json;
    assert.equal(trace.thoughts.length, 1);
    assert.equal(trace.thoughts[0].text, 'Resumo do raciocínio');
    assert.equal(trace.thoughts[0].thought, true);
    assert.equal(trace.tokenUsage.inputTokens, 100);
    assert.equal(trace.tokenUsage.inputUncachedTokens, 40);
    assert.equal(trace.tokenUsage.outputTokens, 20);
    assert.equal(trace.tokenUsage.cachedTokens, 60);
    assert.equal(trace.tokenUsage.toolUsePromptTokens, 7);
    assert.equal(trace.tokenUsage.thoughtsTokens, 13);
    assert.equal(trace.tokenUsage.totalTokens, 140);
    assert.deepEqual(trace.usageMetadata, usageMetadata);
    assert.equal(trace.gemini.modelVersion, 'gemini-test-001');
    assert.equal(trace.gemini.usageMetadata, undefined);
    assert.equal(trace.response.generations[0][0].text, 'Resposta final');
    assert.equal(
      JSON.stringify(trace).split('Resumo do raciocínio').length - 1,
      1,
    );
  } finally {
    global.fetch = originalFetch;
  }
});

test('n8n tracing hides thoughts unless Include Thoughts is enabled', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const outputs = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      thinkingBudget: 256,
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData(connectionType, index, data) {
      outputs.push({ connectionType, index, data });
    },
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    await supplied.response.invoke('teste sem thoughts');

    const trace = outputs[0].data[0][0].json;
    assert.equal(trace.thoughts, undefined);
    assert.equal(trace.response.generations[0][0].text, 'Resposta final');
    assert.equal(trace.tokenUsage.thoughtsTokens, 13);
    assert.equal(JSON.stringify(trace).includes('Resumo do raciocÃ­nio'), false);
  } finally {
    global.fetch = originalFetch;
  }
});

test('tool-only Gemini calls stay executable while trace and Usage Reporter expose every call', async () => {
  const originalFetch = global.fetch;
  const rawCalls = [
    {
      functionCall: {
        name: 'example_lookup',
        args: { resourceId: 'resource-a' },
        id: 'call-a',
      },
      thoughtSignature: 'signature-a',
    },
    {
      functionCall: {
        name: 'example_lookup',
        args: { resourceId: 'resource-b' },
        id: 'call-b',
      },
      thoughtSignature: 'signature-b',
    },
  ];
  global.fetch = async () =>
    new Response(
      JSON.stringify({
        candidates: [
          {
            content: { role: 'model', parts: rawCalls },
            finishReason: 'STOP',
            finishMessage: 'Model generated function call(s).',
            index: 0,
          },
        ],
        usageMetadata,
        modelVersion: 'gemini-test-tools',
        responseId: 'response-tools',
      }),
      {
        status: 200,
        headers: { 'content-type': 'application/json' },
      },
    );

  const outputs = [];
  const reports = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-3.5-flash-lite',
    geminiOptions: {
      usageReporter: {
        settings: {
          enabled: true,
          inputTextMode: 'prompt',
          includeOutputText: true,
        },
      },
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    getParentNodes() {
      return [{ name: 'UsageReporterTool' }];
    },
    async getInputConnectionData() {
      return {
        async func(payload) {
          reports.push(structuredClone(payload));
          return 'ok';
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-tools', name: 'Tool Monitoring' };
    },
    getExecutionId() {
      return 'execution-tools';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData(connectionType, index, data) {
      outputs.push({ connectionType, index, data });
    },
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: { warn() {} },
  };
  const expectedCalls = [
    {
      type: 'functionCall',
      functionCall: {
        name: 'example_lookup',
        args: { resourceId: 'resource-a' },
        id: 'call-a',
      },
    },
    {
      type: 'functionCall',
      functionCall: {
        name: 'example_lookup',
        args: { resourceId: 'resource-b' },
        id: 'call-b',
      },
    },
  ];

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const message = await supplied.response
      .bindTools([
        {
          functionDeclarations: [
            {
              name: 'example_lookup',
              description: 'Looks up one example resource',
              parameters: {
                type: 'object',
                properties: { resourceId: { type: 'string' } },
                required: ['resourceId'],
              },
            },
          ],
        },
      ])
      .invoke('adicione as duas skills');

    // The real AIMessage remains tool-only so the parent agent can execute it.
    assert.equal(message.text, '');
    assert.equal(message.tool_calls.length, 2);
    assert.deepEqual(
      message.tool_calls.map(({ name, args, id }) => ({ name, args, id })),
      expectedCalls.map(({ functionCall }) => functionCall),
    );

    assert.equal(outputs.length, 1);
    const trace = outputs[0].data[0][0].json;
    assert.deepEqual(trace.response.generations[0][0].toolCalls, expectedCalls);
    assert.equal(
      trace.response.generations[0][0].text,
      JSON.stringify(expectedCalls),
    );
    assert.equal(reports.length, 1);
    assert.equal(reports[0].output_text, JSON.stringify(expectedCalls));
    assert.equal(reports[0].output_token, usageMetadata.candidatesTokenCount);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Usage Reporter receives exact per-call tokens and workflow metadata', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const reports = [];
  const warnings = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      thinkingBudget: 256,
      usageReporter: {
        settings: {
          enabled: true,
          inputTextMode: 'label',
          inputTextLabel: 'RAG',
          includeOutputText: true,
          failOnReporterError: false,
        },
      },
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Example Model', parameters };
    },
    getParentNodes(_nodeName, options) {
      assert.equal(options.connectionType, 'ai_tool');
      return [{ name: 'UsageReporterTool' }];
    },
    async getInputConnectionData(connectionType) {
      assert.equal(connectionType, 'ai_tool');
      return {
        async func(payload) {
          reports.push(structuredClone(payload));
          return 'ok';
        },
        async invoke() {
          throw new Error('invoke should not be used when func is available');
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-example', name: 'Example Workflow' };
    },
    getExecutionId() {
      return 'execution-example';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: {
      warn(message) {
        warnings.push(message);
      },
    },
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const message = await supplied.response.invoke('resuma os documentos');

    assert.equal(message.text, 'Resposta final');
    assert.equal(reports.length, 1);
    assert.equal(warnings.length, 0);

    const report = reports[0];
    assert.equal(report.model, 'gemini-2.5-flash');
    assert.equal(report.input_token, 100);
    assert.equal(report.input_uncached_token, 40);
    assert.equal(report.output_token, 20);
    assert.equal(report.cached_token, 60);
    assert.equal(report.thoughts_token, 13);
    assert.equal(report.tool_token, 7);
    assert.equal(report.overhead_token, 20);
    assert.equal(report.total_token, 140);
    assert.equal(report.model_calls, 1);
    assert.equal(report.input_text, 'RAG');
    assert.equal(report.output_text, 'Resposta final');
    assert.equal(report.workflow_id, 'workflow-example');
    assert.equal(report.workflow_name, 'Example Workflow');
    assert.equal(report.execution_id, 'execution-example');
    assert.equal(report.node, 'Example Model');

    const dump = JSON.parse(report.dump);
    assert.equal(dump.provider, 'gemini');
    assert.equal(dump.model, 'gemini-2.5-flash');
    assert.equal(dump.tokenUsage.inputTokens, 100);
    assert.equal(dump.usageMetadata.toolUsePromptTokenCount, 7);
    assert.equal(dump.gemini.modelVersion, 'gemini-test-001');
  } finally {
    global.fetch = originalFetch;
  }
});

test('Usage Reporter prompt mode sends only the latest human input', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const reports = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      systemMessage: 'NODE_SYSTEM_MUST_NOT_BE_REPORTED',
      usageReporter: {
        settings: {
          enabled: true,
          inputTextMode: 'prompt',
          includeOutputText: true,
        },
      },
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'User Input Monitor', parameters };
    },
    getParentNodes() {
      return [{ name: 'UsageReporterTool' }];
    },
    async getInputConnectionData() {
      return {
        async func(payload) {
          reports.push(structuredClone(payload));
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-user-input', name: 'User Input' };
    },
    getExecutionId() {
      return 'execution-user-input';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: { warn() {} },
  };
  const userInput = 'Qual foi o faturamento de julho?';
  const previousToolCall = new AIMessage({
    content: '',
    tool_calls: [
      {
        name: 'analytics_lookup',
        args: { query: 'TOOL_CALL_MUST_NOT_BE_REPORTED' },
        id: 'previous-analytics-call',
        type: 'tool_call',
      },
    ],
  });
  const previousToolResult = new N8n2326ToolMessage({
    content: 'TOOL_RESULT_MUST_NOT_BE_REPORTED',
    tool_call_id: 'previous-analytics-call',
    name: 'analytics_lookup',
  });

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    await supplied.response.invoke([
      new SystemMessage('PARENT_SYSTEM_MUST_NOT_BE_REPORTED'),
      new HumanMessage(userInput),
      previousToolCall,
      previousToolResult,
    ]);

    assert.equal(reports.length, 1);
    assert.equal(reports[0].input_text, userInput);
    assert.equal(reports[0].input_text.includes('SYSTEM'), false);
    assert.equal(reports[0].input_text.includes('TOOL_'), false);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Usage Reporter failures are non-blocking by default', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const warnings = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    enableUsageReporter: true,
    geminiOptions: {},
    usageReportingOptions: {
      inputTextMode: 'prompt',
      includeOutputText: false,
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Example Model', parameters };
    },
    getParentNodes() {
      return [{ name: 'Reporter com falha' }];
    },
    async getInputConnectionData() {
      return {
        async invoke(payload) {
          assert.match(payload.input_text, /summarize/);
          assert.equal(payload.output_text, '');
          throw new Error('subworkflow indisponível');
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-example', name: 'Example Workflow' };
    },
    getExecutionId() {
      return 'execution-456';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: {
      warn(message) {
        warnings.push(message);
      },
    },
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const message = await supplied.response.invoke('summarize this input');

    assert.equal(message.text, 'Resposta final');
    assert.equal(warnings.length, 1);
    assert.match(warnings[0], /subworkflow indisponível/);
  } finally {
    global.fetch = originalFetch;
  }
});

test('slow Usage Reporter never holds a successful model call indefinitely', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  let reporterStarted = 0;
  let reporterCompleted = 0;
  const warnings = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      usageReporter: {
        settings: {
          enabled: true,
          reporterMaxWaitMs: 20,
        },
      },
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Production Model', parameters };
    },
    getParentNodes() {
      return [{ name: 'Slow Reporter' }];
    },
    async getInputConnectionData() {
      return {
        async func() {
          reporterStarted += 1;
          await new Promise((resolve) => setTimeout(resolve, 250));
          reporterCompleted += 1;
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-slow-reporter', name: 'Production' };
    },
    getExecutionId() {
      return 'execution-slow-reporter';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: {
      warn(message) {
        warnings.push(message);
      },
    },
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const startedAt = Date.now();
    const message = await supplied.response.invoke('do not wait for telemetry');
    const elapsedMs = Date.now() - startedAt;

    assert.equal(message.text, 'Resposta final');
    assert.equal(reporterStarted, 1);
    assert.equal(reporterCompleted, 0);
    assert.ok(elapsedMs < 180, `model call waited ${elapsedMs} ms`);
    assert.match(warnings[0], /maximum wait|maximum|exceeded/i);

    await new Promise((resolve) => setTimeout(resolve, 270));
    assert.equal(reporterCompleted, 1);
  } finally {
    global.fetch = originalFetch;
  }
});

test('concurrent Usage Reporter events keep prompts, outputs, and tokens isolated', async () => {
  const originalFetch = global.fetch;
  global.fetch = async (request, init) => {
    const body = await readFetchJson(request, init);
    const prompt = body.contents[0].parts[0].text;
    const isA = prompt === 'request-A';
    await new Promise((resolve) => setTimeout(resolve, isA ? 15 : 2));

    return new Response(
      JSON.stringify({
        candidates: [
          {
            content: {
              role: 'model',
              parts: [{ text: `Response ${isA ? 'A' : 'B'}` }],
            },
            finishReason: 'STOP',
            index: 0,
          },
        ],
        usageMetadata: {
          promptTokenCount: isA ? 10 : 100,
          candidatesTokenCount: isA ? 20 : 200,
          thoughtsTokenCount: isA ? 5 : 50,
          totalTokenCount: isA ? 35 : 350,
        },
        modelVersion: `model-${isA ? 'A' : 'B'}`,
        responseId: `response-${isA ? 'A' : 'B'}`,
      }),
      {
        status: 200,
        headers: { 'content-type': 'application/json' },
      },
    );
  };

  const reports = [];
  let runIndex = 0;
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-3.5-flash-lite',
    enableUsageReporter: true,
    geminiOptions: {
      thinkingLevel: 'MEDIUM',
    },
    usageReportingOptions: {
      inputTextMode: 'prompt',
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Modelo Concorrente', parameters };
    },
    getParentNodes() {
      return [{ name: 'UsageReporterTool' }];
    },
    async getInputConnectionData() {
      return {
        async invoke(payload) {
          reports.push(structuredClone(payload));
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-concurrent', name: 'Concorrência' };
    },
    getExecutionId() {
      return 'execution-concurrent';
    },
    addInputData() {
      return { index: runIndex++ };
    },
    addOutputData() {},
    getNextRunIndex() {
      return runIndex;
    },
    logAiEvent() {},
    logger: {
      warn() {},
    },
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    await Promise.all([
      supplied.response.invoke('request-A'),
      supplied.response.invoke('request-B'),
    ]);

    assert.equal(reports.length, 2);
    const reportA = reports.find((report) => report.output_text === 'Response A');
    const reportB = reports.find((report) => report.output_text === 'Response B');
    assert.match(reportA.input_text, /request-A/);
    assert.equal(reportA.input_token, 10);
    assert.equal(reportA.output_token, 20);
    assert.equal(reportA.thoughts_token, 5);
    assert.equal(reportA.total_token, 35);
    assert.match(reportB.input_text, /request-B/);
    assert.equal(reportB.input_token, 100);
    assert.equal(reportB.output_token, 200);
    assert.equal(reportB.thoughts_token, 50);
    assert.equal(reportB.total_token, 350);
  } finally {
    global.fetch = originalFetch;
  }
});

test('n8n tracing exposes parsed Structured Output separately from generation text', async () => {
  const originalFetch = global.fetch;
  const structured = {
    output: 'Olá! Como posso ajudar?',
    abertura_de_chamado: false,
    cpf: '',
    descricao: '',
  };
  const response = makeGeminiResponse();
  response.candidates[0].content.parts[1].text = JSON.stringify(structured);
  global.fetch = async () =>
    new Response(JSON.stringify(response), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const outputs = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      responseSchema: JSON.stringify({
        type: 'object',
        properties: {
          output: { type: 'string' },
          abertura_de_chamado: { type: 'boolean' },
          cpf: { type: 'string' },
          descricao: { type: 'string' },
        },
        required: ['output', 'abertura_de_chamado', 'cpf', 'descricao'],
      }),
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData(connectionType, index, data) {
      outputs.push({ connectionType, index, data });
    },
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const modelResponse = await supplied.response.invoke('olá');
    assert.equal(modelResponse.text, JSON.stringify(structured));

    const trace = outputs[0].data[0][0].json;
    assert.equal(
      trace.response.generations[0][0].text,
      JSON.stringify(structured),
    );
    assert.deepEqual(
      trace.response.generations[0][0].structuredOutput,
      structured,
    );
    assert.deepEqual(trace.structuredOutput, structured);
  } finally {
    global.fetch = originalFetch;
  }
});

test('streaming sends one complete Usage Reporter event with final token metadata', async () => {
  const originalFetch = global.fetch;
  const thoughtChunk = {
    candidates: [
      {
        content: {
          role: 'model',
          parts: [{ text: 'Resumo do raciocínio', thought: true }],
        },
        index: 0,
      },
    ],
    modelVersion: 'gemini-test-001',
    responseId: 'response-test',
  };
  const finalChunk = {
    candidates: [
      {
        content: {
          role: 'model',
          parts: [{ text: 'Resposta final', thoughtSignature: 'signature' }],
        },
        finishReason: 'STOP',
        index: 0,
      },
    ],
    usageMetadata,
    modelVersion: 'gemini-test-001',
    responseId: 'response-test',
  };
  const event =
    `data: ${JSON.stringify(thoughtChunk)}\n\n` +
    `data: ${JSON.stringify(finalChunk)}\n\n`;
  global.fetch = async () =>
    new Response(event, {
      status: 200,
      headers: { 'content-type': 'text/event-stream' },
    });

  const outputs = [];
  const reports = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    enableUsageReporter: true,
    geminiOptions: {
      thinkingBudget: 256,
      includeThoughts: true,
      includeTokenUsageInAgentOutput: true,
    },
    usageReportingOptions: {
      nodeLabel: 'Streaming Example',
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    getParentNodes() {
      return [{ name: 'UsageReporterTool' }];
    },
    async getInputConnectionData() {
      return {
        async invoke(payload) {
          reports.push(structuredClone(payload));
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-stream', name: 'Streaming Example' };
    },
    getExecutionId() {
      return 'execution-stream';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData(connectionType, index, data) {
      outputs.push({ connectionType, index, data });
    },
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: {
      warn() {},
    },
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const stream = await supplied.response.stream('teste de tracing com streaming');
    const visibleChunks = [];
    for await (const chunk of stream) {
      visibleChunks.push(chunk.text);
      assert.equal(
        Array.isArray(chunk.content)
          ? chunk.content.some((block) => block?.thought === true)
          : false,
        false,
      );
    }

    assert.equal(visibleChunks.join(''), 'Resposta final');
    assert.equal(visibleChunks.join('').includes('Resumo do raciocínio'), false);
    assert.equal(outputs.length, 1);
    const trace = outputs[0].data[0][0].json;
    assert.equal(trace.thoughts[0].text, 'Resumo do raciocínio');
    assert.equal(trace.tokenUsage.inputTokens, 100);
    assert.equal(trace.tokenUsage.outputTokens, 20);
    assert.equal(trace.tokenUsage.cachedTokens, 60);
    assert.equal(trace.tokenUsage.toolUsePromptTokens, 7);
    assert.equal(trace.tokenUsage.thoughtsTokens, 13);
    assert.deepEqual(trace.usageMetadata, usageMetadata);
    assert.equal(trace.response.generations[0][0].text, 'Resposta final');
    assert.equal(reports.length, 1);
    assert.equal(reports[0].output_text, 'Resposta final');
    assert.equal(reports[0].input_token, 100);
    assert.equal(reports[0].thoughts_token, 13);
    assert.equal(reports[0].tool_token, 7);
    assert.equal(reports[0].node, 'Streaming Example');
    assert.equal(
      JSON.stringify(trace).split('Resumo do raciocínio').length - 1,
      1,
    );
  } finally {
    global.fetch = originalFetch;
  }
});

test('streaming tool calls are observable without adding text to the executable AIMessage', async () => {
  const originalFetch = global.fetch;
  const toolChunk = {
    candidates: [
      {
        content: {
          role: 'model',
          parts: [
            {
              functionCall: {
                name: 'analytics_lookup',
                args: {
                  query: 'status:active',
                  datasetId: 'dataset-stream',
                  id: 'call-stream',
                },
                id: 'call-stream',
              },
              thoughtSignature: 'signature-stream',
            },
          ],
        },
        finishReason: 'STOP',
        finishMessage: 'Model generated function call(s).',
        index: 0,
      },
    ],
    usageMetadata,
    modelVersion: 'gemini-stream-tools',
    responseId: 'response-stream-tools',
  };
  global.fetch = async () =>
    new Response(`data: ${JSON.stringify(toolChunk)}\n\n`, {
      status: 200,
      headers: { 'content-type': 'text/event-stream' },
    });

  const outputs = [];
  const reports = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-3.5-flash-lite',
    geminiOptions: {
      usageReporter: {
        settings: {
          enabled: true,
          inputTextMode: 'prompt',
          includeOutputText: true,
        },
      },
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Streaming Tool Model', parameters };
    },
    getParentNodes() {
      return [{ name: 'UsageReporterTool' }];
    },
    async getInputConnectionData() {
      return {
        async func(payload) {
          reports.push(structuredClone(payload));
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-stream-tool', name: 'Streaming Tool' };
    },
    getExecutionId() {
      return 'execution-stream-tool';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData(connectionType, index, data) {
      outputs.push({ connectionType, index, data });
    },
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: { warn() {} },
  };
  const expected = [
    {
      type: 'functionCall',
      functionCall: {
        name: 'analytics_lookup',
        args: {
          query: 'status:active',
          datasetId: 'dataset-stream',
          id: 'call-stream',
        },
        id: 'call-stream',
      },
    },
  ];

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const stream = await supplied.response
      .bindTools([
        {
          functionDeclarations: [
            {
              name: 'analytics_lookup',
              description: 'Runs an example analytics query',
              parameters: {
                type: 'object',
                properties: {
                  query: { type: 'string' },
                  datasetId: { type: 'string' },
                  id: { type: 'string' },
                },
                required: ['query', 'datasetId'],
              },
            },
          ],
        },
      ])
      .stream('consulte o Power BI');
    const chunks = [];
    for await (const chunk of stream) chunks.push(chunk);

    assert.equal(chunks.map((chunk) => chunk.text).join(''), '');
    assert.equal(
      chunks.flatMap((chunk) => chunk.tool_calls ?? []).some((call) => call.name === 'analytics_lookup'),
      true,
    );
    assert.equal(outputs.length, 1);
    const trace = outputs[0].data[0][0].json;
    assert.deepEqual(trace.response.generations[0][0].toolCalls, expected);
    assert.equal(trace.response.generations[0][0].text, JSON.stringify(expected));
    assert.equal(reports.length, 1);
    assert.equal(reports[0].output_text, JSON.stringify(expected));
  } finally {
    global.fetch = originalFetch;
  }
});

test('raw Gemini capture preserves nested thought summaries dropped by the model adapter', async () => {
  const originalFetch = global.fetch;
  const nestedSummaryResponse = {
    candidates: [
      {
        content: {
          role: 'model',
          parts: [
            {
              thought: {
                signature: 'nested-signature',
                summary: [
                  {
                    text: {
                      text: 'Resumo no formato aninhado',
                    },
                  },
                ],
              },
            },
            { text: 'Resposta sem pensamento misturado' },
          ],
        },
        finishReason: 'STOP',
        index: 0,
      },
    ],
    usageMetadata,
    modelVersion: 'gemini-3.5-flash-lite',
    responseId: 'nested-response',
  };
  global.fetch = async () =>
    new Response(JSON.stringify(nestedSummaryResponse), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.5-flash-lite',
      thinkingConfig: {
        thinkingLevel: 'MEDIUM',
        includeThoughts: true,
      },
    });
    const response = await model.invoke('teste');

    assert.equal(response.text, 'Resposta sem pensamento misturado');
    assert.equal(
      response.response_metadata.thoughts[0].text,
      'Resumo no formato aninhado',
    );
    assert.equal(response.response_metadata.thoughts[0].thought, true);
    assert.equal(
      response.response_metadata.thoughts[0].thoughtSignature,
      'nested-signature',
    );
    assert.equal(response.response_metadata.gemini.thoughts.length, 1);
  } finally {
    global.fetch = originalFetch;
  }
});

test('AI Agent output receives separate thoughts and aggregated model metadata', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      thinkingBudget: 256,
      includeThoughts: true,
      includeTokenUsageInAgentOutput: true,
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const agent = new AgentV2();
    agent.run = async () => {
      await supplied.response.invoke('primeira chamada');
      await supplied.response.invoke('segunda chamada');
      return [[{ json: { output: 'Somente a resposta final' } }]];
    };

    const result = await agent.execute();
    const output = result[0][0].json;

    assert.equal(output.output, 'Somente a resposta final');
    assert.equal(output.output.includes('Resumo do raciocínio'), false);
    assert.equal(output.thoughts.length, 1);
    assert.equal(output.thoughts[0].text, 'Resumo do raciocínio');
    assert.equal(output.modelCalls, 2);
    assert.equal(output.modelResponses.length, 2);
    assert.equal(output.tokenUsage.inputTokens, 200);
    assert.equal(output.tokenUsage.inputUncachedTokens, 80);
    assert.equal(output.tokenUsage.outputTokens, 40);
    assert.equal(output.tokenUsage.cachedTokens, 120);
    assert.equal(output.tokenUsage.toolUsePromptTokens, 14);
    assert.equal(output.tokenUsage.thoughtsTokens, 26);
    assert.equal(output.tokenUsage.totalTokens, 280);
    assert.deepEqual(output.usageMetadata, usageMetadata);
    assert.equal(output.gemini.modelVersion, 'gemini-test-001');
    assert.equal(output.gemini.usageMetadata, undefined);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini request diagnostics expose each exact provider body and response in AI Agent output', async () => {
  const originalFetch = global.fetch;
  const sentBodies = [];
  global.fetch = async (request, init) => {
    sentBodies.push(await readFetchJson(request, init));
    return new Response(JSON.stringify({
      ...makeGeminiResponse(),
      steps: [{ type: 'thought', summary: [{ text: 'Outro pensamento' }] }],
    }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      systemMessage: 'Instrução de sistema privada',
      includeRequestDetailsInOutput: true,
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };
  const fixture = join(
    __dirname, 'fixtures', 'n8n-nodes-langchain', 'dist',
    'nodes', 'agents', 'Agent', 'V2', 'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const agent = new AgentV2();
    agent.run = async () => {
      await supplied.response.invoke('primeiro prompt');
      await supplied.response.invoke('segundo prompt');
      return [[{ json: { output: 'Resposta final' } }]];
    };

    const output = (await agent.execute())[0][0].json;
    assert.equal(output.output, 'Resposta final');
    assert.equal(sentBodies.length, 2);
    assert.equal(output.geminiRequests.length, 2);
    for (const [index, detail] of output.geminiRequests.entries()) {
      assert.equal(detail.call, index + 1);
      assert.equal(detail.requestNumber, 1);
      assert.equal(detail.model, 'gemini-2.5-flash');
      assert.deepEqual(detail.request, sentBodies[index]);
      assert.deepEqual(detail.usageMetadata, usageMetadata);
      assert.equal(detail.response.responseId, 'response-test');
      assert.deepEqual(detail.response.steps, []);
      assert.deepEqual(detail.response.candidates[0].content.parts, [
        { text: 'Resposta final', thoughtSignature: 'signature' },
      ]);
    }
    assert.equal(output.geminiRequests[0].request.systemInstruction.parts[0].text,
      'Instrução de sistema privada');
    assert.equal(output.geminiRequests[0].request.contents[0].parts[0].text,
      'primeiro prompt');
    assert.equal(output.geminiRequests[1].request.contents[0].parts[0].text,
      'segundo prompt');
    assert.equal(output.tokenUsage.inputTokens, 200);
  } finally {
    global.fetch = originalFetch;
  }
});

test('AI Agent hides token usage by default while Usage Reporter still receives it', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const reports = [];
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      usageReporter: {
        settings: {
          enabled: true,
        },
      },
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Example Model', parameters };
    },
    getParentNodes() {
      return [{ name: 'Usage Monitor' }];
    },
    async getInputConnectionData() {
      return {
        async invoke(payload) {
          reports.push(structuredClone(payload));
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-agent', name: 'Example Agent' };
    },
    getExecutionId() {
      return 'execution-agent';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: {
      warn() {},
    },
  };

  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const agent = new AgentV2();
    agent.run = async () => {
      await supplied.response.invoke('monitore esta chamada');
      return [[{ json: { output: 'Resposta final limpa' } }]];
    };

    const result = await agent.execute();
    const output = result[0][0].json;

    assert.equal(output.output, 'Resposta final limpa');
    assert.equal(output.thoughts, undefined);
    assert.equal(output.tokenUsage, undefined);
    assert.equal(output.usageMetadata, undefined);
    assert.equal(output.gemini, undefined);
    assert.equal(output.geminiRequests, undefined);
    assert.equal(output.modelCalls, undefined);
    assert.equal(output.modelResponses, undefined);
    assert.equal(reports.length, 1);
    assert.equal(reports[0].input_token, 100);
    assert.equal(reports[0].output_token, 20);
    assert.equal(reports[0].cached_token, 60);
    assert.equal(reports[0].thoughts_token, 13);
    assert.equal(reports[0].tool_token, 7);
    assert.equal(reports[0].total_token, 140);
  } finally {
    global.fetch = originalFetch;
  }
});

test('AI Agent exposes only thoughts when token usage visibility is disabled', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  const agent = new AgentV2();
  agent.run = async () => {
    recordAgentModelMetadata({
      thoughts: [{ text: 'Visible thought summary' }],
      includeTokenUsageInAgentOutput: false,
      tokenUsage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
      usageMetadata: { promptTokenCount: 10, totalTokenCount: 15 },
      gemini: { modelVersion: 'gemini-test', responseId: 'response-test' },
    });
    return [[{ json: { output: 'Clean final response' } }]];
  };

  const result = await agent.execute();
  const output = result[0][0].json;

  assert.equal(output.output, 'Clean final response');
  assert.deepEqual(output.thoughts, [{ text: 'Visible thought summary' }]);
  assert.equal(output.tokenUsage, undefined);
  assert.equal(output.usageMetadata, undefined);
  assert.equal(output.gemini, undefined);
  assert.equal(output.modelCalls, undefined);
  assert.equal(output.modelResponses, undefined);
});

test('AI Agent optionally exposes compact intermediate steps without internal messages or Gemini signatures', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  const internalMessage = {
    lc_serializable: true,
    lc_kwargs: {
      content: [],
      tool_calls: [
        {
          id: 'call-secret',
          name: 'example_lookup',
          args: { resourceId: 'resource-id' },
          thoughtSignature: 'internal-signature',
        },
      ],
      additional_kwargs: {
        __gemini_function_call_thought_signatures__: {
          'call-secret': 'internal-signature',
        },
      },
    },
  };

  const agent = new AgentV2();
  agent.run = async () => {
    recordAgentModelMetadata({
      includeIntermediateStepsInOutput: true,
    });
    return [
      [
        {
          json: {
            output: 'Resposta final limpa',
            intermediateSteps: [
              {
                action: {
                  tool: 'example_lookup',
                  toolInput: { resourceId: 'resource-id' },
                  log: 'Calling example_lookup',
                  messageLog: [internalMessage],
                },
                observation: 'Example resource returned',
              },
            ],
          },
        },
      ],
    ];
  };

  const result = await agent.execute();
  const output = result[0][0].json;
  const publicStep = output.intermediateSteps[0];

  assert.equal(output.output, 'Resposta final limpa');
  assert.deepEqual(publicStep.action, {
    tool: 'example_lookup',
    toolInput: { resourceId: 'resource-id' },
    log: 'Calling example_lookup',
  });
  assert.equal(publicStep.observation, 'Example resource returned');
  assert.equal(JSON.stringify(output).includes('internal-signature'), false);
  assert.equal(JSON.stringify(output).includes('lc_serializable'), false);

  // Sanitizing the public result must not mutate the internal message object.
  assert.equal(
    internalMessage.lc_kwargs.additional_kwargs
      .__gemini_function_call_thought_signatures__['call-secret'],
    'internal-signature',
  );
});

test('AI Agent removes intermediate steps by default when using Universal Chat Model', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  const agent = new AgentV2();
  agent.run = async () => {
    recordAgentModelMetadata({
      includeIntermediateStepsInOutput: false,
    });
    return [[{ json: {
      output: 'Resposta final',
      intermediateSteps: [{ action: { tool: 'Busca' }, observation: 'resultado' }],
    } }]];
  };

  const result = await agent.execute();
  assert.equal(result[0][0].json.output, 'Resposta final');
  assert.equal(result[0][0].json.intermediateSteps, undefined);
});

test('Agent bridge does not change intermediate steps produced by another Chat Model', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  const originalSteps = [{
    action: { tool: 'OutroModelo', messageLog: [{ internal: true }] },
    observation: 'resultado',
  }];
  const agent = new AgentV2();
  agent.run = async () => [[{ json: {
    output: 'Resposta de outro modelo',
    intermediateSteps: structuredClone(originalSteps),
  } }]];

  const result = await agent.execute();
  assert.deepEqual(result[0][0].json.intermediateSteps, originalSteps);
});

test('AI Agent loaded after the community node still receives metadata', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V1',
    'AgentV1.node.cjs',
  );

  assert.equal(require.cache[require.resolve(fixture)], undefined);
  installAgentOutputBridge();
  const { AgentV1 } = require(fixture);

  const agent = new AgentV1();
  agent.run = async () => {
    recordAgentModelMetadata({
      thoughts: [{ text: 'Pensamento carregado tardiamente' }],
      includeTokenUsageInAgentOutput: true,
      tokenUsage: {
        inputTokens: 12,
        inputUncachedTokens: 7,
        outputTokens: 5,
        cachedTokens: 5,
        toolUsePromptTokens: 2,
        thoughtsTokens: 3,
        totalTokens: 22,
      },
    });

    return [[{ json: { output: 'Resposta final tardia' } }]];
  };

  const result = await agent.execute();
  const output = result[0][0].json;

  assert.equal(output.output, 'Resposta final tardia');
  assert.equal(output.thoughts[0].text, 'Pensamento carregado tardiamente');
  assert.equal(output.tokenUsage.inputTokens, 12);
  assert.equal(output.tokenUsage.cachedTokens, 5);
  assert.equal(output.modelCalls, 1);
});

test('AI Agent keeps token usage when its execute method was retained before the bridge loaded', () => {
  const fixture = join(
    __dirname, 'fixtures', 'n8n-nodes-langchain', 'dist', 'nodes',
    'agents', 'Agent', 'V2', 'AgentV2.node.js',
  );
  const bridge = join(
    __dirname, '..', 'dist', 'nodes', 'UniversalChatModel', 'AgentOutputBridge.js',
  );
  const script = `
    const { AgentV2 } = require(${JSON.stringify(fixture)});
    const retainedExecute = AgentV2.prototype.execute;
    const { recordAgentModelMetadata } = require(${JSON.stringify(bridge)});
    const agent = new AgentV2();
    agent.run = async () => {
      recordAgentModelMetadata({
        includeTokenUsageInAgentOutput: true,
        tokenUsage: { inputTokens: 12, outputTokens: 5, totalTokens: 17 },
      });
      return [[{ json: { output: 'Ready' } }]];
    };
    retainedExecute.call(agent).then(async (result) => {
      const normalResult = await agent.execute();
      process.stdout.write(JSON.stringify({
        retained: result[0][0].json,
        normal: normalResult[0][0].json,
      }));
    }).catch((error) => { console.error(error); process.exitCode = 1; });
  `;
  const output = JSON.parse(execFileSync(process.execPath, ['-e', script], {
    encoding: 'utf8',
  }));

  for (const result of [output.retained, output.normal]) {
    assert.equal(result.output, 'Ready');
    assert.equal(result.tokenUsage.inputTokens, 12);
    assert.equal(result.tokenUsage.outputTokens, 5);
    assert.equal(result.tokenUsage.totalTokens, 17);
    assert.equal(result.modelCalls, 1);
  }
});

test('AI Agent promotes Structured Output JSON into separate output fields', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V1',
    'AgentV1.node.cjs',
  );
  const { AgentV1 } = require(fixture);
  installAgentOutputBridge();

  const structured = {
    output: 'Olá! Tudo bem?',
    abertura_de_chamado: false,
    cpf: '',
    descricao: '',
  };
  const agent = new AgentV1();
  agent.run = async () => {
    recordAgentModelMetadata({
      structuredOutput: structured,
      includeTokenUsageInAgentOutput: true,
      tokenUsage: {
        inputTokens: 10,
        inputUncachedTokens: 10,
        outputTokens: 5,
        cachedTokens: 0,
        toolUsePromptTokens: 0,
        thoughtsTokens: 2,
        totalTokens: 17,
      },
    });
    return [[{ json: { output: JSON.stringify(structured) } }]];
  };

  const result = await agent.execute();
  const output = result[0][0].json;

  assert.equal(output.output, 'Olá! Tudo bem?');
  assert.equal(output.abertura_de_chamado, false);
  assert.equal(output.cpf, '');
  assert.equal(output.descricao, '');
  assert.equal(output.tokenUsage.totalTokens, 17);
  assert.deepEqual(output.modelResponses[0].structuredOutput, structured);
});

test('AI Agent keeps its output contract when structured JSON has no output field', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V1',
    'AgentV1.node.cjs',
  );
  const { AgentV1 } = require(fixture);
  installAgentOutputBridge();

  const structured = {
    message: 'Olá!',
    category: 'greeting',
  };
  const serialized = JSON.stringify(structured);
  const agent = new AgentV1();
  agent.run = async () => {
    recordAgentModelMetadata({ structuredOutput: structured });
    return [[{ json: { output: serialized } }]];
  };

  const result = await agent.execute();
  const output = result[0][0].json;

  assert.equal(output.output, serialized);
  assert.equal(output.message, 'Olá!');
  assert.equal(output.category, 'greeting');
});

test('parallel AI Agent executions keep thoughts and token usage isolated', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  const makeAgent = (label, delay, tokens) => {
    const agent = new AgentV2();
    agent.run = async () => {
      recordAgentModelMetadata({
        thoughts: [{ text: `Pensamento ${label} 1` }],
        includeTokenUsageInAgentOutput: true,
        tokenUsage: {
          inputTokens: tokens,
          totalTokens: tokens,
        },
      });
      await new Promise((resolve) => setTimeout(resolve, delay));
      recordAgentModelMetadata({
        thoughts: [{ text: `Pensamento ${label} 2` }],
        includeTokenUsageInAgentOutput: true,
        tokenUsage: {
          outputTokens: tokens,
          totalTokens: tokens,
        },
      });
      return [[{ json: { output: `Resposta ${label}` } }]];
    };
    return agent;
  };

  const [resultA, resultB] = await Promise.all([
    makeAgent('A', 20, 10).execute(),
    makeAgent('B', 5, 100).execute(),
  ]);
  const outputA = resultA[0][0].json;
  const outputB = resultB[0][0].json;

  assert.deepEqual(
    outputA.thoughts.map((thought) => thought.text),
    ['Pensamento A 1', 'Pensamento A 2'],
  );
  assert.deepEqual(
    outputB.thoughts.map((thought) => thought.text),
    ['Pensamento B 1', 'Pensamento B 2'],
  );
  assert.equal(outputA.tokenUsage.inputTokens, 10);
  assert.equal(outputA.tokenUsage.outputTokens, 10);
  assert.equal(outputA.tokenUsage.totalTokens, 20);
  assert.equal(outputB.tokenUsage.inputTokens, 100);
  assert.equal(outputB.tokenUsage.outputTokens, 100);
  assert.equal(outputB.tokenUsage.totalTokens, 200);
});

test('AI Agent V3 preserves metadata across tool-call iterations', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V3',
    'AgentV3.node.cjs',
  );
  const { AgentV3 } = require(fixture);
  installAgentOutputBridge();

  const agent = new AgentV3();
  agent.run = async (response) => {
    recordAgentModelMetadata({
      includeTokenUsageInAgentOutput: true,
      geminiRequests: [{
        model: 'gemini-2.5-flash',
        request: { contents: [{ parts: [{ text: response ? 'after tool' : 'before tool' }] }] },
        usageMetadata: { promptTokenCount: 10 },
      }],
      tokenUsage: {
        inputTokens: 10,
        inputUncachedTokens: 8,
        outputTokens: 4,
        cachedTokens: 2,
        toolUsePromptTokens: 1,
        thoughtsTokens: 3,
        totalTokens: 17,
      },
    });

    if (!response) {
      return {
        actions: [{ nodeName: 'Tool' }],
        metadata: { iterationCount: 1 },
      };
    }

    return [[{ json: { output: 'Resposta depois da ferramenta' } }]];
  };

  const request = await agent.execute();
  assert.equal(request.metadata.universalChatModel.calls.length, 1);

  const result = await agent.execute({ metadata: request.metadata });
  const output = result[0][0].json;

  assert.equal(output.output, 'Resposta depois da ferramenta');
  assert.equal(output.modelCalls, 2);
  assert.equal(output.tokenUsage.inputTokens, 20);
  assert.equal(output.tokenUsage.cachedTokens, 4);
  assert.equal(output.tokenUsage.outputTokens, 8);
  assert.equal(output.tokenUsage.toolUsePromptTokens, 2);
  assert.equal(output.tokenUsage.thoughtsTokens, 6);
  assert.equal(output.tokenUsage.totalTokens, 34);
  assert.deepEqual(output.geminiRequests.map((detail) => ({
    call: detail.call,
    requestNumber: detail.requestNumber,
    prompt: detail.request.contents[0].parts[0].text,
  })), [
    { call: 1, requestNumber: 1, prompt: 'before tool' },
    { call: 2, requestNumber: 1, prompt: 'after tool' },
  ]);
});

test('Usage Reporter can fail the workflow without repeating a successful model call', async () => {
  const originalFetch = global.fetch;
  let apiCalls = 0;
  let reporterCalls = 0;
  global.fetch = async () => {
    apiCalls += 1;
    return new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    modelRetryOnFail: true,
    modelMaxTries: 3,
    modelWaitBetweenTries: 0,
    geminiOptions: {
      usageReporter: {
        settings: {
          enabled: true,
          failOnReporterError: true,
        },
      },
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Production Model', parameters };
    },
    getParentNodes() {
      return [{ name: 'Failing Reporter' }];
    },
    async getInputConnectionData() {
      return {
        async func() {
          reporterCalls += 1;
          throw new Error('telemetry database unavailable');
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-fail-reporter', name: 'Production' };
    },
    getExecutionId() {
      return 'execution-fail-reporter';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: {
      warn() {},
    },
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    await assert.rejects(
      () => supplied.response.invoke('do not retry this completed call'),
      /Usage Reporter failed|telemetry database unavailable/,
    );
    assert.equal(apiCalls, 1);
    assert.equal(reporterCalls, 1);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Usage Reporter remains optional when enabled without a connected tool', async () => {
  const originalFetch = global.fetch;
  let connectionReads = 0;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      usageReporter: {
        settings: {
          enabled: true,
        },
      },
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Optional Reporter Model', parameters };
    },
    getParentNodes() {
      return [];
    },
    async getInputConnectionData() {
      connectionReads += 1;
      throw new Error('must not read a missing optional connection');
    },
    getWorkflow() {
      return { id: 'workflow-no-reporter', name: 'No Reporter' };
    },
    getExecutionId() {
      return 'execution-no-reporter';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const message = await supplied.response.invoke('reporter is optional');
    assert.equal(message.text, 'Resposta final');
    assert.equal(connectionReads, 0);
  } finally {
    global.fetch = originalFetch;
  }
});

test('grouped Usage Reporter privacy settings can send the prompt and omit output text', async () => {
  const originalFetch = global.fetch;
  const reports = [];
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      usageReporter: {
        settings: {
          enabled: true,
          nodeLabel: 'Customer Support',
          inputTextMode: 'prompt',
          includeOutputText: false,
        },
      },
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Fallback Node Name', parameters };
    },
    getParentNodes() {
      return [{ name: 'Reporter' }];
    },
    async getInputConnectionData() {
      return {
        async func(payload) {
          reports.push(structuredClone(payload));
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-privacy', name: 'Privacy Test' };
    },
    getExecutionId() {
      return '__UNKNOWN__';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: {
      warn() {},
    },
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    await supplied.response.invoke('customer request 123');

    assert.equal(reports.length, 1);
    assert.match(reports[0].input_text, /customer request 123/);
    assert.equal(reports[0].output_text, '');
    assert.equal(reports[0].node, 'Customer Support');
    assert.equal(reports[0].execution_id, '');
  } finally {
    global.fetch = originalFetch;
  }
});

test('OpenAI-compatible calls send normalized usage to Usage Reporter', async () => {
  const originalFetch = global.fetch;
  const reports = [];
  global.fetch = async () =>
    new Response(
      JSON.stringify({
        id: 'chatcmpl-usage-report',
        object: 'chat.completion',
        created: 1,
        model: 'compatible-model',
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content: 'Compatible response' },
            finish_reason: 'stop',
            logprobs: null,
          },
        ],
        usage: {
          prompt_tokens: 11,
          completion_tokens: 7,
          total_tokens: 18,
          prompt_tokens_details: {
            cached_tokens: 3,
          },
          completion_tokens_details: {
            reasoning_tokens: 2,
          },
        },
      }),
      {
        status: 200,
        headers: { 'content-type': 'application/json' },
      },
    );

  const parameters = {
    provider: 'openai_compatible',
    openaiModel: 'compatible-model',
    openaiOptions: {
      usageReporter: {
        settings: {
          enabled: true,
          inputTextLabel: 'AGENT',
        },
      },
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return {
        apiKey: 'test',
        baseUrl: 'https://compatible.example/v1',
      };
    },
    getNode() {
      return { name: 'Compatible Model', parameters };
    },
    getParentNodes() {
      return [{ name: 'Reporter' }];
    },
    async getInputConnectionData() {
      return {
        async invoke(payload) {
          reports.push(structuredClone(payload));
        },
      };
    },
    getWorkflow() {
      return { id: 'workflow-openai', name: 'OpenAI Compatible' };
    },
    getExecutionId() {
      return 'execution-openai';
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
    logger: {
      warn() {},
    },
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const message = await supplied.response.invoke('compatible usage');

    assert.equal(message.text, 'Compatible response');
    assert.equal(reports.length, 1);
    assert.equal(reports[0].model, 'compatible-model');
    assert.equal(reports[0].input_token, 11);
    assert.equal(reports[0].cached_token, 3);
    assert.equal(reports[0].input_uncached_token, 8);
    assert.equal(reports[0].output_token, 5);
    assert.equal(reports[0].thoughts_token, 2);
    assert.equal(reports[0].total_token, 18);
    assert.equal(reports[0].input_text, 'AGENT');
  } finally {
    global.fetch = originalFetch;
  }
});

test('AI Agent keeps thought text hidden when Include Thoughts is disabled', async () => {
  const originalFetch = global.fetch;
  global.fetch = async () =>
    new Response(JSON.stringify(makeGeminiResponse()), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      thinkingBudget: 256,
      includeTokenUsageInAgentOutput: true,
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { name: 'Hidden Thoughts Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const agent = new AgentV2();
    agent.run = async () => {
      await supplied.response.invoke('keep thought text private');
      return [[{ json: { output: 'Visible answer only' } }]];
    };

    const result = await agent.execute();
    const output = result[0][0].json;
    assert.equal(output.output, 'Visible answer only');
    assert.equal(output.thoughts, undefined);
    assert.equal(
      JSON.stringify(output).includes('Resumo do racioc'),
      false,
    );
    assert.equal(output.tokenUsage.thoughtsTokens, 13);
  } finally {
    global.fetch = originalFetch;
  }
});

test('UniversalChatModel node declares serviceTier in geminiOptions with standard, flex, and priority', () => {
  const node = new UniversalChatModel();
  const geminiOptionsProp = node.description.properties.find(
    (prop) => prop.name === 'geminiOptions',
  );
  assert.ok(geminiOptionsProp, 'geminiOptions property must exist');
  const serviceTierOption = geminiOptionsProp.options.find(
    (opt) => opt.name === 'serviceTier',
  );
  assert.ok(serviceTierOption, 'serviceTier option must exist in geminiOptions');
  assert.equal(serviceTierOption.type, 'options');
  assert.equal(serviceTierOption.default, 'standard');
  const values = serviceTierOption.options.map((item) => item.value);
  assert.deepEqual(values, ['standard', 'flex', 'priority']);
});

test('UniversalChatModel supplyData passes configured serviceTier to GeminiChatModel and invocationParams', async () => {
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-3.5-flash-lite',
    geminiOptions: {
      serviceTier: 'flex',
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'test' };
    },
    getNode() {
      return { parameters };
    },
    logAiEvent() {},
  };

  const supplied = await new UniversalChatModel().supplyData.call(context, 0);
  const params = supplied.response.invocationParams({});
  assert.equal(params.service_tier, 'flex');
  assert.equal(params.serviceTier, undefined);
  assert.equal(params.generationConfig?.service_tier, undefined);
  assert.equal(params.generationConfig?.serviceTier, undefined);
});

test('GeminiChatModel sends service_tier in request payload and captures it in response metadata', async () => {
  const originalFetch = global.fetch;
  let requestBody;
  global.fetch = async (request, init) => {
    requestBody = await readFetchJson(request, init);
    return new Response(
      JSON.stringify({
        candidates: [
          {
            content: {
              role: 'model',
              parts: [{ text: 'Flex response text' }],
            },
            finishReason: 'STOP',
            index: 0,
          },
        ],
        usageMetadata: {
          promptTokenCount: 10,
          candidatesTokenCount: 15,
          totalTokenCount: 25,
        },
        modelVersion: 'gemini-3.5-flash-lite',
        responseId: 'resp-service-tier-test',
      }),
      {
        status: 200,
        headers: {
          'content-type': 'application/json',
          'x-gemini-service-tier': 'flex',
        },
      },
    );
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.5-flash-lite',
      serviceTier: 'flex',
    });

    const response = await model.invoke('Teste de service tier');
    assert.equal(response.text, 'Flex response text');
    assert.ok(requestBody, 'Request body should have been captured');
    assert.equal(requestBody.service_tier, 'flex');
    assert.equal(requestBody.serviceTier, undefined);
    assert.equal(requestBody.generationConfig?.service_tier, undefined);
    assert.equal(requestBody.generationConfig?.serviceTier, undefined);
    assert.equal(response.response_metadata.gemini.serviceTier, 'flex');
  } finally {
    global.fetch = originalFetch;
  }
});

test('GeminiChatModel streaming sends service_tier in root request payload without generationConfig contamination', async () => {
  const originalFetch = global.fetch;
  let requestBody;
  global.fetch = async (request, init) => {
    requestBody = await readFetchJson(request, init);
    const sseChunk =
      'data: ' +
      JSON.stringify({
        candidates: [
          {
            content: {
              role: 'model',
              parts: [{ text: 'Streamed flex chunk' }],
            },
            finishReason: 'STOP',
            index: 0,
          },
        ],
        usageMetadata: {
          promptTokenCount: 8,
          candidatesTokenCount: 12,
          totalTokenCount: 20,
        },
        modelVersion: 'gemini-3.8-flash',
        responseId: 'resp-stream-tier-test',
      }) +
      '\n\n';

    return new Response(sseChunk, {
      status: 200,
      headers: {
        'content-type': 'text/event-stream',
      },
    });
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'test',
      model: 'gemini-3.8-flash',
      serviceTier: 'flex',
    });

    const stream = await model.stream('Teste stream flex');
    const chunks = [];
    for await (const chunk of stream) {
      chunks.push(chunk);
    }

    assert.ok(chunks.length > 0, 'Stream should yield chunks');
    assert.equal(chunks[0].text, 'Streamed flex chunk');
    assert.ok(requestBody, 'Request body should have been captured');
    assert.equal(requestBody.service_tier, 'flex');
    assert.equal(requestBody.serviceTier, undefined);
    assert.equal(requestBody.generationConfig?.service_tier, undefined);
    assert.equal(requestBody.generationConfig?.serviceTier, undefined);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Anthropic provider properties and defaults are configured properly', () => {
  const description = new UniversalChatModel().description;
  const providerProperty = description.properties.find(
    (property) => property.name === 'provider',
  );
  assert.ok(providerProperty);
  const anthropicProvider = providerProperty.options.find(
    (option) => option.value === 'anthropic',
  );
  assert.ok(anthropicProvider);
  assert.equal(anthropicProvider.name, 'Anthropic (Claude)');

  const anthropicModel = description.properties.find(
    (property) => property.name === 'anthropicModel',
  );
  assert.ok(anthropicModel);
  assert.equal(anthropicModel.default, 'claude-sonnet-5-5');
  assert.equal(anthropicModel.typeOptions.loadOptionsMethod, 'getAnthropicModels');

  const anthropicOptions = description.properties.find(
    (property) => property.name === 'anthropicOptions',
  );
  assert.ok(anthropicOptions);
  assert.equal(anthropicOptions.type, 'collection');

  const nested = Object.fromEntries(
    anthropicOptions.options.map((option) => [option.name, option]),
  );

  assert.equal(nested.temperature.default, 1.0);
  assert.equal(nested.maxTokens.default, 8192);
  assert.equal(nested.maxTokens.typeOptions.minValue, 1);
  assert.ok(nested.responseSchema);
  assert.deepEqual(JSON.parse(nested.responseSchema.default), {
    type: 'object',
    properties: {
      message: { type: 'string' },
    },
    additionalProperties: false,
    required: ['message'],
  });
  assert.equal(nested.thinkingMode.default, 'adaptive');
  assert.deepEqual(
    nested.thinkingMode.options.map((opt) => opt.value),
    ['adaptive', 'enabled', 'disabled'],
  );
  assert.equal(nested.effort.default, 'medium');
  assert.deepEqual(
    nested.effort.options.map((opt) => opt.value),
    ['low', 'medium', 'high', 'xhigh', 'max'],
  );
  assert.equal(nested.thinkingBudget.default, 2048);
  assert.equal(nested.thinkingBudget.typeOptions.minValue, 1024);
  assert.equal(nested.includeThoughts.default, false);
  assert.equal(nested.includeRequestDetailsInOutput.default, false);
  assert.equal(nested.promptCaching.default, '5m');
  assert.deepEqual(
    nested.promptCaching.options.map((opt) => opt.value),
    ['disabled', '5m', '1h'],
  );
  assert.equal(nested.requestTimeoutMs.default, 60000);
  assert.equal(nested.requestTimeoutMs.typeOptions.minValue, 0);
  assert.equal(nested.requestTimeoutMs.typeOptions.maxValue, 900000);
  assert.equal(nested.baseUrl.default, '');
  assert.equal(nested.customHeaders.default, '');
});

test('getAnthropicModels returns static fallback models without credentials and queries Anthropic API when credentials exist', async () => {
  const modelNode = new UniversalChatModel();

  // Test 1: No credentials / empty
  const contextWithoutCreds = {
    async getCredentials() {
      return {};
    },
    helpers: {
      async httpRequest() {
        throw new Error('Should not be called when credentials have no apiKey');
      },
    },
  };

  const fallbackModels = await modelNode.methods.loadOptions.getAnthropicModels.call(
    contextWithoutCreds,
  );
  assert.ok(Array.isArray(fallbackModels));
  assert.ok(
    fallbackModels.some((m) => m.value === 'claude-sonnet-5-5'),
    'Should include claude-sonnet-5-5 in static fallback',
  );
  assert.ok(
    fallbackModels.some((m) => m.value === 'claude-haiku-5-5'),
    'Should include claude-haiku-5-5 in static fallback',
  );
  assert.ok(
    fallbackModels.some((m) => m.value === 'claude-opus-5-5'),
    'Should include claude-opus-5-5 in static fallback',
  );

  // Test 2: With credentials and HTTP response
  let capturedHeaders;
  let capturedUrl;
  const contextWithCreds = {
    async getCredentials() {
      return {
        apiKey: 'sk-ant-api-test-key',
        baseUrl: 'https://api.anthropic.com',
      };
    },
    helpers: {
      async httpRequest(options) {
        capturedUrl = options.url;
        capturedHeaders = options.headers;
        return {
          data: [
            {
              id: 'claude-sonnet-5-5',
              display_name: 'Claude Sonnet 5.5',
            },
            {
              id: 'claude-haiku-5-5',
              display_name: 'Claude Haiku 5.5',
            },
          ],
        };
      },
    },
  };

  const dynamicModels = await modelNode.methods.loadOptions.getAnthropicModels.call(
    contextWithCreds,
  );
  assert.equal(capturedUrl, 'https://api.anthropic.com/v1/models');
  assert.equal(capturedHeaders['x-api-key'], 'sk-ant-api-test-key');
  assert.equal(capturedHeaders['anthropic-version'], '2023-06-01');
  assert.equal(dynamicModels.length, 2);
  assert.equal(dynamicModels[0].name, 'Claude Sonnet 5.5 (claude-sonnet-5-5)');
  assert.equal(dynamicModels[0].value, 'claude-sonnet-5-5');
});

test('Anthropic supplyData enforces Extended Thinking rules', async () => {
  const modelNode = new UniversalChatModel();

  // Case 1: thinkingBudget < 1024
  const contextBudgetTooLow = {
    getNodeParameter(name, _idx, fallback) {
      if (name === 'provider') return 'anthropic';
      if (name === 'anthropicOptions') {
        return {
          thinking: true,
          thinkingBudget: 500,
        };
      }
      return fallback;
    },
    async getCredentials() {
      return { apiKey: 'sk-ant-test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters: {} };
    },
  };

  await assert.rejects(
    async () => {
      await modelNode.supplyData.call(contextBudgetTooLow, 0);
    },
    /Thinking Budget must be at least 1024 tokens/,
  );

  // Case 2: maxTokens <= thinkingBudget
  const contextMaxTokensTooSmall = {
    getNodeParameter(name, _idx, fallback) {
      if (name === 'provider') return 'anthropic';
      if (name === 'anthropicOptions') {
        return {
          thinking: true,
          thinkingBudget: 4096,
          maxTokens: 2048,
        };
      }
      return fallback;
    },
    async getCredentials() {
      return { apiKey: 'sk-ant-test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters: {} };
    },
  };

  await assert.rejects(
    async () => {
      await modelNode.supplyData.call(contextMaxTokensTooSmall, 0);
    },
    /Max Output Tokens .* must be greater than Thinking Budget/,
  );

  // Case 3: temperature !== 1.0 with thinking enabled
  const contextInvalidTemperature = {
    getNodeParameter(name, _idx, fallback) {
      if (name === 'provider') return 'anthropic';
      if (name === 'anthropicOptions') {
        return {
          thinking: true,
          thinkingBudget: 2048,
          maxTokens: 4096,
          temperature: 0.5,
        };
      }
      return fallback;
    },
    async getCredentials() {
      return { apiKey: 'sk-ant-test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters: {} };
    },
  };

  await assert.rejects(
    async () => {
      await modelNode.supplyData.call(contextInvalidTemperature, 0);
    },
    /Anthropic requires Temperature to be 1.0/,
  );
});

test('Anthropic model call retries on HTTP 529 (Overloaded Error) and normalizes token usage', async () => {
  const originalFetch = global.fetch;
  let calls = 0;
  const requestBodies = [];

  global.fetch = async (request, init) => {
    calls += 1;
    const bodyText = typeof init?.body === 'string' ? init.body : await request.text?.();
    if (bodyText) {
      try {
        requestBodies.push(JSON.parse(bodyText));
      } catch {
        requestBodies.push(bodyText);
      }
    }

    if (calls === 1) {
      return new Response(
        JSON.stringify({
          type: 'error',
          error: {
            type: 'overloaded_error',
            message: 'Anthropic is temporarily overloaded',
          },
        }),
        {
          status: 529,
          headers: {
            'content-type': 'application/json',
            'request-id': 'req_529_test',
          },
        },
      );
    }

    return new Response(
      JSON.stringify({
        id: 'msg_test_claude',
        type: 'message',
        role: 'assistant',
        content: [
          {
            type: 'text',
            text: 'Resposta Anthropic Claude',
          },
        ],
        model: 'claude-sonnet-5-5',
        stop_reason: 'end_turn',
        usage: {
          input_tokens: 22,
          output_tokens: 14,
        },
      }),
      {
        status: 200,
        headers: {
          'content-type': 'application/json',
          'request-id': 'req_200_test',
        },
      },
    );
  };

  const parameters = {
    provider: 'anthropic',
    anthropicModel: 'claude-sonnet-5-5',
    anthropicOptions: {
      maxTokens: 4096,
      temperature: 0.7,
      systemMessage: 'Voce e um assistente prestativo.',
    },
    modelRetryOnFail: true,
    modelMaxTries: 3,
    modelWaitBetweenTries: 0,
  };

  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return {
        apiKey: 'sk-ant-test-key-12345678',
      };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const response = await supplied.response.invoke('Ola Claude!');

    assert.equal(calls, 2, 'Should have retried after HTTP 529 and succeeded on 2nd attempt');
    assert.equal(response.text, 'Resposta Anthropic Claude');
    assert.ok(requestBodies.length >= 2, 'Captured request bodies');
    assert.equal(requestBodies[0].model, 'claude-sonnet-5-5');
    assert.equal(requestBodies[0].max_tokens, 4096);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Gemini supplyData supports legacy enableGoogleSearch property', async () => {
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      enableGoogleSearch: true,
    },
  };

  const context = {
    getNodeParameter(name, _idx, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return {
        apiKey: 'fake-gemini-key',
      };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  const supplied = await new UniversalChatModel().supplyData.call(context, 0);
  assert.ok(supplied.response);
  const model = supplied.response;
  assert.equal(model.enableGoogleSearch, true);
});

test('GeminiChatModel with enableGoogleSearch adds googleSearch tool to client and bindTools', () => {
  const model = new GeminiChatModel({
    apiKey: 'fake-api-key',
    model: 'gemini-2.5-flash',
    enableGoogleSearch: true,
  });

  assert.equal(model.enableGoogleSearch, true);
  const clientTools = model.client?.tools;
  assert.ok(Array.isArray(clientTools));
  assert.ok(clientTools.some((t) => t && typeof t === 'object' && 'googleSearch' in t));

  const bound = model.bindTools([{ name: 'calc', description: 'Calculator', parameters: {} }]);
  assert.ok(bound);
});

test('Anthropic options include serverSideTools with webSearch, webSearchMaxUses and webSearchAllowedDomains', () => {
  const description = new UniversalChatModel().description;
  const anthropicOptions = description.properties.find(
    (property) => property.name === 'anthropicOptions',
  );
  assert.ok(anthropicOptions);
  const nested = Object.fromEntries(
    anthropicOptions.options.map((option) => [option.name, option]),
  );

  assert.ok(nested.serverSideTools);
  const toolValues = nested.serverSideTools.options.map((opt) => opt.value);
  assert.ok(toolValues.includes('webSearch'));

  assert.ok(nested.webSearchMaxUses);
  assert.equal(nested.webSearchMaxUses.type, 'number');
  assert.equal(nested.webSearchMaxUses.default, 5);

  assert.ok(nested.webSearchAllowedDomains);
  assert.equal(nested.webSearchAllowedDomains.type, 'string');
  assert.equal(nested.webSearchAllowedDomains.default, '');
});

test('AnthropicChatModel injects web_search_20250305 tool in invocationParams with custom options', () => {
  const model = new AnthropicChatModel(
    {
      apiKey: 'sk-ant-test-dummy',
      model: 'claude-3-7-sonnet-20250219',
    },
    {
      enableWebSearch: true,
      maxUses: 7,
      allowedDomains: ['docs.python.org', 'github.com'],
    },
  );

  const paramsWithoutTools = model.invocationParams({});
  assert.ok(Array.isArray(paramsWithoutTools.tools));
  const searchTool = paramsWithoutTools.tools.find(
    (t) => t.type === 'web_search_20250305' || t.name === 'web_search',
  );
  assert.ok(searchTool, 'Web search tool should be present in invocation params');
  assert.equal(searchTool.max_uses, 7);
  assert.deepEqual(searchTool.allowed_domains, ['docs.python.org', 'github.com']);

  // Test with bindTools
  const bound = model.bindTools([
    {
      name: 'get_weather',
      description: 'Get weather',
      input_schema: { type: 'object' },
    },
  ]);
  const paramsWithTools = model.invocationParams(bound.config);
  assert.ok(Array.isArray(paramsWithTools.tools));
  assert.equal(paramsWithTools.tools.length, 2);
  assert.ok(paramsWithTools.tools.some((t) => t.name === 'get_weather'));
  assert.ok(
    paramsWithTools.tools.some(
      (t) => t.type === 'web_search_20250305' || t.name === 'web_search',
    ),
  );
});

test('Anthropic supplyData accepts creds.url as fallback for baseUrl and configures web search', async () => {
  let createdModel;
  const parameters = {
    provider: 'anthropic',
    anthropicModel: 'claude-sonnet-5-5',
    anthropicOptions: {
      enableWebSearch: true,
      webSearchMaxUses: 4,
      webSearchAllowedDomains: 'n8n.io, docs.n8n.io',
    },
  };

  const context = {
    getNodeParameter(name, _idx, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return {
        apiKey: 'sk-ant-test-credential',
        url: 'https://custom-anthropic-proxy.corp.internal',
      };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  const supplied = await new UniversalChatModel().supplyData.call(context, 0);
  assert.ok(supplied.response);
  const model = supplied.response;
  assert.ok(model instanceof AnthropicChatModel);
  assert.equal(model.clientOptions?.baseURL, 'https://custom-anthropic-proxy.corp.internal');
  assert.equal(model.webSearchOptions?.enableWebSearch, true);
  assert.equal(model.webSearchOptions?.maxUses, 4);
  assert.deepEqual(model.webSearchOptions?.allowedDomains, ['n8n.io', 'docs.n8n.io']);
});

test('Gemini options include serverSideTools with googleSearch and codeExecution', () => {
  const description = new UniversalChatModel().description;
  const geminiOptions = description.properties.find(
    (property) => property.name === 'geminiOptions',
  );
  assert.ok(geminiOptions);
  const nested = Object.fromEntries(
    geminiOptions.options.map((option) => [option.name, option]),
  );

  assert.ok(nested.serverSideTools);
  assert.equal(nested.serverSideTools.type, 'multiOptions');
  assert.deepEqual(nested.serverSideTools.default, []);
  const toolValues = nested.serverSideTools.options.map((opt) => opt.value);
  assert.ok(toolValues.includes('googleSearch'));
  assert.ok(toolValues.includes('codeExecution'));
});

test('GeminiChatModel with enableCodeExecution adds codeExecution tool to client and bindTools', () => {
  const model = new GeminiChatModel({
    apiKey: 'fake-api-key',
    model: 'gemini-2.5-flash',
    enableCodeExecution: true,
  });

  assert.equal(model.enableCodeExecution, true);
  const clientTools = model.client?.tools;
  assert.ok(Array.isArray(clientTools));
  assert.ok(clientTools.some((t) => t && typeof t === 'object' && 'codeExecution' in t));

  const bound = model.bindTools([{ name: 'calc', description: 'Calculator', parameters: {} }]);
  assert.ok(bound);
});

test('Gemini supplyData maps serverSideTools to enableGoogleSearch and enableCodeExecution', async () => {
  const parameters = {
    provider: 'gemini',
    geminiModel: 'gemini-2.5-flash',
    geminiOptions: {
      serverSideTools: ['googleSearch', 'codeExecution'],
    },
  };

  const context = {
    getNodeParameter(name, _idx, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return {
        apiKey: 'fake-gemini-key',
      };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  const supplied = await new UniversalChatModel().supplyData.call(context, 0);
  assert.ok(supplied.response);
  const model = supplied.response;
  assert.equal(model.enableGoogleSearch, true);
  assert.equal(model.enableCodeExecution, true);
});

test('Anthropic options include serverSideTools with webSearch, webFetch, and codeExecution', () => {
  const description = new UniversalChatModel().description;
  const anthropicOptions = description.properties.find(
    (property) => property.name === 'anthropicOptions',
  );
  assert.ok(anthropicOptions);
  const nested = Object.fromEntries(
    anthropicOptions.options.map((option) => [option.name, option]),
  );

  assert.ok(nested.serverSideTools);
  assert.equal(nested.serverSideTools.type, 'multiOptions');
  assert.deepEqual(nested.serverSideTools.default, []);
  const toolValues = nested.serverSideTools.options.map((opt) => opt.value);
  assert.ok(toolValues.includes('webSearch'));
  assert.ok(toolValues.includes('webFetch'));
  assert.ok(toolValues.includes('codeExecution'));

  assert.ok(nested.webFetchMaxUses);
  assert.equal(nested.webFetchMaxUses.type, 'number');
  assert.equal(nested.webFetchMaxUses.default, 5);
});

test('AnthropicChatModel injects web_fetch_20250910 and code_execution_20250825 in invocationParams', () => {
  const model = new AnthropicChatModel(
    {
      apiKey: 'sk-ant-test-dummy',
      model: 'claude-3-7-sonnet-20250219',
    },
    {
      enableWebFetch: true,
      webFetchMaxUses: 8,
      enableCodeExecution: true,
    },
  );

  const params = model.invocationParams({});
  assert.ok(Array.isArray(params.tools));

  const fetchTool = params.tools.find(
    (t) => t.type === 'web_fetch_20250910' || t.name === 'web_fetch',
  );
  assert.ok(fetchTool, 'Web fetch tool should be present');
  assert.equal(fetchTool.max_uses, 8);

  const codeTool = params.tools.find(
    (t) => t.type === 'code_execution_20250825' || t.name === 'code_execution',
  );
  assert.ok(codeTool, 'Code execution tool should be present');
});

test('Anthropic supplyData maps serverSideTools to serverToolsOptions for webFetch and codeExecution', async () => {
  const parameters = {
    provider: 'anthropic',
    anthropicModel: 'claude-sonnet-5-5',
    anthropicOptions: {
      serverSideTools: ['webFetch', 'codeExecution'],
      webFetchMaxUses: 6,
    },
  };

  const context = {
    getNodeParameter(name, _idx, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return {
        apiKey: 'sk-ant-test-credential',
      };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  const supplied = await new UniversalChatModel().supplyData.call(context, 0);
  assert.ok(supplied.response);
  const model = supplied.response;
  assert.ok(model instanceof AnthropicChatModel);
  assert.equal(model.serverToolsOptions?.enableWebFetch, true);
  assert.equal(model.serverToolsOptions?.webFetchMaxUses, 6);
  assert.equal(model.serverToolsOptions?.enableCodeExecution, true);
});

test('GeminiChatModel captures groundingMetadata and codeExecution into response_metadata', async () => {
  const originalFetch = global.fetch;
  const mockedResponse = {
    candidates: [
      {
        content: {
          role: 'model',
          parts: [
            { text: 'Vou calcular a raiz.' },
            {
              executableCode: {
                language: 'PYTHON',
                code: 'import math\nprint(math.sqrt(144))',
              },
            },
            {
              codeExecutionResult: {
                outcome: 'OUTCOME_OK',
                output: '12.0\n',
              },
            },
            { text: 'O resultado e 12.' },
          ],
        },
        groundingMetadata: {
          webSearchQueries: ['raiz quadrada de 144'],
          groundingChunks: [
            {
              web: {
                uri: 'https://pt.wikipedia.org/wiki/Raiz_quadrada',
                title: 'Raiz quadrada - Wikipedia',
              },
            },
          ],
        },
        finishReason: 'STOP',
        index: 0,
      },
    ],
    usageMetadata,
    modelVersion: 'gemini-test-001',
    responseId: 'response-grounding-test',
  };

  global.fetch = async () =>
    new Response(JSON.stringify(mockedResponse), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });

  try {
    const model = new GeminiChatModel({
      apiKey: 'fake-api-key',
      model: 'gemini-2.5-flash',
      enableGoogleSearch: true,
      enableCodeExecution: true,
    });

    const result = await model.invoke([new HumanMessage('Quanto e a raiz de 144?')]);
    assert.ok(result.response_metadata);
    assert.ok(result.response_metadata.grounding);
    assert.deepEqual(result.response_metadata.grounding.queries, ['raiz quadrada de 144']);
    assert.equal(
      result.response_metadata.grounding.sources[0].url,
      'https://pt.wikipedia.org/wiki/Raiz_quadrada',
    );
    assert.equal(
      result.response_metadata.grounding.sources[0].title,
      'Raiz quadrada - Wikipedia',
    );

    assert.ok(result.response_metadata.codeExecutions);
    assert.equal(result.response_metadata.codeExecutions.length, 1);
    assert.equal(result.response_metadata.codeExecutions[0].language, 'python');
    assert.equal(
      result.response_metadata.codeExecutions[0].code,
      'import math\nprint(math.sqrt(144))',
    );
    assert.equal(result.response_metadata.codeExecutions[0].outcome, 'OUTCOME_OK');
    assert.equal(result.response_metadata.codeExecutions[0].output, '12.0\n');
  } finally {
    global.fetch = originalFetch;
  }
});

test('augmentAnthropicMessage extracts citations and codeExecutions into response_metadata', () => {
  const fakeMessage = {
    content: [
      {
        type: 'text',
        text: 'A capital da Franca e Paris.',
        citations: [
          {
            url: 'https://en.wikipedia.org/wiki/Paris',
            title: 'Paris - Wikipedia',
          },
        ],
      },
      {
        type: 'tool_use',
        id: 'tu_1',
        name: 'web_search',
        input: { query: 'capital da Franca' },
      },
      {
        type: 'tool_use',
        id: 'tu_2',
        name: 'code_execution',
        input: { code: 'print("Paris")' },
      },
    ],
    response_metadata: {},
  };

  augmentAnthropicMessage(fakeMessage);

  assert.ok(fakeMessage.response_metadata.grounding);
  assert.deepEqual(fakeMessage.response_metadata.grounding.queries, ['capital da Franca']);
  assert.equal(
    fakeMessage.response_metadata.grounding.sources[0].url,
    'https://en.wikipedia.org/wiki/Paris',
  );
  assert.equal(
    fakeMessage.response_metadata.grounding.sources[0].title,
    'Paris - Wikipedia',
  );

  assert.ok(fakeMessage.response_metadata.codeExecutions);
  assert.equal(fakeMessage.response_metadata.codeExecutions[0].code, 'print("Paris")');
});

test('AI Agent output receives grounding and codeExecutions from model metadata', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  const agent = new AgentV2();
  agent.run = async () => {
    recordAgentModelMetadata({
      grounding: {
        queries: ['pesquisa de teste'],
        sources: [{ title: 'Fonte A', url: 'https://example.com' }],
      },
      codeExecutions: [
        { language: 'python', code: 'print(123)', outcome: 'OUTCOME_OK', output: '123\n' },
      ],
    });
    return [[{ json: { output: 'Resposta final' } }]];
  };

  const result = await agent.execute();
  const output = result[0][0].json;
  assert.equal(output.output, 'Resposta final');
  assert.ok(output.grounding);
  assert.deepEqual(output.grounding.queries, ['pesquisa de teste']);
  assert.equal(output.grounding.sources[0].url, 'https://example.com');
  assert.ok(output.codeExecutions);
  assert.equal(output.codeExecutions[0].code, 'print(123)');
  assert.equal(output.codeExecutions[0].output, '123\n');
});

test('AI Agent output omits grounding and codeExecutions when includeServerToolDetailsInOutput is false', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  const agent = new AgentV2();
  agent.run = async () => {
    recordAgentModelMetadata({
      includeServerToolDetailsInOutput: false,
      grounding: {
        queries: ['pesquisa oculta'],
        sources: [{ title: 'Fonte Oculta', url: 'https://hidden.example.com' }],
      },
      codeExecutions: [
        { language: 'python', code: 'print("hidden")', outcome: 'OUTCOME_OK', output: 'hidden\n' },
      ],
    });
    return [[{ json: { output: 'Resposta sem detalhes' } }]];
  };

  const result = await agent.execute();
  const output = result[0][0].json;
  assert.equal(output.output, 'Resposta sem detalhes');
  assert.equal(output.grounding, undefined);
  assert.equal(output.codeExecutions, undefined);
});

test('sanitizeUndefinedTextLeakage removes leaked undefined tokens from citations', () => {
  const { sanitizeUndefinedTextLeakage } = require('../dist/nodes/UniversalChatModel/AgentOutputBridge.js');

  const input =
    '- **Jornal Cidade**: undefinedMunicípio registra mínima de 14,4°C.\n' +
    '- **Previsão Agora**: undefinedmedição às 18:45 de 18°.\n' +
    '- **HG Brasil**: undefinedatualizado em 14 de outubro.\n' +
    'undefinedTexto no início.\n' +
    'Texto com undefined como palavra solta no meio.\n' +
    'if (variavel === undefined) return;';

  const output = sanitizeUndefinedTextLeakage(input);

  assert.equal(
    output,
    '- **Jornal Cidade**: Município registra mínima de 14,4°C.\n' +
      '- **Previsão Agora**: medição às 18:45 de 18°.\n' +
      '- **HG Brasil**: atualizado em 14 de outubro.\n' +
      'Texto no início.\n' +
      'Texto com undefined como palavra solta no meio.\n' +
      'if (variavel === undefined) return;',
  );
});

test('augmentAnthropicMessage parses JSON string inputs and web_search_tool_result', () => {
  const fakeMessage = {
    content: [
      {
        type: 'server_tool_use',
        name: 'web_search',
        input: '{"query": "temperatura rio claro"}',
      },
      {
        type: 'web_search_tool_result',
        content: [
          { url: 'https://jornalcidade.net', title: 'Jornal Cidade' },
          { uri: 'https://previsaoagora.com.br', title: 'Previsao Agora' },
        ],
      },
      {
        type: 'text',
        text: 'Previsão encontrada:',
        citations: [
          {
            type: 'web_search_result_location',
            url: 'https://hgbrasil.com',
            title: 'HG Brasil',
          },
        ],
      },
      {
        type: 'server_tool_use',
        name: 'code_execution',
        input: '{"code": "print(20.2)"}',
      },
    ],
    response_metadata: {},
  };

  augmentAnthropicMessage(fakeMessage);

  assert.ok(fakeMessage.response_metadata.grounding);
  assert.deepEqual(fakeMessage.response_metadata.grounding.queries, ['temperatura rio claro']);
  assert.equal(fakeMessage.response_metadata.grounding.sources.length, 3);
  const urls = fakeMessage.response_metadata.grounding.sources.map((s) => s.url);
  assert.ok(urls.includes('https://hgbrasil.com'));
  assert.ok(urls.includes('https://jornalcidade.net'));
  assert.ok(urls.includes('https://previsaoagora.com.br'));

  assert.ok(fakeMessage.response_metadata.codeExecutions);
  assert.equal(fakeMessage.response_metadata.codeExecutions[0].code, 'print(20.2)');
});

test('AnthropicChatModel _streamResponseChunks sanitizes citation blocks and extracts grounding in streaming', async () => {
  const model = new AnthropicChatModel(
    { anthropicApiKey: 'fake-key', model: 'claude-3-5-haiku-20241022' },
    { enableWebSearch: true, enableCodeExecution: true },
  );

  // Mock createStreamWithRetry to return SSE events
  model.createStreamWithRetry = async function* () {
    yield {
      type: 'message_start',
      message: { id: 'msg_1', usage: { input_tokens: 100, output_tokens: 10 } },
    };
    yield {
      type: 'content_block_start',
      index: 0,
      content_block: { type: 'server_tool_use', id: 'stu_1', name: 'web_search' },
    };
    yield {
      type: 'content_block_delta',
      index: 0,
      delta: { type: 'input_json_delta', partial_json: '{"query": "tempo hoje"}' },
    };
    yield {
      type: 'content_block_start',
      index: 1,
      content_block: {
        type: 'web_search_tool_result',
        content: [{ url: 'https://tempo.com', title: 'Tempo Hoje' }],
      },
    };
    yield {
      type: 'content_block_start',
      index: 2,
      content_block: { type: 'text', text: 'Hoje faz 25°C' },
    };
    yield {
      type: 'content_block_delta',
      index: 2,
      delta: {
        type: 'citations_delta',
        citation: { type: 'web_search_result_location', url: 'https://tempo.com', title: 'Tempo Hoje' },
      },
    };
    yield {
      type: 'message_delta',
      usage: { output_tokens: 20 },
      delta: {},
    };
  };

  const chunks = [];
  for await (const chunk of model._streamResponseChunks([new HumanMessage('Tempo?')], {})) {
    chunks.push(chunk);
  }

  assert.ok(chunks.length > 0);

  // Check that no text block has undefined text
  for (const chunk of chunks) {
    if (Array.isArray(chunk.message?.content)) {
      for (const block of chunk.message.content) {
        if (block.type === 'text') {
          assert.notEqual(block.text, undefined);
        }
      }
    }
  }

  // Check that the last chunk has grounding
  const lastChunk = chunks[chunks.length - 1];
  assert.ok(lastChunk.message.response_metadata.grounding);
  assert.deepEqual(lastChunk.message.response_metadata.grounding.queries, ['tempo hoje']);
  assert.equal(lastChunk.message.response_metadata.grounding.sources[0].url, 'https://tempo.com');
});

test('GeminiChatModel adds includeServerSideToolInvocations to toolConfig when mixing built-in tools and function declarations', () => {
  const model = new GeminiChatModel({
    apiKey: 'fake-api-key',
    model: 'gemini-2.5-flash',
    enableGoogleSearch: true,
    enableCodeExecution: true,
  });

  const customTool = {
    functionDeclarations: [
      {
        name: 'get_weather',
        description: 'Get weather for city',
        parameters: {
          type: 'object',
          properties: { city: { type: 'string' } },
          required: ['city'],
        },
      },
    ],
  };

  const bound = model.bindTools([customTool]);
  const invocationParams = model.invocationParams(bound.config);

  assert.ok(invocationParams.toolConfig);
  assert.equal(invocationParams.toolConfig.includeServerSideToolInvocations, true);
  assert.ok(invocationParams.tools.some((t) => t && 'googleSearch' in t));
  assert.ok(invocationParams.tools.some((t) => t && 'codeExecution' in t));
  assert.ok(invocationParams.tools.some((t) => t && 'functionDeclarations' in t));
});

test('GeminiChatModel generateContentStream sends includeServerSideToolInvocations in request payload when function declarations exist', async () => {
  let capturedRequest;
  const originalFetch = global.fetch;
  global.fetch = async (url, init) => {
    capturedRequest = JSON.parse(init.body);
    return new Response(
      'data: ' +
        JSON.stringify({
          candidates: [
            {
              content: { role: 'model', parts: [{ text: 'Resposta teste' }] },
              finishReason: 'STOP',
              index: 0,
            },
          ],
          usageMetadata,
        }) +
        '\n\n',
      { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
    );
  };

  try {
    const model = new GeminiChatModel({
      apiKey: 'fake-api-key',
      model: 'gemini-2.5-flash',
      enableGoogleSearch: true,
    });

    const customTool = {
      functionDeclarations: [
        {
          name: 'lookup_user',
          description: 'Look up user',
          parameters: { type: 'object', properties: { id: { type: 'string' } } },
        },
      ],
    };

    const bound = model.bindTools([customTool]);
    const stream = await bound.stream([new HumanMessage('Busque usuario 1')]);
    for await (const chunk of stream) {
      // consume stream
    }

    assert.ok(capturedRequest);
    assert.ok(capturedRequest.tools.some((t) => t && 'googleSearch' in t));
    assert.ok(capturedRequest.tools.some((t) => t && 'functionDeclarations' in t));
    assert.ok(capturedRequest.toolConfig);
    assert.equal(capturedRequest.toolConfig.includeServerSideToolInvocations, true);
  } finally {
    global.fetch = originalFetch;
  }
});

test('getAnthropicModels supports creds.url from native n8n anthropicApi credential', async () => {
  const modelNode = new UniversalChatModel();
  let capturedUrl;
  const models = await modelNode.methods.loadOptions.getAnthropicModels.call({
    async getCredentials() {
      return {
        apiKey: 'sk-ant-gateway-key',
        url: 'https://ai-gateway.internal/',
      };
    },
    helpers: {
      async httpRequest(options) {
        capturedUrl = options.url;
        return {
          data: [{ id: 'claude-sonnet-4-6', display_name: 'Claude Sonnet 4.6' }],
        };
      },
    },
  });

  assert.equal(capturedUrl, 'https://ai-gateway.internal/v1/models');
  assert.equal(models[0].value, 'claude-sonnet-4-6');
});

test('Anthropic Structured Output Schema is parsed, normalizes missing additionalProperties, preserves enum, and sends output_config.format', async () => {
  const originalFetch = global.fetch;
  let capturedBody;
  global.fetch = async (request, init) => {
    capturedBody = await readFetchJson(request, init);
    return new Response(
      JSON.stringify({
        id: 'msg_structured_1',
        type: 'message',
        role: 'assistant',
        model: 'claude-sonnet-4-6',
        stop_reason: 'end_turn',
        content: [
          {
            type: 'text',
            text: JSON.stringify({
              status: 'approved',
              nested: { reason: 'All checks passed' },
            }),
          },
        ],
        usage: {
          input_tokens: 30,
          output_tokens: 18,
        },
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  };

  const schema = {
    type: 'object',
    properties: {
      status: { type: 'string', enum: ['approved', 'rejected'] },
      nested: {
        type: 'object',
        properties: {
          reason: { type: 'string' },
        },
        required: ['reason'],
      },
    },
    required: ['status', 'nested'],
  };

  const parameters = {
    provider: 'anthropic',
    anthropicModel: 'claude-sonnet-4-6',
    anthropicOptions: {
      responseSchema: JSON.stringify(schema),
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'sk-ant-test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const params = supplied.response.invocationParams({});
    assert.deepEqual(params.output_config, {
      format: {
        type: 'json_schema',
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: {
            status: { type: 'string', enum: ['approved', 'rejected'] },
            nested: {
              type: 'object',
              additionalProperties: false,
              properties: {
                reason: { type: 'string' },
              },
              required: ['reason'],
            },
          },
          required: ['status', 'nested'],
        },
      },
    });

    const response = await supplied.response.invoke('Avalie o pedido');
    assert.equal(capturedBody.output_config.format.type, 'json_schema');
    assert.deepEqual(
      capturedBody.output_config.format.schema.properties.status.enum,
      ['approved', 'rejected'],
    );
    assert.equal(capturedBody.output_config.format.schema.additionalProperties, false);
    assert.equal(
      capturedBody.output_config.format.schema.properties.nested.additionalProperties,
      false,
    );
    assert.deepEqual(JSON.parse(response.text), {
      status: 'approved',
      nested: { reason: 'All checks passed' },
    });
  } finally {
    global.fetch = originalFetch;
  }
});

test('Anthropic Structured Output Schema rejects invalid JSON and non-object root before making a request', async () => {
  const makeContext = (responseSchema) => {
    const parameters = {
      provider: 'anthropic',
      anthropicModel: 'claude-sonnet-4-6',
      anthropicOptions: { responseSchema },
    };
    return {
      getNodeParameter(name, _itemIndex, fallback) {
        return parameters[name] ?? fallback;
      },
      async getCredentials() {
        return { apiKey: 'sk-ant-test' };
      },
      getNode() {
        return { name: 'Universal Chat Model', parameters };
      },
      logAiEvent() {},
    };
  };

  await assert.rejects(
    () => new UniversalChatModel().supplyData.call(makeContext('{"type":"object"'), 0),
    /Invalid JSON in Structured Output Schema/,
  );

  await assert.rejects(
    () => new UniversalChatModel().supplyData.call(makeContext('["not-an-object"]'), 0),
    /Invalid JSON in Structured Output Schema: the schema root must be a JSON object/,
  );
});

test('Anthropic Thinking Mode, Effort levels, Include Thoughts, and validation rules work properly', async () => {
  const makeContext = (anthropicOptions, model = 'claude-opus-4-7') => {
    const parameters = {
      provider: 'anthropic',
      anthropicModel: model,
      anthropicOptions,
    };
    return {
      getNodeParameter(name, _itemIndex, fallback) {
        return parameters[name] ?? fallback;
      },
      async getCredentials() {
        return { apiKey: 'sk-ant-test' };
      },
      getNode() {
        return { name: 'Universal Chat Model', parameters };
      },
      addInputData() {
        return { index: 0 };
      },
      addOutputData() {},
      getNextRunIndex() {
        return 0;
      },
      logAiEvent() {},
    };
  };

  // Adaptive thinking + high effort without Include Thoughts omits display: 'summarized'
  const adaptiveHidden = await new UniversalChatModel().supplyData.call(
    makeContext({ thinkingMode: 'adaptive', effort: 'high' }),
    0,
  );
  const adaptiveHiddenParams = adaptiveHidden.response.invocationParams({});
  assert.deepEqual(adaptiveHiddenParams.thinking, { type: 'adaptive' });
  assert.deepEqual(adaptiveHiddenParams.output_config, { effort: 'high' });

  // Adaptive thinking + xhigh effort + Include Thoughts + Structured Output combined
  const schema = {
    type: 'object',
    properties: { answer: { type: 'string' } },
    additionalProperties: false,
    required: ['answer'],
  };
  const adaptiveWithThoughtsAndSchema = await new UniversalChatModel().supplyData.call(
    makeContext({
      thinkingMode: 'adaptive',
      effort: 'xhigh',
      includeThoughts: true,
      responseSchema: JSON.stringify(schema),
    }),
    0,
  );
  const combinedParams = adaptiveWithThoughtsAndSchema.response.invocationParams({});
  assert.deepEqual(combinedParams.thinking, {
    type: 'adaptive',
    display: 'summarized',
  });
  assert.deepEqual(combinedParams.output_config, {
    effort: 'xhigh',
    format: { type: 'json_schema', schema },
  });

  // Standalone effort (without explicit thinkingMode) omits thinking and sends output_config.effort
  const standaloneEffort = await new UniversalChatModel().supplyData.call(
    makeContext({ effort: 'low' }, 'claude-sonnet-4-6'),
    0,
  );
  const standaloneParams = standaloneEffort.response.invocationParams({});
  assert.equal(standaloneParams.thinking, undefined);
  assert.deepEqual(standaloneParams.output_config, { effort: 'low' });

  // Manual budget mode with Include Thoughts
  const manualBudget = await new UniversalChatModel().supplyData.call(
    makeContext(
      {
        thinkingMode: 'enabled',
        thinkingBudget: 3000,
        maxTokens: 8192,
        includeThoughts: true,
      },
      'claude-sonnet-4-5-20250929',
    ),
    0,
  );
  assert.deepEqual(manualBudget.response.invocationParams({}).thinking, {
    type: 'enabled',
    budget_tokens: 3000,
    display: 'summarized',
  });

  // Disabled thinking mode explicitly sends { type: 'disabled' }
  const disabledThinking = await new UniversalChatModel().supplyData.call(
    makeContext({ thinkingMode: 'disabled' }, 'claude-sonnet-4-6'),
    0,
  );
  assert.deepEqual(disabledThinking.response.invocationParams({}).thinking, {
    type: 'disabled',
  });

  // Conflicts and invalid sampling combinations are rejected cleanly
  await assert.rejects(
    () =>
      new UniversalChatModel().supplyData.call(
        makeContext({ thinkingMode: 'adaptive', thinkingBudget: 2048 }),
        0,
      ),
    /Choose either Adaptive Thinking .* or Manual Thinking Budget, not both/,
  );
  await assert.rejects(
    () =>
      new UniversalChatModel().supplyData.call(
        makeContext({ thinkingMode: 'disabled', thinkingBudget: 2048 }),
        0,
      ),
    /Thinking Budget cannot be used when Thinking Mode is Disabled/,
  );
  await assert.rejects(
    () =>
      new UniversalChatModel().supplyData.call(
        makeContext({ thinkingMode: 'adaptive', temperature: 0.5 }),
        0,
      ),
    /Anthropic requires Temperature to be 1.0/,
  );
  await assert.rejects(
    () =>
      new UniversalChatModel().supplyData.call(
        makeContext({ thinkingMode: 'adaptive', topP: 0.9 }),
        0,
      ),
    /Top P and Top K are not supported by Anthropic when Thinking is enabled/,
  );
});

test('Anthropic request diagnostics, token usage, raw usageMetadata, thoughts privacy, and structured output work end-to-end in AI Agent', async () => {
  const originalFetch = global.fetch;
  const sentBodies = [];
  const rawUsage = {
    input_tokens: 100,
    cache_creation_input_tokens: 20,
    cache_read_input_tokens: 40,
    output_tokens: 50,
    output_tokens_details: {
      thinking_tokens: 18,
    },
    server_tool_use: {
      web_search_requests: 1,
    },
    service_tier: 'standard',
    inference_geo: 'us',
  };
  const structuredPayload = {
    output: 'Resposta final estruturada',
    categoria: 'suporte',
    prioridade: 'alta',
  };

  global.fetch = async (request, init) => {
    sentBodies.push(await readFetchJson(request, init));
    return new Response(
      JSON.stringify({
        id: `msg_diag_${sentBodies.length}`,
        type: 'message',
        role: 'assistant',
        model: 'claude-sonnet-4-6',
        stop_reason: 'end_turn',
        stop_sequence: null,
        content: [
          {
            type: 'thinking',
            thinking: 'Raciocínio interno confidencial',
            signature: 'sig_abc123',
          },
          {
            type: 'text',
            text: JSON.stringify(structuredPayload),
          },
        ],
        usage: rawUsage,
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  };

  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  const runWithOptions = async (anthropicOptions) => {
    const loggedEvents = [];
    const reports = [];
    const parameters = {
      provider: 'anthropic',
      anthropicModel: 'claude-sonnet-4-6',
      anthropicOptions,
    };
    const context = {
      getNodeParameter(name, _itemIndex, fallback) {
        return parameters[name] ?? fallback;
      },
      async getCredentials() {
        return { apiKey: 'sk-ant-test' };
      },
      getNode() {
        return { name: 'Universal Chat Model', parameters };
      },
      getParentNodes() {
        return anthropicOptions.usageReporter?.settings?.enabled
          ? [{ name: 'Usage Monitor' }]
          : [];
      },
      async getInputConnectionData() {
        return {
          async invoke(payload) {
            reports.push(structuredClone(payload));
          },
        };
      },
      getWorkflow() {
        return { id: 'wf-anthropic', name: 'Anthropic Agent' };
      },
      getExecutionId() {
        return 'exec-anthropic';
      },
      addInputData() {
        return { index: 0 };
      },
      addOutputData() {},
      getNextRunIndex() {
        return 0;
      },
      logAiEvent(eventName, msg) {
        loggedEvents.push({ eventName, msg });
      },
      logger: { warn() {} },
    };

    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const agent = new AgentV2();
    agent.run = async () => {
      const first = await supplied.response.invoke('primeiro prompt');
      const second = await supplied.response.invoke('segundo prompt');
      return [[{ json: { output: second.text || first.text } }]];
    };
    const output = (await agent.execute())[0][0].json;
    return { output, loggedEvents, reports };
  };

  try {
    // 1. Request details ON, Include Thoughts OFF
    const hiddenThoughtsRun = await runWithOptions({
      thinkingMode: 'adaptive',
      effort: 'high',
      includeThoughts: false,
      includeRequestDetailsInOutput: true,
      responseSchema: JSON.stringify({
        type: 'object',
        properties: {
          output: { type: 'string' },
          categoria: { type: 'string' },
          prioridade: { type: 'string' },
        },
        required: ['output', 'categoria', 'prioridade'],
      }),
    });

    const out1 = hiddenThoughtsRun.output;
    assert.equal(out1.output, 'Resposta final estruturada');
    assert.equal(out1.categoria, 'suporte');
    assert.equal(out1.prioridade, 'alta');
    assert.equal(out1.thoughts, undefined, 'Thoughts must stay hidden when includeThoughts is false');
    assert.equal(out1.modelCalls, 2);
    assert.equal(out1.tokenUsage.inputTokens, 320);
    assert.equal(out1.tokenUsage.cachedTokens, 80);
    assert.equal(out1.tokenUsage.inputUncachedTokens, 240);
    assert.equal(out1.tokenUsage.thoughtsTokens, 36);
    assert.equal(out1.tokenUsage.outputTokens, 64);
    assert.equal(out1.tokenUsage.totalTokens, 420);
    assert.deepEqual(out1.usageMetadata, rawUsage);
    assert.equal(out1.anthropic.model, 'claude-sonnet-4-6');
    assert.equal(out1.anthropic.service_tier, 'standard');
    assert.equal(out1.anthropic.inference_geo, 'us');
    assert.deepEqual(out1.anthropic.server_tool_use, { web_search_requests: 1 });
    assert.equal(out1.anthropicRequests.length, 2);
    assert.equal(out1.anthropicRequests[0].call, 1);
    assert.equal(out1.anthropicRequests[0].requestNumber, 1);
    assert.equal(out1.anthropicRequests[0].model, 'claude-sonnet-4-6');
    assert.deepEqual(out1.anthropicRequests[0].usageMetadata, rawUsage);
    assert.equal(out1.anthropicRequests[0].request.output_config.effort, 'high');
    assert.equal(out1.anthropicRequests[0].request.output_config.format.type, 'json_schema');
    assert.equal(
      out1.anthropicRequests[0].response.content.some((b) => b.type === 'thinking'),
      false,
      'Thinking block must be stripped from diagnostic response when includeThoughts is false',
    );
    assert.equal(hiddenThoughtsRun.loggedEvents.length, 2);
    assert.match(hiddenThoughtsRun.loggedEvents[0].msg, /Input: 160/);
    assert.match(hiddenThoughtsRun.loggedEvents[0].msg, /Thoughts: 18/);

    // 2. Request details ON, Include Thoughts ON
    const visibleThoughtsRun = await runWithOptions({
      thinkingMode: 'adaptive',
      effort: 'high',
      includeThoughts: true,
      includeRequestDetailsInOutput: true,
    });
    const out2 = visibleThoughtsRun.output;
    assert.ok(Array.isArray(out2.thoughts) && out2.thoughts.length === 1);
    assert.equal(out2.thoughts[0].thinking, 'Raciocínio interno confidencial');
    assert.equal(
      out2.anthropicRequests[0].response.content.some((b) => b.type === 'thinking'),
      true,
    );

    // 3. Default clean output (both visibility options OFF), Usage Reporter still receives full usage
    const cleanRun = await runWithOptions({
      thinkingMode: 'adaptive',
      effort: 'medium',
      usageReporter: { settings: { enabled: true } },
    });
    const out3 = cleanRun.output;
    assert.equal(out3.tokenUsage, undefined);
    assert.equal(out3.usageMetadata, undefined);
    assert.equal(out3.anthropic, undefined);
    assert.equal(out3.anthropicRequests, undefined);
    assert.equal(out3.modelCalls, undefined);
    assert.equal(out3.modelResponses, undefined);
    assert.equal(out3.thoughts, undefined);
    assert.equal(cleanRun.reports.length, 2);
    assert.equal(cleanRun.reports[0].input_token, 160);
    assert.equal(cleanRun.reports[0].cached_token, 40);
    assert.equal(cleanRun.reports[0].output_token, 32);
    assert.equal(cleanRun.reports[0].thoughts_token, 18);
    assert.equal(cleanRun.reports[0].total_token, 210);
    const parsedDump = JSON.parse(cleanRun.reports[0].dump);
    assert.deepEqual(parsedDump.usageMetadata, rawUsage);
    assert.equal(parsedDump.anthropic.model, 'claude-sonnet-4-6');
  } finally {
    global.fetch = originalFetch;
  }
});

test('Anthropic streaming captures request details, merges SSE usage accurately, and redacts thinking deltas when includeThoughts is false', async () => {
  const originalFetch = global.fetch;
  const sseEvents = [
    {
      type: 'message_start',
      message: {
        id: 'msg_stream_1',
        type: 'message',
        role: 'assistant',
        model: 'claude-sonnet-4-6',
        content: [],
        stop_reason: null,
        stop_sequence: null,
        usage: {
          input_tokens: 80,
          cache_creation_input_tokens: 10,
          cache_read_input_tokens: 30,
          output_tokens: 2,
          service_tier: 'standard',
        },
      },
    },
    {
      type: 'content_block_start',
      index: 0,
      content_block: { type: 'thinking', thinking: '' },
    },
    {
      type: 'content_block_delta',
      index: 0,
      delta: { type: 'thinking_delta', thinking: 'Pensamento secreto' },
    },
    {
      type: 'content_block_delta',
      index: 0,
      delta: { type: 'signature_delta', signature: 'sig_stream' },
    },
    { type: 'content_block_stop', index: 0 },
    {
      type: 'content_block_start',
      index: 1,
      content_block: { type: 'text', text: '' },
    },
    {
      type: 'content_block_delta',
      index: 1,
      delta: { type: 'text_delta', text: 'Resposta via streaming' },
    },
    { type: 'content_block_stop', index: 1 },
    {
      type: 'message_delta',
      delta: { stop_reason: 'end_turn', stop_sequence: null },
      usage: {
        input_tokens: null,
        cache_creation_input_tokens: null,
        cache_read_input_tokens: null,
        output_tokens: 25,
        output_tokens_details: { thinking_tokens: 9 },
      },
    },
    { type: 'message_stop' },
  ];
  const sseBody = sseEvents
    .map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`)
    .join('');

  global.fetch = async () =>
    new Response(sseBody, {
      status: 200,
      headers: { 'content-type': 'text/event-stream' },
    });

  const parameters = {
    provider: 'anthropic',
    anthropicModel: 'claude-sonnet-4-6',
    anthropicOptions: {
      thinkingMode: 'adaptive',
      effort: 'high',
      includeThoughts: false,
      includeRequestDetailsInOutput: true,
    },
  };
  const context = {
    getNodeParameter(name, _itemIndex, fallback) {
      return parameters[name] ?? fallback;
    },
    async getCredentials() {
      return { apiKey: 'sk-ant-test' };
    },
    getNode() {
      return { name: 'Universal Chat Model', parameters };
    },
    addInputData() {
      return { index: 0 };
    },
    addOutputData() {},
    getNextRunIndex() {
      return 0;
    },
    logAiEvent() {},
  };

  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V2',
    'AgentV2.node.cjs',
  );
  const { AgentV2 } = require(fixture);
  installAgentOutputBridge();

  try {
    const supplied = await new UniversalChatModel().supplyData.call(context, 0);
    const agent = new AgentV2();
    agent.run = async () => {
      let text = '';
      for await (const chunk of await supplied.response.stream('teste stream')) {
        if (typeof chunk.text === 'string') text += chunk.text;
      }
      return [[{ json: { output: text || 'Resposta via streaming' } }]];
    };

    const output = (await agent.execute())[0][0].json;
    assert.equal(output.tokenUsage.inputTokens, 120);
    assert.equal(output.tokenUsage.cachedTokens, 30);
    assert.equal(output.tokenUsage.inputUncachedTokens, 90);
    assert.equal(output.tokenUsage.thoughtsTokens, 9);
    assert.equal(output.tokenUsage.outputTokens, 16);
    assert.equal(output.tokenUsage.totalTokens, 145);
    assert.equal(output.usageMetadata.output_tokens, 25);
    assert.equal(output.usageMetadata.output_tokens_details.thinking_tokens, 9);
    assert.equal(output.thoughts, undefined);
    assert.equal(output.anthropicRequests.length, 1);
    assert.equal(output.anthropicRequests[0].request.stream, true);
    assert.ok(Array.isArray(output.anthropicRequests[0].responseChunks));
    assert.equal(
      output.anthropicRequests[0].responseChunks.some(
        (ev) =>
          ev.delta?.type === 'thinking_delta' ||
          ev.delta?.type === 'signature_delta' ||
          ev.content_block?.type === 'thinking',
      ),
      false,
      'Streaming diagnostics must omit thinking events when includeThoughts is false',
    );
  } finally {
    global.fetch = originalFetch;
  }
});

test('AI Agent V3 preserves anthropicRequests across tool-call iterations', async () => {
  const fixture = join(
    __dirname,
    'fixtures',
    'n8n-nodes-langchain',
    'dist',
    'nodes',
    'agents',
    'Agent',
    'V3',
    'AgentV3.node.cjs',
  );
  const { AgentV3 } = require(fixture);
  installAgentOutputBridge();

  const agent = new AgentV3();
  agent.run = async (response) => {
    recordAgentModelMetadata({
      includeTokenUsageInAgentOutput: true,
      anthropic: { model: 'claude-sonnet-4-6', stop_reason: 'end_turn' },
      anthropicRequests: [
        {
          model: 'claude-sonnet-4-6',
          request: {
            messages: [
              { role: 'user', content: response ? 'after tool' : 'before tool' },
            ],
          },
          usageMetadata: { input_tokens: 15, output_tokens: 5 },
        },
      ],
      tokenUsage: {
        inputTokens: 15,
        inputUncachedTokens: 15,
        outputTokens: 5,
        cachedTokens: 0,
        toolUsePromptTokens: 0,
        thoughtsTokens: 0,
        totalTokens: 20,
      },
    });

    if (!response) {
      return {
        actions: [{ nodeName: 'Tool' }],
        metadata: { iterationCount: 1 },
      };
    }

    return [[{ json: { output: 'Resposta Anthropic V3' } }]];
  };

  const request = await agent.execute();
  assert.equal(request.metadata.universalChatModel.calls.length, 1);

  const result = await agent.execute({ metadata: request.metadata });
  const output = result[0][0].json;

  assert.equal(output.output, 'Resposta Anthropic V3');
  assert.equal(output.modelCalls, 2);
  assert.equal(output.tokenUsage.inputTokens, 30);
  assert.equal(output.tokenUsage.outputTokens, 10);
  assert.equal(output.anthropic.model, 'claude-sonnet-4-6');
  assert.deepEqual(
    output.anthropicRequests.map((detail) => ({
      call: detail.call,
      requestNumber: detail.requestNumber,
      prompt: detail.request.messages[0].content,
    })),
    [
      { call: 1, requestNumber: 1, prompt: 'before tool' },
      { call: 2, requestNumber: 1, prompt: 'after tool' },
    ],
  );
});

test('Anthropic Prompt Caching sends top-level cache_control with 5m or 1h TTL and omits when disabled', async () => {
  const originalFetch = global.fetch;
  const sentBodies = [];
  global.fetch = async (request, init) => {
    sentBodies.push(await readFetchJson(request, init));
    return new Response(
      JSON.stringify({
        id: 'msg_cache_1',
        type: 'message',
        role: 'assistant',
        model: 'claude-sonnet-4-6',
        stop_reason: 'end_turn',
        content: [{ type: 'text', text: 'Cached ok' }],
        usage: {
          input_tokens: 10,
          cache_creation_input_tokens: 500,
          cache_read_input_tokens: 0,
          output_tokens: 5,
        },
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  };

  const makeContext = (anthropicOptions) => {
    const parameters = {
      provider: 'anthropic',
      anthropicModel: 'claude-sonnet-4-6',
      anthropicOptions,
    };
    return {
      getNodeParameter(name, _idx, fallback) {
        return parameters[name] ?? fallback;
      },
      async getCredentials() {
        return { apiKey: 'sk-ant-test' };
      },
      getNode() {
        return { name: 'Universal Chat Model', parameters };
      },
      addInputData() {
        return { index: 0 };
      },
      addOutputData() {},
      getNextRunIndex() {
        return 0;
      },
      logAiEvent() {},
    };
  };

  try {
    const model5m = await new UniversalChatModel().supplyData.call(
      makeContext({ promptCaching: '5m' }),
      0,
    );
    assert.deepEqual(model5m.response.invocationParams({}).cache_control, {
      type: 'ephemeral',
      ttl: '5m',
    });
    await model5m.response.invoke('Teste cache 5m');
    assert.deepEqual(sentBodies[0].cache_control, {
      type: 'ephemeral',
      ttl: '5m',
    });

    const model1h = await new UniversalChatModel().supplyData.call(
      makeContext({ promptCaching: '1h' }),
      0,
    );
    assert.deepEqual(model1h.response.invocationParams({}).cache_control, {
      type: 'ephemeral',
      ttl: '1h',
    });
    await model1h.response.invoke('Teste cache 1h');
    assert.deepEqual(sentBodies[1].cache_control, {
      type: 'ephemeral',
      ttl: '1h',
    });

    const modelDisabled = await new UniversalChatModel().supplyData.call(
      makeContext({ promptCaching: 'disabled' }),
      0,
    );
    assert.equal(modelDisabled.response.invocationParams({}).cache_control, undefined);
    await modelDisabled.response.invoke('Teste sem cache');
    assert.equal(sentBodies[2].cache_control, undefined);
  } finally {
    global.fetch = originalFetch;
  }
});

test('Anthropic Custom Headers are forwarded on HTTP requests alongside Base URL and validate JSON', async () => {
  const originalFetch = global.fetch;
  let capturedUrl;
  let capturedHeaders;
  global.fetch = async (request, init) => {
    capturedUrl = typeof request === 'string' ? request : request.url;
    const rawHeaders = init?.headers ?? (request && request.headers);
    if (rawHeaders instanceof Headers) {
      capturedHeaders = Object.fromEntries(rawHeaders.entries());
    } else if (rawHeaders && typeof rawHeaders === 'object') {
      capturedHeaders = Object.fromEntries(
        Object.entries(rawHeaders).map(([k, v]) => [k.toLowerCase(), String(v)]),
      );
    }
    return new Response(
      JSON.stringify({
        id: 'msg_hdr_1',
        type: 'message',
        role: 'assistant',
        model: 'claude-sonnet-4-6',
        stop_reason: 'end_turn',
        content: [{ type: 'text', text: 'Headers ok' }],
        usage: { input_tokens: 12, output_tokens: 4 },
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  };

  const makeContext = (anthropicOptions) => {
    const parameters = {
      provider: 'anthropic',
      anthropicModel: 'claude-sonnet-4-6',
      anthropicOptions,
    };
    return {
      getNodeParameter(name, _idx, fallback) {
        return parameters[name] ?? fallback;
      },
      async getCredentials() {
        return {
          apiKey: 'sk-ant-gw-key',
          url: 'https://agentgateway.internal',
        };
      },
      getNode() {
        return { name: 'Universal Chat Model', parameters };
      },
      addInputData() {
        return { index: 0 };
      },
      addOutputData() {},
      getNextRunIndex() {
        return 0;
      },
      logAiEvent() {},
    };
  };

  try {
    const supplied = await new UniversalChatModel().supplyData.call(
      makeContext({
        customHeaders: JSON.stringify({
          'X-Tenant-Id': 'finance-team',
          'anthropic-beta': 'context-1m-2025-08-07',
        }),
      }),
      0,
    );
    const response = await supplied.response.invoke('Teste headers');
    assert.equal(response.text, 'Headers ok');
    assert.equal(capturedUrl, 'https://agentgateway.internal/v1/messages');
    assert.equal(capturedHeaders['x-tenant-id'], 'finance-team');
    assert.equal(capturedHeaders['anthropic-beta'], 'context-1m-2025-08-07');

    // Invalid JSON and non-object JSON are rejected before making any request
    await assert.rejects(
      () =>
        new UniversalChatModel().supplyData.call(
          makeContext({ customHeaders: '{"X-Tenant-Id":' }),
          0,
        ),
      /Invalid JSON in Custom Headers/,
    );
    await assert.rejects(
      () =>
        new UniversalChatModel().supplyData.call(
          makeContext({ customHeaders: '["not-an-object"]' }),
          0,
        ),
      /Invalid JSON in Custom Headers: custom headers must be a JSON object/,
    );
  } finally {
    global.fetch = originalFetch;
  }
});

test('Anthropic request timeout is retryable and surfaces normalized timeout error when retries are disabled', async () => {
  const originalFetch = global.fetch;
  let attempts = 0;

  global.fetch = async (_request, init) => {
    attempts += 1;
    if (attempts === 1) {
      return await new Promise((_resolve, reject) => {
        const signal = init?.signal;
        if (signal?.aborted) {
          const err = new Error('aborted');
          err.name = 'AbortError';
          reject(err);
          return;
        }
        signal?.addEventListener(
          'abort',
          () => {
            const err = new Error('aborted');
            err.name = 'AbortError';
            reject(err);
          },
          { once: true },
        );
      });
    }
    return new Response(
      JSON.stringify({
        id: 'msg_timeout_retry',
        type: 'message',
        role: 'assistant',
        model: 'claude-sonnet-4-6',
        stop_reason: 'end_turn',
        content: [{ type: 'text', text: 'Recuperado apos timeout' }],
        usage: { input_tokens: 15, output_tokens: 6 },
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    );
  };

  const makeContext = (retryOnFail, requestTimeoutMs = 40) => {
    const parameters = {
      provider: 'anthropic',
      anthropicModel: 'claude-sonnet-4-6',
      anthropicOptions: { requestTimeoutMs },
    };
    return {
      getNodeParameter(name, _idx, fallback) {
        return parameters[name] ?? fallback;
      },
      async getCredentials() {
        return { apiKey: 'sk-ant-test' };
      },
      getNode() {
        return {
          name: 'Universal Chat Model',
          parameters,
          retryOnFail,
          maxTries: 2,
          waitBetweenTries: 0,
        };
      },
      addInputData() {
        return { index: 0 };
      },
      addOutputData() {},
      getNextRunIndex() {
        return 0;
      },
      logAiEvent() {},
    };
  };

  try {
    // 1. With Retry On Fail enabled, timeout on attempt 1 retries and succeeds on attempt 2
    const retryable = await new UniversalChatModel().supplyData.call(
      makeContext(true, 40),
      0,
    );
    const res = await retryable.response.invoke('Teste timeout com retry');
    assert.equal(attempts, 2);
    assert.equal(res.text, 'Recuperado apos timeout');

    // 2. With Retry On Fail disabled, timeout rejects with normalized timeout error
    attempts = 0;
    const noRetry = await new UniversalChatModel().supplyData.call(
      makeContext(false, 40),
      0,
    );
    await assert.rejects(
      () => noRetry.response.invoke('Teste timeout sem retry'),
      (error) => {
        assert.equal(error.normalizedModelError?.category, 'timeout');
        assert.equal(error.normalizedModelError?.retryable, true);
        assert.match(error.message, /timed out after 40 ms/);
        return true;
      },
    );

    // 3. requestTimeoutMs: 0 disables timeout and configures safe high SDK client timeout
    const unlimited = await new UniversalChatModel().supplyData.call(
      makeContext(false, 0),
      0,
    );
    assert.equal(unlimited.response.clientOptions?.timeout, 3_600_000);
  } finally {
    global.fetch = originalFetch;
  }
});





# Changelog

## 1.0.44 - 2026-12-29

- Amplia os recursos nativos do provedor **Anthropic (Claude)** sem alterar o comportamento de Google Gemini ou OpenAI Compatible:
  - **Structured Output Schema (JSON):** adiciona suporte nativo via `output_config.format` (`type: "json_schema"`), com validação prévia de JSON, normalização automática de `additionalProperties: false` em objetos quando omitido (preservando keywords como `enum`) e promoção dos campos estruturados na saída do AI Agent.
  - **Thinking Mode, Efforts e Include Thoughts:** substitui o toggle simples por **Thinking Mode** (`adaptive`, `enabled`, `disabled`), **Thinking / Output Effort** (`low`, `medium`, `high`, `xhigh`, `max` via `output_config.effort`) e **Include Thoughts** (`display: "summarized"` e controle de privacidade de `thoughts`), mantendo retrocompatibilidade em runtime com workflows salvos que usavam `thinking: true`.
  - **Telemetria de tokens e diagnósticos de requisição:** adiciona **Include Anthropic Request Details in Output** (`anthropicRequests` por chamada, em chamadas normais e streaming, ocultando blocos/deltas de thinking quando `Include Thoughts` está desativado), captura raw `usageMetadata` (incluindo `cache_creation_input_tokens`, `cache_read_input_tokens`, `output_tokens_details.thinking_tokens` -> `thoughtsTokens`, `server_tool_use`, `service_tier`, `inference_geo` e `clientTiming`) e envia métricas para AI Agent V1/V2/V3, `Usage Reporter` e `logAiEvent`.
  - **Prompt Caching automático:** adiciona opção **Prompt Caching** (`disabled`, `5m`, `1h`) enviando `cache_control: { type: "ephemeral", ttl }` no nível raiz da requisição.
  - **Model Request Timeout:** adiciona timeout configurável (`requestTimeoutMs`, padrão `60000` ms, `0` desativa) para chamadas normais e streaming, integrado ao **Retry On Fail** como falha transitória (`ETIMEDOUT`).
  - **Custom Headers (JSON):** permite enviar headers HTTP adicionais (`clientOptions.defaultHeaders`) em requisições para Anthropic ou AI Gateways (ex.: headers de tenant, autenticação ou `anthropic-beta`).
  - **Listagem de modelos via credencial nativa:** corrige `getAnthropicModels` para ler `creds.url || creds.baseUrl` (compatível com o campo Base URL da credencial `anthropicApi` do n8n).
- Atualiza o `README.md` completo em inglês e amplia a suíte para 120 testes automatizados.

## 1.0.43 - 2026-11-26

- Corrige falha de hot-update sem reinício do container no n8n 2.32.6 (`The specified package could not be loaded` / `ENOENT` em `.../@langchain/core/node_modules/langsmith/run_trees.cjs`) ao atualizar a partir de versões anteriores (ex.: `1.0.34`–`1.0.37`):
  - Fixa `langsmith` (`0.14.0`) diretamente em `dependencies`, instalando-o em um caminho limpo sob `node_modules/langsmith` (fora do caminho antigo cacheado pelo Node.js com `langsmith@<=0.10.9` em formato `*.cjs`).
  - Aprimora o fallback de resolução em `AgentOutputBridge.ts` para limpar entradas obsoletas de `Module._pathCache` no hot-reload e validar `existsSync(resolved)` antes de retornar um caminho cacheado, prevenindo `ENOENT` em `Module.load()`.
- Corrige reset de parâmetros e configurações ao trocar de credencial no nó no n8n 2.32.6:
  - Ajusta `displayOptions` da credencial opcional `openAiCompatibleApi` com condição `{ _cnd: { eq: 'openai_compatible' } }`, evitando que o frontend do n8n classifique `provider` como `mainNodeAuthField`, reemita `parameters.provider` a cada troca de credencial e dispare o bug de `removeMismatchedOptionValues()` que apagava `geminiOptions`, `anthropicOptions` e `openaiOptions` (mantendo 100% de compatibilidade inclusive com workflows antigos sem `provider` explícito).
  - Preserva o modelo atualmente selecionado em `getGeminiModels`, `getAnthropicModels` e `getOpenAiModels` quando a nova credencial retorna uma lista diferente ou falha temporariamente na consulta, impedindo o reset do dropdown de modelo para o valor padrão.

## 1.0.41 - 2026-10-23

- Corrige falha de carregamento e atualização do pacote no n8n (`The specified package could not be loaded` / `Cannot find module '.../@langchain/core/node_modules/zod/v4/core/index.cjs'`) em ambientes de produção:
  - Implementa Lazy Loading completo de `@langchain/core`, `UniversalChatModelTracing` e dos adaptadores de modelo (`GeminiChatModel`, `AnthropicChatModel`, `ChatOpenAI`), eliminando qualquer importação de `@langchain/*` ou `zod` no top-level durante a validação de instalação/atualização do pacote pelo n8n.
  - Adiciona fallback de resolução em `Module._resolveFilename` e symlinks de segurança em `AgentOutputBridge.ts` para contornar o cache em memória de `package.json` do Node.js quando o `npm` deduplica subdependências (como `zod`) durante um hot-update sem reinício do container.
  - Isola a função pura `augmentAnthropicMessage` e `parsePayload` em `AnthropicMessageAugmenter.ts`.
  - Fixa `@anthropic-ai/sdk` (`^0.115.0`) diretamente em `dependencies` para evitar resolução de SDKs legados no diretório compartilhado do n8n.
  - Garante persistência do singleton de captura de telemetria do AI Agent em `globalThis` (`Symbol.for`), tornando o `AsyncLocalStorage` imune a hot-reloads.

## 1.0.39 - 2026-10-22

- Adiciona suporte nativo a **Server-Side Tools** no provedor Anthropic Claude:
  - **Web Search** (`web_search_20250305`) com limites configuráveis de uso e domínios permitidos/bloqueados.
  - **Web Fetch** (`web_fetch_20250910`) com limite configurável de requisições.
  - **Code Execution** (`code_execution_20250825`) para execução de código Python em sandbox.
- Adiciona seletor unificado de **Server-Side Tools** no Google Gemini:
  - **Google Search** (grounding nativo do Gemini).
  - **Code Execution** (execução de código Python).
- Corrige incompatibilidade do Gemini com Function Calling e ferramentas built-in:
  - Injeta automaticamente `toolConfig.includeServerSideToolInvocations: true` ao combinar ferramentas nativas com ferramentas de AI Agent.
- Captura e expõe metadados de busca e código no output do AI Agent:
  - `grounding`: queries de busca e fontes com títulos e URLs.
  - `codeExecutions`: código executado e resultados.
  - Opção **Include Server-Side Tool Details in Output** para controle de visibilidade.
- Corrige vazamento da palavra literal `"undefined"` no texto durante streaming com citações da Anthropic.
- Reutiliza a credencial nativa `anthropicApi` do n8n para prevenir conflito de registro e falha na instalação.

## 1.0.37 - 2026-09-28

- Adiciona a opção Gemini **Include Gemini Request Details in Output** para
  mostrar no AI Agent o corpo completo enviado e a resposta recebida por
  requisição, inclusive streaming e recuperação de resposta vazia.
- Mantém `usageMetadata` individual por requisição e separa requisições
  múltiplas por chamada do modelo em `geminiRequests`.
- Preserva a privacidade de resumos de pensamento quando **Include Thoughts**
  está desativado.

## 1.0.36 - 2026-09-28

- Reforça a integração com AI Agent V1/V2/V3 quando o n8n carrega o Agent
  antes do community node: a captura de `tokenUsage` também intercepta o
  executor delegado pelo Agent.
- Adiciona regressão para a ordem de carregamento em que `execute` já foi
  retido pelo runtime.

## 1.0.35 - 2026-09-28

- Adiciona **Service Tier** para Gemini (`standard`, `flex`, `priority`) e envia
  `service_tier` no corpo da requisição, inclusive no streaming.
- Registra o tier selecionado nos metadados da resposta Gemini.

## 1.0.34 - 2026-08-13

- Impede que `gemini`, `modelCalls` e `modelResponses` aparecam no output do
  node consumidor quando **Include Token Usage in Output** estiver desativado.
- Quando somente **Include Thoughts** estiver ativo, expoe apenas `thoughts`,
  sem anexar telemetria adicional.
- Mantem tracing e Usage Reporter completos, independentemente da visibilidade
  escolhida para o output publico.
- Envia Structured Output pelo campo moderno `responseJsonSchema`, preservando
  `additionalProperties` e evitando o erro HTTP 400 do `responseSchema` legado.

## 1.0.33 — 2026-08-13

- Corrige a exposição indevida de `tokenUsage` e `usageMetadata` no output de
  nodes consumidores quando **Include Token Usage in Output** não foi ativado.
- A exposição passa a exigir `true` explícito; ausente ou desativada, a opção
  mantém o output limpo.
- Mantém a contagem interna, o output diagnóstico do próprio Chat Model e o
  Usage Reporter independentes dessa opção.

## 1.0.32 — 2026-08-13

- Adiciona **Model Request Timeout** para impedir que uma chamada do Gemini
  mantenha o Agent preso indefinidamente; o padrão é 60 segundos e `0`
  desativa o limite.
- Trata timeout como falha transitória: quando **Retry On Fail** está ativo, a
  próxima tentativa recebe uma requisição nova e independente.
- Expõe `gemini.clientTiming` com o tempo gasto aguardando o provedor e no
  pós-processamento local, facilitando diagnosticar caudas de latência.
- Alinha `@google/generative-ai` exatamente à versão 0.24.0 usada pelo nó
  Gemini nativo do n8n 2.32.x.
- Documenta que **Include Thoughts** pede ao Gemini a geração de resumos de
  pensamento e pode aumentar a latência da resposta.

## 1.0.31 — 2026-08-13

- Adiciona **Include Intermediate Steps in Output** às opções dos provedores.
- Mantém `intermediateSteps` fora do output por padrão para evitar itens muito
  grandes; quando ativado, expõe somente ferramenta, argumentos, log e
  observação, removendo mensagens internas e assinaturas.
- Restringe essa transformação aos agentes que realmente executaram o Universal
  Chat Model, sem alterar workflows atendidos por outros Chat Models.

## 1.0.30 — 2026-08-13

- Mantém thought signatures e o `AIMessage` completo somente durante o ciclo
  interno de ferramentas do agente.
- Remove `messageLog`/`message_log` de `intermediateSteps` na saída pública do
  AI Agent, evitando expor assinaturas do Gemini e a serialização interna do
  LangChain (`lc_serializable`, `lc_kwargs` e outros metadados técnicos).
- Preserva no output as informações úteis de cada etapa: nome da ferramenta,
  argumentos, log da chamada e observação/resultado.

## 1.0.29 — 2026-08-13

- Migra o Gemini para `@langchain/google-genai` 2.1.24, o mesmo adaptador
  oficial usado pelo nó nativo do n8n 2.32.x.
- Preserva corretamente o histórico `usuário -> modelo/functionCall ->
  functionResponse`, inclusive quando o AI Agent V3 reconstrói as mensagens
  entre iterações.
- Preserva thought signatures, chamadas sequenciais e paralelas, structured
  output, streaming, thoughts e todos os metadados de tokens do Gemini.
- Adiciona **Maximum Wait** ao Usage Reporter (1.000 ms por padrão): o reporte
  já iniciado continua em segundo plano, mas não pode segurar o agente por
  minutos quando um subworkflow ou banco de telemetria fica lento.
- Mantém os status de erro canônicos do Gemini mesmo quando o SDK expõe apenas
  o código HTTP.
- Amplia a suíte para 70 testes, incluindo reconstrução realista do AI Agent e
  reporter lento.

Todas as mudanças relevantes deste projeto serão registradas aqui.

## 1.0.28 — 2026-08-03

- Corrige `input_text` no modo **Actual User Input** para enviar somente a
  última mensagem humana, excluindo system prompts, tool calls, resultados de
  ferramentas e mensagens anteriores da IA.
- Captura function calls diretamente da resposta bruta do Gemini como fonte
  autoritativa quando o callback do Agent remove ou substitui seus campos.
- Adiciona suporte de observabilidade a `tool_call_chunks`, `contentBlocks`,
  `generationInfo` e representações legadas OpenAI/LangChain.
- Evita duplicar uma chamada quando o LangChain substitui o ID original do
  Gemini por um ID interno de execução.
- Amplia a suíte para 68 testes com regressão de system prompt, histórico de
  tools, resposta bruta do Gemini e streaming.

## 1.0.27 — 2026-08-03

- Torna cada function call visível no output de execução do Chat Model, com
  nome, argumentos e ID em um JSON compatível com o formato do Gemini.
- Preenche `output_text` do Usage Reporter nas chamadas intermediárias que
  contêm somente tools, inclusive chamadas paralelas e streaming.
- Mantém o `AIMessage` original sem texto artificial: o AI Agent continua
  recebendo e executando `tool_calls` estruturadas, sem confundi-las com a
  resposta final ao usuário.
- Normaliza chamadas nativas Gemini, LangChain e OpenAI-compatible e elimina
  representações duplicadas da mesma chamada.
- Amplia a suíte para 67 testes, incluindo múltiplas tools, DAX/Power BI,
  Usage Reporter e streaming.

## 1.0.26 — 2026-07-31

- Atualiza o alvo de produção para **n8n 2.32.6** e Node.js 22.22–24.x.
- Alinha `n8n-workflow` a 2.32.1, versão usada pelo n8n 2.32.6.
- Valida interoperabilidade com `@n8n/n8n-nodes-langchain` 2.32.4 e o
  `@langchain/core` 1.2.0 usado por esse pacote.
- Atualiza `@langchain/core` para 1.2.4 e `@langchain/openai` para 1.5.5.
- Mantém compatibilidade com o AI Agent V3, tools estruturadas, tool loops,
  streaming, thoughts, token usage e recuperação de resposta final vazia.
- Adiciona metadados do repositório GitHub e CI para validar build, testes e
  `npm publish --dry-run` antes da publicação manual pelo Codespaces.
- Amplia a suíte para 64 testes, incluindo uma verificação explícita do conjunto
  de versões usado pelo n8n 2.32.6.

## 1.0.25 — 2026-07-30

- Força `functionCallingConfig: NONE` somente na recuperação de uma resposta
  terminal vazia, evitando um segundo `STOP` vazio depois de loops longos com
  ferramentas e impedindo a repetição de chamadas com efeitos colaterais.
- Mantém `AUTO` nas chamadas normais do agente e preserva todas as function
  calls válidas antes da recuperação.
- Remove **Base URL (Override)** e **API Key (Override)** do formulário OpenAI
  Compatible; ambos passam a vir exclusivamente da credencial.
- Ignora com segurança os overrides antigos que ainda existam no JSON de
  workflows salvos.
- Valida o comportamento em 63 testes, incluindo loop multi-tool, recuperação,
  streaming, Retry On Fail e credenciais OpenAI Compatible.

## 1.0.24 — 2026-07-30

- Detecta a diferença entre uma geração textual vazia e uma chamada estruturada
  de ferramenta, cujo `text` vazio é esperado.
- Recupera automaticamente uma resposta terminal `STOP` sem texto e sem
  function call com uma única solicitação de continuação.
- Nunca repete uma geração que contenha tool calls, evitando execução duplicada
  de ferramentas com efeitos colaterais.
- Soma os tokens cobrados da tentativa vazia e da recuperação em `tokenUsage`,
  `usageMetadata`, tracing e Usage Reporter.
- Aplica a mesma proteção a chamadas normais e streaming.
- Converte uma segunda resposta vazia ou bloqueada em erro detalhado, em vez de
  encerrar o AI Agent silenciosamente com `output: ""`.
- Adiciona a opção **Recover Empty Final Responses**, ativada por padrão.
- Valida um loop com três tools, resposta terminal vazia, recuperação, safety,
  contagem agregada e streaming em 63 testes.

## 1.0.23 — 2026-07-28

- Integra `Always Output Data`, `Execute Once`, `Retry On Fail`, `Max Tries`,
  `Wait Between Tries` e `On Error` com os campos nativos do node no n8n.
- Faz os indicadores visuais de Always Output Data, Execute Once, Retry On Fail
  e Continue On Error aparecerem no canvas quando ativados.
- Corrige a leitura das Settings em editores novos, nos quais model subnodes não
  recebem automaticamente todas as configurações comuns.
- Mantém compatibilidade com os antigos campos `model*` salvos pelas versões
  anteriores do community node.
- Confirma que o n8n 2.2.5 continua usando suas Settings nativas, sem campos
  duplicados no formulário.
- Amplia a suíte para 57 testes.

## 1.0.22 — 2026-07-28

- Corrige `Fail Workflow if Reporter Fails`: falhas do Usage Reporter agora
  interrompem a execução quando a opção estrita está ativa.
- Garante que uma falha de telemetria após uma resposta bem-sucedida não repita
  a chamada da LLM nem gere cobrança duplicada.
- Amplia a suíte para 55 testes, incluindo reporter opcional sem conexão,
  privacidade do prompt/output, OpenAI-compatible e thoughts ocultos no Agent.
- Valida os manifests reais do n8n 2.2.5, n8n-core 2.2.3 e
  `@n8n/n8n-nodes-langchain` 2.2.3.
- Executa o pipeline do GitLab em Node.js 20.19, 22 e 24.
- Adiciona inspeção do `.tgz` para impedir fontes, testes, `node_modules` ou
  arquivos potencialmente sensíveis no artifact.

## 1.0.21 — 2026-07-28

- Renomeia o campo visível para `Include Token Usage in Output`.
- Remove da interface a associação exclusiva com o AI Agent, já que o Chat
  Model também pode ser conectado a outros nodes compatíveis.
- Mantém o identificador interno anterior para não quebrar workflows salvos.
- Mantém 50 testes aprovados.

## 1.0.20 — 2026-07-28

- Agrupa toda a configuração do reporter em uma única opção `Usage Reporter`.
- Mantém `Enable Usage Reporter` como chave principal dentro do grupo.
- Mostra Node Label, Input Text Mode/Label, Include Output Text e política de
  erro apenas como subopções quando a chave estiver ativada.
- Preserva a leitura dos formatos salvos nas versões 1.0.17, 1.0.18 e 1.0.19.
- Mantém 50 testes aprovados, incluindo compatibilidade com n8n 2.2.5.

## 1.0.19 — 2026-07-28

- Move `System Message`, `Include Token Usage in AI Agent Output` e
  `Enable Usage Reporter` para dentro de `Options`.
- Mantém essas configurações totalmente opcionais nos provedores Gemini e
  OpenAI-compatible.
- Recolhe também Node Label, privacidade do prompt, output text e política de
  erro do Usage Reporter dentro de `Options`.
- Mantém compatibilidade com workflows salvos nas versões 1.0.17 e 1.0.18.
- Valida o novo layout e o comportamento com 50 testes.

## 1.0.18 — 2026-07-28

- Adiciona `Include Token Usage in AI Agent Output` para controlar a exposição
  de tokens no resultado do Agent sem desativar a captura interna.
- Mantém o envio de tokens ao `Usage Reporter` mesmo quando os metadados estão
  ocultos no output do AI Agent.
- Adiciona `Enable Usage Reporter`; o conector de AI Tool só aparece quando a
  opção é ativada, mantendo o Chat Model circular quando desligada.
- Move todas as opções de Usage Reporting para o final da configuração.
- Adiciona `System Message`, combinado depois das instruções de sistema
  recebidas do AI Agent ou de outro node pai.
- Amplia a suíte para 50 testes.

## 1.0.17 — 2026-07-27

- Adiciona a entrada opcional `Usage Reporter` para executar uma AI Tool de
  telemetria após cada chamada bem-sucedida da LLM.
- Envia tokens de input, input sem cache, output, cache, thoughts, tool use,
  overhead e total, além de contexto do workflow e metadados brutos.
- Permite usar um rótulo fixo como `RAG` ou enviar o prompt real.
- Mantém falhas do reporter não bloqueantes por padrão.
- Valida reporting em chamadas normais, streaming e execuções concorrentes.
- Amplia a suíte para 48 testes.

## 1.0.16 — 2026-07-27

- Faz `Include Thoughts` controlar explicitamente toda exposição dos resumos de
  pensamento.
- Mantém thoughts ocultos por padrão no Chat Model, tracing e output do AI
  Agent, mesmo quando Thinking Level ou Thinking Budget estiver configurado.
- Preserva `thoughtsTokens` nas métricas de uso sem revelar o conteúdo do
  pensamento.
- Amplia a suíte para 44 testes.

## 1.0.15 — 2026-07-27

- Converte JSON de Structured Output em campos reais no output do AI Agent.
- Mantém `generation.text` como string para compatibilidade com LangChain.
- Adiciona `structuredOutput` separado ao tracing do Chat Model.
- Preserva o contrato `output` do Chat Trigger quando o schema usa outro nome,
  como `message`.
- Impede prototype pollution ao promover campos estruturados.
- Amplia a suíte para 42 testes.

## 1.0.14 — 2026-07-27

- Prepara o projeto para versionamento e empacotamento pelo GitLab.
- Adiciona pipeline de CI para build, 38 testes e geração do pacote `.tgz`.
- Documenta instalação manual, instalação direta do GitLab e uso em Docker.
- Mantém compatibilidade testada com n8n 2.2.5 e n8n 2.x atual.
- Normaliza erros de API, rede, timeout, schema, safety e ferramentas.
- Implementa retry seletivo para erros transitórios.
- Expõe thoughts disponíveis, consumo detalhado de tokens e metadados no AI Agent.
- Adiciona Structured Output Schema opcional.

## 1.0.13

- Adiciona tratamento detalhado de erros e proteção de dados sensíveis.
- Adiciona Settings equivalentes a Retry On Fail, Always Output Data, Execute
  Once e On Error.

## 1.0.12

- Adiciona Structured Output Schema e melhorias de thoughts e token usage.
- Preserva tool call IDs e thought signatures em agentes com múltiplas tools.

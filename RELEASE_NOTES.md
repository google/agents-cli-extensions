# Release notes

## [2.0.0a2] - 2026-12-22

- Raise the contract tests' `google-agents-cli` floor to the 2.0 alphas (`>=2.0.0a1`), so this release is tested
  against `google-agents-cli` 2.0.0a2 instead of 1.x. The extensions themselves still accept
  `google-agents-cli>=1.14`.

## [2.0.0a1] - 2026-12-18

- Add `agents-cli` 2.0 compatibility across the Claude and LangChain extensions
  while keeping 1.x fallback support:
  - Read `.agents-cli/manifest.yaml` and `.agents-cli/deployment_metadata.json`
    (falling back to legacy root files) in `publish gemini`, LangChain's
    `eval generate`, and Claude's load test.
  - Accept `--timeout`, `--retries`, and `--format` on `eval generate` so
    `agents-cli eval run` works with 2.0 flags.
  - Remove the `eval.dataset` and `eval.optimize` overrides so `agents-cli` 2.0
    handles ADK-only eval commands natively without command-group override
    warnings.
  - Update READMEs, `AGENTS.md`, and shipped extension skills for 2.0 commands
    and flags (`--template`, `uv sync`, `agents-cli extension sync`,
    `agents-cli eval run`, and `agents-cli observability enable`).
- Claude: Honor `BQ_ANALYTICS=off` (and `false`, `0`, `no`) in BigQuery Agent
  Analytics so disabling analytics at deploy time keeps the writer off even
  when `BQ_ANALYTICS_DATASET_ID` is set.

## [1.18.0] - 2026-12-17

- Claude: Serve the REST API of ADK's `api_server`, so
  `agents-cli run --url <server> --mode adk --app-name app`,
  `agents-cli aqua attach`, and other ADK clients work against a Claude agent
  (`/run_live` is not served, and sessions cannot be created with `events`).
  With `--session-type cloud_sql`, REST sessions and turn events persist in
  Cloud SQL across restarts and instances.
- Claude: Align `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` with ADK's
  four modes (`NO_CONTENT`, `SPAN_ONLY`, `EVENT_ONLY`, `SPAN_AND_EVENT`), and
  disable completion-hook uploads when
  `GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY=false` or
  `OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK=none`.
- Claude: Propagate W3C `traceparent` on outbound Vertex AI, MCP, and
  `remote_agent` A2A calls so egress Agent Gateway and Model Armor spans appear
  in the Agent Runtime Security tab.
- Claude: Fix an intermittent startup race in BigQuery Agent Analytics
  (`--bq-analytics`) where some `v_*` views failed to create, and align
  recorded tool metadata and response formatting with ADK and AQuA.

## [1.17.0] - 2026-12-02

- Claude: Export `gen_ai.invoke_workflow.duration` for top-level turns and set
  OTel `service.name` to the Agent Engine ID when `OTEL_SERVICE_NAME` is unset,
  so the Agent Engine Overview dashboard's workflow latency, workflow QPS, P95
  latency, and other OTel metric charts populate out of the box.

## [1.16.0] - 2026-11-24

- Claude: Add `agent_platform_sessions` as a `--session-type` option alongside
  `cloud_sql` and `in_memory` (rendered to `SESSION_TYPE` in
  `app/app_utils/settings.py` and overridable via the `SESSION_TYPE`
  environment variable). With `agent_platform_sessions`, conversations survive
  instance restarts and redeploys, `:query` serves `async_create_session`,
  `async_get_session`, `async_list_sessions` and `async_delete_session`, and
  the Google Cloud console playground and Sessions view work on Agent Runtime.
- Claude: List both local (`--session-id`, `-v`/`--verbose`) and remote
  (`--url`, `--mode`) flags in `agents-cli run --help` and `agents-cli run -h`
  instead of showing only the generic extension wrapper description.

## [1.15.0] - 2026-11-18

- LangChain: Pass `--session-type cloud_sql` to `agents-cli create` or
  `scaffold enhance` on Cloud Run or GKE to persist thread checkpoints
  (`AsyncPostgresSaver`) and cross-thread long-term store items
  (`AsyncPostgresStore`) in Cloud SQL for PostgreSQL. When database
  credentials are unset, the agent falls back to `InMemorySaver` and
  `InMemoryStore`.

## [1.14.2] - 2026-11-16

- Claude: Pass `--memory-bank` to `agents-cli create` to give the agent
  long-term memory of each user in Vertex AI Memory Bank, which works the way
  ADK's does. The agent recalls the user's memories at the start of each turn,
  learns from each finished turn, and can call a `search_memory` tool. Needs
  `agents-cli` 1.14.0 or later.
  - Memory is per user. For A2A callers without authentication, it lasts one
    conversation, as in ADK.
  - With `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` on, the agent
    records the system prompt the model got, recalled memories included, as
    `gen_ai.system_instructions` on the turn span.
- Claude: Model calls send
  `x-goog-api-client: agents-cli-app/<version>+claude-agent-sdk`, so Google can
  count usage from agents-cli projects. Set `DO_NOT_TRACK=1` or
  `AGENTS_CLI_TELEMETRY=0` to turn it off; your own `ANTHROPIC_CUSTOM_HEADERS`
  are always sent.
- Claude: New projects get a `.env` with the Google Cloud project, location and
  Claude region (`CLOUD_ML_REGION`) defaults.


## [0.1.0] - 2026-11-10

Initial release. The extensions previously shipped in [google/agents-cli](https://github.com/google/agents-cli) under `extensions/` move to this repository under `core/`. The code matches `agents-cli` v1.13.0.

### Extensions

- **Claude** (experimental): scaffolds, runs, evaluates and deploys Claude Agent SDK agents on Claude on Gemini platform, served over A2A. Deploys to `cloud_run` or `agent_runtime`.
- **Langchain** (experimental): scaffolds, runs, evaluates and deploys LangChain agents, LangGraph graphs and Deep Agents, served over A2A. Deploys to `cloud_run` or `gke`; `agent_runtime` has reduced functionality.

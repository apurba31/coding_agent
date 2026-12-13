# Mini Code Agent

Mini Code Agent is an educational, local-first coding assistant. It indexes a
repository, finds relevant code with keyword and semantic search, navigates
symbols, and answers questions through a configured language-model provider.
Interactive chat can also read files, inspect Git state, and—when explicitly
enabled—write repository files or run bounded commands.

The project is designed to make the subsystems of a coding agent understandable:
repository scanning, syntax parsing, chunking, embeddings, vector storage,
retrieval, planning, tool calls, conversation memory, and observability.

## Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Provider configuration](#provider-configuration)
- [Quick start](#quick-start)
- [CLI reference](#cli-reference)
- [Chat tools](#chat-tools)
- [Safety notes](#safety-notes)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Tests and quality checks](#tests-and-quality-checks)
- [Configuration reference](#configuration-reference)
- [Limitations](#limitations)

## Features

- Incremental repository indexing with SHA-256 file manifests and deletion cleanup.
- Tree-sitter parsing and syntax-aware code chunks.
- Local Sentence Transformers embeddings, stored in LanceDB.
- Hybrid retrieval that combines BM25 keyword search and semantic vector search,
  with configurable score fusion.
- AST-backed definition and symbol lookup, plus lexical whole-identifier
  reference search.
- Interactive chat, persistent conversation history, and SQLite-backed
  LangGraph checkpoints.
- A deterministic planner that routes requests to direct answers, repository
  retrieval, or explicitly permitted tools.
- Groq and NVIDIA NIM language-model providers through compatible chat APIs.
- Optional multi-agent research and answer synthesis.
- Repository-local task skills loaded from `.agents/skills`, `.github/skills`, or `.claude/skills`.
- Read-only local change review and managed Git worktrees for isolated task checkouts.
- Opt-in repository-configured before/after tool lifecycle hooks.
- Durable goal records with conversation resume and cross-task project notes.
- Markdown-configured specialist profiles with tool allowlists.
- Explicit review autofix using a Git-validated unified patch.
- Local issue-to-worktree and pull-request draft workflow; no remote PR is created.
- Loopback-only browser verification (optional Playwright dependency).
- Local time and file-change jobs, plus deterministic JSONL eval scoring and transcript replay.
- Optional Model Context Protocol (MCP) stdio servers.
- Per-process timings, counters, token metrics, and retrieval/tool observations.
- Command-line tools for indexing, searching, repository inspection, and chat.

The scanner recognizes source files including Python, Java, JavaScript,
TypeScript, Go, and Rust. AST chunking and symbol navigation are implemented
for Python, Java, JavaScript, and TypeScript. Other recognized files may be
included in repository inventory, but do not necessarily produce code chunks
or AST navigation results.

## Requirements

- Python 3.12 or newer.
- Git is optional for scanning and indexing. Git-backed chat tools require a
  Git working tree.
- A Groq or NVIDIA NIM API key for live chat.
- Internet access the first time the configured Sentence Transformers model is
  downloaded. Embeddings then run locally by default on CPU.

The model, vector index, conversation data, and graph checkpoints are stored
locally. Do not commit `.env` or other credentials.

## Installation

From the repository root, create and activate a virtual environment.

### Windows PowerShell

```powershell
Set-Location D:\coding_agent
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

### macOS or Linux

```bash
cd /path/to/coding_agent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
cp -n .env.example .env
```

The editable install creates the `mini-agent` command and installs the project
dependencies plus development tools. If you only need to run the application,
install with `pip install -e .` instead of `pip install -e ".[dev]"`.

## Provider configuration

Edit `.env` and configure the provider you intend to use. The API key value
belongs only in your local `.env`; never paste it into source code, chat logs,
or a commit.

### Groq

```dotenv
MINI_AGENT_LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-api-key
# Optional. The application supplies a default if omitted.
# MINI_AGENT_LLM_MODEL=your-groq-model
```

### NVIDIA NIM

```dotenv
MINI_AGENT_LLM_PROVIDER=nvidia
NVIDIA_API_KEY=your-nvidia-api-key
NVIDIA_MODEL=your-nvidia-model-id
# Optional; this is the default NVIDIA NIM OpenAI-compatible endpoint.
# NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
```

The chat command loads `.env` when it starts. Provider and model may also be
selected with `--provider` and `--model`; these command-line options take
precedence over the corresponding defaults.

## Quick start

Index a repository before using semantic search or chat. Replace the sample path
with the repository you want to explore.

### Windows PowerShell

```powershell
$repo = "D:\coding_agent\tests\fixtures\sample_repo"
$db = "$env:TEMP\mini-agent-sample-index"

mini-agent index $repo --db-path $db
mini-agent inspect $repo --db-path $db
mini-agent search "Where is the user service implemented?" --repo $repo --db-path $db
mini-agent chat --repo $repo --db-path $db
```

### macOS or Linux

```bash
repo=/path/to/coding_agent/tests/fixtures/sample_repo
db=/tmp/mini-agent-sample-index

mini-agent index "$repo" --db-path "$db"
mini-agent inspect "$repo" --db-path "$db"
mini-agent search "Where is the user service implemented?" --repo "$repo" --db-path "$db"
mini-agent chat --repo "$repo" --db-path "$db"
```

At the interactive `You:` prompt, enter a question or task. Use `/exit` or
`/quit` to end the chat. Chat is read-only by default. To allow edits, start
chat with `--allow-write`; see [Chat tools](#chat-tools) and
[Safety notes](#safety-notes).

If the command is not on `PATH`, run the installed script directly:

```powershell
.\.venv\Scripts\mini-agent.exe --help
```

```bash
.venv/bin/mini-agent --help
```

## CLI reference

Run `mini-agent --help` or `mini-agent <command> --help` for the live option
list.

| Command | Purpose |
| --- | --- |
| `mini-agent index [REPO]` | Incrementally scan, parse, embed, and index a repository. The repository can also be supplied with `--repo`. |
| `mini-agent reindex [REPO]` | Rebuild the vector index from scratch. |
| `mini-agent inspect [REPO]` | List repository files and show index-manifest status. |
| `mini-agent stats [REPO]` | Report file/language, chunk, vector, manifest, and current-process metric counts. |
| `mini-agent search QUERY` | Run hybrid keyword and semantic search and display ranked chunks. |
| `mini-agent review` | Review tracked working-tree changes against `HEAD` (or `--base`) without editing files. |
| `mini-agent goal create/list/show/status` | Persist goals, criteria, progress, and resumable conversation links under `.mini-agent/`. |
| `mini-agent worktree create/list/remove` | Create and manage isolated Git worktrees beside a repository. |
| `mini-agent pr-draft ISSUE.md` | Create an issue worktree, resumable coding goal, and Markdown PR draft. |
| `mini-agent agents` / `chat --agent NAME` | List or use a profile from `.agents/agents/NAME.md`. |
| `mini-agent automation add/run-due` | Store and inspect local scheduled or file-change jobs. |
| `mini-agent browser-check URL` | Capture local UI evidence from localhost with optional Playwright. |
| `mini-agent eval CASES.jsonl` | Run agent evaluations with `--run`, or score saved answers using `--answers`. |
| `mini-agent replay ID` | Print a transcript, or rerun user turns using `--rerun`. |
| `mini-agent find-definition SYMBOL` | Find AST-indexed definitions by exact or qualified name. |
| `mini-agent find-references SYMBOL` | Find whole-identifier occurrences in supported source files. |
| `mini-agent search-symbols QUERY` | Search AST-indexed functions, methods, classes, and interfaces. |
| `mini-agent chat` | Start an interactive repository chat session. |

### Indexing options

Indexing is incremental by default: unchanged files are skipped, changed files
are re-embedded, and chunks for deleted files are removed.

```powershell
mini-agent index D:\path\to\repo
mini-agent index --repo D:\path\to\repo --overwrite
mini-agent index D:\path\to\repo --watch
mini-agent reindex D:\path\to\repo
```

- `--overwrite` replaces the existing index during an `index` run.
- `--watch` keeps watching supported source-file changes until interrupted
  with Ctrl+C.
- `reindex` forces a full rebuild.
- `--db-path PATH` selects a vector database location. The default is
  `.mini-agent/lancedb`.

### Search and navigation examples

```powershell
mini-agent search "user lookup by id" --repo D:\path\to\repo
mini-agent find-definition UserService.find_user --repo D:\path\to\repo
mini-agent find-references find_user --repo D:\path\to\repo
mini-agent search-symbols "user service" --repo D:\path\to\repo
mini-agent review --repo D:\path\to\repo --base main
mini-agent worktree create issue-123 --repo D:\path\to\repo
mini-agent worktree list --repo D:\path\to\repo
mini-agent goal create "Add reliable retry support" --repo D:\path\to\repo --criterion "Tests pass"
mini-agent chat --repo D:\path\to\repo --goal-id GOAL_ID
mini-agent review --repo D:\path\to\repo --fix
mini-agent pr-draft .\issues\retry-support.md --repo D:\path\to\repo
mini-agent automation add "Review the nightly build" --due-at 2026-12-20T09:00:00+05:30 --repo D:\path\to\repo
mini-agent browser-check http://localhost:3000 --repo D:\path\to\repo
mini-agent eval .\evals\cases.jsonl --answers .\evals\answers.jsonl
mini-agent eval .\evals\cases.jsonl --run --repo D:\path\to\repo
mini-agent replay CONVERSATION_ID --memory-path .mini-agent\conversations
mini-agent replay CONVERSATION_ID --rerun --repo D:\path\to\repo
```

### Goals, specialists, and local workflows

Goals are saved under `.mini-agent/goals/`. A goal keeps its acceptance criteria,
turn-by-turn progress, and conversation ID, so the same conversation can be
resumed after closing the CLI:

```powershell
mini-agent goal create "Add retry support" --repo D:\path\to\repo --criterion "Tests pass"
mini-agent goal list --repo D:\path\to\repo
mini-agent chat --repo D:\path\to\repo --goal-id GOAL_ID --allow-write
```

Inside a goal chat, `/goal` shows saved progress, `/goal-pause` pauses it, and
`/goal-complete` marks it complete. Specialists are Markdown files in
`.agents/agents/`; optional frontmatter supports `description` and a comma
separated `tools` allowlist, followed by the specialist instructions:

```markdown
---
description: Reviews Python changes
tools: read_file, git_diff, search_code
---
Look for concrete correctness problems and cite relevant files.
```

Use `mini-agent chat --repo PATH --agent reviewer` to select that profile.
During chat, the agent can save and search repository notes with its project
memory tools; these notes are stored in `.mini-agent/project_memory.json`.

`mini-agent pr-draft ISSUE.md` creates a managed Git worktree, a resumable goal
with any Markdown checklist items as acceptance criteria, and a local draft
under `.mini-agent/pr-drafts/`. Continue in the worktree with the printed
`mini-agent chat --goal-id ... --allow-write` command. The draft has TODOs for
implementation summary and verification; no remote pull request is created.
`mini-agent review --fix` explicitly asks the model for a unified patch and
applies it only if `git apply --check` accepts it.

`mini-agent automation add PROMPT --due-at ISO_TIMESTAMP` records a one-shot
time job. Add `--on-change PATH` to trigger when a repository file changes.
`mini-agent automation run-due` checks and prints ready jobs for an operator.
Pass `--execute` to run them through the local agent; add `--allow-write` only
when those jobs should edit files. There is no background scheduler. Eval case
files are JSONL with at least a `prompt` field and optional `expected_contains`
strings. `eval --run` executes cases with the configured agent, while the
optional `--answers` JSONL file supplies one `prompt` and `answer` object per
case for deterministic substring scoring. `mini-agent replay ID` prints a
saved local transcript; `replay ID --rerun` re-executes its user turns and
shows the new answers beside the saved replies.

Search and chat use the vector index at `--db-path`; index the same repository
to that path first. Definition, symbol, and reference navigation work directly
from source parsing and do not load the embedding model.

### Chat options

```powershell
mini-agent chat --repo D:\path\to\repo
mini-agent chat --repo D:\path\to\repo --allow-write
mini-agent chat --repo D:\path\to\repo --allow-terminal
mini-agent chat --repo D:\path\to\repo --allow-terminal --allow-write
mini-agent chat --repo D:\path\to\repo --allow-hooks
mini-agent chat --repo D:\path\to\repo --multi-agent
mini-agent chat --repo D:\path\to\repo --provider nvidia --model your-model-id
mini-agent chat --repo D:\path\to\repo --conversation-id <id>
```

- `--repo` scopes repository operations to the selected directory.
- `--db-path` selects the index used for retrieval.
- `--memory-path` selects where conversation history is stored.
- `--conversation-id` resumes a saved conversation.
- `--allow-write` enables `write_file`; it is off by default.
- `--allow-terminal` enables `run_terminal`, `run_powershell`, and
  `run_tests`; all are off by default.
- `--allow-hooks` enables commands configured in `.mini-agent/hooks.json`.
- `--multi-agent` uses a researcher stage and a separate synthesis stage. It
  may make multiple sequential or parallel model requests.
- `--provider` accepts `groq` or `nvidia`; `--model` overrides the configured
  model.

## Chat tools

The default chat registers read-only repository tools. The planner decides
whether a request needs repository retrieval or tool access; for example, an
explicit “read this file” or “add a line to this file” request is routed toward
tools. Merely mentioning a repository does not automatically grant write or
terminal access.

| Tool | Enabled by | What it does |
| --- | --- | --- |
| `read_file` | Default | Reads a UTF-8 repository file. Secret paths and paths outside the selected repository are rejected. |
| `system_info` | Default | Shows OS, architecture, Python version and host command shell. |
| `check_commands` | Default | Checks up to 20 space-separated executable names without running them. |
| `find_files` | Default | Finds files recursively by case-sensitive filename glob, up to 200 matches. |
| `read_lines` | Default | Reads an inclusive range of up to 200 numbered lines, starting at line 1 or later. |
| `list_directory` | Default | Lists entries in a repository directory and omits secret files. |
| `search_code` | Default | Searches indexed code using hybrid keyword and semantic retrieval. |
| `find_definition` | Default | Finds a definition by symbol or qualified name using the AST navigation index. |
| `find_references` | Default | Finds whole-identifier source-line occurrences; results are lexical rather than compiler/LSP accurate. |
| `search_symbols` | Default | Searches AST-indexed functions, methods, classes, and interfaces. |
| `git_status` | Default | Reads Git working-tree status through GitPython. |
| `git_diff` | Default | Reads staged and unstaged diffs; it does not change the working tree. |
| `git_log` | Default | Shows up to 50 recent commit summaries (10 by default). |
| `git_branches` | Default | Lists local branches and marks the current branch. |
| Repository skills | Matching task | Loads up to three matching `SKILL.md` workflows and prints their names before the answer. |
| `write_file` | `--allow-write` | Writes complete UTF-8 content to a path inside the selected repository. Secret files are blocked. |
| `run_terminal` | `--allow-terminal` | Runs one command using the operating system's default shell (`cmd` on Windows, the default shell on macOS/Linux), from the selected repository root. |
| `run_powershell` | `--allow-terminal` | Runs one command with PowerShell 7 (`pwsh`) on Windows, macOS, or Linux. Windows PowerShell is used as a fallback on Windows. |
| `run_tests` | `--allow-terminal` | Runs pytest for a selected repository-relative test file or directory; defaults to `tests`. |
| `mcp_<server>_<tool>` | MCP server configured | Makes a tool advertised by a configured MCP stdio server available to the chat agent. |

Built-in file tools resolve paths against the `--repo` root. To let the agent
edit a project, set `--repo` to that project and explicitly pass
`--allow-write`. For example:

```powershell
mini-agent chat --repo D:\my-project --allow-write
```

For terminal access, explicitly opt in when starting chat:

```powershell
mini-agent chat --repo D:\my-project --allow-terminal
```

The host-shell tool runs commands for the current operating system. For example,
it can invoke `git status --short` or `python -m pytest tests -q`. The PowerShell
tool runs a PowerShell command such as `Get-Location`; PowerShell 7 (`pwsh`) is
available across Windows, macOS, and Linux when installed. Both tools execute
from the selected repository root and share command-pattern checks, timeouts,
and output limits. Command chaining, pipes, redirects, and environment
expansion are rejected.

The agent's dedicated Git tools are read-only: they report status, diffs,
recent commit summaries, and local branches. They do not stage, commit, reset,
push, or otherwise change Git state.

The agent receives only the tools enabled for that session. Tool results are
logged; the application should not claim a file was changed unless
`write_file` returns successfully.

### MCP servers

MCP server definitions are read from `MINI_AGENT_MCP_SERVERS` as JSON. Each
server entry specifies a local command, optional arguments, and an optional
explicit environment:

```dotenv
MINI_AGENT_MCP_SERVERS={"filesystem":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","D:/my-project"]}}
```

The MCP Python SDK is only needed when MCP servers are configured. Install the
optional dependency into the active environment with:

```powershell
python -m pip install -e ".[mcp]"
```

MCP server processes and their tools are external to this project's built-in
repository tools; configure only servers you trust. Their descriptions and
results are treated as untrusted content by the agent.

Install browser support separately with `python -m pip install -e ".[browser]"`
and install Playwright's Chromium browser. Browser navigation and subrequests
are restricted to localhost/loopback URLs.

Local automation records due work and prints it from `automation run-due`; it
does not install a background service or execute prompts without an operator.
Issue-to-PR drafts are Markdown files under `.mini-agent/pr-drafts/`; the
workflow does not contact GitHub. Review autofix is opt-in with `review --fix`
and applies only a patch accepted by `git apply --check`.

## Safety notes

- Chat starts with file writing and terminal execution disabled. Opt in using
  `--allow-write` and/or `--allow-terminal` only when appropriate.
- The built-in filesystem policy rejects paths outside the selected repository
  and blocks common credential file names and key/certificate suffixes.
- Repository scanning also skips common generated directories, binary files,
  secret files, and basic `.gitignore` matches.
- Terminal tools have timeout/output limits and reject common shell
  metacharacters and destructive-command patterns, but they are **not an
  operating-system sandbox**. Commands can still have side effects. Do not give
  them access to an untrusted repository or rely on them as a security boundary.
- MCP servers run as local processes and have their own permissions. The
  repository path restrictions of built-in file tools do not sandbox MCP
  servers.
- Keep API keys in `.env`; the repository scanner and built-in file tools block
  `.env` from indexing/reading.

## How it works

```text
Repository
   |
   v
Scanner --> parser --> syntax-aware chunks --> local embeddings
   |                                             |
   |                                             v
   +------------------------------------------> LanceDB
                                                 |
User prompt --> deterministic planner --> direct / retrieve / tool route
                                           |         |
                                           |         +--> repository tools
                                           v
                                  BM25 + vector search
                                           |
                                           v
                                  prompt + conversation
                                           |
                                           v
                                  Groq or NVIDIA NIM
                                           |
                                           v
                                  answer / tool cycle
```

1. **Scan:** Walks the selected repository, identifies files, calculates hashes,
   honors common ignore rules, and filters secrets and binary files.
2. **Parse and chunk:** Tree-sitter syntax trees are used to extract code
   chunks and symbols for supported languages.
3. **Embed and store:** Sentence Transformers encodes chunks locally; LanceDB
   stores their vectors and metadata. A manifest tracks file hashes for
   incremental indexing.
4. **Plan:** A small deterministic planner routes a request to a direct answer,
   retrieval, or tool-enabled path. Tool execution is gated by this plan as
   well as by session options.
5. **Retrieve:** BM25 keyword search and vector similarity search contribute
   candidates to hybrid retrieval; optional score fusion reranking can refine
   the order.
6. **Answer and tools:** A configured provider receives the prompt and
   available tool schemas. The bounded executor processes structured tool calls
   and returns results to the model.
7. **Persist and measure:** Conversations and LangGraph checkpoints are stored
   locally. Runtime metrics are collected in memory for the current process.

## Project structure

```text
src/coding_agent/
├── agent/          # Executor, prompts, LangGraph routing, multi-agent handoff
├── chunker/        # Syntax-aware code chunk models and chunking
├── embedding/      # Sentence Transformers and test/mock embeddings
├── harness/        # Development and test harness utilities
├── indexing/       # Index pipeline, incremental manifest, watch support
├── llm/            # Provider clients, caching, and stream collection
├── memory/         # Conversation models and local persistence
├── models/         # Repository, file, and language models
├── navigation/     # Definition, symbol, and reference lookup
├── observability/  # Timings, counters, and distributions
├── parser/         # Tree-sitter grammar loading and parsing
├── planner/        # Direct/retrieve/tool routing
├── prompt/         # Prompt utilities
├── reranker/       # Search score fusion/reranking
├── scanner/        # Repository walking and ignore handling
├── search/         # BM25, semantic, and hybrid retrieval
├── security/       # Repository path, secret, and command policies
├── skills/         # Repository-local task workflow discovery and selection
├── tools/          # Filesystem, Git, terminal, MCP, registry and schemas
├── utils/          # Shared helpers
└── vectordb/       # LanceDB client and chunk schema

tests/
├── agent/          # Agent orchestration and workflow tests
├── fixtures/       # Small sample repositories
├── integration/    # Offline end-to-end coverage
├── indexing/       # Index pipeline tests
├── llm/            # Provider adapter and streaming tests
├── navigation/     # Symbol and reference tests
├── planner/        # Routing and tool-gating tests
└── ...             # Other subsystem tests
```

## Tests and quality checks

Install the development dependencies with `pip install -e ".[dev]"`, then run:

```powershell
python -m pytest -q
ruff check .
ruff format --check .
```

On macOS or Linux, the same commands work in the activated virtual environment.
Integration tests are offline and use mock embeddings and a fake LLM:

```powershell
python -m pytest -m integration -q
```

Tests requiring a live language model or a real embedding model are marked
separately. Do not run them unless their credentials/network/model requirements
are available.

## Configuration reference

`AgentConfig` reads `MINI_AGENT_`-prefixed settings from environment variables
and `.env`. Chat also reads provider-specific API-key variables.

| Setting | Default | Purpose |
| --- | --- | --- |
| `MINI_AGENT_LLM_PROVIDER` | `groq` | Provider: `groq` or `nvidia`. |
| `MINI_AGENT_LLM_MODEL` | Provider default | Optional model override. |
| `MINI_AGENT_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local sentence embedding model. |
| `MINI_AGENT_EMBEDDING_DEVICE` | `cpu` | Embedding device, for example `cpu` or a supported accelerator. |
| `MINI_AGENT_EMBEDDING_BATCH_SIZE` | `32` | Batch size for local embeddings. |
| `MINI_AGENT_USE_RERANKER` | `true` | Enable the configured score-fusion reranker. |
| `MINI_AGENT_RERANK_ALPHA` | `0.7` | Score-fusion parameter. |
| `MINI_AGENT_TERMINAL_TIMEOUT_SECONDS` | `15` | Maximum terminal command duration. |
| `MINI_AGENT_TERMINAL_MAX_OUTPUT_BYTES` | `32000` | Maximum captured command output. |
| `MINI_AGENT_MCP_SERVERS` | `{}` | JSON map of local stdio MCP server configurations. |

Chat flags such as `--repo`, `--db-path`, and `--memory-path` let a user select
paths for a particular command without changing these settings.

See [Repository skills](docs/skills.md) for the `SKILL.md` format and supported
locations.
See [Tool lifecycle hooks](docs/hooks.md) for hook configuration and behavior.

## Limitations

- AST chunking and navigation currently support Python, Java, JavaScript, and
  TypeScript; scanner language recognition is broader than AST feature support.
- Reference search is lexical and whole-identifier based. It is not
  compiler-aware and may include comments or strings.
- Indexing source is limited to the supported file types and repositories can
  contain ignored, binary, or unsupported files.
- The planner uses deterministic heuristics. It may route an ambiguous request
  imperfectly; explicitly describe whether you want a file read, search, or
  edit.
- The terminal denylist is intentionally conservative and is not a complete
  shell security mechanism.
- Metrics are process-local and are not persisted between CLI invocations.
- Multi-agent mode can use more model calls and incur additional latency or
  provider usage.
- MCP support depends on a separately installed MCP SDK and trusted local
  servers.

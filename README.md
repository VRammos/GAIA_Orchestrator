<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:EA580C,100:FB923C&height=190&section=header&text=GAIA%20ORCHESTRATOR&fontSize=48&fontColor=FFFFFF&fontAlignY=38&desc=Local%20Multi-Agent%20AI%20Ecosystem%20%E2%80%A2%20Bionic%20%E2%80%A2%20Hybrid%20RAG%20%E2%80%A2%20Security%20Sandboxing&descAlignY=62&descSize=16" width="100%" alt="GAIA Orchestrator Banner" />

<a href="https://github.com/VRammos/GAIA_Orchestrator">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=17&pause=1200&color=FF6B00&center=true&vCenter=true&width=720&lines=Local%20Bionic%20Multi-Agent%20Fleet;GAIA%20Router%20%2B%206%20Specialists%20%2B%20ELEUTHIA%2FARTEMIS;SQLite%20Hybrid%20RAG%20%2B%20Docker%20Sandboxing;Web%20UI%2C%20HADES%20Lab%20%26%20Scoped%20Security%20Auditing" alt="Typing SVG" />
</a>

<br/>

![Python](https://img.shields.io/badge/Python-3.11+-EA580C?style=for-the-badge&logo=python&logoColor=white)
![Bionic](https://img.shields.io/badge/Bionic-Local_API-F97316?style=for-the-badge&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Web_UI-FF6B00?style=for-the-badge&logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-FTS_RAG-EA580C?style=for-the-badge&logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Sandbox-C2410C?style=for-the-badge&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-GPLv3-FB923C?style=for-the-badge)

<br/>

[![Screenshots](https://img.shields.io/badge/%F0%9F%96%BC%EF%B8%8F_Screenshots-FF6B00?style=flat-square)](#screenshots)
[![Architecture](https://img.shields.io/badge/%E2%9A%99%EF%B8%8F_Architecture-F97316?style=flat-square)](#system-architecture)
[![Agents](https://img.shields.io/badge/%F0%9F%A4%96_Agents-EA580C?style=flat-square)](#the-agent-fleet)
[![Security](https://img.shields.io/badge/%F0%9F%9B%A1%EF%B8%8F_Security-C2410C?style=flat-square)](#security--sandboxing)
[![Quick Start](https://img.shields.io/badge/%F0%9F%9A%80_Quick_Start-FB923C?style=flat-square)](#quick-start)

</div>

<br/>

**Project GAIA** (`GAIA_Orchestrator`) is a local, autonomous **multi-agent orchestration system** that routes requests through a fleet of specialized AI agents running against a **local Bionic** API server (`http://localhost:1235`). It combines router-first orchestration, hybrid SQLite RAG memory, CPU-based semantic embeddings, isolated Docker/subprocess sandboxing, and a local FastAPI web console with approval-gated security workflows.

> **Why the name?** This project is a fun nod to **Project Zero Dawn** from *Horizon Zero Dawn* — one of my favorite game universes and stories. Nothing apocalyptic here, just a central `GAIA` router delegating tasks to specialized subfunctions instead of cramming everything into a single prompt.

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## Screenshots

### Chat Console & Multi-Agent Routing
Select `@agent` chips manually (up to 3 unique agents), drag UTF-8 files onto the composer, toggle `ELEUTHIA` databases, switch RAG/sandbox modes, and monitor live `BIONIC` status, memory counts, and inline `ARTEMIS` verification logs.

![Project GAIA Chat Console](docs/screenshots/chat-ui.png)

### Quick Sandbox & Scoped Web Checks
Run authorized passive recon or scoped checks against target URLs, inspect findings, isolate engagement memory into a dedicated `pentest_<target>.db`, and review recent runs stored locally.

![Quick Sandbox and Scoped Web Check](docs/screenshots/quick-sandbox.png)

### HADES Multi-Domain Planner & Approval Queue
Queue security review plans across domains (such as `web_api`), attach optional prior run context or read-only Arena targets, and require explicit card approval before `HADES` executes anything.

![HADES Multi-Domain Planner and Approval Queue](docs/screenshots/hades-planner.png)

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## System Architecture

Requests enter through the **CLI REPL** (`orchestrator.py`) or **Web UI** (`web_ui.py`), are classified by **GAIA** (`core/router.py` + `orchestrator.py`), and are routed to **any specialist in any order** (up to 3 explicit `@agent` tags, or chained pipelines). `HADES` is one peer specialist among the rest—not a mandatory final stage—and can run standalone, early in a chain, or via `APOLLO` delegation.

All specialists share context through **ELEUTHIA** (SQLite + FTS) backed by **ARTEMIS** CPU-only embeddings (`memory_pkg/`). Isolated execution (`sandbox.py`, `web_sandbox.py`, `web_checks.py`) and approval-gated security checks (`action_broker.py`) live in `security/`.

```text
+-----------------------------------------------------------------------------+
|                      USER REQUEST  (CLI REPL / Web UI)                      |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|               GAIA ROUTER  (core/router.py + orchestrator.py)               |
|  - Classifies intent & sequences peers in any order (max 3 explicit)        |
|  - RAG: off / fts / hybrid         Sandbox: off / auto / docker / sub       |
|  - APOLLO delegation loop via [CONSULT_SPECIALIST: ...] tags                |
+------+-------------+-------------+-------------+-------------+--------------+
       |             |             |             |             |
       v             v             v             v             v
+----------+  +----------+  +----------+  +----------+  +----------+  +----------+
| ELISABET |  |HEPHAESTUS|  | MINERVA  |  |  APOLLO  |  |  HADES   |  | POSEIDON |
|  Specs   |  |   Code   |  |  Review  |  |  Tutor   |  |Sec/Audit |  | Storage  |
+----+-----+  +----+-----+  +----+-----+  +----+-----+  +----+-----+  +----+-----+
     |             |             |             |             |             |
     +-------------+-------------+------+------+-------------+-------------+
                                        |
                                        v
+-----------------------------------------------------------------------------+
|             ELEUTHIA RAG (SQLite + FTS)  <------>  ARTEMIS (CPU)            |
|  - Shared inter-agent cache & recall      - Offloaded CPU embeddings        |
|  - Per-engagement DB isolation            - Retry / verification hooks      |
+--------------------------------------+--------------------------------------+
                                       |
                       +---------------+---------------+
                       |                               |
                       v                               v
           +-----------------------+       +-----------------------+
           |   SANDBOX / WEB LAB   |       |     ACTION BROKER     |
           |  (security/sandbox*   |       | (security/action_     |
           |   & web_checks.py)    |       |  broker.py)           |
           +-----------------------+       +-----------------------+
```

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## Why Multi-Agent on 16 GB RAM/VRAM

Instead of trying to fit one giant generalist model into memory, Project GAIA trades single-model size for **specialist breadth under tight hardware budgets (16 GB RAM / VRAM)**:

* **Focused specialists over one monolith:** Smaller, tuned models per domain (`specs`, `code`, `review`, `tutoring`, `security`, `storage`) cover more ground than a single compromised checkpoint.
* **Sequential VRAM/RAM budgeting:** Models load on demand (with optional unload-after-turn, `q8_0` KV cache / `flashAttention` tuning on **Bionic**, and per-agent timeouts) so you don't pay the full fleet's memory cost at once.
* **CPU-offloaded embeddings:** `ARTEMIS` runs on CPU so GPU/unified memory stays available for active generation.
* **Cheaper re-checks via memory:** `ELEUTHIA` caches prior findings and handoffs so follow-up turns don't have to replay full context from scratch.

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## The Agent Fleet

Each agent has its own system prompt in `prompts/`, model assignment, sampling parameters, and timeout configured in `config.py`.

| Component | Role | Responsibility |
| :--- | :--- | :--- |
| **GAIA** | Router | Classifies incoming requests and orchestrates specialist routing |
| **ELISABET** | Spec Analyst | Breaks down requirements, critiques designs, and scopes plans |
| **HEPHAESTUS** | Code Generator | Writes, patches, and repairs implementation code |
| **MINERVA** | Code Reviewer | Reverse-engineers, reviews, and audits logic and edge cases |
| **APOLLO** | Tutor & Guide | Explains concepts and can delegate via `[CONSULT_SPECIALIST: ...]` |
| **HADES** | Security Specialist | Runs scoped audits, multi-domain planning, and sandbox verification |
| **POSEIDON** | Data / Storage | Handles storage-oriented and data-management tasks |
| **ELEUTHIA** | Memory Layer | SQLite + FTS knowledge base with switchable DB files per engagement |
| **ARTEMIS** | Embeddings & Verifier | CPU-only semantic embeddings (`hybrid` RAG) and automated retry loops |

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## Core Features

### Router-First Orchestration
* **Flexible Routing (`core/router.py`, `orchestrator.py`):** Let `GAIA` auto-route or explicitly select up to 3 unique `@agent` chips in the Web UI or CLI.
* **Single Source of Truth (`config.py`):** Per-agent model keys, temperatures, context settings, timeouts, and VRAM unload controls live in one place.
* **Bilingual UX:** Works cleanly with prompts in **English** or **PT-BR**.

### Hybrid RAG Memory (`ELEUTHIA` + `ARTEMIS`)
* **Switchable SQLite Databases:** Keep general memories in `eleuthia.db` or spin up an isolated `pentest_<target>.db` before working on sensitive or client-specific targets.
* **Three Recall Modes:** Toggle between `off`, `fts` (SQLite full-text search), and `hybrid` (FTS + CPU-only `ARTEMIS` semantic embeddings).

### Sandboxed Verification & `HADES Lab`
* **Isolated Execution (`security/sandbox.py`, `security/web_sandbox.py`):** Runs agent-generated code inside a non-root Docker container (`USER 10001`) or an isolated subprocess sandbox, with configurable `ARTEMIS` retry limits and `HEPHAESTUS` repair loops.
* **Approval-Gated Security Planning:** `HADES` proposes structured next steps in the Multi-Domain Planner queue and waits for explicit user approval before executing any queued card.
* **Action Broker (`security/action_broker.py`):** Provides built-in checks including secret scanning, IaC linting, YAML/JSON summaries, and APK/file inventory.

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## Security & Sandboxing

GAIA executes generated code and optional scoped web checks locally, so it is built around a **least-privilege, fail-closed** posture:

1. **Environment-Based Auth:** API tokens are read from `LM_API_TOKEN` in `core/llm_client.py` and `web_ui.py` rather than hardcoded in source files. Local `.env` files, databases (`memory/`), logs (`logs/`), and run outputs (`sandbox_runs/`) are git-ignored.
2. **Non-Root Sandboxing:** `HADES` executes untrusted code inside a non-root Docker user (`USER 10001`) or a bounded subprocess sandbox with probe/payload size limits.
3. **Human-in-the-Loop Execution:** Queued `HADES` test plans require explicit manual approval per card before execution.
4. **Local-Only LLM Traffic:** All model inference runs against your local **Bionic** server on `http://localhost:1235`. Outbound HTTP requests only occur when you explicitly trigger a scoped web check against an authorized target.

> **Note:** Scoped web checks and `HADES Lab` features are strictly for **authorized targets and isolated labs**. Always switch to a dedicated `ELEUTHIA` database (or set RAG to `off`) before inspecting sensitive engagement data.

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Target Hardware** | 16 GB RAM / VRAM (sequential model loading + CPU embeddings) |
| **Language** | Python 3.11+ |
| **LLM Serving** | Bionic local API (`http://localhost:1235`) |
| **HTTP Client** | `httpx` |
| **Web UI** | FastAPI + `uvicorn` |
| **RAG Memory** | SQLite + FTS (`ELEUTHIA`) |
| **Embeddings** | CPU-only embedder (`ARTEMIS`) |
| **Sandboxing** | Docker (non-root) / subprocess |
| **HTML Parsing** | `beautifulsoup4` |

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## Repository Structure

```text
GAIA_Orchestrator/
├── config.py                      # Models & agent profiles (edit here)
├── orchestrator.py                # Routing & orchestration core (CLI REPL)
├── web_ui.py                      # FastAPI/uvicorn Web UI backend
├── web_ui.html                    # Web UI frontend (Chat, Sandbox, HADES Lab)
├── core/
│   ├── __init__.py
│   ├── llm_client.py              # Bionic HTTP client (token via env var)
│   └── router.py                  # Request classification & explicit tag validation
├── memory_pkg/
│   ├── __init__.py
│   ├── eleuthia.py                # SQLite + FTS RAG memory layer
│   ├── eleuthia_index.py          # Memory indexing utilities
│   └── artemis.py                 # CPU-only embedding model & recall
├── security/
│   ├── __init__.py
│   ├── sandbox.py                 # Subprocess / Docker sandboxing
│   ├── web_sandbox.py             # Scoped web-check sandbox
│   ├── web_checks.py              # Scoped HTTP security checks
│   └── action_broker.py           # Task broker + secret/IaC/inventory checks
├── scripts/
│   ├── smoke_test_live.py         # Live connectivity smoke test
│   └── verify_artemis_offline.py  # Offline embedding verification check
├── prompts/                       # Per-agent system prompts
├── docker/                        # Container definitions for sandboxing
├── docs/screenshots/              # Web UI screenshots
├── logs/                          # Session & audit logs (git-ignored)
├── memory/                        # SQLite RAG databases (git-ignored)
└── sandbox_runs/                  # Sandbox output artifacts (git-ignored)
```

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## Quick Start

### Prerequisites
* **Python 3.11+**
* **16 GB RAM / VRAM recommended target** (with sequential model loading on **Bionic**)
* **Bionic** running its local API server on `http://localhost:1235`
* **Optional:** Docker Desktop for containerized `HADES` sandboxing
* Environment variable `LM_API_TOKEN` if your local server requires authentication

### 1. Install Dependencies

```bash
pip install httpx fastapi uvicorn beautifulsoup4
```

### 2. Configure API Token

```bash
# Linux / macOS
export LM_API_TOKEN="your-token-here"

# Windows PowerShell
$env:LM_API_TOKEN = "your-token-here"
```

### 3. Run the CLI Orchestrator

```bash
# Interactive REPL (:help for commands, exit to quit)
python orchestrator.py

# Example with Docker sandbox and hybrid RAG enabled
python orchestrator.py --sandbox docker --rag hybrid

# Single-shot prompt
python orchestrator.py --once
```

### 4. Run the Web UI

```bash
# Serves on http://127.0.0.1:8000
python web_ui.py
```

### 5. Sanity-Check Connectivity

```bash
python scripts/smoke_test_live.py
```

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## FAQ

<details>
<summary><b>Does GAIA send my prompts or code to the cloud?</b></summary>
<br>
By default, all LLM inference stays on <code>http://localhost:1235</code> via your local Bionic instance. The only outbound network requests happen if you explicitly run a scoped web check against a target URL you provide.
</details>

<details>
<summary><b>How do I add a new agent?</b></summary>
<br>
Add a model spec and agent profile in <code>config.py</code>, place the agent's system prompt inside <code>prompts/</code>, and register it in the <code>AGENTS</code> map so the router can classify and route to it.
</details>

<details>
<summary><b>Why does the first request take longer than follow-ups?</b></summary>
<br>
Models are loaded into VRAM on demand and warmed on first use. Turning on <i>Unload LLM after turn</i> frees VRAM between calls at the cost of reloading on the next turn.
</details>

<details>
<summary><b>Why is there a separate DB selector in the Web UI?</b></summary>
<br>
Switching from <code>eleuthia.db</code> to a dedicated database (for example, <code>pentest_client.db</code>) prevents findings or notes from one target or engagement from leaking into unrelated RAG recalls.
</details>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:EA580C,100:FB923C&height=3" width="100%" />

## License

Licensed under the **GNU General Public License v3.0 (GPLv3)** — see the [`LICENSE`](LICENSE) file for details.

## Disclaimer

> [!WARNING]
> **GAIA runs local AI agents that generate and execute code, including inside sandboxes and scoped security workflows.**
> Review agent outputs carefully, only target systems you are explicitly authorized to test, and avoid running untrusted scripts with elevated privileges.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:EA580C,100:FB923C&height=110&section=footer" width="100%" alt="GAIA Footer" />
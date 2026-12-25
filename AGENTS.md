# Agent Setup & Initialization Guide (`AGENTS.md`)

This repository intentionally contains **no private credentials, no personal deployment settings, and no hardcoded LLM model names**. When an AI agent clones, installs, configures, or runs this project for a user, follow this sequence strictly:

## 1. First Step on Install: Configure Models (Required)

Model settings in `curate_qoder.py` are intentionally left blank (`""`). Before running the full curation pipeline for the first time, the agent **must configure the models with the user**:

1. Inspect the user's available CLI models (e.g., `qodercli`) or ask the user which models to use for:
   - **Pass 1 (`filterModel` / `filterEffort`)**: fast relevance filtering & topic classification
   - **Pass 2 (`synthModel` / `synthEffort`)**: Chinese editorial synthesis & daily brief generation
2. Write the configuration to the gitignored local file `.state/models.json` (template in `models.config.example.json`):
   ```bash
   mkdir -p .state
   cp models.config.example.json .state/models.json
   # Fill in filterModel and synthModel (and optional cliBinary)
   ```
   Alternatively, configure via environment variables (`YUGO_FILTER_MODEL` / `YUGO_SYNTH_MODEL`) or CLI flags (`--filter-model` / `--synth-model`).
3. **Unconfigured fallback**: If the user only wants a quick local preview without configuring models, run `python3 curate_qoder.py --skip-qoder` (or leave models blank to degrade cleanly to deterministic fallback).

## 2. Optional Static Hosting / Scheduling

- **GitHub Pages**: Enable GitHub Pages (Source: GitHub Actions) to deploy `site/` automatically with `.github/workflows/pages.yml`.
- **macOS Scheduled Refresh**: Copy `com.yugo-ai-desk.publish.plist.example`, replace `__PYTHON3__`, `__REPO_DIR__`, and `__HOME__`, and load it under `~/Library/LaunchAgents/`.

## 3. Security Rules

- **Never commit secrets or local state**: `.state/` (`models.json`, caches, logs) is gitignored. Never commit API keys, tokens, cookies, personal paths (`/Users/...`), or private deployment IDs.
- **Verify before publishing**: Run `python3 verify.py && node verify-ui.cjs` after changes.

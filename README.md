# Custom Prompt Library

Semantic-search powered prompt library with a modern Bootstrap UI. Local‑first, built on FastAPI + SQLite.

## Quick start

Prerequisites
- Python 3.10+ (3.13 supported)

Setup (Windows PowerShell)
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run
```powershell
. .\.venv\Scripts\Activate.ps1
python -m uvicorn app:app --host 127.0.0.1 --port 8000
# or
python app.py
```

Open the app at `http://127.0.0.1:8000`.

## Prepare for GitHub

1) Create `.gitignore` (already included) to avoid committing virtualenv, logs, and local DB.
2) Initialize git and make the first commit:

```powershell
git init
git add .
git commit -m "feat: initial import of Custom Prompt Library"
```

3) Create a new GitHub repository and push:

```powershell
git branch -M main
git remote add origin https://github.com/<your-org-or-user>/<repo>.git
git push -u origin main
```

Release tip: Add a GitHub Actions workflow later for `uvicorn` smoke tests and flake/black checks if desired.

## Architecture overview

- `app.py`: FastAPI app initialization, CORS, static files, router wiring.
- `api_routes.py`: JSON API for prompts, search, context/mode, import/export, approvals.
- `web_routes.py`: HTML pages (Jinja2) for dashboard, search, add, details, threads, analytics, admin.
- `database_unified.py`: SQLAlchemy models and DB session helpers (SQLite). Auto-creates tables at startup.
- `shared_instances.py`: Singletons for `PromptLibrary` and `ModeManager` used across API and web routes.
- `prompt_library.py`: Core prompt operations, persistence, and statistics.
- `semantic_search.py`: Embedding/search utilities.
- `tagging_system.py`: Auto-tagging and suggestions.
- `thread_clustering.py`: Clusters prompts into threads.
- `templates/*`: Jinja2 templates; `base.html` contains global nav, warning banner, and modal block; `index.html` holds dashboard and the Import modal JS.
- `static/*`: Static assets.

Key UX/JS details
- Import modal moved to a top-level `modals` block to avoid backdrop/z-index issues.
- Robust cleanup after modal close to remove any lingering `.modal-backdrop`/`modal-open` state.
- Global banner warns when a project is selected in context while Client Mode is OFF, with a one-click toggle.

## Features

- Semantic, keyword, and hybrid search with filters and suggestions
- Auto-tagging, analytics, and thread clustering
- Import (Cursor history, Copilot history, JSON arrays/objects) and export (disabled in Client Mode)
- Prompt rating, approvals workflow, audit and compliance pages
- Context awareness: team/project selection and client/internal modes

## Startup and common actions

- Start server: `python -m uvicorn app:app --host 127.0.0.1 --port 8000`
- Open dashboard: `http://127.0.0.1:8000`
- Toggle Client Mode: Navbar button (persists in app state)
- Import library: Dashboard → Import Library → choose `.json`
- Export library: Dashboard → Export Library (disabled in Client Mode)
- Reorganize threads: Dashboard → Reorganize Threads

## Debugging guide

Modal/backdrop lock
- The Import modal is rendered in `{% block modals %}` (outside `.container`) to avoid stacking context issues.
- JS uses `bootstrap.Modal.getOrCreateInstance()` and removes any stray `.modal-backdrop` and `modal-open` on hide.
- If you still see a gray overlay, check browser console and verify there are no leftover `.modal-backdrop` nodes.

Ports and startup
- If port 8000 is busy, run with `--port 8001`.
- Database auto-creates; delete `prompt_library.db` to reset state.

Encoding/Import
- Import endpoint tries multiple encodings (`utf-8`, `utf-8-sig`, `utf-16*`, `latin-1`). If parsing fails, the API returns a clear error.

## Project layout

- `app.py` — entrypoint
- `api_routes.py` — JSON API
- `web_routes.py` — HTML routes
- `database_unified.py` — DB models
- `shared_instances.py` — singletons
- `prompt_library.py`, `semantic_search.py`, `tagging_system.py`, `thread_clustering.py` — core logic
- `templates/` — UI templates
- `static/` — assets

## Housekeeping

- Removed repo-tracked runtime logs (`logs/server_8001.log`). Runtime logs should not be committed.

—

Built with FastAPI, SQLAlchemy, Bootstrap 5.

## Expansion to platforms

Goal: make this library a unified prompt hub across IDEs and tools (VS Code/Cursor, JetBrains/IntelliJ, Builder.io, Eraser, Postman Bot, ChatGPT, Sidekick, etc.). The API you will use is the standard JSON endpoint:

- Create prompt: `POST /api/prompts` with body `{ "raw_prompt": string, "tags?": string[], "title?": string, "description?": string, "effectiveness_rating?": number }`

### VS Code extension (GitHub Copilot Chat friendly)

Approach
- Provide two capture paths that work today in stable VS Code:
  1) Send the current editor selection (or prompt from an input box) to the library.
  2) “Copy from Copilot Chat” helper that reads the clipboard after the user copies the last chat input.
- Optional: Use the Chat Participant API (proposed) to automatically observe Copilot Chat prompts when running VS Code with proposed APIs enabled.

Scaffold
1) Create a VS Code extension (`yo code` or manual). Add a dependency on `axios` for HTTP.
2) Add these contributions in `package.json`:

```json
{
  "name": "prompt-library-collector",
  "publisher": "your-org",
  "version": "0.0.1",
  "engines": { "vscode": "^1.90.0" },
  "activationEvents": [
    "onCommand:promptLibrary.sendSelection",
    "onCommand:promptLibrary.inputPrompt",
    "onCommand:promptLibrary.fromClipboard"
  ],
  "contributes": {
    "commands": [
      { "command": "promptLibrary.sendSelection", "title": "Prompt Library: Send Selection" },
      { "command": "promptLibrary.inputPrompt", "title": "Prompt Library: Enter Prompt" },
      { "command": "promptLibrary.fromClipboard", "title": "Prompt Library: Capture From Clipboard" }
    ],
    "configuration": {
      "type": "object",
      "title": "Prompt Library",
      "properties": {
        "promptLibrary.serverUrl": {
          "type": "string",
          "default": "http://127.0.0.1:8000",
          "description": "Base URL of the Prompt Library server"
        },
        "promptLibrary.defaultTags": {
          "type": "array",
          "items": { "type": "string" },
          "default": ["vscode"],
          "description": "Tags to add to captured prompts"
        }
      }
    }
  }
}
```

3) Implement `src/extension.ts`:

```ts
import * as vscode from 'vscode';
import axios from 'axios';

async function postPrompt(serverUrl: string, raw: string, tags: string[]) {
  const url = `${serverUrl.replace(/\/$/, '')}/api/prompts`;
  await axios.post(url, { raw_prompt: raw, tags });
}

export function activate(context: vscode.ExtensionContext) {
  const cfg = () => vscode.workspace.getConfiguration();

  context.subscriptions.push(
    vscode.commands.registerCommand('promptLibrary.sendSelection', async () => {
      const serverUrl = cfg().get<string>('promptLibrary.serverUrl') || 'http://127.0.0.1:8000';
      const tags = cfg().get<string[]>('promptLibrary.defaultTags') || ['vscode'];

      const editor = vscode.window.activeTextEditor;
      const selected = editor?.document.getText(editor.selection);
      const raw = selected && selected.trim().length > 0
        ? selected
        : await vscode.window.showInputBox({ prompt: 'Enter prompt to send to library' });
      if (!raw) { return; }

      try {
        await postPrompt(serverUrl, raw, tags);
        vscode.window.showInformationMessage('Prompt sent to library');
      } catch (err: any) {
        vscode.window.showErrorMessage(`Failed to send prompt: ${err?.message || err}`);
      }
    }),

    vscode.commands.registerCommand('promptLibrary.inputPrompt', async () => {
      const serverUrl = cfg().get<string>('promptLibrary.serverUrl') || 'http://127.0.0.1:8000';
      const tags = cfg().get<string[]>('promptLibrary.defaultTags') || ['vscode'];
      const raw = await vscode.window.showInputBox({ prompt: 'Enter prompt' });
      if (!raw) { return; }
      try {
        await postPrompt(serverUrl, raw, tags);
        vscode.window.showInformationMessage('Prompt sent to library');
      } catch (err: any) {
        vscode.window.showErrorMessage(`Failed to send prompt: ${err?.message || err}`);
      }
    }),

    vscode.commands.registerCommand('promptLibrary.fromClipboard', async () => {
      const serverUrl = cfg().get<string>('promptLibrary.serverUrl') || 'http://127.0.0.1:8000';
      const tags = cfg().get<string[]>('promptLibrary.defaultTags') || ['vscode', 'copilot'];
      const raw = await vscode.env.clipboard.readText();
      if (!raw || raw.trim().length === 0) {
        vscode.window.showWarningMessage('Clipboard is empty. Copy your Copilot Chat prompt first.');
        return;
      }
      try {
        await postPrompt(serverUrl, raw, tags);
        vscode.window.showInformationMessage('Prompt from clipboard sent to library');
      } catch (err: any) {
        vscode.window.showErrorMessage(`Failed to send prompt: ${err?.message || err}`);
      }
    })
  );
}

export function deactivate() {}
```

Optional (proposed APIs)
- Add `"enabledApiProposals": ["chat" ]` and implement a `ChatParticipant` that forwards user messages to the library. This requires running VS Code with proposed API enabled and is subject to change.

### JetBrains (IntelliJ) plugin (high level)

- Create an IntelliJ plugin with an action “Send Selection to Prompt Library”.
- Use `java.net.http.HttpClient` to POST to `/api/prompts`.
- Add a tool window to browse and insert prompts by calling `/api/search` and rendering results.

### Browser extension for ChatGPT, Builder.io, Eraser, Postman Bot, Sidekick

Content script pattern (simplified):

```js
// content.js
function getCurrentPrompt() {
  const textarea = document.querySelector('textarea, [contenteditable="true"]');
  return textarea ? textarea.value || textarea.innerText : '';
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg === 'capturePrompt') {
    const raw = getCurrentPrompt();
    fetch('http://127.0.0.1:8000/api/prompts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ raw_prompt: raw, tags: ['browser'] })
    });
  }
});
```

You can trigger this via an extension button or keyboard shortcut.

### Cursor and other IDEs/tools

- Cursor: Use “Export Chat History” to JSON and import via the dashboard Import modal (already supported). For live capture, use the same clipboard/browser-extension approach if running in a web shell.
- Postman: Add a pre-request script or a custom button in the new Postman Flows to POST prompts to `/api/prompts`.
- Builder.io/Eraser/Sidekick: use the browser extension snippet to capture from their textareas.

### Server-side considerations

- Context-aware tags: the server adds auto-tags for team/project; you can pass additional tags from clients.
- Client Mode: when a project is selected, a banner suggests enabling Client Mode; external collectors can ignore or expose a toggle.

### Security

- If exposing the API beyond localhost, add auth (e.g., API key header) and restrict CORS to trusted origins.
- Consider rate limiting and size limits on `/api/prompts` if collecting from multiple sources.

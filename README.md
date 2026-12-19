<p align="center">
  <img src="https://www.buildathon.studio1hq.com/brand-kit/readme-banner.jpg" alt="Buildathon 2026 by Studio1" width="100%" />
</p>

<h1 align="center">LarpCheck (LarpWare)</h1>

<p align="center">Multimodal AI-generated content detection and fact-check verification — right in your browser feed and web app.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Buildathon-2026-2f8cff?style=flat-square" alt="Buildathon 2026" />
  <img src="https://img.shields.io/badge/Problem%20statement-PS--0X-f26a1b?style=flat-square" alt="Problem statement" />
  <img src="https://img.shields.io/badge/Memory-Geniffy-17b26a?style=flat-square" alt="Built with Geniffy" />
</p>

<p align="center">
  <a href="#demo">Demo</a> ·
  <a href="#the-problem">Problem</a> ·
  <a href="#how-geniffy-is-used">Geniffy</a> ·
  <a href="#install-the-browser-extension-developer-mode">Extension</a> ·
  <a href="#run-it-locally">Run it</a> ·
  <a href="#team">Team</a>
</p>

---

## Demo

| | |
| --- | --- |
| Video (3 minutes) | [VIDEO](https://drive.google.com/drive/folders/1mcBEAuzVjP3th4nkVVVzalv4g-oBDeJz?usp=sharing) |
| Live app | [larpcheck.shibraj.dev](https://larpcheck.shibraj.dev/) |
| Live ML API (Modal) | [`https://cyberbee-pro--larpware-api-serve.modal.run/health`](https://cyberbee-pro--larpware-api-serve.modal.run/health) |
| Extension Downloads | [Chrome MV3](https://github.com/KuroSaka-Tech/LarpCheck/releases/latest/download/larp-check-ext-chrome-mv3.zip) · [Firefox MV2](https://github.com/KuroSaka-Tech/LarpCheck/releases/latest/download/larp-check-ext-firefox-mv2.zip) · [SHA256SUMS](https://github.com/KuroSaka-Tech/LarpCheck/releases/latest/download/SHA256SUMS.txt) |
| Slides (PDF) | [docs/slides](https://docs.google.com/presentation/d/15mM2M9oIyUQTZS5b7QN7-_WN51v4C5v2P54wRQdrwSs/edit?usp=sharing) |
| Problem statement | Social media users lack a fast, transparent way to verify multimodal AI-generated content and misleading claims directly in their feed—without jumping across fragmented, single-modality detector websites. |

## The problem

Everyday social media users, journalists, and researchers constantly encounter AI-generated text, manipulated images, and misleading claims. Most existing detectors only check a single modality (text *or* image) behind a separate website where users have to copy-paste content, returning opaque "fake/real" percentages without fact-check provenance.

## What we built

**LarpCheck** (powered by the **LarpWare** FastAPI backend) is a multimodal verification platform delivered as both a Next.js web app and a cross-browser extension (Chrome MV3 & Firefox MV2):
- **Multimodal detection:** Scores text, images, and **CLIP** cross-modal consistency (checking whether an image actually matches its claim) in one request.
- **Fact-check provenance:** Integrates Google ClaimReview lookup alongside model scores for an explainable `overall_verdict`, `authenticity_score`, and per-model breakdown.
- **In-feed browser extension:** Lets users verify content directly while browsing instead of switching tabs, backed by a scale-to-zero serverless API on Modal.

## How Geniffy is used

| Step | What happens | Code |
| --- | --- | --- |
| Save | Store verification verdicts, checked claims, and user context in Geniffy | `[src/memory/](src/memory/)` |
| Return | Later session or browser extension check references prior verified claims | `[file](path/to/file)` |
| Retrieve | Query past verifications via `briefing()`, `context()`, or `search()` | `[file](path/to/file)` |
| Continue | Surface repeat misinformation patterns and avoid re-analyzing known claims | `[file](path/to/file)` |

- **Spaces:** One per user (or shared team verification space)
- **Data:** Test or consented data only, each user's memory kept separate, and "Forget me" supported

## Impact

- Cuts verification friction by checking claims directly in-feed via the browser extension instead of copy-pasting across multiple single-purpose detector websites.
- Eliminates redundant re-checks by combining vision, text, CLIP, and fact-check provenance in a single API call.
- **$0/mo idle cost:** Serverless scale-to-zero deployment on Modal with persistent model-weight caching.

## How it works

![Architecture](docs/diagram.svg)

1. The **Next.js web app** (`larpcheck.shibraj.dev`) or **Plasmo browser extension** (Chrome MV3 / Firefox MV2) sends text, image, or URL payloads to the API.
2. The **FastAPI ML backend** running on **Modal** (`larpware-api`) loads `vision`, `text`, and `clip` models from a persistent `larpware-model-cache` Volume and queries Google Fact Check (`ClaimReview`).
3. Structured verdicts (`overall_verdict`, `authenticity_score`, `breakdown`, `fact_check`) are returned to the client.

## Install the browser extension (Developer Mode)

### Chrome, Brave, Edge, or Arc (Manifest V3)

1. Download [larp-check-ext-chrome-mv3.zip](https://github.com/KuroSaka-Tech/LarpCheck/releases/latest/download/larp-check-ext-chrome-mv3.zip) (or build from source below).
2. **Extract (unzip)** the archive into a permanent folder (confirm `manifest.json` is at the root of that folder).
3. Open your extensions page: `chrome://extensions`, `brave://extensions`, or `edge://extensions`.
4. Toggle **Developer mode** **ON** (top-right corner).
5. Click **Load unpacked** and select the extracted folder.
6. *(Optional)* Pin **LarpCheck** from the toolbar puzzle-piece icon.

### Firefox (Manifest V2 — Temporary Add-on)

1. Download [larp-check-ext-firefox-mv2.zip](https://github.com/KuroSaka-Tech/LarpCheck/releases/latest/download/larp-check-ext-firefox-mv2.zip).
2. **Extract (unzip)** the archive into a folder.
3. Open `about:debugging` in the address bar and click **This Firefox**.
4. Click **Load Temporary Add-on…** and select `manifest.json` inside the extracted folder.

> **Note:** On standard Firefox Release, temporary add-ons unload when the browser closes.

## Project structure

```text
.
├── .github/workflows/          # Automated extension build & release workflow
├── Extension/larp-check-ext/   # Plasmo browser extension (Chrome MV3 & Firefox MV2)
├── app/                        # Next.js App Router pages & API proxy routes
├── components/                 # UI components
├── lib/                        # Shared helpers & utilities
├── public/                     # Static assets
├── scripts/                    # Utility scripts
├── .env.example                # Every key the app needs, no values
└── .gitignore                  # Includes .env
```
Run it locallyBashgit clone [https://github.com/KuroSaka-Tech/LarpCheck.git](https://github.com/KuroSaka-Tech/LarpCheck.git)
cd LarpCheck
cp .env.example .env.local
npm install && npm run dev
Add these values to .env.local:Code snippetLARPWARE_API_URL=[https://cyberbee-pro--larpware-api-serve.modal.run](https://cyberbee-pro--larpware-api-serve.modal.run)
NEXT_PUBLIC_EXTENSION_DOWNLOAD_URL=[https://github.com/KuroSaka-Tech/LarpCheck/releases/latest/download/larp-check-ext-chrome-mv3.zip](https://github.com/KuroSaka-Tech/LarpCheck/releases/latest/download/larp-check-ext-chrome-mv3.zip)
Never commit .env or .env.local. Keep GENIFFY_API_KEY and server secrets in server code only.Build the extension from sourceBashcd Extension/larp-check-ext
npm ci

```bash
# Set PLASMO_PUBLIC_ANALYSIS_API_BASE_URL and PLASMO_PUBLIC_ANALYSIS_API_HOST_PERMISSION
npm run build && npm run package   # Chrome MV3
npm run package:firefox            # Firefox MV2
```

Built zips are written to `Extension/larp-check-ext/build/`.

## Tech stack

| Layer | Choice |
| --- | --- |
| Frontend | Next.js (App Router), TypeScript, Tailwind CSS |
| Browser Extension | Plasmo (Chrome MV3 & Firefox MV2) |
| Backend | FastAPI (Python), hosted serverless on Modal |
| AI Models | Vision, Text, CLIP (PyTorch / Transformers) + Google Fact Check API |
| CI/CD | GitHub Actions (`release-extension.yml` with SHA-256 verification) |
| Memory | Geniffy |

## Team

| Name | Role | GitHub |
| --- | --- | --- |
| Shibraj Das | ML Deployment, CI/CD & Full-Stack | [@Cyberbee-pro](https://github.com/Cyberbee-pro) |
| Subhajit | Frontend & Browser Extension | [@fullstackwithsubhajit](https://github.com/fullstackwithsubhajit) |
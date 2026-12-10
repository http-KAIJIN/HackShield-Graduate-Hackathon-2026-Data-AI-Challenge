# Windows Setup & Launch Guide — VeriClaim (Team Nexora AI)

This guide explains how a hackathon jury member or developer can **install, launch, and test VeriClaim on Windows** without encountering Python version conflicts or Windows Application Control (`WinError 4551`) errors, and **without disabling Windows Defender or Application Control** or installing Docker/WSL2.

---

## 1. Why This Guide Exists (Error `4551` & Python `3.14` Context)

VeriClaim requires **Python `>=3.12,<3.14`**. On modern Windows 11 machines, two common issues arise when running `uv sync` or standard virtual environments:

1. **Windows Application Control (`WinError 4551`):** `uv` downloads unsigned `python-build-standalone` builds and creates unsigned executable shims inside `.venv\Scripts\python.exe`. Windows Smart App Control (SAC) and Windows Defender Application Control (WDAC) block these unsigned `.venv` binaries automatically.
2. **Python `3.14` pre-installed:** `onnxruntime` and project dependencies target Python **3.12** or **3.13** (`<3.14`), so a machine with only Python 3.14 cannot install the lockfile cleanly.

### Recommended Deployment Solution

**Signed System Python (`3.12` or `3.13`) + Direct Module Execution (`python -m`) without `.venv`:**
- Uses the official **Microsoft Store** or **python.org** digitally signed interpreter (`py -3.13` or `py -3.12`).
- Installs packages cleanly via `python -m pip install --user` without creating an unsigned `.venv\Scripts\python.exe` wrapper.
- Launches VeriClaim directly via `python -m vericlaim` and `python -m uvicorn` (no unsigned `.exe` CLI trampolines).
- **Zero Google Drive access required:** the trained `YOLO11s-seg` ONNX model (`models/yolo11s_seg/model.onnx`) and all evaluation/synthetic fixtures are already included directly inside this repository (`BRANCH_Nexora-Ai`).

> [!NOTE]
> If your organization enforces a strict corporate WDAC policy that blocks **all** third-party `.pyd`/`.dll` C-extensions loaded from user directories (e.g., `onnxruntime` or `opencv` DLLs), see the optional **Docker Desktop** fallback or IT allowlist notes in [Section 7](#7-troubleshooting-common-windows-errors).

---

## 2. Required Software & Prerequisites

1. **Git for Windows** (if cloning from GitHub): <https://git-scm.com/download/win>
2. **Signed Python 3.12 or 3.13** (`>=3.12,<3.14`):
   - Open **Command Prompt (`cmd`)** or **PowerShell** and check what is already installed:
     ```bat
     py -0p
     ```
   - If you already see **`-V:3.13`** (such as Python `3.13.18`) or **`-V:3.12`**, you do **not** need to uninstall Python 3.14 or install another Python.
   - If you only have Python 3.14 (or no Python installed), install **Python 3.12** from Microsoft Store (`winget` automatically pulls the signed installer):
     ```bat
     winget install Python.Python.3.12
     ```
     Then restart your Command Prompt so `py -3.12` is available.
3. **Optional (only if testing scanned image-only PDFs):** Tesseract OCR for Windows:
   ```bat
   winget install UB-Mannheim.TesseractOCR
   ```
   *(Standard text PDFs, `.txt` estimates, all synthetic cases, real vehicle JPG/PNG photos, and `YOLO11s-seg` vision run **without** Tesseract or Poppler.)*

---

## 3. Download the Project & Verify the Local YOLO11s-seg Model

Clone Team Nexora AI's branch directly (no Google Drive login or extra download required):

```bat
git clone -b BRANCH_Nexora-Ai https://github.com/http-KAIJIN/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge.git
cd HackShield-Graduate-Hackathon-2026-Data-AI-Challenge
```

Verify that the trained **YOLO11s-seg** ONNX bundle is present locally:

```bat
dir models\yolo11s_seg
```

You should see all 5 files (`model.onnx` ~40.6 MB, `model_manifest.json`, `preprocessing_config.json`, `class_mapping.json`, `vision_thresholds.json`). VeriClaim automatically verifies the model's `SHA-256` hash (`5741fa66cb6a52bf9134ebc2db340cc5326f62d4c1274ab287e454ad8f6c2b5a`) at startup.

---

## 4. Quick Launch vs. Step-by-Step Installation

### Option A — Automated One-Step Launcher (`start_windows.bat`)

From the project folder (in **Command Prompt**, or by double-clicking **`start_windows.bat`** in File Explorer):

```bat
start_windows.bat
```

This batch script automatically:
1. Detects your signed Python `3.13` or `3.12` interpreter (`py -3.13` / `py -3.12`).
2. Confirms `models\yolo11s_seg\model.onnx` exists locally.
3. Installs dependencies cleanly into your signed Python user site-packages (skipping `.venv` and `uv`).
4. Seeds the synthetic demo cases into `results\vericlaim.sqlite3` if not yet initialized.
5. Starts FastAPI + the French 360° web interface and opens **`http://127.0.0.1:8000/`**.

### Option B — Manual Step-by-Step Commands (Command Prompt / PowerShell)

Replace `py -3.13` with `py -3.12` if you installed Python 3.12:

```bat
REM 1. Optional environment copy (offline mode works with defaults even without .env)
copy .env.example .env

REM 2. Install VeriClaim and dependencies into signed user site-packages (NO .venv)
py -3.13 -m pip install --user --no-warn-script-location -e .

REM 3. Run offline smoke tests & seed SQLite demo cases (CLM-DEMO-001 + CLM-SYN-001..004)
py -3.13 -m vericlaim run-demo --offline
py -3.13 -m vericlaim run-synthetic --offline --write-example

REM 4. Start the unified FastAPI backend + French 360° web UI
py -3.13 -m uvicorn vericlaim.api.app:app --host 127.0.0.1 --port 8000
```

Leave that terminal open while testing.

---

## 5. Access the Web Interface & Test Claims

Open your browser (Edge, Chrome, or Firefox) at:

**<http://127.0.0.1:8000/>**

Verify every component step by step:

1. **Check Readiness Pill:** In the top navigation bar, confirm the green badge displays **`API CONNECTÉE • YOLO11S-SEG`**.
2. **Test the 4 Mandatory Synthetic Claims (`CAS 01`–`CAS 04`):**
   - Click **`CAS 01`** (`CLM-SYN-001`) → `SINISTRE COUVERT`, `APPROUVÉ AUTO`, `1 550 € ÉLIGIBLES`, low fraud risk (`0,08`), citing `C-01` & `C-05`.
   - Click **`CAS 02`** (`CLM-SYN-002`) → Missing repair estimate escalates neutrally to `RÉVISION HUMAINE REQUISE` (`C-03`).
   - Click **`CAS 03`** (`CLM-SYN-003`) → Detects pre-dated estimate & amount contradiction → `REVUE FRAUDE REQUISE` (`0,92 >= 0,55`, `C-01`/`C-04`). Test the **Décision Gestionnaire** panel to persist a human review decision in SQLite.
   - Click **`CAS 04`** (`CLM-SYN-004`) → Uncovered `mechanical_failure` → `SINISTRE NON COUVERT` (`C-02`), low risk (`0,08`).
3. **Test Live Perturbations:** Select `Perturbation : Devis manquant`, `Photo corrompue`, or `Injection prompt` in the top dropdown on `CAS 01` to verify controlled error handling.
4. **Upload a New Multimodal Claim (`+ NOUVEAU SINISTRE`):**
   - Click **`NOUVEAU SINISTRE`**, click **Préremplir exemple collision**, attach a vehicle damage photo (`.jpg`/`.png`) plus `data\sample-claim\repair-estimate.txt` (or any repair quote `.pdf`), and submit **`ANALYSER LE SINISTRE`**.
   - Click **`AUDIT PREUVES`** to inspect **YOLO11s-seg pixel segmentation overlays**, detected classes/percentage surface area, `CITATIONS 100% VÉRIFIÉES (0 HALLUCINATION)`, and the drafted French response letter.
5. **View Evaluation PDF:** Click **`RAPPORT`** to open `/eval/report/pdf` (`results/eval_report.pdf`).

### Run Automated Tests (Optional Dev Verification)

```bat
py -3.13 -m pip install --user --no-warn-script-location pytest pytest-asyncio
py -3.13 -m pytest -v tests
```

*(Note: scanned image-only PDF OCR tests in `tests\test_v2_audit_fixes.py` require `Tesseract OCR` installed on `PATH`; all other automated tests run in pure Python + ONNX.)*

---

## 6. How to Stop the Application

- Click inside the Command Prompt / PowerShell window running `uvicorn` and press **`Ctrl + C`** (press twice if prompted).
- If the window was closed accidentally and port `8000` remains bound:
  ```bat
  for /f "tokens=5" %a in ('netstat -ano ^| findstr :8000') do taskkill /F /PID %a
  ```

---

## 7. Troubleshooting Common Windows Errors

| Symptom | Cause | Solution |
|---|---|---|
| `[WinError 4551] An Application Control policy has blocked this file` | Running `uv sync`, `uvx`, or `.venv\Scripts\python.exe` triggers Smart App Control / WDAC on unsigned shims. | **Do not use `uv` or `.venv`.** Use signed `py -3.13 -m ...` or `py -3.12 -m ...` directly via [`start_windows.bat`](start_windows.bat). If a strict corporate laptop blocks even PyPI `.pyd` DLLs (`onnxruntime`/`cv2`), request an IT hash exception or run on a personal Windows 11 account / Docker Desktop Linux container. |
| `Python 3.14` error or wheel build fails (`requires-python >=3.12,<3.14`) | Default `python` resolves to 3.14 instead of 3.12/3.13. | Explicitly target **`py -3.13`** or install signed Python 3.12 (`winget install Python.Python.3.12`) and use **`py -3.12`**. |
| `OSError: no library called "cairo-2" was found` | Older code eager-imported `cairosvg` without GTK3 DLLs installed. | Ensure you cloned the latest `BRANCH_Nexora-Ai` commit (`cairosvg` is lazy-loaded only when rasterizing SVGs for an optional online Vision LLM; offline mode does not require GTK3). |
| `Tesseract OCR introuvable dans le PATH` when uploading an image-only scanned PDF | Windows does not pre-install Tesseract OCR. | Normal `.txt` and digital `.pdf` quotes work natively. Install `winget install UB-Mannheim.TesseractOCR` and reopen your terminal only if you need OCR on scanned image-only PDFs. |
| `[Errno 10048] only one usage of each socket address` on port `8000` | Another server is already listening on port `8000`. | Stop the old process or change port cleanly: `py -3.13 -m uvicorn vericlaim.api.app:app --host 127.0.0.1 --port 8010` and open `http://127.0.0.1:8010/`. |
| PowerShell says `running scripts is disabled` | Default `ExecutionPolicy` blocks `.ps1` scripts. | Run commands directly in **Command Prompt (`cmd`)** or launch `start_windows.bat` (`.bat` files run natively without altering PowerShell policies). |

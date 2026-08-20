# SENTRIX Temporary Memory & Context

This file serves as a persistent memory block for transitioning Sentrix development to a new PC. It contains a summary of completed engineering phases, the established methodology, and the exact status of the dataset acquisition.

---

## 1. Past Phases Summary

### Phase 1 (Commit `4a762eb`)
- **Evaluation Harness & Mock Boundary:** Created `scripts/e2e_evaluation.py` and `core/instrumentation.py`. 
- **Safety:** Enforced `SENTRIX_EVAL_MODE=1` to mock all external side effects (Twilio SMS/calls, Siren, SQLite DB writes, Cloud HTTP calls, Evidence encryption).
- **Instrumentation:** Injected JSONL logging across all AI models to capture inference latency, confidence scores, exceptions, and fallback activations.
- **Fix:** Resolved a duplicate class/syntax error in `ai/local_fallback_engine.py`.

### Phase 1.1 (Commit `acbc410`)
- **Harness Correctness:** Fixed a bug where the evaluation harness was skipping frames due to a live-feed optimization (`_frame_count`).
- **Implementation:** Added `process_eval_frame()` to `SystemEngine` to bypass frame-skipping and camera acquisition, ensuring every single evaluation frame is fully processed.
- **Validation:** Added robust dataset accounting, duplicate detection, and non-zero exit codes on failures.

### Phase 2 (Commit `611eefe`)
- **Infrastructure:** Built the `evaluation/` directory structure and evaluation scripts:
  - `scripts/calculate_metrics.py`
  - `scripts/calibrate_models.py`
  - `scripts/train_xgboost.py`
  - `scripts/ablation_analysis.py`
- **Blocker Identified:** Discovered that there were **0 real labelled samples** (only 3 synthetic smoke-test frames).
- **Action:** Strictly enforced the rule against fabricating results. All scripts cleanly abort with `INSUFFICIENT DATA` until real ground truth is provided. 

---

## 2. Intended Evaluation Methodology

We established a strict, data-driven methodology for improving the system. We **do NOT** assume the weakest model is the bottleneck based on intuition. We must prove it via ablation first.

**The Workflow:**
1. **Phase 1:** Can we observe SENTRIX? (Harness & Instrumentation)
2. **Phase 2:** Why does SENTRIX behave this way? 
   - Individual metrics → Calibration → Fusion/Gating → XGBoost Refit → **Ablation Analysis** → Actual measured bottleneck → Targeted improvement (training new models).
3. **Phase 2.5:** External Dataset Acquisition & Integration (Current focus).
4. **Phase 3:** Does the whole system actually work? (End-to-End System Evaluation). *Do not start this until Phase 2 is complete with real data.*

**Strict Rules:**
- Evaluation side-effects MUST be mocked.
- Synthetic/unlabelled data CANNOT be used for performance metrics.
- Ground truth MUST be independent of SENTRIX's own predictions.
- No model architecture changes (e.g., building Audio CNN) until ablation proves the existing modality is the actual end-to-end bottleneck.

---

## 3. Dataset Strategy & Storage Constraints

Due to local storage limits (~35GB), we are **NOT** downloading massive datasets to use entirely as an evaluation corpus. 
Instead, we are curating a **small evaluation benchmark (~500–1500 samples total)** that fits within 1–3 GB.

### Current Dataset Status
These datasets are intended to become the actual training/validation/evaluation data to replace heuristic logic with trained ML models.

| Dataset | SENTRIX Capability | Type | Current Status | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **UCF-Crime** | Anomaly detection | Video | ✅ Downloaded | Selected anomaly parts, test normal, and temporal annotations obtained. Use for `NORMAL vs ANOMALOUS`. |
| **RWF-2000** | Violence detection | Video | ✅ Downloaded | ~1.31 GB from Hugging Face (`A1mal/RWF-2000-Dataset`). Primary training for `VIOLENT vs NON-VIOLENT`. |
| **D-Fire** | Fire + smoke detection | Images + YOLO | ✅ Downloaded | Use for Object Detection (`FIRE`, `SMOKE`). Preserve official YOLO labels. |
| **AudioSet** | Threat/audio detection | Audio | 🟡 Metadata only | Only `.csv` and `ontology.json` downloaded. Must strategically extract specific YouTube IDs/timestamps for relevant classes (Gunshot, Scream, Glass, Siren, Explosion). |
| **WeaponsData v4** | Weapon detection | Images + YOLO | ✅ Downloaded | From Roboflow Universe (color v4). ~9,472 images. Must verify exact class IDs (e.g., ensure `person` is not treated as a weapon). |

---

## 4. Next Immediate Steps (Phase 2.5)

1. **AudioSet Extraction:** Use the downloaded metadata to identify and download only a minimal, relevant subset of audio segments (Gunshot, Scream, Glass, etc.).
2. **Curated Evaluation Corpus:** Extract strategically sampled frames/clips from the downloaded sources (e.g., 5-10 representative frames per UCF-Crime video, rather than millions of frames).
3. **SENTRIX Common Manifest:** Convert the curated samples into a unified evaluation format tracking `sample_id`, `dataset`, `ground_truth`, `split`, etc.
4. **Prevent Leakage:** Ensure absolute separation between `TRAIN`, `VALIDATION`, and `TEST` splits. Evaluation/XGBoost refit must only happen on the test subset.
5. **Re-run Phase 2:** Once the curated corpus is integrated, run the metrics, calibration, fusion, XGBoost, and ablation scripts to find the true bottlenecks.
6. **Train New Models:** Finally, use the downloaded training splits of these datasets to improve the specific models identified by the ablation analysis.

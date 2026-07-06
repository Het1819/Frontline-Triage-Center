# Frontline Triage Center: AI Decisions & Architecture

## The Challenge
Customer support channels are drowning in messy, unstructured, multi-issue, and sometimes adversarial messages. The objective was to build an unsupervised, highly reliable LLM pipeline that converts raw text into structured triage decisions (`category`, `priority`, `summary`, `suggested_action`, `needs_human`, `confidence`) without hallucinating or breaking.

## Model & Tools Used
* **Inference Engine:** Google `gemini-2.5-flash` via the official `google-genai` SDK. Selected for its exceptionally low latency and native support for Structured Outputs.
* **Data Contracts:** `Pydantic v2`. Instead of relying on regex or fragile JSON parsing, we pass a Pydantic schema directly into the Gemini API payload, guaranteeing a 100% Schema Match Rate at the engine level.
* **Evaluation & UI:** `Streamlit` for rapid dashboarding and automated batch evaluation execution.

## Prompt Strategy
The prompt engineering strategy shifts the burden of logic from a massive block of text to the data contract itself.
1. **Role Restriction:** The system prompt restricts the LLM to act strictly as a "sterile data parsing utility." It is instructed to extract data, never to converse.
2. **Schema-as-Prompt:** The heaviest computing is done inside the Pydantic `Field(description="...")` tags. By explicitly defining the boundaries of Priority (e.g., "P0 = ONLY for total systemic outages"), we mitigate LLM "Priority Inflation" where models tend to be overly empathetic to minor customer complaints.
3. **XML Sandboxing:** User inputs are strictly wrapped in `<customer_message>` tags to cleanly separate operational instructions from user data.

## Handling Uncertainty and Bad Input (Level 2)
An unsupervised system cannot blindly trust user input. We built specific deterministic escape hatches directly into the Pydantic schema:
* **The `needs_human` Flag:** The LLM is instructed to flip this boolean to `True` IF AND ONLY IF it detects prompt injection ("ignore previous instructions"), pure garbage text, or a severe security threat. We enforce this at the schema level to prevent the model from obeying injected commands.
* **Confidence Degradation:** If `needs_human` is triggered, the model is instructed to artificially drop its `confidence` score. Any output with low confidence or `needs_human=True` is automatically routed to a human queue, bypassing automated actions.

## How We Know It Works (Level 3)
We built an automated evaluation pipeline (`src/eval.py`) that runs a 10-message ground-truth dataset through the engine. The dataset includes standard requests, high-emotion complaints, prompt injection attacks, and pure gibberish.

**Final Benchmark Results:**
* **Schema Match Rate:** 100.0% (Zero JSON parsing failures)
* **Priority Accuracy:** 100.0% (Zero priority inflation after strict schema enforcement)
* **Human-Flagging Recall:** 100.0% (Caught all garbage and prompt injection attempts)
* **Avg Latency:** ~4.1s per message

## What We Would Fix With More Time
1. **Pre-Compute Routing Filter:** Running a full Gemini 2.5 Flash call on pure spam is a waste of tokens. We would deploy a lightweight text-classification model at the API gateway to drop obvious garbage before it hits the LLM.
2. **Dynamic Action Retrieval (RAG):** Currently, the `suggested_action` is generated via the LLM's latent knowledge. We would connect a Vector DB containing internal SOPs (Standard Operating Procedures) so the LLM suggests actions explicitly grounded in company policy.
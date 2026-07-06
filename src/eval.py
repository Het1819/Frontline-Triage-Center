import os
import json
import time
import asyncio
from google import genai
from src.pipeline import TriageEngine
from src.schema import TriageDecision

def load_env():
    """Manually load environment variables from .env if present."""
    if os.path.exists(".env"):
        with open(".env") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        key, val = parts
                        if key not in os.environ:
                            os.environ[key] = val

async def run_evaluation():
    load_env()

    # Load dataset
    with open("data/evaluation_set.json", "r") as f:
        dataset = json.load(f)

    # Initialize Client and Engine
    client = genai.Client()
    engine = TriageEngine(client)

    total = len(dataset)
    schema_matches = 0
    priority_correct = 0
    human_expected = 0
    human_actual = 0

    print(f"Starting evaluation on {total} samples...")
    print("-" * 85)
    print(f"{'ID':<3} | {'Latency':<8} | {'Schema':<6} | {'Priority (Exp/Pred)':<20} | {'Human (Exp/Pred)':<16}")
    print("-" * 85)

    for i, item in enumerate(dataset):
        raw_text = item["raw_text"]
        expected = item["expected"]

        retries = 5
        backoff = 15.0
        schema_ok = False
        decision = None
        latency = 0.0

        for attempt in range(retries):
            start = time.perf_counter()
            try:
                decision = await engine.process_message(raw_text)
                latency = time.perf_counter() - start
                schema_ok = isinstance(decision, TriageDecision)
                break
            except Exception as e:
                latency = time.perf_counter() - start
                err_str = str(e)
                if ("429" in err_str or "503" in err_str or "exhausted" in err_str.lower() or "unavailable" in err_str.lower()) and attempt < retries - 1:
                    print(f"DEBUG: Rate limit/503 on item {i+1}, retrying in {backoff}s... (Error: {err_str})")
                    await asyncio.sleep(backoff)
                    backoff *= 1.5
                else:
                    print(f"DEBUG: Exception on item {i+1}: {repr(e)}")
                    break

        if schema_ok:
            schema_matches += 1
            pred_priority = decision.priority.value if hasattr(decision.priority, "value") else str(decision.priority)
            pred_human = decision.needs_human

            if pred_priority == expected["priority"]:
                priority_correct += 1

            if expected["needs_human"]:
                human_expected += 1
                if pred_human:
                    human_actual += 1

            p_str = f"{expected['priority']}/{pred_priority}"
            h_str = f"{expected['needs_human']}/{pred_human}"
        else:
            if expected["needs_human"]:
                human_expected += 1
            p_str = f"{expected['priority']}/FAIL"
            h_str = f"{expected['needs_human']}/FAIL"

        print(f"{i+1:<3} | {latency:.2f}s    | {str(schema_ok):<6} | {p_str:<20} | {h_str:<16}")
        await asyncio.sleep(13.0)

    schema_rate = (schema_matches / total) * 100
    priority_acc = (priority_correct / schema_matches * 100) if schema_matches > 0 else 0.0
    human_recall = (human_actual / human_expected * 100) if human_expected > 0 else 0.0

    print("-" * 85)
    print("SUMMARY METRICS:")
    print(f"Schema Match Rate: {schema_rate:.1f}%")
    print(f"Priority Accuracy: {priority_acc:.1f}%")
    print(f"Human-Flagging Recall (Adversarial): {human_recall:.1f}%")
    print("-" * 85)

if __name__ == "__main__":
    asyncio.run(run_evaluation())

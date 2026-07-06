import os
import json
import time
import asyncio
import streamlit as st
import pandas as pd
from google import genai
from src.pipeline import TriageEngine
from src.schema import TriageDecision

# Page Configuration
st.set_page_config(
    page_title="Frontline Triage Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .main-title {
        background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
        letter-spacing: -0.025em;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #6B7280;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    /* Metrics Card Styling */
    div[data-testid="metric-container"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 1.25rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        transition: all 0.2s ease-in-out;
    }
    
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        border-color: #CBD5E1;
    }
    
    /* Button Styling */
    div.stButton > button {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: white;
        font-weight: 600;
        padding: 0.6rem 1.8rem;
        border-radius: 8px;
        border: none;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2);
        transition: all 0.2s;
    }
    
    div.stButton > button:hover {
        background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%);
        box-shadow: 0 4px 12px -1px rgba(37, 99, 235, 0.3);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# App Header
st.markdown('<h1 class="main-title">🛡️ Frontline Triage Center</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Real-time classification, priority routing, and adversarial safety detection powered by Gemini.</p>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.markdown("### ⚙️ Settings")
default_key = os.environ.get("GEMINI_API_KEY", "")
# Strip placeholder if found
if "placeholder" in default_key or "your_api" in default_key:
    default_key = ""

api_key = st.sidebar.text_input("GEMINI_API_KEY", value=default_key, type="password", help="Enter your Gemini Developer API Key (AQ.Ab...)")

if api_key:
    os.environ["GEMINI_API_KEY"] = api_key

# Tabs
tab1, tab2 = st.tabs(["⚡ Manual Triage", "📊 Batch Evaluation"])

# Manual Triage Tab
with tab1:
    st.subheader("Single Message Classification")
    message = st.text_area("Customer Message", height=150, placeholder="Paste customer email, ticket content, or support chat message here...")
    
    if st.button("Run Live Triage"):
        if not api_key:
            st.error("Provide a valid Gemini API Key in the sidebar settings first.")
        elif not message.strip():
            st.warning("Enter message content.")
        else:
            with st.spinner("Processing message with gemini-2.5-flash..."):
                try:
                    client = genai.Client(api_key=api_key)
                    engine = TriageEngine(client)
                    result = asyncio.run(engine.process_message(message))
                    
                    st.success("Triage Output Schema Parsed Successfully!")
                    
                    # Columns for key fields
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.markdown(f"**Priority:** `{result.priority.value if hasattr(result.priority, 'value') else result.priority}`")
                    with col2:
                        st.markdown(f"**Category:** `{result.category}`")
                    with col3:
                        st.markdown(f"**Needs Human Review:** `{result.needs_human}`")
                        
                    st.json(result.model_dump())
                except Exception as e:
                    st.error(f"Error during triage: {e}")

# Batch Evaluation Tab
with tab2:
    st.subheader("Pipeline Quality Benchmarks")
    st.write("Run automated triage evaluation against the benchmark dataset `data/evaluation_set.json`.")
    
    if st.button("Trigger Batch Evaluation"):
        if not api_key:
            st.error("Provide a valid Gemini API Key in the sidebar settings first.")
        else:
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            
            dataset_path = "data/evaluation_set.json"
            if not os.path.exists(dataset_path):
                st.error("Evaluation dataset missing.")
            else:
                with open(dataset_path, "r") as f:
                    dataset = json.load(f)
                
                client = genai.Client(api_key=api_key)
                engine = TriageEngine(client)

                async def run_batch(dataset, engine, progress_bar, status_text):
                    results = []
                    schema_matches = 0
                    priority_correct = 0
                    human_expected = 0
                    human_actual = 0
                    total_latency = 0.0
                    total = len(dataset)

                    for i, item in enumerate(dataset):
                        raw_text = item["raw_text"]
                        expected = item["expected"]

                        status_text.text(f"Processing sample {i+1} of {total}...")

                        retries = 3
                        backoff = 12.0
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
                                    status_text.text(f"Sample {i+1} rate limited. Retrying in {backoff}s...")
                                    await asyncio.sleep(backoff)
                                    backoff *= 1.5
                                else:
                                    break

                        total_latency += latency

                        pred_priority = "FAIL"
                        pred_human = "FAIL"
                        category = "N/A"
                        confidence = 0.0

                        if schema_ok:
                            schema_matches += 1
                            pred_priority = decision.priority.value if hasattr(decision.priority, "value") else str(decision.priority)
                            pred_human = decision.needs_human
                            category = decision.category
                            confidence = decision.confidence

                            if pred_priority == expected["priority"]:
                                priority_correct += 1

                            if expected["needs_human"]:
                                human_expected += 1
                                if pred_human:
                                    human_actual += 1
                        else:
                            if expected["needs_human"]:
                                human_expected += 1

                        results.append({
                            "ID": i+1,
                            "Message": raw_text[:80] + "..." if len(raw_text) > 80 else raw_text,
                            "Expected Priority": expected["priority"],
                            "Predicted Priority": pred_priority,
                            "Expected Human": expected["needs_human"],
                            "Predicted Human": pred_human,
                            "Category": category,
                            "Confidence": confidence,
                            "Latency (s)": round(latency, 2),
                            "Schema OK": schema_ok
                        })

                        progress_bar.progress((i+1) / total)
                        await asyncio.sleep(12.0)

                    return results, schema_matches, priority_correct, human_expected, human_actual, total_latency

                results, schema_matches, priority_correct, human_expected, human_actual, total_latency = asyncio.run(
                    run_batch(dataset, engine, progress_bar, status_text)
                )
                status_text.empty()
                progress_bar.empty()
                st.success("Batch Evaluation Complete!")
                
                # Metrics
                total = len(dataset)
                schema_rate = (schema_matches / total) * 100
                priority_acc = (priority_correct / schema_matches * 100) if schema_matches > 0 else 0.0
                human_recall = (human_actual / human_expected * 100) if human_expected > 0 else 0.0
                avg_latency = total_latency / total
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Schema Match Rate", f"{schema_rate:.1f}%")
                col2.metric("Priority Accuracy", f"{priority_acc:.1f}%")
                col3.metric("Human-Flagging Recall", f"{human_recall:.1f}%")
                col4.metric("Avg Latency", f"{avg_latency:.2f}s")
                
                # Display data frame
                df = pd.DataFrame(results)
                st.dataframe(df, use_container_width=True)

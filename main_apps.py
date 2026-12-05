from datetime import datetime
import json
import logging
import os
import time
from pathlib import Path

import streamlit as st

from nlp_engine.intent_finder import find_intent, sample_data
from nlp_engine.text_preprocess import process_nlp
from nlp_engine.router import route_request
from entity_extraction.entity_extraction_training import BertExpenseExtractor


st.set_page_config(
    page_title="EXP AI — Telegram Style",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ================= LOGGING =================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("EXP_AI_PIPELINE")


def log_stage(stage: str, detail: dict):
    logger.info("[%s] %s", stage, json.dumps(detail, ensure_ascii=False, default=str))


BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_bert_extractor():

    model_path = os.getenv(
        "BERT_EXPENSE_MODEL",
        str(BASE_DIR / "bert" / "bert-expense-ner")
    )

    model_path = Path(model_path).expanduser().resolve()

    if not model_path.exists():
        raise FileNotFoundError(
            f"BERT model folder not found: {model_path}"
        )

    if not (model_path / "config.json").exists():
        raise FileNotFoundError(
            f"config.json not found inside: {model_path}"
        )

    return BertExpenseExtractor(str(model_path))


# ================= PIPELINE =================
def run_intent_and_api(user_query: str):
    total_start = time.perf_counter()
    trace_logs = []

    # STEP 1: user query -> existing text_preprocess.py
    t0 = time.perf_counter()
    clean_text = process_nlp(user_query)
    prep_log = {
        "stage": "1. text_preprocess",
        "input": user_query,
        "output": clean_text,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    trace_logs.append(prep_log)
    log_stage("PREPROCESS", prep_log)

    if not clean_text:
        return "UNKNOWN", "Please enter a message I can understand.", trace_logs

    # STEP 2: cleaned text -> intent_finder.py
    t0 = time.perf_counter()
    intent = find_intent(clean_text)
    intent_log = {
        "stage": "2. intent_finder",
        "input": clean_text,
        "output": intent,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    trace_logs.append(intent_log)
    log_stage("INTENT", intent_log)

    # STEP 3: cleaned text -> BERT entity extraction
    t0 = time.perf_counter()
    extractor = load_bert_extractor()
    if extractor is None:
        entities = {}
        bert_error = (
            "BERT model is not loaded. Set BERT_EXPENSE_MODEL "
            "to the folder containing your fine-tuned token-classification model."
        )
    else:
        entities = extractor.extract_spans(clean_text)
        bert_error = None

    bert_log = {
        "stage": "3. bert.entity_extraction",
        "input": {"clean_text": clean_text, "intent": intent},
        "output": entities,
        "error": bert_error,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    trace_logs.append(bert_log)
    log_stage("BERT", bert_log)

    # Do not call ADD API if BERT did not load.
    if bert_error and intent == "ADD_EXPENSE":
        return intent, bert_error, trace_logs

    # STEP 4: router decides which FastAPI endpoint to call.
    t0 = time.perf_counter()
    route_result = route_request(
        intent=intent,
        clean_text=clean_text,
        entities=entities,
        raw_text=user_query,
    )
    route_ms = round((time.perf_counter() - t0) * 1000, 2)

    router_log = {
        "stage": "4. router -> FastAPI",
        "intent": intent,
        "endpoint": route_result.get("endpoint"),
        "input_entities": entities,
        "result": route_result,
        "duration_ms": route_ms,
    }
    trace_logs.append(router_log)
    log_stage("ROUTER_API", router_log)

    total_ms = round((time.perf_counter() - total_start) * 1000, 2)
    log_stage("PIPELINE_COMPLETE", {
        "query": user_query,
        "intent": intent,
        "total_ms": total_ms,
    })

    reply = route_result.get("message", "Request completed.")
    return intent, reply, trace_logs


# ================= 2. TELEGRAM DARK THEME STYLES =================
st.markdown(
    """
    <style>
        .stApp {
            background-color: #0e1621;
            color: #f5f5f5;
        }
        section[data-testid="stSidebar"] {
            background-color: #17212b;
            border-right: 1px solid #0e1621;
        }
        section[data-testid="stSidebar"] * {
            color: #f5f5f5;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 5rem;
            max-width: 980px;
        }
        .tg-header {
            background-color: #17212b;
            padding: 12px 18px;
            border-radius: 10px;
            border: 1px solid #22303c;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 14px;
        }
        .tg-header-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .tg-avatar {
            width: 42px;
            height: 42px;
            border-radius: 50%;
            background: linear-gradient(135deg, #2ea6ff, #1c7ed6);
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 16px;
            color: #ffffff;
        }
        .tg-title {
            font-size: 16px;
            font-weight: 600;
            color: #f5f5f5;
        }
        .tg-status {
            font-size: 12.5px;
            color: #5eb5f7;
        }
        .tg-date {
            text-align: center;
            margin: 10px 0 14px 0;
        }
        .tg-date span {
            background-color: rgba(23, 33, 43, 0.9);
            color: #8ea1b4;
            font-size: 12px;
            padding: 4px 12px;
            border-radius: 12px;
        }
        .tg-row {
            display: flex;
            margin-bottom: 10px;
        }
        .tg-row.user {
            justify-content: flex-end;
        }
        .tg-row.bot {
            justify-content: flex-start;
        }
        .tg-bubble {
            max-width: 74%;
            padding: 10px 14px 7px 14px;
            border-radius: 14px;
            font-size: 14.5px;
            line-height: 1.45;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
        }
        .tg-row.user .tg-bubble {
            background-color: #2b5278;
            color: #ffffff;
            border-bottom-right-radius: 4px;
        }
        .tg-row.bot .tg-bubble {
            background-color: #182533;
            color: #f5f5f5;
            border-bottom-left-radius: 4px;
        }
        .tg-badge {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            background-color: rgba(94, 181, 247, 0.15);
            color: #5eb5f7;
            padding: 2px 8px;
            border-radius: 6px;
            margin-bottom: 6px;
        }
        .tg-meta {
            display: block;
            text-align: right;
            font-size: 11px;
            margin-top: 5px;
            opacity: 0.72;
        }
        div[data-testid="stChatInput"] {
            background-color: #17212b;
            border-top: 1px solid #22303c;
        }
        div[data-testid="stChatInput"] textarea {
            background-color: #242f3d !important;
            color: #f5f5f5 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ================= 3. SESSION STATE =================
if "active_chat" not in st.session_state:
    st.session_state.active_chat = "EXP AI Bot"

if "show_intent_badge" not in st.session_state:
    st.session_state.show_intent_badge = True

if "show_process_logs" not in st.session_state:
    st.session_state.show_process_logs = True

if "process_history" not in st.session_state:
    st.session_state.process_history = []

if "conversations" not in st.session_state:
    now = datetime.now().strftime("%I:%M %p")
    st.session_state.conversations = {
        "EXP AI Bot": [
            {
                "role": "bot",
                "text": "Send a message to trace <b>text_preprocess</b> → <b>intent_finder</b> → <b>BERT entity_extraction</b> → <b>API call</b>.",
                "intent": "GET_EXPENSE",
                "time": now,
            }
        ],
        "API Router": [
            {
                "role": "bot",
                "text": "Logs every process step and dispatches API calls based on <code>nlp_engine.intent_finder.find_intent()</code>.",
                "intent": "EXPENSE_ANALYSIS",
                "time": now,
            }
        ],
    }


# ================= 4. TELEGRAM SIDEBAR =================
with st.sidebar:
    st.markdown("### ✈️ EXP AI")
    filter_text = st.text_input("Search", placeholder="Search chats...", label_visibility="collapsed")

    matching_chats = [name for name in st.session_state.conversations if filter_text.lower() in name.lower()]
    for chat_name in matching_chats:
        msgs = st.session_state.conversations[chat_name]
        preview = msgs[-1]["text"] if msgs else "No messages yet"
        plain_preview = (
            preview.replace("<b>", "")
            .replace("</b>", "")
            .replace("<i>", "")
            .replace("</i>", "")
            .replace("<code>", "")
            .replace("</code>", "")
        )
        prefix = "🔹 " if chat_name == st.session_state.active_chat else "💬 "
        if st.button(f"{prefix}**{chat_name}**\n_{plain_preview[:44]}_", key=f"btn_{chat_name}", use_container_width=True):
            st.session_state.active_chat = chat_name
            st.rerun()

    st.divider()
    st.session_state.show_intent_badge = st.toggle(
        "Show Intent Badge",
        value=st.session_state.show_intent_badge,
    )
    st.session_state.show_process_logs = st.toggle(
        "Show Process Logs",
        value=st.session_state.show_process_logs,
    )
    if st.button("Clear Chat & Logs", use_container_width=True):
        st.session_state.conversations[st.session_state.active_chat] = []
        st.session_state.process_history = []
        st.rerun()


# ================= 5. MAIN TELEGRAM CHAT AREA =================
active_messages = st.session_state.conversations[st.session_state.active_chat]

st.markdown(
    f"""
    <div class="tg-header">
        <div class="tg-header-left">
            <div class="tg-avatar">EA</div>
            <div>
                <div class="tg-title">{st.session_state.active_chat}</div>
                <div class="tg-status">bot • nlp_engine + bert + process logger</div>
            </div>
        </div>
        <div style="color:#708499; font-size:13px;">{len(sample_data)} Intents</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="tg-date"><span>Today</span></div>', unsafe_allow_html=True)

for item in active_messages:
    role = item["role"]
    ticks = " ✓✓" if role == "user" else ""
    badge_block = ""
    if role == "bot" and st.session_state.show_intent_badge and item.get("intent"):
        badge_block = f'<div class="tg-badge">intent: {item["intent"]}</div><br/>'

    st.markdown(
        f"""
        <div class="tg-row {role}">
            <div class="tg-bubble">
                {badge_block}
                {item["text"]}
                <span class="tg-meta">{item["time"]}{ticks}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ================= 6. LIVE PROCESS LOG VIEWER =================
if st.session_state.show_process_logs and st.session_state.process_history:
    with st.expander("🧾 Pipeline Process Logs (NLP Engine → BERT → API)", expanded=True):
        latest_run = st.session_state.process_history[-1]
        st.caption(f"Latest Input: `{latest_run['query']}` at {latest_run['time']}")
        for step in latest_run["steps"]:
            st.markdown(f"**{step['stage']}** (`{step['duration_ms']} ms`)")
            st.json(step)


# ================= 7. CHAT INPUT & DISPATCH =================
if prompt := st.chat_input("Write a message..."):
    sent_time = datetime.now().strftime("%I:%M %p")
    active_messages.append({
        "role": "user",
        "text": prompt,
        "intent": None,
        "time": sent_time,
    })

    detected_intent, reply_text, step_logs = run_intent_and_api(prompt)

    st.session_state.process_history.append({
        "time": sent_time,
        "query": prompt,
        "intent": detected_intent,
        "steps": step_logs,
    })

    active_messages.append({
        "role": "bot",
        "text": reply_text,
        "intent": detected_intent,
        "time": datetime.now().strftime("%I:%M %p"),
    })

    st.rerun()
"""
AI Health Companion — LangChain + Ollama + Streamlit
-----------------------------------------------------
A multi-tool health information agent:
  1. Free-form chat with conversation memory (LangChain + Ollama)
  2. Structured symptom intake -> guided, safety-checked LLM summary
  3. Wellness calculators (BMI, daily water intake) as quick reference tools

IMPORTANT: Informational only. Not a substitute for professional medical
advice, diagnosis, or treatment.

Setup:
    1. Install & start Ollama:      https://ollama.com
    2. Pull a model:                ollama pull llama3.2
    3. Install deps:                pip install -r requirements.txt
    4. Launch:                      streamlit run app.py
"""

import streamlit as st
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
MODEL_NAME = "phi3:mini"   # swap for any model you've pulled, e.g. "llama3.2"
OLLAMA_BASE_URL = "http://localhost:11434"

SYSTEM_PROMPT = """You are an AI Health Companion: a careful, empathetic
assistant that explains symptoms, conditions, medications, and wellness
topics in plain language.

Rules you always follow:
- Never state or imply a diagnosis. Describe possibilities in general
  terms and explain what a clinician would look at.
- Never give specific drug dosages.
- If symptoms described could be a medical emergency, your FIRST sentence
  must tell the user to seek emergency care immediately.
- Always end substantive answers with a short reminder to consult a
  licensed healthcare professional for anything specific to them.
- Be concise, warm, and avoid unnecessary alarm.
"""

FULL_CHECK_INSTRUCTIONS = """Perform a full information check based on the details below. Structure your
response with these exact section headers, in this order:

### Possible General Explanations
List 2-4 general categories or common, non-diagnostic explanations that fit
this symptom pattern. Never state a specific diagnosis.

### Red Flags to Watch For
List specific signs that would mean this needs urgent or same-day medical
attention, even if not present now.

### Self-Care That Commonly Helps
Practical, non-prescription measures (rest, hydration, OTC guidance without
specific dosages, lifestyle adjustments).

### When to See a Doctor
Give three tiers: (1) seek care immediately if..., (2) see a doctor within
a few days if..., (3) this is likely fine to monitor if...

### Questions a Doctor Might Ask
2-3 questions a clinician would likely ask at a visit, so the user can
prepare.

Keep each section to 2-4 short bullet points. Do not diagnose. Do not give
specific drug dosages. If anything described matches a medical emergency,
put a one-line urgent warning BEFORE the sections, not inside them.

Patient-reported details:
{summary}
"""
EMERGENCY_KEYWORDS=["chest pain", "can't breathe", "cannot breathe", "difficulty breathing","suicide", "kill myself", "want to die", "severe bleeding","stroke", "unconscious", "overdose", "not breathing", "seizure"]



def looks_urgent(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in EMERGENCY_KEYWORDS)


@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatOllama(model=MODEL_NAME, base_url=OLLAMA_BASE_URL, temperature=0.4)


def to_lc_messages(history):
    """Convert our simple session history into LangChain message objects."""
    msgs = [SystemMessage(content=SYSTEM_PROMPT)]
    for role, content in history:
        if role == "user":
            msgs.append(HumanMessage(content=content))
        else:
            msgs.append(AIMessage(content=content))
    return msgs


# --------------------------------------------------------------------------
# Streamlit setup
# --------------------------------------------------------------------------
st.set_page_config(page_title="AI Health Companion", page_icon="🩺", layout="centered")

if "history" not in st.session_state:
    st.session_state.history = []  # list of (role, content)

with st.sidebar:
    st.header("🩺 AI Health Companion")
    st.caption(f"Local model via Ollama: `{MODEL_NAME}`")
    st.warning(
        "Informational only — not a substitute for professional medical "
        "advice. In an emergency, call your local emergency number."
    )
    if st.button("Clear chat history"):
        st.session_state.history = []
        st.rerun()

tab_chat, tab_intake, tab_tools = st.tabs(
    ["💬 Chat", "📋 Symptom Intake", "🧮 Wellness Tools"]
)

# --------------------------------------------------------------------------
# TAB 1 — Free-form chat with memory
# --------------------------------------------------------------------------
with tab_chat:
    st.subheader("Ask a health question")

    for role, content in st.session_state.history:
        with st.chat_message(role):
            st.markdown(content)

    user_input = st.chat_input("e.g. What can help with seasonal allergies?")
    if user_input:
        st.session_state.history.append(("user", user_input))
        with st.chat_message("user"):
            st.markdown(user_input)

        if looks_urgent(user_input):
            st.error(
                "🚨 This may describe a medical emergency. If you or someone "
                "else is in immediate danger, call your local emergency "
                "number or go to the nearest emergency room now."
            )

        with st.chat_message("assistant"):
            try:
                llm = get_llm()
                messages = to_lc_messages(st.session_state.history)
                response_box = st.empty()
                full_text = ""
                for chunk in llm.stream(messages):
                    full_text += chunk.content
                    response_box.markdown(full_text + "▌")
                response_box.markdown(full_text)
            except Exception as e:
                full_text = (
                    "⚠️ Couldn't reach Ollama. Make sure it's running "
                    f"(`ollama serve`) and `{MODEL_NAME}` is pulled.\n\n"
                    f"Details: {e}"
                )
                st.error(full_text)

        st.session_state.history.append(("assistant", full_text))

# --------------------------------------------------------------------------
# TAB 2 — Structured symptom intake
# --------------------------------------------------------------------------
with tab_intake:
    st.subheader("Describe your symptoms")
    st.caption("Fill in what applies — this builds a structured summary for the assistant to respond to.")

    with st.form("intake_form"):
        col1, col2 = st.columns(2)
        with col1:
            main_symptom = st.text_input("Main symptom")
            duration = st.selectbox(
                "How long has this been going on?",
                ["< 1 day", "1–3 days", "4–7 days", "1–4 weeks", "> 1 month"],
            )
            severity = st.slider("Severity (1 = mild, 10 = severe)", 1, 10, 4)
        with col2:
            other_symptoms = st.text_area("Any other symptoms?", height=68)
            existing_conditions = st.text_input("Existing conditions or medications (optional)")

        full_check = st.checkbox(
            "Run full check (detailed, structured breakdown)", value=False
        )
        submitted = st.form_submit_button("Get information")

    if submitted:
        if not main_symptom.strip():
            st.warning("Please enter a main symptom first.")
        else:
            summary = (
                f"Main symptom: {main_symptom}\n"
                f"Duration: {duration}\n"
                f"Severity: {severity}/10\n"
                f"Other symptoms: {other_symptoms or 'none reported'}\n"
                f"Existing conditions/medications: {existing_conditions or 'none reported'}"
            )
            combined_text = f"{main_symptom} {other_symptoms}"

            if looks_urgent(combined_text) or severity >= 9:
                st.error(
                    "🚨 Based on what you entered, this could be urgent. "
                    "Please call your local emergency number or go to the "
                    "nearest emergency room now."
                )

            st.markdown("##### Structured summary")
            st.code(summary, language=None)

            with st.spinner("Getting information..."):
                try:
                    llm = get_llm()
                    if full_check:
                        prompt = FULL_CHECK_INSTRUCTIONS.format(summary=summary)
                    else:
                        prompt = (
                            "A user submitted this structured symptom intake form:\n\n"
                            f"{summary}\n\n"
                            "Explain, in plain language, general possibilities for what "
                            "this pattern of symptoms can be associated with, what "
                            "self-care measures commonly help, and what would warrant "
                            "seeing a doctor. Do not diagnose."
                        )
                    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
                    result = llm.invoke(messages)
                    st.markdown("##### Information")
                    st.markdown(result.content)
                except Exception as e:
                    st.error(
                        "⚠️ Couldn't reach Ollama. Make sure it's running and "
                        f"`{MODEL_NAME}` is pulled. Details: {e}"
                    )

# --------------------------------------------------------------------------
# TAB 3 — Wellness calculators (no LLM needed — instant, deterministic)
# --------------------------------------------------------------------------
with tab_tools:
    st.subheader("Quick wellness calculators")

    st.markdown("**BMI Calculator**")
    c1, c2, c3 = st.columns(3)
    with c1:
        weight_kg = st.number_input("Weight (kg)", min_value=1.0, max_value=300.0, value=70.0)
    with c2:
        height_cm = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=170.0)
    with c3:
        st.write("")
        st.write("")
        calc_bmi = st.button("Calculate BMI")

    if calc_bmi:
        height_m = height_cm / 100
        bmi = weight_kg / (height_m ** 2)
        if bmi < 18.5:
            category = "Underweight"
        elif bmi < 25:
            category = "Normal range"
        elif bmi < 30:
            category = "Overweight"
        else:
            category = "Obesity range"
        st.metric("BMI", f"{bmi:.1f}", category)
        st.caption("BMI is a general screening tool, not a diagnosis — it doesn't account for muscle mass, frame, or other factors.")

    st.divider()

    st.markdown("**Daily Water Intake Estimate**")
    w1, w2 = st.columns(2)
    with w1:
        body_weight = st.number_input("Body weight (kg)", min_value=1.0, max_value=300.0, value=70.0, key="water_weight")
    with w2:
        activity = st.selectbox("Activity level", ["Low", "Moderate", "High"])

    if st.button("Estimate water intake"):
        base_ml = body_weight * 33  # common rule-of-thumb: ~33ml per kg
        multiplier = {"Low": 1.0, "Moderate": 1.15, "High": 1.3}[activity]
        total_l = (base_ml * multiplier) / 1000
        st.metric("Suggested daily intake", f"{total_l:.1f} L")
        st.caption("A general estimate — needs vary with climate, health conditions, and pregnancy/breastfeeding status.")

st.divider()
st.caption(
    "This app provides general information only and is not medical advice. "
    "Always consult a qualified healthcare provider for diagnosis or treatment."
)

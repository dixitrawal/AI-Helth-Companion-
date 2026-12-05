# AI Health Companion (LangChain + Ollama + Streamlit)

A different take on the health-info agent: this version uses **LangChain**
to manage the Ollama connection and conversation, and adds two extra tools
beyond free chat.

## Features

- **💬 Chat** — free-form Q&A with conversation memory, streamed responses
- **📋 Symptom Intake** — a structured form (symptom, duration, severity,
  related symptoms, existing conditions) that gets turned into a clear
  summary and sent to the model for general, non-diagnostic information
- **🧮 Wellness Tools** — instant, deterministic calculators (BMI, daily
  water intake) that don't need the LLM at all
- Emergency-keyword and high-severity checks that show a warning banner
  independent of the model's own response

## Setup

1. **Install Ollama**: https://ollama.com/download
2. **Pull a model** (default is `llama3.2`; swap in `app.py` if you'd rather use `phi3:mini` or another):
   ```bash
   ollama pull llama3.2
   ```
3. **Make sure Ollama is running**:
   ```bash
   ollama serve
   ```
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
5. **Run the app**:
   ```bash
   streamlit run app.py
   ```

The app opens at `http://localhost:8501`.

## Notes

- Model & host are set at the top of `app.py` (`MODEL_NAME`, `OLLAMA_BASE_URL`) — change either without touching the rest of the code.
- The LLM connection is cached with `st.cache_resource`, so it's created once per session, not on every message.
- This app is informational only — it does not diagnose, prescribe, or replace a licensed healthcare professional. In an emergency, contact local emergency services immediately.

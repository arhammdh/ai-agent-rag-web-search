import os
import json
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="RAG + Web Search Agent", page_icon="🤖", layout="centered")
st.title("RAG + Web Search Agent")


query = st.text_input("Ask a question", placeholder="Ask a question about your knowledge base or web search")
if st.button("Send") and query.strip():
    try:
        resp = requests.post(
            f"{API_BASE}/chat",
            headers={"Content-Type": "application/json"},
            data=json.dumps({"query": query}),
            timeout=60,
        )
        if resp.ok:
            data = resp.json()
            # st.success(f"Source: {data.get('source', '')}")
            st.write(data.get("answer", "[no answer]"))
        else:
            st.error(f"HTTP {resp.status_code}: {resp.text}")
    except Exception as e:
        st.error(f"Chat request failed: {e}")




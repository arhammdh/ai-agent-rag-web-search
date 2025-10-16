## Simple RAG + Web Search Agent (FastAPI)

An AI Agent system which has RAG (to talk with documents) and web search if RAG is not enough.

- Tech Stack Used:
  - LangGraph/LangChain
  - OpenAI API Key
  - LlamaCloud Parser (Convert PDF into MD files)
  - FastAPI (backend)
  - FAISS (Vector Database)
  - Knowledge Base (Contains PDF and Markdown files)
  - Tavily API Key for Web Search

- Create virtual environment and activate it. I used Python=3.10.12 (recommended)
- After activating the environment, install requirements.txt (`pip install -r requirements.txt`)

- Run the server using following command:
```bash
uvicorn app.api.main:app --reload --port 8000
```

- Test with curl:
```bash
# Health
curl -s http://127.0.0.1:8000/health

# chat example one (RAG)
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"What is DynamicSoft?"}'

# chat example one (RAG)
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"Who is Saeed Khan?"}'

# Another example (Web Search)
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"What is weather today in Pakistan?"}'
```

- Streamlit demo (frontend):
```bash
cd frontend/
streamlit run streamlit_app.py
```

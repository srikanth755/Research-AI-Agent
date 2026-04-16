# 🔬 Autonomous Research Agent

An AI-powered autonomous agent built on **LangChain** and **LangGraph** that handles end-to-end research workflows. Give it a topic, and it will:
1. Break down the query into actionable research sub-tasks.
2. Autonomously execute tool calls to search the web (Tavily) and academic databases (ArXiv, PDFs).
3. Semantically chunk and read underlying documents.
4. Extract deep insights and identify literature research gaps.
5. Compile a structured final Markdown report.

## 🌟 Key Features
- **Provider Agnosticity**: Run fully local (Ollama `llama3.2`) or seamlessly switch to cloud (OpenAI `gpt-4o-mini`).
- **Diverse Memory Backends**: Features short-term agent scratchpads, paired with configurable long-term Vector DBs linking to FAISS (local), Chroma (local), or Pinecone (cloud) for semantic context.
- **Architectural Flexibility**: Exposes the research engine via robust asynchronous FastAPI endpoints and visualizes the logic tree in an interactive Streamlit UI!

## ⚙️ Setup and Installation

1. **Clone the repository**
2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure the environment variables:**
   - Modify the `.env` file variables.
   - At a minimum, provide your `TAVILY_API_KEY`.
   - Defaults to local configurations: `LLM_PROVIDER=ollama` and `VECTOR_STORE_TYPE=faiss`.
4. **Pull Local Models (if keeping Ollama base)**
   Ensure the Ollama application is active before pulling models.
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```

## 🚀 Running the Agent Locally

**1. Ignite the FastAPI Backend**
```bash
uvicorn api.main:app --reload
```
Runs at `http://localhost:8000`. Test via `GET /health`.

**2. Turn on the Streamlit UI** *(open a secondary terminal)*
```bash
streamlit run frontend/streamlit_app.py
```
This spawns an immersive dashboard presenting the research agent's detailed planning, analyzing traces, and final generated report outputs.

## 🐳 Docker Deployment
Easily ship to cloud instances (AWS EC2, Render, Railway).
```bash
docker build -t auto-research-agent .
docker run -p 8000:8000 auto-research-agent
```

## 🧪 Testing Overview
To run integrations testing over our LangGraph memory, node edges, tool bindings, and prompt execution frameworks:
```bash
python -m pytest tests/ -v
```
*(Optionally execute ROUGE scores via quantitative evaluator: `python -m tests.eval_summarization`)*

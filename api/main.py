"""
api/main.py
FastAPI backend exposing the Autonomous Research Agent over HTTP.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

from pipeline.research_pipeline import ResearchPipeline

app = FastAPI(
    title="Autonomous Research Agent API",
    description="API for running research tasks autonomously via LangGraph.",
    version="1.0.0"
)

# Initialize the pipeline globally
try:
    pipeline = ResearchPipeline()
except Exception as e:
    pipeline = None
    print(f"Warning: Failed to initialize ResearchPipeline: {e}")


class ResearchRequest(BaseModel):
    query: str


class ResearchResponse(BaseModel):
    report: str
    plan: List[str]
    summaries: str
    insights: str
    gaps: str
    ideas: str


@app.get("/health")
def health_check():
    """Health check endpoint to verify the API is running."""
    status = "ok" if pipeline is not None else "degraded"
    return {"status": status, "pipeline_initialized": pipeline is not None}


@app.post("/research", response_model=ResearchResponse)
def run_research(request: ResearchRequest):
    """
    Executes a full research session synchronously based on the provided query.
    Note: This endpoint may take several minutes to complete as the agent
    retrieves, reads, analyzes, and writes the report.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=503, 
            detail="Pipeline is not properly initialized. Check environment variables."
        )
    
    try:
        result = pipeline.run(request.query)
        
        return ResearchResponse(
            report=result.get("report", ""),
            plan=result.get("plan", []),
            summaries=result.get("summaries", ""),
            insights=result.get("insights", ""),
            gaps=result.get("gaps", ""),
            ideas=result.get("ideas", "")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

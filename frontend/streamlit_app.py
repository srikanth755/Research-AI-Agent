"""
frontend/streamlit_app.py
Streamlit UI for the Autonomous Research Agent.
Communicates with the FastAPI backend.
"""

import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Autonomous Research Agent", page_icon="🔬", layout="wide")

st.title("🔬 Autonomous Research Agent")
st.write("Enter a research topic, and the agent will autonomously search, analyze, and generate a comprehensive report.")

query = st.text_input("Research Topic", placeholder="e.g., Applications of few-shot learning in medical imaging")

if st.button("Run Research", type="primary"):
    if not query.strip():
        st.warning("Please enter a research topic.", icon="⚠️")
    else:
        st.info("Agent is working... This may take several minutes as it retrieves, reads, and analyzes documents.")
        
        with st.spinner("Executing research pipeline via API..."):
            try:
                # 900 seconds (15 mins) timeout since thorough LLM processing can take a while
                response = requests.post(f"{API_URL}/research", json={"query": query}, timeout=900)
                
                if response.status_code == 200:
                    data = response.json()
                    st.success("Research complete!", icon="✅")
                    
                    st.markdown("---")
                    
                    # Display the final report
                    st.header("📝 Final Report")
                    st.markdown(data.get("report", "No report generated."))
                    
                    st.markdown("---")
                    
                    # Display underlying agent logic in an expander
                    with st.expander("⚙️ View Execution Details", expanded=False):
                        st.subheader("📋 Research Plan Executed")
                        plan = data.get("plan", [])
                        if plan:
                            for idx, step in enumerate(plan):
                                st.write(f"**Step {idx+1}:** {step}")
                        else:
                            st.write("No specific plan generated.")
                        
                        st.subheader("📑 Document Summaries")
                        st.markdown(data.get("summaries", "No summaries available."))
                        
                        st.subheader("💡 Key Insights")
                        st.markdown(data.get("insights", "No insights available."))
                        
                        st.subheader("🧩 Identified Gaps")
                        st.markdown(data.get("gaps", "No gaps identified."))
                        
                        st.subheader("🚀 Proposed Ideas")
                        st.markdown(data.get("ideas", "No ideas generated."))
                
                else:
                    st.error(f"Error from API ({response.status_code}): {response.text}")
                    
            except requests.exceptions.RequestException as e:
                st.error(
                    f"Failed to connect to the backend API. "
                    f"Please ensure the FastAPI server is running at {API_URL}.\n\n"
                    f"Run `uvicorn api.main:app --reload` in a separate terminal. "
                    f"(Detailed Error: {e})"
                )

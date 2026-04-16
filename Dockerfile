# Use an official lightweight Python image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set the working directory
WORKDIR /app

# Install system dependencies required for pdf compilation or db bindings
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Expose ports for FastAPI (8000) and Streamlit (8501)
EXPOSE 8000
EXPOSE 8501

# The execution command. By default, it runs the backend FastAPI over Uvicorn.
# Change this command to `streamlit run frontend/streamlit_app.py --server.port=8501 --server.address=0.0.0.0`
# if deploying strictly as a frontend container.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

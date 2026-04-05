FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY data/ ./data/
COPY env/ ./env/
COPY tasks/ ./tasks/
COPY baselines/ ./baselines/
COPY api/ ./api/
COPY baseline.py .

# Expose port 7860 (required by Hugging Face Spaces)
EXPOSE 7860

# Start the API server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
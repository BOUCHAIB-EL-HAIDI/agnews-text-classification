
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY app/ ./app/
COPY src/ ./src/
COPY models/lstm/ ./models/lstm/
COPY data/processed/glove_sequences/ ./data/processed/glove_sequences/

# Download NLTK resources
RUN python -c "import nltk; nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger_eng')"

# Expose Streamlit port
EXPOSE 8501

# Run Streamlit automatically
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]

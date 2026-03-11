FROM python:3.10-slim

# Install system dependencies including FFmpeg
RUN apt-get update && apt-get install -y ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir setuptools==68.0.0
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire backend directory (which now includes the frontend folder)
COPY . .

# Run the Uvicorn server on the port provided by Render
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "10000"]

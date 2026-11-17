# Use a lightweight Python base image
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies required for image processing (OpenCV/PIL)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install Python dependencies (installing PyTorch CPU version to keep image light)
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Copy the rest of your project code (src/, api/, notebooks/, weights/, app_ui.py, etc.)
COPY . .

# Make the entrypoint script executable
RUN chmod +x entrypoint.sh

# Expose ports for FastAPI (8000) and Streamlit (8501)
EXPOSE 8000 8501

# Set the entrypoint to run our orchestration script
ENTRYPOINT ["./entrypoint.sh"]
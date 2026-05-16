FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*
    
COPY services/render_generator/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY shared/ /app/shared/
COPY services/render_generator/app.py .

# HuggingFace cache → volume
ENV HF_HOME=/models/hf_cache
ENV TRANSFORMERS_CACHE=/models/hf_cache
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXPOSE 8002
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8002", "--workers", "1", "--timeout-keep-alive", "600"]

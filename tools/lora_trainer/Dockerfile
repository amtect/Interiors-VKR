FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY tools/lora_trainer/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY shared/ /app/shared/
COPY tools/lora_trainer/ /app/lora_trainer/

ENV HF_HOME=/models/hf_cache
ENV TRANSFORMERS_CACHE=/models/hf_cache
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV PYTHONPATH=/app/shared:/app/lora_trainer

# Не CMD-сервис: запускается явно через docker compose run lora_trainer
ENTRYPOINT ["python", "/app/lora_trainer/train.py"]

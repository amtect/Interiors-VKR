# ── Base image: PyTorch 2.5.1 ────────────────────────────────────────────────
# PyTorch 2.4 имеет баг в torch.library.infer_schema: он не умеет резолвить
# forward-reference аннотации (когда `from __future__ import annotations`
# превращает `q: torch.Tensor` в строку 'torch.Tensor'). Любой пакет с такой
# регистрацией custom_op'ов (например flash-attn 3) валит импорт diffusers с
# "infer_schema(func): Parameter q has unsupported type torch.Tensor".
#
# В PyTorch 2.5 этот баг починен upstream — infer_schema корректно eval'ит
# string-аннотации. Переезжаем на 2.5.1 — это убирает проблему в корне.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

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

COPY services/inpainting/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Опциональные зависимости для FLUX-версии (bitsandbytes, новый diffusers и т.п.).
COPY services/inpainting/requirements_flux.txt* /tmp/
RUN if [ -f /tmp/requirements_flux.txt ]; then \
        pip install --no-cache-dir -r /tmp/requirements_flux.txt ; \
    fi

# ── Сносим flash-attn 3.x ────────────────────────────────────────────────────
# pytorch/pytorch:2.4.1 base-образ часто предустанавливает flash-attn 3 в виде
# отдельных пакетов. Его FA3-функции зарегистрированы через @torch.library.custom_op
# с forward-references в аннотациях ('torch.Tensor'), что несовместимо с
# torch.library.infer_schema в PyTorch 2.4 → diffusers падает на импорте
# AutoencoderKL с "infer_schema(func): Parameter q has unsupported type torch.Tensor".
#
# Простой `pip uninstall flash-attn` не достаёт некоторые альтернативные имена
# и conda-installed копии. Сносим по всем фронтам:
RUN set -eux; \
    pip uninstall -y flash-attn flash_attn flash-attn-3 flash_attn_3 \
                     flashattn flash-attention flash_attention \
                     fa3 hopper_flash_attn 2>/dev/null || true; \
    # вычистить любые директории site-packages, начинающиеся с flash*
    for d in /opt/conda/lib/python*/site-packages /usr/lib/python*/site-packages \
             /usr/local/lib/python*/site-packages; do \
      if [ -d "$d" ]; then \
        find "$d" -maxdepth 1 -iname "flash*" -exec rm -rf {} + 2>/dev/null || true; \
        find "$d" -maxdepth 1 -iname "fa3*"   -exec rm -rf {} + 2>/dev/null || true; \
      fi; \
    done; \
    # Проверить что больше не импортируется. ВАЖНО: importlib.util — это
    # подмодуль, его нужно импортировать ЯВНО (`import importlib` его не тянет).
    python -c "import importlib.util, sys; \
mods=['flash_attn','flash_attn_3','flash_attn_interface','fa3']; \
left=[m for m in mods if importlib.util.find_spec(m) is not None]; \
print('flash-attn modules left:', left); \
sys.exit(1 if left else 0)"

# Доп. страховка: переменные окружения чтобы transformers/diffusers не пытались
# подключить flash-attn даже если оно вдруг каким-то путём окажется в среде.
ENV TRANSFORMERS_NO_ADVISORY_WARNINGS=1
ENV DIFFUSERS_DISABLE_TELEMETRY=1

COPY shared/ /app/shared/
# Копируем ВСЕ .py из services/inpainting/ — это app.py, inpaint_core_v9.py,
# app_v9.py, inpaint_core_flux.py, app_flux.py и т.д.
COPY services/inpainting/*.py /app/
COPY services/inpainting/ui/ /app/ui/

ENV HF_HOME=/models/hf_cache
ENV TRANSFORMERS_CACHE=/models/hf_cache
ENV UI_DIR=/app/ui
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXPOSE 8003
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8003", "--workers", "1", "--timeout-keep-alive", "600"]

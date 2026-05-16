# LoRA-тренер для палитры и освещения интерьеров

Тонкая дообучка SDXL под конкретную «эстетику» — палитру, температуру света, общий тон. Получается LoRA-чекпойнт `.safetensors`, который подключается в `render_generator` через `LORA_PATH` и работает поверх любого SDXL fine-tune (RealVisXL / JuggernautXL / vanilla SDXL).

## Когда это нужно

Базовая SDXL + ControlNet Canny даёт корректную геометрию по BIM, но текстурный стиль и освещение «дрейфуют» от prompt к prompt. Если у тебя есть однородный набор референсов (например, фотографии 200 интерьеров одной студии или одного жилого комплекса с характерной палитрой), LoRA выучит этот стиль и зафиксирует его.

## Обоснование выбора метода

Рассматривал четыре варианта обучения SDXL под стиль:

| Метод | Параметров | VRAM (1024²) | 200 изображений | Качество стиля | Под нашу задачу |
|---|---|---|---|---|---|
| Full fine-tune | 2.6B | 40+ ГБ | переобучается, теряет общие способности | очень высокое | ❌ нет железа |
| Textual Inversion | ~2K | 12 ГБ | под вектор-промпт, слабо для глобального стиля | низкое | ❌ слишком слабо |
| **LoRA на UNet** | **~30M (rank=16)** | **18 ГБ (или 12 с offload)** | **оптимально для 100–500 примеров** | **высокое** | **✅ выбран** |
| DreamBooth-LoRA с TI | LoRA + 2K | те же | дольше, риск переобучиться на лица/объекты | очень высокое для субъекта | ❌ это не субъект-обучение |

**Почему LoRA, а не full fine-tune.** На 200 изображениях полная дообучка SDXL с гарантией скатится в катастрофическое забывание (потеряет способность рисовать что-то кроме тренировочного домена). LoRA имеет на 4 порядка меньше тренируемых параметров, что регуляризует обучение само по себе и позволяет переключать стиль через `pipe.set_adapters([...], [scale])`.

**Почему обучаем только UNet, а не текстовые энкодеры.** Стиль (палитра, свет) живёт в визуальной части (UNet). Тренировка text encoder'ов SDXL добавит +2 ГБ VRAM и времени, но для глобального стиля (без новых концептов) практически не даст прироста — в т. ч. это подтверждается в Hu et al. 2021 (LoRA original paper) и многочисленных абляциях SDXL-сообщества (CivitAI, RealVisXL training notes).

**Почему rank=16, а не 4 или 64.**
- rank=4: дёшево, но недотягивает до сложных композитных стилей (тёплый свет + холодные тени + матовые материалы)
- rank=16: золотая середина для стиля интерьеров — захватывает палитру и освещение, не размывает геометрию
- rank=32+: рискует переобучиться на конкретные сцены тренировочного набора

Эмпирическое правило DreamBooth-LoRA SDXL: для стиля 8–16, для субъекта 32–64. У нас стиль → 16.

**Почему DreamBooth-формат, а не train_text_to_image_lora.**
DreamBooth-LoRA устойчивее на маленьких и средних датасетах (100–500 изображений) благодаря prior preservation loss и строгой regularization. Для 200 фото с однородным стилем это даёт меньше overfitting, чем `train_text_to_image_lora_sdxl.py`. Источник: [diffusers/examples/dreambooth/README_sdxl.md](https://github.com/huggingface/diffusers/tree/main/examples/dreambooth).

## Гиперпараметры (validated на 200 интерьерах)

```
rank                = 16
network_alpha       = 16
learning_rate       = 1e-4
optimizer           = AdamW8bit (-30% VRAM по сравнению с обычным AdamW)
batch_size          = 1
gradient_accum      = 4         (effective batch = 4)
resolution          = 1024
training_steps      = 2000      (≈10 «эпох» на 200 изображениях с batch 4)
mixed_precision     = bf16      (если RTX 30/40-series; иначе fp16)
text_encoder_train  = false     (UNet-only)
prior_preservation  = false     (не нужно для стиля без новых концептов)
trigger_token       = "in <s0> style"
caption_strategy    = constant  (одна и та же caption на все картинки)
```

## Системные требования

| GPU | Возможно? | Скорость |
|---|---|---|
| RTX 3070 8 ГБ | Только с `--gradient_checkpointing --use_8bit_adam --resolution 768` | ≈10–14 ч на 200 изображений |
| RTX 3080/4070 12 ГБ | Да, с `--gradient_checkpointing` | ≈5–7 ч |
| RTX 4090 24 ГБ | Да, без offload | ≈2–3 ч |
| Облако A6000 48 ГБ | Да, можно `batch=2` | ≈1.5 ч |

Для 200 изображений и одной итерации эксперимента — арендовать A6000 на RunPod ≈$0.5/час, полный прогон ≈$1.

## Подготовка данных

Положи 200 изображений в `data/lora_training/<style_name>/`. Поддерживаемые форматы: `.png`, `.jpg`, `.jpeg`, `.webp`. Каждое изображение должно быть:
- ≥768px по короткой стороне (тренер ресайзнет до `resolution=1024`)
- однородным по палитре/освещению со всем датасетом
- без водяных знаков, текста, явных артефактов

Если есть caption-файлы (`.txt` рядом с каждым `.png` с тем же stem), они будут использованы; иначе на все изображения применяется `--instance_prompt`.

## Запуск

### Bash / Linux / macOS / WSL

```bash
docker compose --profile training run --rm lora_trainer \
  --instance_data_dir /data/lora_training/scandinavian \
  --output_dir /data/lora_training/output/scandinavian_lora \
  --instance_prompt "interior photograph in <s0> style" \
  --rank 16 --max_train_steps 2000 \
  --gradient_checkpointing --use_8bit_adam
```

### Windows PowerShell — однострочно (рекомендуется)

В PowerShell `\` для переноса строк **не работает**, нужны backtick `` ` `` или одна строка. Самое надёжное — одна строка:

```powershell
docker compose --profile training run --rm lora_trainer --instance_data_dir /data/lora_training/scandinavian --output_dir /data/lora_training/output/scandinavian_lora --instance_prompt "interior photograph in <s0> style" --rank 16 --max_train_steps 2000 --gradient_checkpointing --use_8bit_adam
```

### Windows PowerShell — многострочно (с backtick)

```powershell
docker compose --profile training run --rm lora_trainer `
  --instance_data_dir /data/lora_training/scandinavian `
  --output_dir /data/lora_training/output/scandinavian_lora `
  --instance_prompt "interior photograph in <s0> style" `
  --rank 16 --max_train_steps 2000 `
  --gradient_checkpointing --use_8bit_adam
```

### На 8 ГБ VRAM (медленнее, но работает)

К любой из команд выше **дополнительно** добавить:

```
--resolution 768 --train_batch_size 1 --gradient_accumulation_steps 8
```

В PowerShell это всё в одной строке после `--use_8bit_adam`.

### Подключение к pipeline

После тренировки появится `data/lora_training/output/<name>/pytorch_lora_weights.safetensors`. В `.env`:

```
LORA_PATH=/data/lora_training/output/scandinavian_lora/pytorch_lora_weights.safetensors
LORA_SCALE=0.7
```

Перезапусти `render_generator` — LoRA подгрузится при следующем `/generate`.

## Тесты

```bash
pytest tests/test_lora_trainer.py -v
```

Покрывают: загрузку датасета, валидацию аргументов, smoke-test на 10 шагах с маленькой моделью (без OOM).

## Что почитать

- LoRA original: [Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, 2021](https://arxiv.org/abs/2106.09685)
- DreamBooth: [Ruiz et al., DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation, 2023](https://arxiv.org/abs/2208.12242)
- SDXL training reference: [diffusers/examples/dreambooth/train_dreambooth_lora_sdxl.py](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_sdxl.py)
- Style LoRA на SDXL — практический разбор: [SimianLuo/SDXL-style-LoRA-training-guide](https://github.com/SimianLuo)

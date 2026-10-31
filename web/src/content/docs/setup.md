# راه‌اندازی و زیرساخت

## ابزارها و دلیل انتخاب

| ابزار | نقش | چرا |
|---|---|---|
| uv | مدیریت پایتون ۳.۱۲ و وابستگی‌ها، فایل قفل `uv.lock` | سریع، تکرارپذیر و نسخه‌ی پایتون را هم خودش نصب می‌کند |
| PyTorch 2.14 (CUDA 12.6) | اجرای مدل لوکال روی GPU | RTX 2080 Max-Q با compute capability 7.5 را پشتیبانی می‌کند |
| transformers 5.x | بارگذاری Qwen2.5-1.5B-Instruct و `generate` | شمارش دقیق توکن و کنترل seed در همان پردازه |
| LangGraph 1.2 | تعریف گره‌ها و مسیرهای چرخه | الزام صورت تمرین |
| OpenAI SDK | اتصال به AvalAI | AvalAI سازگار با OpenAI است |
| FastAPI + SSE | اجرای زنده‌ی اپیزود برای وب | پخش رویدادها همان لحظه |
| Next.js 16 + pnpm | همین وب‌سایت | نمایش زنده، بازپخش، نتایج و مستندات |
| Docker Compose | اجرای api و web در کانتینر | با پشتیبانی GPU از طریق WSL2 |

## نصب

```bash
uv sync                              # پیش‌فرض: torch با CUDA 12.6 (گروه gpu)
uv sync --no-group gpu --group cpu   # بدون کارت گرافیک NVIDIA
uv sync --no-group gpu               # فقط API، بدون torch
cp .env.example .env         # AVALAI_API_KEY را این‌جا بگذارید
```

torch در دو گروه وابستگی `gpu` و `cpu` تعریف شده که با هم تداخل دارند (`conflicts` در `pyproject.toml`) و هر کدام از ایندکس جداگانه‌ی PyTorch نصب می‌شود. `gpu` گروه پیش‌فرض است تا `uv run` آن را حذف نکند.

## اجرا

```bash
uv run escape-room play --system two_agent --seed 11
uv run escape-room experiment                     # ۵ جفت با مدل لوکال
uv run escape-room experiment --provider gpt-4o-mini-avalai
uv run escape-room optimal                        # مسیرهای مرجع با دانش کامل
uv run escape-room serve                          # API برای وب روی پورت 8000
pnpm --dir web dev                                # وب روی پورت 3000
```

## سخت‌افزار و تصمیم‌های اجرای لوکال

لپ‌تاپ: RTX 2080 Max-Q با ۸ گیگابایت VRAM، Core i7-9750H و ۳۲ گیگابایت RAM.

- مدل ۱.۵ میلیارد پارامتری در fp16 حدود ۳.۱ گیگابایت است و کامل روی GPU جا می‌شود، پس **Quantization لازم نیست** و استفاده نشده (Quantization یک متغیر مخدوش‌کننده‌ی اضافه بود).
- معماری Turing از bfloat16 بومی پشتیبانی نمی‌کند؛ کد با `dtype: auto` روی این کارت fp16 و روی Ampere به بعد bf16 انتخاب می‌کند:

```source src/escape_room/llm/transformers_client.py#_pick_dtype
```

## Docker

```bash
docker compose up -d --build       # api با GPU و web
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build   # بدون GPU
```

- `api.Dockerfile` با آرگومان `TORCH_GROUP` بین torch مخصوص GPU و CPU انتخاب می‌کند.
- وزن‌های مدل در volume به نام `hf-cache` می‌مانند تا با هر build دوباره دانلود نشوند.
- `web.Dockerfile` از ریشه‌ی مخزن build می‌شود تا صفحه‌های مستندات بتوانند کد واقعی را نمایش دهند.

```source docker-compose.yml
```

## آزمون‌ها

```bash
uv run pytest
```

آزمون‌ها به GPU نیاز ندارند: یک `ScriptedClient` جای مدل را می‌گیرد و پاسخ‌ها را از روی پرامپت می‌سازد. این آزمون‌ها همه‌ی مسیرهای گراف (تأیید، اصلاح، Fallback، پایان بودجه) و عدم نشت اطلاعات را پوشش می‌دهند.

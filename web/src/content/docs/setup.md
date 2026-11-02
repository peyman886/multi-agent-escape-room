# راه‌اندازی و زیرساخت

## ابزارها و دلیل انتخاب

| ابزار | نقش | چرا |
|---|---|---|
| uv | مدیریت پایتون ۳.۱۲ و وابستگی‌ها، فایل قفل `uv.lock` | سریع، تکرارپذیر و نسخه‌ی پایتون را هم خودش نصب می‌کند |
| Ollama (Docker، GPU) | اجرای لوکال Qwen3-4B-Instruct-2507 با وزن‌های `Q8_0` | مدل ۴B را در ۸ گیگابایت VRAM جا می‌دهد و seed و نمونه‌برداری را کنترل می‌کند |
| transformers 5.x | tokenizer و قالب چت مدل | ساختن پرامپت و شمارش دقیق توکن؛ اجرای in-process روی GPUهای بزرگ‌تر |
| LangGraph 1.2 | تعریف گره‌ها و مسیرهای چرخه | الزام صورت تمرین |
| OpenAI SDK | endpointهای سازگار با OpenAI (اختیاری) | همان رابط برای اجرای مدل از طریق API |
| FastAPI + SSE | اجرای زنده‌ی اپیزود برای وب | پخش رویدادها همان لحظه |
| Next.js 16 + pnpm | همین وب‌سایت | نمایش زنده، بازپخش، نتایج و مستندات |
| Docker Compose | اجرای ollama، api و web در کانتینر | با پشتیبانی GPU از طریق WSL2 |

## نصب

```bash
uv sync                              # پیش‌فرض: torch با CUDA 12.6 (گروه gpu)
uv sync --no-group gpu --group cpu   # بدون کارت گرافیک NVIDIA
uv sync --no-group gpu               # فقط API، بدون torch
docker compose up -d ollama                                  # سرور مدل روی GPU
docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q8_0
```

torch در دو گروه وابستگی `gpu` و `cpu` تعریف شده که با هم تداخل دارند (`conflicts` در `pyproject.toml`) و هر کدام از ایندکس جداگانه‌ی PyTorch نصب می‌شود. `gpu` گروه پیش‌فرض است تا `uv run` آن را حذف نکند.

## اجرا

```bash
uv run escape-room play --system two_agent --seed 11
uv run escape-room tune                           # جست‌وجوی شبکه‌ای پارامترها روی seedهای تنظیم
uv run escape-room experiment                     # ۱۰ جفت ارزیابی نهایی با مدل لوکال
uv run escape-room optimal                        # مسیرهای مرجع با دانش کامل
uv run escape-room serve                          # API برای وب روی پورت 8000
pnpm --dir web dev                                # وب روی پورت 3000
```

## سخت‌افزار و تصمیم‌های اجرای لوکال

لپ‌تاپ: RTX 2080 Max-Q با ۸ گیگابایت VRAM، Core i7-9750H و ۳۲ گیگابایت RAM.

- مدل ۴ میلیارد پارامتری در fp16 حدود ۸ گیگابایت است و با KV cache در این کارت جا نمی‌شود؛ برای همین وزن‌های GGUF با Quantization هشت‌بیتی `Q8_0` (حدود ۴٫۳ گیگابایت، تقریباً بدون افت کیفیت) با Ollama روی GPU اجرا می‌شوند.
- `OLLAMA_NUM_PARALLEL=1`: یک درخواست در هر لحظه، تا مدل و KV cache کامل روی GPU بمانند.
- در `docker-compose.yml` سرویس `ollama` کارت گرافیک را رزرو می‌کند؛ `api` فقط tokenizer لازم دارد و torch نسخه‌ی CPU می‌گیرد.

## Docker

```bash
docker compose up -d --build       # ollama (GPU)، api و web
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build   # بدون GPU
```

- مدل در سرویس `ollama` اجرا می‌شود و وزن‌هایش در volume به نام `ollama-models` می‌مانند تا با هر build دوباره دانلود نشوند.
- `api.Dockerfile` با آرگومان `TORCH_GROUP` بین torch مخصوص GPU و CPU انتخاب می‌کند؛ در compose نسخه‌ی CPU کافی است چون api فقط tokenizer را لازم دارد (فایل‌هایش در volume به نام `hf-cache`).
- `web.Dockerfile` از ریشه‌ی مخزن build می‌شود تا صفحه‌های مستندات بتوانند کد واقعی را نمایش دهند.

```source docker-compose.yml
```

## آزمون‌ها

```bash
uv run pytest
```

آزمون‌ها به GPU نیاز ندارند: یک `ScriptedClient` جای مدل را می‌گیرد و پاسخ‌ها را از روی پرامپت می‌سازد. این آزمون‌ها همه‌ی مسیرهای گراف (تأیید، اصلاح، Fallback، پایان بودجه) و عدم نشت اطلاعات را پوشش می‌دهند.

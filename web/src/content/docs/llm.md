# مدل زبانی، بودجه‌ی توکن و seed

## یک رابط، دو پیاده‌سازی

```source src/escape_room/llm/base.py#LLMClient
```

| پیاده‌سازی | کجا اجرا می‌شود | شمارش توکن | Prefill |
|---|---|---|---|
| `TransformersChatClient` | داخل همان پردازه روی GPU لپ‌تاپ (fp16) | دقیق، با tokenizer خود مدل | دارد |
| `OpenAIChatClient` | AvalAI (هر endpoint سازگار با OpenAI) | از `usage` پاسخ API | ندارد؛ JSON mode |

انتخاب پیاده‌سازی فقط در `factory.py` است؛ بقیه‌ی کد هیچ‌وقت نام کلاس‌های واقعی را نمی‌بیند.

```source src/escape_room/llm/factory.py#create_client
```

## اجرای لوکال: Qwen2.5-1.5B-Instruct

```source src/escape_room/llm/transformers_client.py#complete
```

- پرامپت = قالب چت خود مدل (`apply_chat_template`) + prefill. همیشه یک پیام system فرستاده می‌شود، چون Qwen در نبود آن یک پرامپت سیستم پیش‌فرض اضافه می‌کند.
- **توکن ورودی** طول همین رشته‌ی توکن‌شده است و **توکن خروجی** تعداد idهای تولیدشده (شامل توکن پایان نوبت). هر دو دقیق‌اند.
- `repetition_penalty=1.0` صریحاً داده می‌شود؛ مقدار پیش‌فرض کارت مدل ۱٫۱ است که برای JSON (با کاراکترهای تکراری `"` و `{`) مضر است.

## بودجه‌ی ۳۰ هزار توکنی

```source src/escape_room/llm/base.py#TokenBudget
```

قبل از **هر** فراخوانی، اگر `used + prompt + max_new_tokens > 30000` باشد، فراخوانی انجام نمی‌شود و اپیزود با `token_budget` تمام می‌شود. بنابراین بودجه هرگز رد نمی‌شود. فراخوانی‌های Producer، Critic و اصلاح همه از همین بودجه کم می‌کنند؛ Fallback قاعده‌محور توکنی مصرف نمی‌کند.

```source src/escape_room/llm/base.py#BudgetedLLM
```

`BudgetedLLM` یک decorator ساده است: همان رابط کلاینت را دارد، بودجه را چک و شارژ می‌کند و تعداد فراخوانی هر نقش را می‌شمارد.

## seed و اعداد تصادفی مشترک

```source src/escape_room/llm/base.py#call_seed
```

seed هر فراخوانی از `(pair_seed, step, role, attempt)` مشتق می‌شود. در یک جفت، Producer در هر دو سیستم در گام‌های متناظر **همان عدد تصادفی** را می‌گیرد (common random numbers)؛ این واریانس مقایسه‌ی جفتی را کم می‌کند. تا وقتی دو سیستم وضعیت یکسانی دارند، پیشنهاد Producer هم یکسان است و تفاوت فقط از نقد Critic شروع می‌شود.

## تنظیمات تولید

| تنظیم | مقدار | دلیل |
|---|---|---|
| temperature | 0.3 | کم ولی غیر صفر تا seedها واقعاً پنج اجرای متفاوت بسازند |
| top_p | 0.8 | مقدار رسمی کارت مدل |
| top_k | 20 | مقدار رسمی کارت مدل |
| repetition_penalty | 1.0 | بدون جریمه‌ی تکرار برای JSON |
| max_new_tokens | 64 برای Producer و 128 برای Critic | JSON اقدام حدود ۲۰ توکن و نقد حدود ۵۰ توکن است |
| quantization | ندارد | fp16 روی GPU جا می‌شود |

## API: AvalAI

AvalAI مدل Qwen2.5-1.5B را ندارد؛ برای همین آزمایش API با `gpt-4o-mini` انجام شده و فقط **آزمایش تکمیلی** است. در API، `top_k` و `repetition_penalty` جزو Chat Completions نیستند و استفاده نمی‌شوند؛ این در `manifest.json` همان اجرا ثبت شده است.

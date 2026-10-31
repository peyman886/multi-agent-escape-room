# مدل زبانی، بودجه‌ی توکن و seed

## مدل: Qwen3-4B-Instruct-2507

Producer و Critic در هر دو سیستم **یک مدل** هستند: `Qwen3-4B-Instruct-2507`، نسخه‌ی non-thinking از Qwen3 با ۴ میلیارد پارامتر. چون این نسخه حالت thinking ندارد، خروجی فقط همان JSON است و توکنی صرف استدلال پنهان نمی‌شود.

| مورد | مقدار |
|---|---|
| اجرا | سرور Ollama روی GPU لپ‌تاپ (کانتینر Docker) |
| وزن‌ها | GGUF با Quantization هشت‌بیتی `Q8_0` (حدود ۴٫۳ گیگابایت) |
| چرا Quantization | مدل ۴B در fp16 حدود ۸ گیگابایت است و با KV cache در کارت ۸ گیگابایتی جا نمی‌شود؛ `Q8_0` تقریباً بدون افت کیفیت است |
| قالب چت | قالب خود مدل از tokenizer هاگینگ‌فیس، ارسال در حالت `raw` |

## یک رابط، چند پیاده‌سازی

```source src/escape_room/llm/base.py#LLMClient
```

| پیاده‌سازی | کجا اجرا می‌شود | شمارش توکن | Prefill |
|---|---|---|---|
| `OllamaChatClient` | سرور Ollama روی GPU (پیش‌فرض) | ورودی دقیق با tokenizer مدل، خروجی از `eval_count` | دارد |
| `TransformersChatClient` | داخل همان پردازه (برای GPU بزرگ‌تر، بدون Quantization) | دقیق | دارد |
| `OpenAIChatClient` | هر endpoint سازگار با OpenAI | از `usage` پاسخ | ندارد؛ JSON mode |

انتخاب پیاده‌سازی فقط در `factory.py` است؛ بقیه‌ی کد هیچ‌وقت نام کلاس‌های واقعی را نمی‌بیند.

```source src/escape_room/llm/factory.py#create_client
```

## قالب چت و شمارش دقیق توکن

```source src/escape_room/llm/chat_template.py#ChatTemplate
```

پرامپت با قالب چت خود مدل ساخته می‌شود و prefill (مثلاً `{"action": "`) به انتهایش اضافه می‌شود. همین رشته هم به Ollama فرستاده می‌شود (با `raw: true`، یعنی Ollama قالب دیگری اعمال نمی‌کند) و هم با tokenizer شمرده می‌شود؛ پس توکن ورودی‌ای که از بودجه کم می‌شود دقیقاً همان چیزی است که مدل دیده است. تعداد توکن خروجی را خود Ollama برمی‌گرداند.

```source src/escape_room/llm/ollama_client.py#complete
```

## بودجه‌ی توکن

```source src/escape_room/llm/base.py#TokenBudget
```

قبل از **هر** فراخوانی، اگر `used + prompt + max_new_tokens` از بودجه بیشتر شود، فراخوانی انجام نمی‌شود و اپیزود با `token_budget` تمام می‌شود. بنابراین بودجه هرگز رد نمی‌شود. فراخوانی‌های Producer، Critic و اصلاح همه از همین بودجه کم می‌کنند؛ Fallback قاعده‌محور توکنی مصرف نمی‌کند.

```source src/escape_room/llm/base.py#BudgetedLLM
```

## seed و اعداد تصادفی مشترک

```source src/escape_room/llm/base.py#call_seed
```

seed هر فراخوانی از `(pair_seed, step, role, attempt)` مشتق می‌شود و به Ollama داده می‌شود. در یک جفت، Producer در هر دو سیستم در گام‌های متناظر **همان عدد تصادفی** را می‌گیرد؛ تا وقتی دو سیستم وضعیت یکسانی دارند، پیشنهاد Producer هم یکسان است و تفاوت فقط از نقد Critic شروع می‌شود.

## تنظیمات تولید

نقطه‌ی شروع، تنظیمات پیشنهادی Qwen برای حالت non-thinking است (`temperature=0.7, top_p=0.8, top_k=20, min_p=0`). سپس با فرمان `escape-room tune` یک جست‌وجوی شبکه‌ای روی `temperature` و `top_p` اجرا شد؛ هر تنظیم روی seedهای جداگانه‌ی تنظیم (نه seedهای ۵ جفت گزارش‌شده) و با **هر دو سیستم** آزموده شد و معیار انتخاب، میانگین امتیاز هر دو سیستم بود تا انتخاب به نفع یکی نباشد. جدول آن در [نتایج](/docs/results) و گزارش آمده است.

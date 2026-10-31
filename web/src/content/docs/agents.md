# Producer، Critic و پرامپت‌ها

## Producer

Producer فقط پیشنهاد می‌دهد و خروجی خودش را بررسی نمی‌کند؛ بررسی کار Validator است. در فراخوانی اول `feedback` خالی است و در دور اصلاح، دلیل رد شدن به پرامپت اضافه می‌شود.

```source src/escape_room/producer.py
```

**Prefill**: متن `{"action": "` به انتهای قالب چت اضافه می‌شود؛ مدل مجبور است پاسخ را از داخل JSON ادامه دهد و متن آزادی قبل از آن نمی‌نویسد. این روش برای مدل لوکال است؛ APIهای چت ادامه‌دادن پیام دستیار را پشتیبانی نمی‌کنند و به‌جایش JSON mode فعال می‌شود.

## Critic

```source src/escape_room/critic.py#Critic
```

- Prefill منتقد `{"reason": "` است: مدل **اول استدلال می‌کند و بعد تصمیم می‌گیرد**. مطالعه‌ی Tam و همکاران (2024) نشان داد محدودیت قالب، استدلال را تضعیف می‌کند و قرار دادن استدلال قبل از حکم این اثر را کم می‌کند.
- اگر خروجی منتقد قابل خواندن نباشد، به‌صورت محافظه‌کارانه «رد» حساب می‌شود (نمی‌تواند چیزی را تأیید کند) و در لاگ `critic_parse_errors` ثبت می‌شود، ولی جریمه‌ی I ندارد چون I فقط برای پیشنهادهای Producer تعریف شده.
- Critic **همیشه** اجرا می‌شود، حتی وقتی Validator رد کرده، چون چرخه‌ی صورت تمرین می‌گوید Critic اقدام و گزارش Validator را بررسی می‌کند و `suggestion` او ورودی اصلاح و Fallback است.

## پرامپت‌ها: تقسیم کار

پرامپت‌ها نقش‌ها را از هم جدا می‌کنند و هیچ‌کدام دستورالعمل مخصوص یک اتاق یا فهرست اقدام‌های مجاز ندارند:

| | Producer | Critic |
|---|---|---|
| قواعد بازی، نقشه، امتیاز، شکل اقدام‌ها | دارد | دارد |
| معیارهای ارزیابی | ندارد | قانونی بودن (Validator مرجع است)، پیشرفت، اطلاعات و امتیاز اتاق inspect‌نشده، اتلاف |
| تاریخچه | ۴ اقدام آخر با نتیجه‌ی هر کدام | همه‌ی اقدام‌ها با اتاق بعد از هر کدام (برای دیدن حلقه) |
| خروجی | JSON اقدام | JSON نقد: reason، issue، suggestion، approved |

```source src/escape_room/prompts.py#PromptBook
```

ساختار پیام کاربر Producer در هر گام:

```text
Observation: {...مشاهده‌ی فعلی...}
Memory: visited: ... | inspected: ... | keys seen: ... | clues found: 2 | doors unlocked: none
Current room already inspected: no
Recent actions:
3. inspect -> Tall bookshelves surround a reading desk. You see: brass_key (key): ...
4. move north -> You walk north into the study.
Actions used: 4 of 30.
```

در دور اصلاح این بخش اضافه می‌شود (خط Critic فقط در سیستم دوعاملی):

```text
Your previous proposal was rejected.
Proposal: {"action": "use", "parameters": {"object_id": "silver_key", "target_id": "east"}}
Validator: invalid (E_NOT_IN_INVENTORY: You do not carry silver_key; pick it up first.)
Critic: issue='...'; reason='...'; suggestion='use silver_key inventory'
Give a corrected action as ONE JSON object.
```

## صرفه‌جویی در توکن

بودجه‌ی هر اپیزود برای هر دو سیستم ۶۰ هزار توکن است و سیستم دوعاملی به‌ازای هر اقدام تقریباً دو برابر فراخوانی دارد، پس:

- تاریخچه به‌صورت **پنجره‌ی لغزان** است (۴ اقدام آخر، `history_window`) و پیام هر اقدام کوتاه می‌شود.
- به‌جای کل تاریخچه، خلاصه‌ی **قطعی و غیر LLM** به نام `Memory` می‌آید (اتاق‌های دیده‌شده، inspect‌شده، کلیدهای دیده‌شده، درهای بازشده).
- خلاصه‌سازی با LLM انجام نمی‌شود: هم توکن مصرف می‌کند و هم ممکن است توهم بسازد.

## حافظه‌ی قابل مشاهده

```source src/escape_room/memory.py#VisibleMemory
```

هر فیلد از یک `Observation` یا اقدامی که خود سیستم اجرا کرده ساخته می‌شود؛ بنابراین اطلاعات اتاق دیده‌نشده راهی به این‌جا ندارد. آزمون `test_prompts_never_reveal_unvisited_rooms` تمام پرامپت‌های یک اپیزود را می‌گیرد و بررسی می‌کند هیچ سرنخی از اتاقی که هنوز inspect نشده در آن‌ها نیامده باشد.

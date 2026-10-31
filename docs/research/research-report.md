# گزارش پیاده‌سازی تمرین ۱ سیستم‌های چندعاملی: Producer–Critic در LangGraph با Qwen2.5-1.5B-Instruct

بهترین مسیر برای رسیدن به ددلاین این است: یک graph builder واحد با فلگ `use_critic` در LangGraph 1.2.x بسازید، مدل Qwen2.5-1.5B-Instruct را محلی با transformers 5.x و تولید ساده (بدون constrained decoding) به‌همراه assistant-prefill و parser سخت‌گیر اجرا کنید، Fallback را کاملاً rule-based (BFS روی نقشه‌ی شناخته‌شده) بنویسید و ۵ جفت اجرا را فقط با آمار توصیفی و تفاضل‌های زوجی گزارش کنید. دلیل: با n=5 هیچ آزمون معناداری قابل اتکا نیست و کمترین p-value دوطرفه‌ی Wilcoxon برابر 0.0625 است.

## TL;DR

- **معماری:** یک `build_graph(env, llm, use_critic)` بنویسید که nodeهای `producer`، `validator`، `critic`، `fallback` و `execute` را به اشتراک می‌گذارد. Baseline فقط node منتقد را حذف می‌کند و بقیه‌ی کد یکی است. `recursion_limit=300` را در سطح بالای config بدهید، چون بدترین حالت ۸ superstep برای هر action و ۳۰ action است.
- **JSON و توکن:** تولید را با `model.generate` ساده انجام دهید، assistant prefill (`{"action": "`) بگذارید و parser سخت‌گیر بدون repair داشته باشید. خطای ساختاری و خطای legality را جدا لاگ کنید، توکن‌ها را دقیقاً با `apply_chat_template` و طول ids تولیدشده بشمارید و قبل از هر فراخوانی چک کنید که `used + n_in + max_new_tokens ≤ 30000` باشد.
- **تصمیم‌ها:**
  - جهت‌ها کامل و lowercase باشند (`south` از Entrance به Central Hall).
  - شناسه‌ی کلیدها `key_brass` و `key_silver` باشد.
  - `target_id` برای برداشتن `"inventory"` و برای بازکردن قفل **جهت** در قفل‌شده از اتاق فعلی باشد.
  - Fallback از نوع rule-based باشد.
  - تنظیمات تولید: `temperature=0.3`، `top_p=0.8`، `top_k=20` و `repetition_penalty=1.0`.
  - مسیر بهینه‌ی مرجع ۹ action با پاداش 120 است.

---

## ۱. خلاصه‌ی اجرایی: ۱۰ توصیه‌ی کلیدی

1. **یک graph builder با فلگ:** `build_graph(env, llm, use_critic: bool)`. همه‌ی nodeها، Validator، Env، Fallback، prompt سازنده‌ی Producer و لاگر مشترک‌اند و فقط node `critic` و یک edge تغییر می‌کند. این همان «fair baseline» است که rubric روی آن ۱۰ نمره گذاشته.
2. **Env خارج از State گراف:** شیء محیط (با state کامل داخلی) را در closure نگه دارید، نه در `GameState`. در State فقط `obs` (مشاهده‌ی فیلترشده) قرار بگیرد. این کار نشت اطلاعات را در سطح معماری غیرممکن می‌کند، نه فقط در سطح prompt.
3. **بدون constrained decoding در اجرای اصلی:** تولید ساده با prefill داشته باشید و parse بدون repair. سه دلیل:
   - شمارش دقیق توکن خروجی (ids واقعی تولیدشده) ممکن می‌شود.
   - ریسک وابستگی صفر است. lm-format-enforcer از 0.11.3 (Aug 2025) release نداشته و سازگاری Outlines 1.3.3 با transformers 5.x صریحاً اعلام نشده.
   - خطای ساختاری خودش داده‌ای است که حلقه‌ی revision می‌تواند آن را اصلاح کند.
4. **دو نوع invalid را جدا بشمارید:** `invalid_structural` (JSON خراب، کلید/نوع/enum غلط) و `invalid_legality` (مسیر ناموجود، در قفل، شیء نامرئی). `I` در فرمول پاداش مجموع هر دو است. هر proposal اولیه و هر revision که رد شود −5 می‌گیرد.
5. **سقف و پیش‌بررسی بودجه‌ی توکن:** قبل از هر فراخوانی LLM اگر `used + n_in + max_new_tokens > 30000` شد، اپیزود با `end_reason="token_budget_exhausted"` تمام شود. این تضمین می‌کند بودجه هرگز رد نمی‌شود و قابل دفاع است.
6. **Common random numbers:** seed هر فراخوانی را از `(pair_seed, step, role, attempt)` مشتق کنید و پیش از هر `generate` با `set_seed` اعمال کنید. Producer در دو سیستم در گام‌های یکسان نمونه‌های یکسان می‌گیرد و واریانس مقایسه‌ی زوجی کم می‌شود.
7. **`repetition_penalty=1.0` را صریحاً override کنید.** فایل رسمی `generation_config.json` مدل Qwen/Qwen2.5-1.5B-Instruct در Hugging Face مقدار `"repetition_penalty": 1.1` دارد (Qwen2.5-3B-Instruct مقدار 1.05 دارد، پس 1.1 مختص مدل 1.5B است) و این برای JSON که کاراکترهای `"`، `:` و `{` را تکرار می‌کند مضر است. مقادیر پیش‌فرض همان فایل `"temperature": 0.7`، `"top_p": 0.8`، `"top_k": 20` و `"do_sample": true` است.
8. **Fallback کاملاً rule-based:**
   - تلاش ۱: تبدیل `suggestion` منتقد به action.
   - تلاش ۲: planner مبتنی بر BFS روی دانش قابل‌مشاهده.
   - تلاش ۳: امن‌ترین action قانونی.
   هیچ توکنی مصرف نمی‌شود، کاملاً قطعی و توضیح‌پذیر است و در ارائه‌ی شفاهی راحت دفاع می‌شود.
9. **گزارش آماری فقط توصیفی + زوجی:** جدول هر pair، میانگین ± انحراف معیار، تفاضل زوجی، و شمارش «چند جفت از ۵ جفت به نفع two-agent». صریحاً بنویسید Wilcoxon با n=5 حداقل p=0.0625 دارد و نمی‌تواند به 0.05 برسد.
10. **ابزار تشخیص failure mode در لاگ:** oscillation (A→B→A→B)، inspect تکراری، `E_NO_PATH`، `E_NOT_VISIBLE` (شیء توهمی)، `E_LOCKED`، critic rubber-stamping (تأیید action نامعتبر) و critic over-rejection (رد action معتبر). همه را خودکار از JSONL استخراج کنید و در بخش تحلیل جدول کنید.

---

## ۲. تصمیم‌های قطعی درباره‌ی همه‌ی ابهام‌ها

| موضوع | تصمیم | توجیه |
|---|---|---|
| قالب جهت‌ها | کلمه‌ی کامل lowercase: `north/south/east/west` | توکن‌های کامل برای مدل 1.5B معنادارترند و با «N» مبهم کمتر اشتباه می‌شوند. هزینه‌ی توکن تقریباً برابر است. |
| جهت هر یال (بر اساس چیدمان بازسازی‌شده) | Entrance→`south`→Central Hall (برعکس `north`)؛ Central Hall→`west`→Kitchen (برعکس `east`)؛ Central Hall→`east`→Library (برعکس `west`)؛ Library→`south`→Study (برعکس `north`)؛ Study→`west`→Storage 🔒`key_silver` (برعکس `east`)؛ Kitchen→`south`→Gallery 🔒`key_brass` (برعکس `north`)؛ Gallery→`east`→Storage (برعکس `west`)؛ Storage→`south`→Exit (برعکس `north`) | چیدمان فضایی شکل مرجع حقیقت است (Entrance بالا، Exit پایین) و برچسب‌های «N/S» و «E/W» در جدول فقط محور یال را نشان می‌دهند. این جهت‌ها با همه‌ی روابط چیدمان سازگارند. |
| نام کلیدها | `key_brass` و `key_silver` (نه `brass_key`) | جدول اشیا و بخش actions هر دو `key_*` دارند و `key_silver` الگو را تأیید می‌کند. مثال observation تنها مورد ناسازگار است. در README یک خط درباره‌ی این انتخاب بنویسید. |
| شناسه‌ی سرنخ‌ها | `clue_library`، `clue_kitchen`، `clue_study`، `clue_gallery` با `type="clue"` | یکتا و خوانا هستند و از نامشان مکان اتاق‌های بازدیدنشده لو نمی‌رود، چون فقط پس از inspect آن اتاق در observation ظاهر می‌شوند. |
| `target_id` در `use` | برداشتن کلید: `"inventory"`. بازکردن قفل: **جهت** در قفل‌شده از اتاق فعلی (مثلاً `"west"` در Study) | جهت نسبت به observation فعلی تعریف می‌شود که Producer همان را می‌بیند. Validator هم فقط باید `(current_room, direction)` را چک کند. یک مجموعه‌ی بسته‌ی ۵ مقداری (`inventory` + ۴ جهت) احتمال توهم را کم می‌کند. |
| آیا قفل باز کردن کلید را مصرف می‌کند؟ | خیر، کلید در inventory می‌ماند و یال در هر دو جهت باز می‌شود | ساده‌ترین مدل قطعی است و مشخصات تمرین مصرف کلید را ذکر نکرده. |
| وضعیت قفل‌ها برای عامل | عمومی است (بخشی از نقشه)؛ مکان کلیدها مخفی است | مشخصات می‌گوید «map connectivity و rules از ابتدا معلوم‌اند». قفل و کلید لازم جزو قواعد نقشه‌اند ولی مکان اشیا نیست. |
| Critic با JSON خراب | `approved=false` و `issue="critic_parse_error"`؛ در `I` شمرده نمی‌شود | مشخصات اجرا را مشروط به «valid & approved» کرده، پس محافظه‌کاری درست است. `I` فقط برای proposalهای Producer تعریف شده. |
| فراخوانی Critic وقتی Validator رد کرده | بله، Critic همیشه اجرا می‌شود | چرخه‌ی مشخصات صریحاً «Critic reviews action + Validator report» است و `suggestion` منتقد ورودی revision و Fallback است. |
| نوع Fallback | rule-based | بدون مصرف توکن، قطعی و همیشه قانونی است. Fallback مبتنی بر LLM همان مدلی را صدا می‌زند که دو بار شکست خورده. |
| Structured decoding | خیر در اجرای اصلی؛ prefill + parser سخت‌گیر | دلایل در توصیه‌ی ۳ آمده. در گزارش، تأثیر فرضی constrained decoding را تحلیل کنید (بخش ۵). |
| تنظیمات تولید | Producer: `max_new_tokens=48`؛ Critic: `max_new_tokens=96`؛ هر دو `do_sample=True, temperature=0.3, top_p=0.8, top_k=20, repetition_penalty=1.0` | دمای پایین ولی غیرصفر لازم است. با greedy، ۵ جفت کاملاً یکسان می‌شوند و seed بی‌معنا می‌شود. `top_p` و `top_k` همان مقادیر رسمی مدل‌اند. |
| تنوع بین pairها | فقط seed تغییر کند (11، 22، 33، 44، 55)؛ تنظیمات در همه‌ی pairها یکسان | میانگین‌گیری روی pairها فقط وقتی معنا دارد که شرایط یکسان باشد. |
| آمار | توصیفی + تفاضل زوجی + شمارش برد/باخت؛ p-value تزئینی گزارش نشود | با n=5، Wilcoxon دوطرفه حداقل p=2/32=0.0625 دارد. فرض نرمال بودن paired t-test هم با ۵ نقطه قابل بررسی نیست. |
| کوانتیزاسیون | ندارد؛ `float16` روی GPU (مثلاً T4) و `bfloat16` روی Ampere به بعد، `float32` روی CPU | مدل ۱.۵B حدود 3.1 GB است و بدون کوانتیزاسیون جا می‌شود.\[1\] کوانتیزاسیون یک متغیر مخدوش‌کننده‌ی اضافه است. |

---

## ۳. تحلیل مسیر بهینه و هزینه‌ی سرنخ‌ها

پاداش جریمه‌ی گام ندارد. محدودیت‌های واقعی سقف ۳۰ action و بودجه‌ی ۳۰٬۰۰۰ توکن‌اند.

| مسیر | دنباله‌ی actionها | تعداد action | سرنخ | R (با I=0) |
|---|---|---|---|---|
| A-min (از Study، بدون inspect کتابخانه) | S, E, S, inspect, use(key_silver,inventory), use(key_silver,west), W, S | 8 | 1 | 110 |
| **A* (مرجع پیشنهادی)** | S, E, **inspect**, S, inspect, pick silver, unlock west, W, S | **9** | 2 | **120** |
| B (از Kitchen–Gallery) | S, E, inspect, pick brass, W, W, inspect, unlock south, S, inspect, E, S | 12 | 3 | 130 |
| Full (همه‌ی ۴ سرنخ) | S, E, inspect, pick brass, S, inspect, N, W, W, inspect, unlock south, S, inspect, E, S | 15 | 4 | 140 |

**تفسیر و تصمیم:**
- اختلاف A* و Full فقط 20 امتیاز است، ولی Full حدود ۶ action بیشتر دارد. در two-agent این تقریباً ۶ تا ۱۲ هزار توکن اضافه است و احتمال خطای مدل کوچک را هم بالا می‌برد.
- در prompt هدف را «رسیدن به Exit؛ سرنخ‌های اتاق‌های سر راه را inspect کن» بیان کنید. در گزارش، A* (9 action، 120) را «مرجع بهینه‌ی عملی» و Full (15 action، 140) را «سقف نظری» معرفی کنید.
- نکته‌ی تحلیلی: عامل بدون دانستن مکان کلید نمی‌داند کدام مسیر کوتاه‌تر است. inspect کتابخانه (اولین اتاق دارای شیء) هم ارزش اطلاعاتی دارد و هم 10 امتیاز. پس A* از نظر اطلاعاتی بهینه است، نه فقط از نظر شمارش.

---

## ۴. معماری گراف و تعریف State

### ۴.۱ نمودار

```mermaid
flowchart TD
  S([START]) --> P[producer]
  P -->|budget ok| V[validator]
  P -->|budget exhausted| E([END])
  V -->|use_critic=True| C[critic]
  V -->|use_critic=False: route_decision| R{route_decision}
  C --> R
  R -->|valid AND approved| X[execute]
  R -->|rejected AND revision_used=False| P
  R -->|rejected AND revision_used=True| F[fallback]
  F -->|legal action within 3 tries| X
  F -->|3 failures| E
  X -->|not done| P
  X -->|exit / 30 actions / budget| E
```

`route_decision` یک تابع مسیریابی است، نه node، و در `add_conditional_edges` استفاده می‌شود. در baseline شرط «approved» همیشه True فرض می‌شود.

### ۴.۲ شمارش superstep و `recursion_limit`

- **Two-agent، بدترین حالت برای هر action:** producer → validator → critic → producer(rev) → validator → critic → fallback → execute، یعنی **۸ superstep**. در بهترین حالت ۴ superstep است.
- **Baseline، بدترین حالت:** producer → validator → producer(rev) → validator → fallback → execute، یعنی **۶ superstep**.
- برای ۳۰ action: 30 × 8 = 240. با حاشیه‌ی اطمینان **`recursion_limit=300`** بگذارید.
- مستندات رسمی LangGraph می‌گوید پیش‌فرض از نسخه‌ی 1.1.4 برابر 10,007 است، ولی بخش دیگری از مستندات هنوز 1000 نوشته. به پیش‌فرض تکیه نکنید و مقدار را صریح بدهید.\[2\]\[3\]
- `recursion_limit` باید **کلید سطح بالای config** باشد: `graph.invoke(state, {"recursion_limit": 300})`. اگر داخل `configurable` بگذارید بی‌صدا نادیده گرفته می‌شود.\[4\]\[5\]
- **خاتمه‌ی منطقی** (Exit، ۳۰ action، بودجه، شکست Fallback) با فلگ `done` در State و مسیر به `END` انجام می‌شود. `recursion_limit` فقط تور ایمنی است و اگر `GraphRecursionError` رخ داد یعنی باگ دارید.

### ۴.۳ State (TypedDict، نه Pydantic)

TypedDict را انتخاب کنید. مستندات LangGraph آن را «main documented way» می‌داند و می‌گوید Pydantic کندتر است.\[3\] اعتبارسنجی را هم خودمان در Validator انجام می‌دهیم.

```python
# src/state.py
import operator
from typing import Annotated, Optional, TypedDict


class GameState(TypedDict):
    # --- episode meta ---
    run_id: str
    pair_seed: int
    use_critic: bool
    # --- observable only (NO internal env state here) ---
    obs: dict  # filtered observation from env.observe()
    memory: dict  # visited/inspected/unlocked, derived from visible info
    history: Annotated[list[dict], operator.add]  # executed actions + results (visible)
    # --- current decision cycle (default reducer = overwrite) ---
    proposal: Optional[dict]
    raw_output: str
    val_report: Optional[dict]
    critique: Optional[dict]
    revision_used: bool
    # --- counters ---
    actions_executed: int
    invalid_structural: int
    invalid_legality: int
    clues: int
    tokens_in: int
    tokens_out: int
    # --- termination ---
    done: bool
    end_reason: str
    # --- logging (append-only) ---
    events: Annotated[list[dict], operator.add]
```

**نکته‌ی reducer:** فیلدهای چرخه‌ای مثل `proposal`، `critique` و `revision_used` reducer پیش‌فرض (overwrite) دارند و در `execute` ریست می‌شوند. برای فیلدهای `operator.add`، برگرداندن لیست خالی آن‌ها را پاک **نمی‌کند**. اگر لازم شد از `langgraph.types.Overwrite` استفاده کنید.\[3\]

---

## ۵. JSON قابل‌اعتماد از مدل کوچک: انتخاب و توجیه

**گزینه‌ها و وضعیت اواخر ۲۰۲۶:**

| گزینه | وضعیت | تصمیم |
|---|---|---|
| Outlines 1.3.3 (6 Aug 2026)، `outlines.from_transformers(model, tok)` و سپس `model(prompt, PydanticType, max_new_tokens=...)` | فعال. خروجی یک **رشته‌ی JSON** است که باید `model_validate_json` شود. سازگاری با transformers 5.x صریحاً اعلام نشده ولی وابستگی transformers در آن unpinned است و fixهای سازگاری توکنایزر دارد.\[6\] | در اجرای اصلی استفاده نمی‌شود |
| lm-format-enforcer 0.11.3 (24 Aug 2025) با `prefix_allowed_tokens_fn` | بیش از یک سال release نداشته و وضعیت سازگاری با v5 نامعلوم است\[7\] | رد |
| vLLM structured outputs | فیلدهای `guided_json` و مشابه در v0.12.0 حذف شده‌اند و باید `structured_outputs` / `StructuredOutputsParams(json=...)` به‌کار رود.\[8\]\[9\] برای یک تمرین تک‌مدلی ۱.۵B سربار نصب و سرور دارد. | رد |
| **transformers `generate` + assistant prefill + parser سخت‌گیر** | بدون وابستگی اضافه، با شمارش دقیق ids | **انتخاب‌شده** |

**اگر constrained decoding استفاده می‌شد چه اتفاقی می‌افتاد؟** این را در گزارش بنویسید:
- خطای ساختاری عملاً صفر می‌شد و کل `I` فقط از legality می‌آمد.
- در نتیجه یکی از مسیرهای اثر Critic (کمک به اصلاح JSON خراب در revision) حذف می‌شد و مقایسه فقط روی «قضاوت راهبردی/قانونی» متمرکز می‌شد.
- حتی schema با enum کامل هم legality را تضمین نمی‌کند. مثلاً `move west` از Entrance از نظر schema معتبر ولی غیرقانونی است. پس Validator همچنان لازم است.\[7\]
- طبق Tam et al. («Let Me Speak Freely?»، arXiv 2408.02442) «stricter format constraints generally lead to greater performance degradation in reasoning tasks»؛ یعنی هرچه محدودیت فرمت سخت‌تر باشد، افت توان استدلال بیشتر است. استدلال Critic در فیلد `reason` قبل از `approved` تا حدی این را جبران می‌کند.
- **جمع‌بندی برای گزارش:** «structure ≠ legality ≠ strategy». این سه لایه را با سه مؤلفه‌ی جدا (parser، Validator، Critic) و سه شمارنده‌ی جدا نشان دهید.

**Prefill:** بعد از chat template رشته‌ی `{"action": "` (برای Producer) یا `{"issue": "` (برای Critic) را اضافه کنید. مدل مجبور می‌شود مستقیماً وارد JSON شود و متن آزاد قبل از آن حذف می‌شود.

---

## ۶. کد نمونه

### ۶.۱ نسخه‌ها (`requirements.txt`)

```
langgraph==1.2.18          # PyPI, released Oct 26, 2026
transformers==5.22.1       # PyPI, released Oct 30, 2026
accelerate                 # needed for device_map="auto"; pin the version that pip resolves
torch                      # the stable build matching your CUDA; pin from pip freeze
# langchain-core: transitive dependency of langgraph; do not pin by hand, record it from pip freeze
```

- **قاعده‌ی تصمیم:** اگر smoke test (بارگذاری مدل + یک `generate`) با transformers 5.22.1 مشکل داشت، فوراً به `transformers==4.57.6` (آخرین نسخه‌ی خط 4.x، 16 Jan 2026) برگردید و به‌جای `dtype=` از `torch_dtype=` استفاده کنید.\[10\]
- در `config.json` خروجی `pip freeze`، نسخه‌ی CUDA، نوع GPU و dtype را ثبت کنید.
- **تغییرات transformers v5:** `torch_dtype` منسوخ شده و `dtype` جای آن آمده؛ dtype پیش‌فرض `auto` است؛ `apply_chat_template(..., tokenize=True)` حالا `BatchEncoding` برمی‌گرداند.\[11\]\[12\]\[13\] کد پایین با `tokenize=False` از این تفاوت مستقل است.

### ۶.۲ بارگذاری Qwen، تولید JSON و شمارش دقیق توکن

```python
# src/llm.py
import hashlib, json, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


class BudgetExceeded(Exception):
    pass


def call_seed(pair_seed: int, step: int, role: str, attempt: int) -> int:
    h = hashlib.sha256(f"{pair_seed}|{step}|{role}|{attempt}".encode()).hexdigest()
    return int(h, 16) % (2**31 - 1)


class QwenLLM:
    def __init__(self, gen_cfg: dict, token_budget: int = 30_000):
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=dtype, device_map="auto"
        )  # v5: dtype=, not torch_dtype=
        self.model.eval()
        self.cfg, self.budget = gen_cfg, token_budget
        self.used_in = self.used_out = 0

    @property
    def used(self):
        return self.used_in + self.used_out

    def chat_json(self, system: str, user: str, prefill: str, max_new_tokens: int, seed: int):
        msgs = [
            {"role": "system", "content": system},  # always pass a system prompt:
            {"role": "user", "content": user},
        ]  # otherwise Qwen's default one is injected
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefill
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        n_in = int(enc["input_ids"].shape[1])  # exact input count incl. template + prefill
        if self.used + n_in + max_new_tokens > self.budget:
            raise BudgetExceeded(f"used={self.used}, need<={n_in + max_new_tokens}")
        set_seed(seed)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=self.cfg["temperature"],
                top_p=self.cfg["top_p"],
                top_k=self.cfg["top_k"],
                repetition_penalty=1.0,  # override model default 1.1
                pad_token_id=self.tok.pad_token_id,
            )
        gen_ids = out[0, n_in:]
        n_out = int(gen_ids.shape[0])  # exact: includes the <|im_end|> it generated
        self.used_in += n_in
        self.used_out += n_out
        text = prefill + self.tok.decode(gen_ids, skip_special_tokens=True)
        return text, n_in, n_out, time.perf_counter() - t0


def parse_first_json(text: str):
    """Strict: no repair. Returns (obj, None) or (None, error_code)."""
    start = text.find("{")
    if start < 0:
        return None, "STRUCT_NO_JSON"
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        return (obj, None) if isinstance(obj, dict) else (None, "STRUCT_NOT_OBJECT")
    except json.JSONDecodeError:
        return None, "STRUCT_BAD_JSON"
```

**تکرارپذیری:** در ابتدای اسکریپت `transformers.enable_full_determinism(seed)` را صدا بزنید (deterministic algorithms را فعال می‌کند و کندتر است).\[14\]\[15\] seed هر فراخوانی هم با `call_seed` تعیین می‌شود. در گزارش بنویسید حتی با این تنظیمات تطابق بیت‌به‌بیت روی GPUها یا درایورهای مختلف تضمین نمی‌شود و نوع GPU را ثبت کرده‌اید.\[16\]

### ۶.۳ محیط، Validator و Fallback (اسکلت)

```python
# src/environment.py
EDGES = {  # (room, direction) -> neighbor  (bidirectional, both sides listed)
    ("Entrance", "south"): "Central Hall",
    ("Central Hall", "north"): "Entrance",
    ("Central Hall", "west"): "Kitchen",
    ("Kitchen", "east"): "Central Hall",
    ("Central Hall", "east"): "Library",
    ("Library", "west"): "Central Hall",
    ("Library", "south"): "Study",
    ("Study", "north"): "Library",
    ("Study", "west"): "Storage",
    ("Storage", "east"): "Study",
    ("Kitchen", "south"): "Gallery",
    ("Gallery", "north"): "Kitchen",
    ("Gallery", "east"): "Storage",
    ("Storage", "west"): "Gallery",
    ("Storage", "south"): "Exit",
    ("Exit", "north"): "Storage",
}
LOCKS = {frozenset({"Study", "Storage"}): "key_silver", frozenset({"Kitchen", "Gallery"}): "key_brass"}
OBJECTS = {
    "Library": [("key_brass", "key"), ("clue_library", "clue")],
    "Kitchen": [("clue_kitchen", "clue")],
    "Study": [("key_silver", "key"), ("clue_study", "clue")],
    "Gallery": [("clue_gallery", "clue")],
}


class MansionEnv:
    def __init__(self):
        self.room = "Entrance"
        self.inventory = []
        self.locked = set(LOCKS)  # frozensets still locked
        self.inspected = set()  # rooms whose objects are revealed
        self.collected = set()
        self.clues_found = set()

    def observe(self) -> dict:  # the ONLY thing agents ever see
        objs = []
        if self.room in self.inspected:
            for oid, typ in OBJECTS.get(self.room, []):
                o = {"id": oid, "type": typ, "visible": True}
                o["collected" if typ == "key" else "discovered"] = (
                    oid in self.collected if typ == "key" else oid in self.clues_found
                )
                if not (typ == "key" and oid in self.collected):
                    objs.append(o)
        exits, locked = {}, {}
        for (r, d), n in EDGES.items():
            if r == self.room:
                (locked if frozenset({r, n}) in self.locked else exits)[d] = n
        return {
            "location": self.room,
            "inventory": list(self.inventory),
            "objects": objs,
            "exits": exits,
            "locked_exits": locked,
            "goal": "reach_exit",
        }
```

**Validator.** دو مرحله دارد و همیشه گزارشی به این شکل برمی‌گرداند: `{"valid": bool, "stage": "structure"|"legality"|"ok", "code": str, "message": str}`.
- **ساختار:**
  - کلیدها دقیقاً `action` و `parameters` باشند.
  - `action ∈ {move, inspect, use}`.
  - برای move: `parameters == {"direction": d}` و `d ∈ {north, south, east, west}`.
  - برای inspect: `parameters == {}`.
  - برای use: `object_id: str` و `target_id ∈ {inventory, north, south, east, west}`.
  - کدهای خطا: `STRUCT_KEYS`، `STRUCT_ACTION`، `STRUCT_PARAM_TYPE`، `STRUCT_ENUM`.
- **legality:**
  - move: `E_NO_PATH` اگر یال وجود نداشته باشد، `E_LOCKED` اگر در قفل باشد.
  - use با `inventory`: `E_NOT_VISIBLE` اگر شیء در observation فعلی نباشد یا کلید نباشد.
  - use با جهت: `E_NOT_IN_INVENTORY`، `E_NOT_LOCKED` و `E_WRONG_KEY`.
- **ورودی Validator:** فقط `env.observe()` به‌اضافه‌ی جدول عمومی `EDGES`/`LOCKS`.
- **پیام‌های خطا** از روی قالب و فقط با اطلاعات قابل‌مشاهده ساخته می‌شوند. مثلاً «key_silver is not visible here» درست است، ولی «key_silver is in Study» نشت محسوب می‌شود.

**Fallback (rule-based، حداکثر ۳ تلاش، هر تلاش از Validator می‌گذرد):**
1. **از `suggestion` منتقد:** با regex دنبال `inspect`، `pick up <id>` یا `unlock <dir>` یا `(north|south|east|west)` بگردید و action بسازید. در baseline این تلاش وجود ندارد و مستقیم به تلاش ۲ می‌رویم.
2. **planner روی دانش قابل‌مشاهده:**
   - اگر اتاق فعلی inspect نشده → `inspect`.
   - اگر کلید قابل‌مشاهده‌ی برداشته‌نشده هست → برداشتن.
   - اگر قفل مجاور با کلید موجود هست → unlock.
   - در غیر این صورت BFS روی یال‌های باز به نزدیک‌ترین هدف با این اولویت: Exit؛ سپس اتاقِ مجاورِ قفلی که کلیدش را داریم؛ سپس نزدیک‌ترین اتاق inspect‌نشده.
3. **امن‌ترین action قانونی:** اولین move باز به اتاقی که کمتر بازدید شده.

اگر هر سه رد شوند، `done=True` و `end_reason="fallback_failed"`. actionهای fallback با `source="fallback"` جدا لاگ می‌شوند.

### ۶.۴ ساخت گراف (Two-agent و Baseline با یک builder)

```python
# src/graph.py
from functools import partial
from langgraph.graph import StateGraph, START, END
from .state import GameState


def route_after_producer(s: GameState):
    return END if s["done"] else "validator"


def route_decision(s: GameState, use_critic: bool):
    if s["done"]:
        return END
    ok = s["val_report"]["valid"] and (s["critique"]["approved"] if use_critic else True)
    if ok:
        return "execute"
    return "fallback" if s["revision_used"] else "producer"  # producer node sees revision_used


def route_after_fallback(s: GameState):
    return END if s["done"] else "execute"


def route_after_execute(s: GameState):
    return END if s["done"] else "producer"


def build_graph(env, llm, logger, use_critic: bool):
    from .producer import make_producer
    from .validator import make_validator
    from .critic import make_critic
    from .fallback_policy import make_fallback
    from .executor import make_execute

    g = StateGraph(GameState)
    g.add_node("producer", make_producer(llm, logger))  # identical in both systems
    g.add_node("validator", make_validator(env, logger))
    g.add_node("fallback", make_fallback(env, logger, use_critic))
    g.add_node("execute", make_execute(env, logger))  # resets cycle fields
    g.add_edge(START, "producer")
    g.add_conditional_edges("producer", route_after_producer, ["validator", END])
    decide = partial(route_decision, use_critic=use_critic)
    targets = ["execute", "producer", "fallback", END]
    if use_critic:
        g.add_node("critic", make_critic(llm, logger))
        g.add_edge("validator", "critic")
        g.add_conditional_edges("critic", decide, targets)
    else:
        g.add_conditional_edges("validator", decide, targets)
    g.add_conditional_edges("fallback", route_after_fallback, ["execute", END])
    g.add_conditional_edges("execute", route_after_execute, ["producer", END])
    return g.compile()


# run:
# app = build_graph(env, llm, logger, use_critic=True)
# final = app.invoke(init_state, {"recursion_limit": 300})   # top-level key!
```

**جزئیات مهم nodeها:**
- **`producer`:** اگر وارد این node شدیم و `val_report` یا `critique` قبلی رد شده باشد، یعنی دور revision است. در این حالت `revision_used=True` می‌شود و پیام revision (بازخورد Validator + در two-agent بازخورد Critic) به prompt اضافه می‌شود.
- **شمارش invalid:** هر رد Validator `invalid_structural` یا `invalid_legality` را یک واحد زیاد می‌کند. این شمارش داخل node `validator` انجام شود تا برای هر دو سیستم یکسان باشد.
- **`BudgetExceeded`:** در producer یا critic گرفته می‌شود و `done=True, end_reason="token_budget_exhausted"` می‌گذارد.
- **`execute`:** `env.step` را اجرا می‌کند، پاداش سرنخ را در اولین inspect حساب می‌کند، `history` را append می‌کند، شرایط پایان (Exit یا `actions_executed == 30`) را چک می‌کند و فیلدهای چرخه را ریست می‌کند.
- **مدل محلی بدون API خارجی:** nodeها توابع ساده‌ی پایتون‌اند که `llm.chat_json` را صدا می‌زنند. به `ChatModel`های LangChain یا سرویس خارجی نیازی نیست و LangGraph فقط orchestration را انجام می‌دهد.

---

## ۷. Promptهای پیشنهادی (کوتاه برای صرفه‌جویی توکن)

### Producer: system

```
You control an agent in a text adventure. Goal: reach the Exit room.
Reply with ONE JSON object and nothing else. Allowed forms:
{"action": "move", "parameters": {"direction": "north|south|east|west"}}
{"action": "inspect", "parameters": {}}
{"action": "use", "parameters": {"object_id": "<visible key id>", "target_id": "inventory"}}   <- pick up
{"action": "use", "parameters": {"object_id": "<key in inventory>", "target_id": "<direction of locked exit>"}}   <- unlock
Rules: objects appear only after you inspect a room. Pick up a key before using it.
Locked exits need the named key. +10 for each new clue (found by inspect), -5 for each illegal proposal.
Map: Entrance -south- Central Hall; Central Hall -west- Kitchen; Central Hall -east- Library;
Library -south- Study; Study -west- Storage [LOCKED key_silver]; Kitchen -south- Gallery [LOCKED key_brass];
Gallery -east- Storage; Storage -south- Exit.
Do not inspect a room twice. Do not walk back and forth.
```

### Producer: user (هر گام)

```
OBS: {"location":"Library","inventory":[],"objects":[...],"exits":{"west":"Central Hall","south":"Study"},"locked_exits":{},"goal":"reach_exit"}
KNOWN: visited=[Entrance, Central Hall, Library] inspected=[Library] unlocked=[]
LAST: 1) move south -> ok  2) move east -> ok  3) inspect -> found key_brass, clue_library
Next action:
```

در دور revision سه خط `REJECTED: <json>`، `VALIDATOR: invalid, <code>: <message>` و (فقط در two-agent) `CRITIC: issue=...; suggestion=...` و سپس `Give a DIFFERENT, legal action:` اضافه می‌شود.

### Critic: system

```
You review ONE proposed action in a text adventure. Goal: reach Exit with few actions.
Judge: is it legal (see VALIDATOR), does it make progress, does it waste actions
(re-inspecting, backtracking, unlocking without the key)?
Reply with ONE JSON object:
{"issue": "...", "reason": "<=15 words", "suggestion": "<one concrete legal action>", "approved": true|false}
If approved: issue and suggestion must be "". If VALIDATOR says invalid: approved must be false.
```

پیام user منتقد همان OBS/KNOWN/LAST به‌اضافه‌ی `PROPOSED: {...}` و `VALIDATOR: valid|invalid, <code>` است.

**پس‌پردازش قطعی Critic:**
- اگر `approved=True` بود، `issue` و `suggestion` را `""` کنید. اگر این نرمال‌سازی لازم شد، `normalized=True` را لاگ کنید.
- اگر Validator رد کرده ولی Critic تأیید کرده، به‌عنوان `critic_rubber_stamp` لاگ شود. به‌هرحال چیزی اجرا نمی‌شود، چون شرط اجرا «valid AND approved» است.

---

## ۸. بودجه‌ی توکن: برآورد و مدیریت

- **روش شمارش:** ورودی را با `len(tok(apply_chat_template(..., tokenize=False) + prefill, add_special_tokens=False).input_ids)` و خروجی را با `len(output_ids[n_in:])` بشمارید. هر دو دقیق‌اند و همه‌ی فراخوانی‌ها شامل revision جمع زده می‌شوند. Fallback rule-based صفر توکن مصرف می‌کند.
- **برآورد تقریبی برای هر گام** (قبل از اجرا با یک dry run اندازه بگیرید):
  - Producer حدود ۳۵۰ تا ۴۵۰ توکن ورودی (system حدود ۲۲۰ + OBS/KNOWN/LAST) و ۲۰ تا ۳۰ توکن خروجی مصرف می‌کند.
  - Critic حدود ۴۰۰ تا ۵۰۰ توکن ورودی و ۴۰ تا ۶۰ توکن خروجی مصرف می‌کند.
  - **Two-agent:** حدود ۹۵۰ توکن در هر گام بدون revision و حدود ۱٬۹۰۰ با revision. مسیر ۹ گامی A* حدود ۸ تا ۱۰ هزار توکن، ۱۵ گام حدود ۱۴ تا ۱۸ هزار و **۳۰ گام حدود ۲۸ تا ۳۰ هزار+** می‌شود که با چند revision از بودجه بیرون می‌زند.
  - **Baseline:** حدود ۴۵۰ توکن در هر گام، پس ۳۰ گام حدود ۱۳.۵ هزار است و جا می‌شود.
- **نتیجه برای تحلیل:** در اپیزودهایی که عامل گیر می‌کند، two-agent احتمالاً زودتر با `token_budget_exhausted` تمام می‌شود و baseline با `max_actions`. این تفاوت ذاتی هزینه‌ی critique است و باید جدا گزارش شود.
- **مدیریت history بدون نشت:**
  - sliding window با K=3 آخرین action اجراشده و نتیجه‌ی قابل‌مشاهده‌ی آن.
  - یک خلاصه‌ی **قطعی و غیر-LLM** به‌نام `KNOWN` (visited، inspected، unlocked) که فقط از observationهای گذشته ساخته می‌شود.
  - خلاصه‌سازی با LLM انجام ندهید. توکن مصرف می‌کند و ممکن است توهم بسازد.
- **تست نشت (حتماً در دمو نشان دهید):** یک unit test بنویسید که برای هر prompt ساخته‌شده چک کند هیچ `object_id` متعلق به اتاق‌های inspect‌نشده در رشته‌ی prompt نباشد. مثلاً `assert "key_silver" not in prompt` تا وقتی Study inspect نشده.

---

## ۹. طراحی آزمایش و گزارش

**پروتکل:**
- ۵ جفت با seedهای 11، 22، 33، 44 و 55.
- در هر جفت، two-agent و baseline با همان seed، همان `gen_cfg`، همان بودجه، همان سقف ۳۰ action و همان محیط اجرا می‌شوند.
- seed هر فراخوانی با `call_seed` تعیین می‌شود (common random numbers).
- ترتیب اجرا درون جفت را یک‌درمیان عوض کنید (pair فرد: two-agent اول) و قبل از اولین اجرا یک warm-up generate بزنید.

**ساختار JSONL** (`experiments/raw_results.jsonl`): هر رویداد یک خط با فیلدهای `run_id, pair, system, seed, step, phase, attempt, prompt_tokens, completion_tokens, latency_s, raw_output, parsed, val_report, approved, source, obs_before, env_internal_after, reward_delta, cum_reward, tokens_used_total`، و در پایان هر اپیزود یک خط `episode_summary`. `env_internal_after` فقط در لاگ نوشته می‌شود و هرگز وارد prompt نمی‌شود.

**ستون‌های `summary.csv`:**
`pair, system, seed, temperature, top_p, top_k, max_new_tokens_producer, max_new_tokens_critic, reached_exit, clues, invalid_total, invalid_structural, invalid_legality, proposals_total, invalid_rate, actions_executed, revisions, fallback_actions, critic_rejected_valid, critic_approved_invalid, oscillations, repeated_inspects, tokens_in, tokens_out, tokens_total, runtime_s, end_reason, reward`

**جدول نتایج اصلی گزارش:** برای هر سیستم، میانگین ± std این معیارها: reward، success rate (x/5)، actions، invalid rate، tokens، runtime. یک ستون Δ زوجی (two-agent منهای baseline) با میانگین Δ و «تعداد جفت‌هایی که Δ>0» اضافه کنید. جدول خام ۱۰ ردیفی را هم در پیوست بگذارید.

**آمار:** فقط توصیفی. این جمله را در گزارش بنویسید: «با n=5 جفت، کمترین p-value دوطرفه‌ی Wilcoxon signed-rank برابر 2/2⁵=0.0625 است، بنابراین هیچ نتیجه‌ای در سطح 0.05 قابل ادعا نیست. نتایج را به‌صورت اکتشافی و بر اساس اندازه و جهت تفاضل‌های زوجی تفسیر می‌کنیم.» برای نرخ invalid در سطح proposal می‌توانید نسبت کل را گزارش کنید، ولی یادآوری کنید proposalهای یک اپیزود مستقل نیستند.

**جدا کردن سهم Fallback:** چون planner rule-based قوی است، ممکن است هر دو سیستم را به Exit برساند. «success بدون fallback» و «درصد actionهای fallback» را جدا گزارش کنید تا اثر Critic در سایه‌ی Fallback پنهان نماند.

**دو مثال کامل produce→critique→revise:** از JSONL رویدادهایی را فیلتر کنید که در آن‌ها `phase=="producer"` و `revision_used==True` است. یک مثال انتخاب کنید که revision موفق بوده (مثلاً `E_NO_PATH` → جهت درست) و یک مثال که Critic action معتبر را رد کرده یا revision شکست خورده و Fallback وارد شده. دومی برای بخش تحلیل خطا ارزشمندتر است.

---

## ۱۰. جدول ریسک‌ها و خطاهای رایج

| ریسک / خطا | نشانه | راه‌حل |
|---|---|---|
| `recursion_limit` داخل `configurable` | گراف بی‌صدا با پیش‌فرض اجرا می‌شود | کلید سطح بالا: `{"recursion_limit": 300}`\[4\] |
| نشت اطلاعات اتاق‌های بازدیدنشده | Producer کلیدی را نام می‌برد که هنوز ندیده | Env در closure بماند. `observe()` فیلترشده باشد. تست assert روی رشته‌ی prompt. پیام‌های Validator از قالب ساخته شوند. |
| `repetition_penalty=1.1` پیش‌فرض مدل | JSON ناقص، کلیدهای جاافتاده | صریحاً `repetition_penalty=1.0` |
| Oscillation (A→B→A→B) | actions زیاد و بدون پیشرفت | تشخیص خودکار در لاگ. «do not walk back and forth» در prompt. Critic باید رد کند. |
| inspect تکراری | چند inspect پیاپی در یک اتاق | `KNOWN.inspected` در prompt. شمارنده‌ی `repeated_inspects`. |
| شیء توهمی (مثلاً `brass_key`، `key`) | `E_NOT_VISIBLE` | فقط idهای OBS معتبرند. نام‌گذاری یکسان `key_*` در همه‌جا. |
| Critic rubber-stamp | `approved=true` برای action نامعتبر | قاعده‌ی سخت در کد: اجرا = valid AND approved. شمارنده‌ی `critic_approved_invalid`. |
| Critic over-rejection | رد action معتبر و افت reward | شمارنده‌ی `critic_rejected_valid` و تحلیل آن در گزارش (پیش‌بینی ادبیات برای مدل‌های کوچک) |
| پایان بودجه در two-agent | `end_reason=token_budget_exhausted` | promptهای کوتاه، K=3، `reason` حداکثر ۱۵ کلمه، `max_new_tokens` محدود |
| ناسازگاری کتابخانه | خطا هنگام import یا generate | smoke test در ۱۰ دقیقه‌ی اول. بازگشت به `transformers==4.57.6`. |

---

## ۱۱. پیشینه‌ی علمی برای بخش تحلیل

| منبع | سال | لینک | ارتباط با این تمرین |
|---|---|---|---|
| Self-Refine: Iterative Refinement with Self-Feedback (Madaan et al.) | 2023 (NeurIPS) | https://arxiv.org/abs/2303.17651 | الگوی پایه‌ی generate→feedback→refine با یک مدل واحد.\[17\] حلقه‌ی شما نسخه‌ی تک‌دوری آن با نقش‌های جدا و Validator خارجی است. |
| Reflexion: Language Agents with Verbal Reinforcement Learning (Shinn et al.) | 2023 (NeurIPS) | https://arxiv.org/abs/2303.11366 | بازخورد زبانی برای عامل‌های تصمیم‌گیر ترتیبی (از جمله ALFWorld).\[18\]\[19\] نزدیک‌ترین الگو به Critic در یک بازی متنی. |
| CRITIC: LLMs Can Self-Correct with Tool-Interactive Critiquing (Gou et al.) | 2024 (ICLR) | https://arxiv.org/abs/2305.11738 | نویسندگان صریحاً می‌گویند «our research highlights the crucial importance of external feedback in promoting the ongoing self-improvement of LLMs» (ارزیابی روی free-form QA، mathematical program synthesis و toxicity reduction). Validator شما همان «ابزار» است و Critic که گزارش Validator را می‌بیند مصداق این الگوست. |
| Large Language Models Cannot Self-Correct Reasoning Yet (Huang et al.) | 2024 (ICLR) | https://arxiv.org/abs/2310.01798 | بدون بازخورد خارجی خوداصلاحی استدلال کار نمی‌کند و گاهی عملکرد را بدتر می‌کند.\[20\] پیش‌بینی: بخش «راهبردی» Critic با همان مدل 1.5B ممکن است مفید نباشد. |
| Small Language Models Need Strong Verifiers to Self-Correct Reasoning (Zhang et al.) | 2024 | https://arxiv.org/abs/2404.17140 | روی مدل‌های ≤13B و پنج دیتاست ریاضی/commonsense، «notable performance gains when paired with a strong GPT-4-based verifier, though limitations are identified when using a weak self-verifier». Validator قطعی شما verifier قوی legality است ولی برای strategy verifier قوی ندارید. |
| Self-Correcting Code Generation Using Small Language Models (Cho et al., POSTECH) | 2025 | https://arxiv.org/abs/2505.23060 | گزارش می‌کند «smaller models struggle to exhibit reflective revision behavior across both self-correction paradigms» (هم prompting و هم training)؛ بهبود فقط با آموزش RL ویژه (CoCoS) به‌دست آمد. استدلال مستقیم برای اینکه Critic هم‌اندازه‌ی prompt-only احتمالاً کم‌اثر است. |
| Improving Factuality and Reasoning through Multiagent Debate (Du et al.) | 2023 (ICML 2024) | https://arxiv.org/abs/2305.14325 | پایه‌ی رویکردهای چندعاملی critique/debate.\[21\] Producer–Critic حالت دوعاملی و نامتقارن آن است. |
| Let Me Speak Freely? Format Restrictions and LLM Performance (Tam et al.) | 2024 (EMNLP Industry) | https://arxiv.org/abs/2408.02442 | محدودیت فرمت (به‌خصوص JSON-mode) استدلال را تضعیف می‌کند، ولی تفکیک NL→format بیشتر عملکرد را برمی‌گرداند.\[22\]\[23\] توجیه قراردادن `reason` قبل از `approved`. |
| TextWorld: A Learning Environment for Text-based Games (Côté et al.) | 2018 | https://arxiv.org/abs/1806.11532 | چارچوب مرجع بازی‌های متنی با state tracking و پاداش. محیط شما نسخه‌ی کوچک و قطعی همین ایده است.\[24\] |
| Interactive Fiction Games: A Colossal Adventure (Jericho; Hausknecht et al.) | 2019 (AAAI 2020) | https://arxiv.org/abs/1909.05398 | بنچمارک بازی‌های داستانی تعاملی. منشأ چالش‌های partial observability و action space.\[25\] |
| ALFWorld: Aligning Text and Embodied Environments (Shridhar et al.) | 2021 (ICLR) | https://arxiv.org/abs/2010.03768 | محیط متنی مبتنی بر TextWorld که Reflexion و ReAct روی آن ارزیابی شده‌اند.\[19\]\[26\] زمینه‌ی مقایسه برای عامل‌های LLM در محیط متنی. |

**جمع‌بندی ادبیات برای فرضیه‌ی گزارش** (این فرضیه است، نه نتیجه): پیش‌بینی می‌شود Critic عمدتاً از مسیر انتقال بازخورد Validator به revision سود برساند (الگوی CRITIC). قضاوت راهبردی مستقل همان مدل ۱.۵B احتمالاً پرنویز است (Huang et al. و Zhang et al.). هزینه‌ی تقریباً دوبرابری توکن هم ممکن است در اپیزودهای طولانی به ضرر two-agent تمام شود. نتیجه‌ی واقعی را با داده‌های خودتان تأیید یا رد کنید.

---

## Caveats

- **شماره‌ی نسخه‌ها** از صفحات PyPI در اواخر اکتبر ۲۰۲۶ برداشته شده: langgraph 1.2.18 (26 Oct)، transformers 5.22.1 (30 Oct؛ فقط یک روز قبل از امروز)، outlines 1.3.3 و lm-format-enforcer 0.11.3.\[6\]\[7\]\[27\]\[28\] smoke test را جدی بگیرید و نسخه‌های نهایی را از `pip freeze` ثبت کنید.
- **سازگاری Outlines و lm-format-enforcer با transformers 5.x** در منابع رسمی صریحاً تأیید یا رد نشده. این یکی از دلایل کنار گذاشتن آن‌هاست.\[29\]\[30\]
- **جهت‌گذاری یال‌ها** بر پایه‌ی چیدمان بازسازی‌شده است. اگر فایل اصلی MA_HW1.md شکل متفاوتی دارد، فقط دیکشنری `EDGES` و خط Map در prompt را عوض کنید. بقیه‌ی طراحی مستقل است.

## Sources

1. [Qwen/Qwen2.5-1.5B-Instruct at main](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/main)
2. [docs/src/oss/langgraph/graph-api.mdx at main · langchain-ai/docs · GitHub](https://github.com/langchain-ai/docs/blob/main/src/oss/langgraph/graph-api.mdx)
3. [Graph API overview - Docs by LangChain](https://docs.langchain.com/oss/python/langgraph/graph-api)
4. [docs(langgraph): correct default recursion limit and add usage example by xiongQvQ · Pull Request #7035 · langchain-ai/docs · GitHub](https://github.com/langchain-ai/docs/pull/7035)
5. [\[langgraph\]: Python docs state the default recursion limit is 1,000; it is 10,007 · Issue #7034 · langchain-ai/docs · GitHub](https://github.com/langchain-ai/docs/issues/7034)
6. [outlines](https://pypi.org/project/outlines/)
7. [lm-format-enforcer](https://pypi.org/project/lm-format-enforcer/)
8. [vllm/docs/features/structured\_outputs.md at main · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/blob/main/docs/features/structured_outputs.md)
9. [structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/)
10. [Releases · transformers - Python Package Index](https://releasealert.dev/pypi/transformers)
11. [transformers/MIGRATION\_GUIDE\_V5.md at main · huggingface/transformers · GitHub](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md)
12. [github.com](https://github.com/huggingface/transformers/pull/40808/files)
13. [transformers 5.0.0 on Python PyPI](https://newreleases.io/project/pypi/transformers/release/5.0.0)
14. [Utilities for Trainer · Hugging Face](https://huggingface.co/docs/transformers/internal/trainer_utils)
15. [Trainer · Hugging Face](https://huggingface.co/docs/transformers/main_classes/trainer)
16. [\# Determinism and reproducibility](https://rocm.docs.amd.com/projects/primus/en/latest/_sources/04-technical-guides/determinism-and-reproducibility.md)
17. [\[2303.17651\] Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651)
18. [\[2303.11366\] Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)
19. [How Can LLM Guide RL? A Value-Based Approach](https://arxiv.org/pdf/2402.16181)
20. [\[2310.01798\] Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798)
21. [Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://www.alphaxiv.org/resources/2305.14325v1)
22. [\[2408.02442\] Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models](https://ar5iv.labs.arxiv.org/html/2408.02442)
23. [Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models — Lacuna](https://lacuna.tiptreesystems.com/work/let-me-speak-freely-a-study-on-the-impact-of-format-restrictions-on-performance/wrk_c1ad3c0e43ccb9d8fc693ea2ef1bb2c2)
24. [TextWorld: A Learning Environment for Text-based Games](https://arxiv.org/abs/1806.11532)
25. [Interactive Fiction Games: A Colossal Adventure](https://arxiv.org/abs/1909.05398)
26. [GitHub - alfworld/alfworld: ALFWorld: Aligning Text and Embodied Environments for Interactive Learning · GitHub](https://github.com/alfworld/alfworld)
27. [langgraph · PyPI](https://pypi.org/project/langgraph/)
28. [transformers · PyPI](https://pypi.org/project/transformers/)
29. [Releases · dottxt-ai/outlines · GitHub](https://github.com/dottxt-ai/outlines/releases)
30. [lm-format-enforcer/CHANGELOG.md at main · noamgat/lm-format-enforcer · GitHub](https://github.com/noamgat/lm-format-enforcer/blob/main/CHANGELOG.md)

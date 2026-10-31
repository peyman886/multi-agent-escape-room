# قراردادهای JSON و Validator

## قرارداد خروجی Producer

هر اقدام یک شیء JSON با دو کلید `action` و `parameters` است. قرارداد با pydantic در حالت **strict** و `extra="forbid"` تعریف شده: کلید اضافه، نوع اشتباه (مثلاً عدد به جای رشته) یا جهت ناشناخته، خطای ساختاری است و بی‌صدا اصلاح نمی‌شود.

```source src/escape_room/contracts.py:26-59
```

`Action` یک **discriminated union** روی فیلد `action` است؛ pydantic از روی مقدار `action` می‌فهمد کدام مدل پارامترها را بسنجد.

| اقدام | نمونه |
|---|---|
| حرکت | `{"action": "move", "parameters": {"direction": "north"}}` |
| بررسی | `{"action": "inspect", "parameters": {}}` |
| برداشتن کلید | `{"action": "use", "parameters": {"object_id": "brass_key", "target_id": "inventory"}}` |
| باز کردن قفل | `{"action": "use", "parameters": {"object_id": "brass_key", "target_id": "north"}}` |

## قرارداد خروجی Critic

```source src/escape_room/contracts.py#CriticReview
```

`normalised` قاعده‌ی صورت تمرین را اعمال می‌کند: در صورت تأیید، `issue` و `suggestion` رشته‌ی خالی‌اند.

## Validator: دو بررسی، بدون قضاوت راهبردی

```source src/escape_room/validator.py#Validator
```

1. **ساختار**: اولین شیء JSON متن استخراج می‌شود (متن یا code fence قبل از آن تحمل می‌شود ولی هیچ «تعمیری» انجام نمی‌شود) و با قرارداد سنجیده می‌شود. کدها: `E_JSON` و `E_SCHEMA`.
2. **قانونی بودن**: همان `check` محیط. کدها:

| کد | معنا |
|---|---|
| `E_NO_PASSAGE` | در آن جهت مسیری نیست |
| `E_LOCKED` | در قفل است (کلید لازم در پیام می‌آید چون عمومی است) |
| `E_NOT_VISIBLE` | چنین شیئی این‌جا دیده نمی‌شود |
| `E_ALREADY_HELD` | کلید از قبل در کوله است |
| `E_NOT_USABLE` | سرنخ با use استفاده نمی‌شود |
| `E_NOT_IN_INVENTORY` | برای باز کردن قفل، کلید باید در کوله باشد |
| `E_BAD_TARGET` | target_id نه inventory است، نه جهت، نه اتاق مجاور |
| `E_NOT_LOCKED` | آن در قفل نیست |
| `E_WRONG_KEY` | این کلید به این در نمی‌خورد |

گزارش Validator همیشه یک `ValidationReport` است: `valid`، `stage` (structure / legality / ok)، `code`، `message` و اقدام نرمال‌شده.

## چرا Validator به پروتکل وابسته است، نه به خود محیط؟

```source src/escape_room/validator.py#RuleChecker
```

Validator فقط چیزی می‌خواهد که متد `check` داشته باشد (اصل وارونگی وابستگی). در عمل همان `MansionEnv` است، چون یک منبع حقیقت برای قوانین داریم و `step` و Validator هرگز با هم اختلاف ندارند.

## جلوگیری از نشت در پیام‌ها

پیام‌ها فقط از واقعیت‌های قابل مشاهده ساخته می‌شوند. مثلاً اگر در کتابخانه‌ی بررسی‌نشده بگویید `use silver_key inventory`، پاسخ «there is no visible object called silver_key here» است، نه «silver_key در اتاق مطالعه است». آزمون `test_messages_never_name_objects_of_uninspected_rooms` این را بررسی می‌کند.

## سه لایه‌ی جدا: structure ≠ legality ≠ strategy

| لایه | چه کسی | شمارنده در لاگ |
|---|---|---|
| ساختار | Validator (مرحله‌ی ۱) | `invalid_structural` |
| قانونی بودن | Validator (مرحله‌ی ۲) | `invalid_legality` |
| راهبرد | Critic | `critic_rejected_valid`، `critic_approved_invalid` |

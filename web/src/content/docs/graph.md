# گراف LangGraph و چرخه‌ی تعامل

## State

State یک `TypedDict` است (روش اصلی مستند LangGraph و سریع‌تر از Pydantic). نکته‌ی کلیدی: **شیء محیط در State نیست**؛ فقط مشاهده و حافظه‌ی قابل مشاهده آن‌جاست.

```source src/escape_room/graph.py#EpisodeState
```

- `history` تنها فیلدی است که reducer دارد (`operator.add`): هر گره `execute` یک `Turn` به آن اضافه می‌کند.
- بقیه‌ی فیلدها reducer پیش‌فرض (جایگزینی) دارند و `execute` فیلدهای چرخه را برای اقدام بعد پاک می‌کند.
- `Turn` همه‌ی چیزهایی را که سیستم هنگام انتخاب آن اقدام دید نگه می‌دارد: پیشنهادهای اولیه و اصلاح‌شده، گزارش‌های Validator، نقدها، تلاش‌های Fallback و مشاهده‌ی بعد از اقدام.

## گره‌ها

گره‌ها متدهای کلاس `CycleNodes` هستند و هر کدام یک به‌روزرسانی جزئی State برمی‌گردانند. سرویس‌ها (محیط، عامل‌ها، Validator، Fallback، لاگ) از طریق سازنده تزریق می‌شوند.

```source src/escape_room/graph.py#producer
```

اگر `validation` قبلی وجود داشته باشد، یعنی اقدام قبلی رد شده و این دور **اصلاح** است؛ `attempt` یکی زیاد می‌شود. اگر بودجه تمام شود، `status` به `token_budget` تغییر می‌کند و گراف به END می‌رود.

```source src/escape_room/graph.py#execute
```

## مسیریابی

```source src/escape_room/graph.py#route_decision
```

قاعده‌ی سخت «فقط معتبر و تأییدشده اجرا می‌شود» در **کد** است، نه در پرامپت منتقد. اگر Critic اقدامی نامعتبر را تأیید کند، باز هم اجرا نمی‌شود و این رویداد `critic_approved_invalid` ثبت می‌شود.

## سازنده‌ی گراف: دو سیستم با یک کد

```source src/escape_room/graph.py#build_graph
```

تنها تفاوت Baseline این است که گره `critic` و یال آن ساخته نمی‌شود و تصمیم مستقیماً بعد از Validator گرفته می‌شود. در Baseline، `approved` به‌طور ضمنی درست است، پس:

- اقدام معتبر بلافاصله اجرا می‌شود؛
- اقدام نامعتبر یک فرصت اصلاح با بازخورد Validator دارد؛
- اصلاح نامعتبر → همان Fallback (بدون پیشنهاد Critic).

این دقیقاً همان Baseline بند ۹ صورت تمرین است.

## recursion_limit

بدترین حالت هر اقدام در سیستم دوعاملی ۸ superstep است (producer، validator، critic، producer، validator، critic، fallback، execute). برای ۳۰ اقدام یعنی ۲۴۰؛ مقدار ۴۰۰ در `config.json` حاشیه‌ی امن است. این مقدار باید کلید **سطح بالای** config باشد، نه داخل `configurable`:

```python
app.invoke(initial_state(env.observe()), {"recursion_limit": game.recursion_limit})
```

پایان منطقی اپیزود با `status` انجام می‌شود (رسیدن به خروج، ۳۰ اقدام، بودجه، شکست Fallback) و `recursion_limit` فقط تور ایمنی است.

## اجرای یک اپیزود

```source src/escape_room/runner.py#run_episode
```

برای هر اپیزود همه‌چیز تازه ساخته می‌شود: محیط، بودجه، عامل‌ها و گراف. بنابراین هیچ وضعیتی بین اپیزودها نشت نمی‌کند.

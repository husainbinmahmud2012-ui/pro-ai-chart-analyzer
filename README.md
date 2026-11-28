# PRO AI Chart Analyzer — Android Backend

এই backend তোমার আগের HTML UI-এর সঙ্গে কাজ করার জন্য তৈরি। UI নতুন করে বানানোর দরকার নেই।

## ১) Android ফোনে চালাতে যা লাগবে

- Termux (বিশ্বস্ত F-Droid/GitHub উৎস থেকে)
- Anthropic API key এবং API ব্যবহারের অনুমতি/বিলিং
- তোমার আগের HTML frontend

## ২) Termux-এ সেটআপ

Termux খুলে একে একে চালাও:

```bash
pkg update -y
pkg install python -y
```

এই চারটি ফাইল একই project folder-এ রাখো:
- `main.py`
- `requirements.txt`
- `.env.example`
- তোমার HTML ফাইল

তারপর project folder-এ গিয়ে:

```bash
pip install -r requirements.txt
cp .env.example .env
nano .env
```

`.env` ফাইলে `ANTHROPIC_API_KEY=`-এর পরে নিজের API key বসাও। ফাইল save করো। API key কাউকে পাঠাবে না।

## ৩) HTML-কে backend-এর সঙ্গে একই origin-এ চালানো

Project folder-এ `static` নামে folder তৈরি করো এবং তোমার আগের HTML ফাইলটি `index.html` নামে সেখানে রাখো:

```bash
mkdir -p static
```

ফোল্ডারের কাঠামো এমন হবে:

```text
project/
  main.py
  requirements.txt
  .env
  .env.example
  static/
    index.html
```

## ৪) সার্ভার চালাও

```bash
python main.py
```

Android Chrome-এ খোলো:

```text
http://127.0.0.1:8000
```

API health check:

```text
http://127.0.0.1:8000/health
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## ৫) Frontend connection

HTML থেকে image upload endpoint:

- `POST /api/analyze-image`
- multipart form fields: `file`, `asset`, `timeframe`
- optional field: `candles_json`
- সফল response JSON-এ `decision`, `score`, `explanation_bn`, `vision` ইত্যাদি থাকবে।

OHLC candles endpoint:

- `POST /api/analyze-candles`
- JSON body: `{"asset":"EURUSD","timeframe":"M1","candles":[{"o":1.1,"h":1.2,"l":1.0,"c":1.15}, ...]}`
- কমপক্ষে ৩৫টি candle দিতে হবে।

যদি `.env`-এ `APP_TOKEN` সেট করো, প্রতিটি API request-এ `X-API-Token` header পাঠাতে হবে। না চাইলে `APP_TOKEN=` ফাঁকা রাখো।

## গুরুত্বপূর্ণ সীমাবদ্ধতা

- এই backend নিজে থেকে live market price feed আনে না। `/api/analyze-candles`-এ frontend বা অন্য data source থেকে OHLC candle পাঠাতে হবে।
- Screenshot বিশ্লেষণ Claude Vision API-এর মাধ্যমে হয়; API key, internet, model access এবং billing প্রয়োজন হতে পারে।
- `CALL/PUT/WAIT` হলো নিয়মভিত্তিক technical bias, নিশ্চিত signal বা আর্থিক পরামর্শ নয়। OTC/Forex বাজারে ভুল বিশ্লেষণ ও মূলধন হারানোর ঝুঁকি আছে।
- Android-এ app/Termux বন্ধ হয়ে গেলে server বন্ধ হতে পারে। server চলার সময় Termux চালু রাখো।
- `main.py`-এর default model `claude-sonnet-5-5`; model access না থাকলে `.env`-এর `CLAUDE_MODEL`-এ তোমার account-এ উপলভ্য model ID বসাও।

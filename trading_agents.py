"""
وكلاء التداول الثلاثة (مجانية بالكامل)
  1) وكيل الإحصائيات: أسعار حقيقية من yfinance + مؤشرات RSI وMACD وATR + قراءة نماذج الشموع
     (ابتلاع، مطرقة، شهاب، دوجي، ثلاث شموع متتالية)
  2) وكيل الأخبار:    عناوين Google News (RSS) + تقييم عبر Gemini (طبقة مجانية)
  3) وكيل التحليل:    يجمع الإحصائيات والشموع والأخبار ويخرج القرار والثقة
     والدخول والوقف والهدف ووقت الدخول والخروج المقترح

التثبيت:
    pip install yfinance feedparser pandas requests

المفتاح المجاني (اختياري، بدونه يعمل وكيل الأخبار بتقييم كلمات مفتاحية بسيط):
    من https://aistudio.google.com/apikey ثم:
    export GEMINI_API_KEY="مفتاحك"          # على ويندوز: set GEMINI_API_KEY=مفتاحك
    export GEMINI_MODEL="gemini-2.0-flash"   # غيّره إذا تغير اسم النموذج المجاني

التشغيل:
    python trading_agents.py                 # يحلل كل الرموز ويحفظ report.json
    python trading_agents.py "BTC/USDT"      # رمز واحد

تنبيه: هذا ليس نصيحة مالية. جرّب على حساب تجريبي قبل أي مال حقيقي.
"""
import json
import math
import os
import sys
import time
import urllib.parse
from datetime import datetime

import feedparser
import pandas as pd
import requests
import yfinance as yf

# الاسم المعروض -> رمز yfinance -> كلمات البحث عن الأخبار
SYMBOLS = {
    "EUR/USD": ("EURUSD=X", "EUR USD euro dollar forex"),
    "GBP/USD": ("GBPUSD=X", "GBP USD pound dollar forex"),
    "XAU/USD": ("GC=F", "gold price"),
    "AAPL": ("AAPL", "Apple AAPL stock"),
    "NVDA": ("NVDA", "Nvidia NVDA stock"),
    "TSLA": ("TSLA", "Tesla TSLA stock"),
    "BTC/USDT": ("BTC-USD", "Bitcoin BTC crypto"),
    "ETH/USDT": ("ETH-USD", "Ethereum ETH crypto"),
}
PERIOD, INTERVAL = "60d", "1h"
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
SIG_AR = {"b": "شراء", "s": "بيع", "n": "محايد"}
SCORE = {"b": 1, "s": -1, "n": 0}


# ---------- أدوات المؤشرات ----------
def rsi(close, n=14):
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, 1e-9))


def macd_hist(close):
    line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    return line - line.ewm(span=9, adjust=False).mean()


def atr(df, n=14):
    prev = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


STEP_MIN = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440}


def pattern(df):
    """قراءة آخر ثلاث شموع."""
    l, p, q = df.iloc[-1], df.iloc[-2], df.iloc[-3]
    body = abs(l.Close - l.Open)
    rng = (l.High - l.Low) or 1e-9
    up = l.High - max(l.Open, l.Close)
    lw = min(l.Open, l.Close) - l.Low
    if p.Close < p.Open and l.Close > l.Open and l.Close >= p.Open and l.Open <= p.Close:
        return {"signal": "b", "reason": "نموذج ابتلاعي صاعد: المشترون سيطروا على الشمعة الأخيرة."}
    if p.Close > p.Open and l.Close < l.Open and l.Open >= p.Close and l.Close <= p.Open:
        return {"signal": "s", "reason": "نموذج ابتلاعي هابط: البائعون سيطروا على الشمعة الأخيرة."}
    if lw > 2 * body and up < body + rng * 0.1:
        return {"signal": "b", "reason": "شمعة مطرقة: رفض واضح للهبوط."}
    if up > 2 * body and lw < body + rng * 0.1:
        return {"signal": "s", "reason": "شمعة شهاب: رفض واضح للصعود."}
    if body < rng * 0.1:
        return {"signal": "n", "reason": "شمعة دوجي: تردد في السوق."}
    if l.Close > p.Close > q.Close:
        return {"signal": "b", "reason": "ثلاث شموع صاعدة متتالية."}
    if l.Close < p.Close < q.Close:
        return {"signal": "s", "reason": "ثلاث شموع هابطة متتالية."}
    return {"signal": "n", "reason": "لا يوجد نموذج شموع واضح."}


def entry_times():
    """وقت بداية الشمعة القادمة (الدخول) وبعد 4 شموع (الخروج المتوقع)، بتوقيت جهازك."""
    step = STEP_MIN[INTERVAL] * 60
    en = math.ceil(time.time() / step) * step
    f = lambda t: datetime.fromtimestamp(t).strftime("%d/%m %H:%M")
    return {"entry": f(en), "exit": f(en + 4 * step)}


# ---------- نموذج الذكاء الاصطناعي ----------
def ask_gemini(prompt):
    """يرجع JSON (dict) أو None عند أي مشكلة."""
    if not GEMINI_KEY:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
    }
    try:
        r = requests.post(url, params={"key": GEMINI_KEY}, json=body, timeout=40)
        r.raise_for_status()
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text.strip().strip("`").removeprefix("json").strip())
    except Exception as e:
        print(f"  (تعذر الاتصال بالنموذج: {e})")
        return None


# ---------- الوكيل 1: الإحصائيات ----------
def stats_agent(ticker):
    df = yf.download(ticker, period=PERIOD, interval=INTERVAL, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    if len(df) < 40:
        raise RuntimeError("بيانات غير كافية لهذا الرمز")
    r, h, a = rsi(df["Close"]).iloc[-1], macd_hist(df["Close"]).iloc[-1], atr(df).iloc[-1]
    price = float(df["Close"].iloc[-1])
    if r > 70:
        sig = "s"
    elif r < 30:
        sig = "b"
    elif h > 0 and r < 68:
        sig = "b"
    elif h < 0 and r > 32:
        sig = "s"
    else:
        sig = "n"
    zone = "تشبع شراء" if r > 70 else "تشبع بيع" if r < 30 else "منطقة معتدلة"
    reason = f"RSI عند {r:.0f} ({zone}) والماكد {'إيجابي' if h > 0 else 'سلبي'}."
    return {"signal": sig, "reason": reason, "price": price, "atr": float(a), "rsi": float(r), "pattern": pattern(df),
            "candles": [{"o": round(float(x.Open), 6), "h": round(float(x.High), 6), "l": round(float(x.Low), 6), "c": round(float(x.Close), 6)} for x in df.tail(90).itertuples()]}


# ---------- الوكيل 2: الأخبار ----------
POS = ("surge", "rally", "gain", "rise", "beat", "record", "upgrade", "bull", "soar", "approval")
NEG = ("fall", "drop", "plunge", "miss", "cut", "downgrade", "bear", "crash", "ban", "probe", "lawsuit")


def fetch_headlines(query, limit=8):
    url = "https://news.google.com/rss/search?q=" + urllib.parse.quote(query + " when:2d") + "&hl=en-US&gl=US&ceid=US:en"
    return [e.title for e in feedparser.parse(url).entries[:limit]]


def news_agent(name, query):
    heads = fetch_headlines(query)
    if not heads:
        return {"signal": "n", "reason": "لا توجد أخبار حديثة كافية.", "headlines": []}
    prompt = (
        f"You are a market news analyst. Asset: {name}. Headlines from the last 2 days:\n- "
        + "\n- ".join(heads)
        + '\nDecide the likely short-term price impact. Reply ONLY JSON: {"signal":"b|s|n","reason":"جملة عربية قصيرة"} '
        "(b=bullish, s=bearish, n=neutral)."
    )
    out = ask_gemini(prompt)
    if out and out.get("signal") in SCORE:
        return {"signal": out["signal"], "reason": out.get("reason", ""), "headlines": heads}
    text = " ".join(heads).lower()
    p, n = sum(w in text for w in POS), sum(w in text for w in NEG)
    sig = "b" if p > n else "s" if n > p else "n"
    return {"signal": sig, "reason": f"تقييم تقريبي بالكلمات المفتاحية ({p} إيجابية مقابل {n} سلبية).", "headlines": heads}


# ---------- الوكيل 3: التحليل ----------
def analyst_agent(name, st, nw):
    score = SCORE[st["signal"]] * 0.4 + SCORE[st["pattern"]["signal"]] * 0.2 + SCORE[nw["signal"]] * 0.4
    sig = "b" if score > 0.25 else "s" if score < -0.25 else "n"
    conf = round(50 + abs(score) * 40)
    levels = None
    if sig != "n":
        k = 1 if sig == "b" else -1
        p, a = st["price"], st["atr"]
        levels = {"entry": p, "stop": p - k * 1.5 * a, "target": p + k * 3 * a}
    summary = f"{SIG_AR[sig]} بثقة {conf}%. الإحصائيات: {SIG_AR[st['signal']]}، الأخبار: {SIG_AR[nw['signal']]}."
    out = ask_gemini(
        f"Asset {name}. Stats agent: {SIG_AR[st['signal']]} ({st['reason']}). Candle pattern: {st['pattern']['reason']} News agent: {SIG_AR[nw['signal']]} ({nw['reason']}). "
        f"Final decision: {SIG_AR[sig]} with confidence {conf}%. "
        'Write 2 short Arabic sentences explaining the decision and one key risk. Reply ONLY JSON: {"text":"..."}'
    )
    if out and out.get("text"):
        summary = out["text"]
    return {"signal": sig, "confidence": conf, "levels": levels, "times": entry_times(), "summary": summary}


# ---------- التشغيل ----------
def run(name):
    ticker, query = SYMBOLS[name]
    st = stats_agent(ticker)
    nw = news_agent(name, query)
    an = analyst_agent(name, st, nw)
    return {"symbol": name, "price": st["price"], "stats": st, "news": nw, "analysis": an}


def main():
    names = sys.argv[1:] or list(SYMBOLS)
    report = []
    for n in names:
        if n not in SYMBOLS:
            print(f"رمز غير معروف: {n}. المتاح: {', '.join(SYMBOLS)}")
            continue
        print(f"\n== {n} ==")
        try:
            r = run(n)
        except Exception as e:
            print(f"  فشل التحليل: {e}")
            continue
        report.append(r)
        a = r["analysis"]
        print(f"  السعر: {r['price']:.4f}")
        print(f"  وكيل الإحصائيات: {SIG_AR[r['stats']['signal']]} - {r['stats']['reason']}")
        print(f"  قراءة الشموع:    {SIG_AR[r['stats']['pattern']['signal']]} - {r['stats']['pattern']['reason']}")
        print(f"  وكيل الأخبار:    {SIG_AR[r['news']['signal']]} - {r['news']['reason']}")
        print(f"  وكيل التحليل:    {a['summary']}")
        if a["levels"]:
            L = a["levels"]
            print(f"  دخول {L['entry']:.4f} | وقف {L['stop']:.4f} | هدف {L['target']:.4f}")
            print(f"  وقت الدخول المقترح: {a['times']['entry']} | الخروج المتوقع قرب: {a['times']['exit']}")
    with open("report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\nتم حفظ النتائج في report.json")


if __name__ == "__main__":
    main()

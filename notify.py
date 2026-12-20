"""يرسل تنبيه تيليغرام بالفرص القوية. بدون المفتاحين لا يفعل شيئاً."""
import json
import os

import requests

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT = os.getenv("TELEGRAM_CHAT_ID")
MIN_CONF = 70
SIG = {"b": "شراء 🟢", "s": "بيع 🔴"}

if not (TOKEN and CHAT):
    raise SystemExit("تيليغرام غير مفعّل، تم التخطي.")

lines = []
for r in json.load(open("report.json", encoding="utf-8")):
    a = r["analysis"]
    if a["signal"] in SIG and a["confidence"] >= MIN_CONF and a["levels"]:
        L, t = a["levels"], a["times"]
        lines.append(
            f"{r['symbol']}: {SIG[a['signal']]} (ثقة {a['confidence']}%)\n"
            f"دخول {L['entry']:.4f} | وقف {L['stop']:.4f} | هدف {L['target']:.4f}\n"
            f"الوقت المقترح: {t['entry']} ← الخروج قرب {t['exit']}"
        )
if lines:
    text = "فرص التداول:\n\n" + "\n\n".join(lines) + "\n\nليست نصيحة مالية."
    requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage", json={"chat_id": CHAT, "text": text}, timeout=30)

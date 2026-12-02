"""Fail-open notifications: console + optional Telegram (D25).

Env:
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID — if both set, POSTs message.
Never raises — returns False on any failure.
"""
import os
import urllib.request
import urllib.parse
import json


def notify(msg: str, kind: str = "info") -> bool:
    line = f"[notify:{kind}] {msg}"
    print(line)
    tok = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat = os.getenv("TELEGRAM_CHAT_ID", "")
    if not tok or not chat:
        return False
    try:
        url = f"https://api.telegram.org/bot{tok}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat, "text": f"[{kind}] {msg}"}).encode()
        req = urllib.request.Request(url, data=data, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read().decode() or "{}")
            return bool(body.get("ok"))
    except Exception as e:
        print(f"[notify] telegram failed (fail-open): {e}")
        return False

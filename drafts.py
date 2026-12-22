"""Drafts waiting for Abi.   python drafts.py list | add FILE.mp4 KIND TITLE CAPTION.txt | mark SLUG changes|rejected | schedule SLUG
KIND is classic, original or word. 'schedule' puts a draft in the next free 6 pm slot (the day after the last queued post)."""
import json, os, shutil, sys
from datetime import datetime, timedelta, timezone
IST = timezone(timedelta(hours=5, minutes=30)); now = datetime.now(IST); P = "drafts/drafts.json"
D = json.load(open(P)) if os.path.exists(P) else []
def save(p, x): json.dump(x, open(p, "w"), ensure_ascii=False, indent=2)
def get(s): return next(d for d in D if d["slug"] == s)
c, a = sys.argv[1], sys.argv[2:]
if c == "list":
    for d in D[-12:]:
        age = (now - datetime.fromisoformat(d["sent_at"])).total_seconds() / 3600
        print(d["slug"], "|", d["kind"], "|", d["title"], "|", d["status"], f"| {age:.0f} h ago")
    r = ["classic", "original", "classic", "word"]; made = [d["kind"] for d in D if d["status"] != "rejected"]
    print("NEXT KIND:", r[len(made) % 4])
elif c == "add":
    f, kind, title, cap = a; assert kind in ("classic", "original", "word"); slug = os.path.basename(f)[:-4]; cap = open(cap, encoding="utf-8").read().strip()
    assert "\u2014" not in cap and "\u2013" not in cap, "no long dashes"; q = json.load(open("queue.json")); assert not any(e["file"] == slug + ".mp4" for e in q)
    shutil.copy(f, f"drafts/{slug}.mp4"); D[:] = [d for d in D if d["slug"] != slug] + [{"slug": slug, "kind": kind, "title": title, "caption": cap, "status": "waiting", "sent_at": now.isoformat(timespec="minutes")}]; save(P, D); print("waiting:", slug)
elif c == "mark":
    get(a[0])["status"] = a[1]; save(P, D); print(a[0], a[1])
elif c == "schedule":
    d = get(a[0]); assert d["status"] in ("waiting", "changes"), d["status"]; q = json.load(open("queue.json")); assert not any(e["file"] == a[0] + ".mp4" for e in q)
    day = max(max(datetime.fromisoformat(e["post_at"]).date() for e in q), now.date()) + timedelta(days=1); at = f"{day}T18:00"
    shutil.move(f"drafts/{a[0]}.mp4", f"media/{a[0]}.mp4"); q.append({"file": a[0] + ".mp4", "post_at": at, "caption": d["caption"]}); q.sort(key=lambda e: e["post_at"]); save("queue.json", q)
    d["status"], d["post_at"] = "scheduled", at; save(P, D); print("scheduled", a[0], day.strftime("%a %d %b %Y"), "6 pm")

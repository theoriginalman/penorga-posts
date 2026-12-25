"""Drafts waiting for Abi.   python drafts.py list | add FILE.mp4 KIND TITLE CAPTION.txt [COVER_MS] | mark SLUG changes|rejected | schedule SLUG
KIND is classic, original or word. 'schedule' puts a draft in the first day with no 6 pm post."""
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
    print("BEFORE CHOOSING: read claude/do-not-suggest.md and claude/book-page-style.md in the Project. Never make a burning book or burning page.")
elif c == "add":
    f, kind, title, cap = a[:4]; cover = {"cover_ms": int(a[4])} if len(a) > 4 else {}; assert kind in ("classic", "original", "word"); slug = os.path.basename(f)[:-4]; cap = open(cap, encoding="utf-8").read().strip()
    assert "\u2014" not in cap and "\u2013" not in cap, "no long dashes"; q = json.load(open("queue.json")); assert not any(e["file"] == slug + ".mp4" for e in q)
    shutil.copy(f, f"drafts/{slug}.mp4"); D[:] = [d for d in D if d["slug"] != slug] + [{"slug": slug, "kind": kind, "title": title, "caption": cap, "status": "waiting", "sent_at": now.isoformat(timespec="minutes"), **cover}]; save(P, D); print("waiting:", slug)
elif c == "mark":
    get(a[0])["status"] = a[1]; save(P, D); print(a[0], a[1])
elif c == "schedule":
    d = get(a[0]); assert d["status"] in ("waiting", "changes"), d["status"]; q = json.load(open("queue.json")); assert not any(e["file"] == a[0] + ".mp4" for e in q)
    taken = {e["post_at"][:10] for e in q if e["post_at"][11:16] == "18:00"}; day = now.date() + timedelta(days=1)
    while str(day) in taken: day += timedelta(days=1)
    at = f"{day}T18:00"
    shutil.move(f"drafts/{a[0]}.mp4", f"media/{a[0]}.mp4"); q.append({"file": a[0] + ".mp4", "post_at": at, "caption": d["caption"], **({"cover_ms": d["cover_ms"]} if "cover_ms" in d else {})}); q.sort(key=lambda e: e["post_at"]); save("queue.json", q)
    d["status"], d["post_at"] = "scheduled", at; save(P, D); print("scheduled", a[0], day.strftime("%a %d %b %Y"), "6 pm")

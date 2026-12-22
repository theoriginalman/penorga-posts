"""Save the page's publicly visible numbers to stats.json (likes, comments, Reel views, followers).

Only numbers anyone can already see on Instagram are stored, because this repo is public.
Reads only. It never posts, edits or deletes anything.
"""
import json, os
from datetime import datetime
from publish import call, USER_ID, IST

OUT = "stats.json"
old = json.load(open(OUT)) if os.path.exists(OUT) else {}
today = datetime.now(IST).date().isoformat()
me = call("GET", USER_ID, {"fields": "username,followers_count,media_count"})
items = call("GET", f"{USER_ID}/media", {"fields": "id,caption,timestamp,media_type,media_product_type,like_count,comments_count,permalink", "limit": "60"}).get("data", [])
prev = {p["id"]: p for p in old.get("posts", [])}
posts, view_error = [], None
for m in items:
    p = {"id": m["id"], "title": (m.get("caption") or "").split("\n")[0][:90], "posted": m.get("timestamp"), "type": m.get("media_product_type"),
         "likes": m.get("like_count"), "comments": m.get("comments_count"), "link": m.get("permalink")}
    if m.get("media_product_type") == "REELS" and view_error is None:
        try:
            p["views"] = call("GET", f"{m['id']}/insights", {"metric": "views"})["data"][0]["values"][0]["value"]
        except Exception as e:
            view_error = str(e)[:300]
    if "views" not in p and "views" in prev.get(m["id"], {}):
        p["views"] = prev[m["id"]]["views"]
    posts.append(p)
followers = {**old.get("followers", {}), today: me.get("followers_count")}
json.dump({"updated": datetime.now(IST).isoformat(timespec="minutes"), "followers": followers, "views_error": view_error, "posts": posts}, open(OUT, "w"), ensure_ascii=False, indent=1)
print("saved", len(posts), "posts; followers", me.get("followers_count"), "; views:", view_error or "ok")

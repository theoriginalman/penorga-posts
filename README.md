# Penorga posts

Automatic posting to Instagram (@penorga).

- `media/` holds the posters (.jpg/.png) and video posters (.mp4).
- `queue.json` lists what to post, with the caption and the time (India time). After a post goes out, its status changes to `posted`.
- GitHub checks the queue every few minutes around 6:00 pm and 9:00 am (and twice an hour otherwise).
- A post goes out only within 30 minutes of its time (normally 6:00 pm). If that is missed, for example because GitHub started late, it is held and goes out at 9:00 am the next morning instead (or the morning after, if 9:00 am is missed too). It never goes out at odd hours. A held post gets a `missed` note in the queue.
- The Instagram token lives in the repo secret `IG_TOKEN` (Settings → Secrets and variables → Actions). It is never stored in these files.

A queue entry looks like:

```json
{ "file": "dickinson-nobody.mp4", "caption": "…", "post_at": "2026-11-20T18:00" }
```

If a post fails, its status becomes `failed` with the reason, and it is not retried until someone looks at it.

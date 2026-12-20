"""EDIT-NOTES.md: what was done to the reel, in plain words, with the checks it passed and anything that could not be
done. Written next to every reel and updated when the last checks finish."""
import os


def _t(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "?"
    m, s = divmod(x, 60)
    return f"{int(m)}:{s:05.2f}"


def _cell(x):
    return str(x if x is not None else "").replace("|", "/").replace("\n", " ").strip()


STATUS = {"pass": "OK", "warn": "Look at this", "fail": "Problem", "skipped": "Skipped"}


def build(report):
    out = report.get("output") or {}
    src = report.get("source") or {}
    keep = report.get("timing") == "keep"
    L = ["# Edit notes", ""]
    L.append(f"Reel: {_cell(out.get('file'))}, {out.get('duration', '?')} s, {out.get('width', '?')}x{out.get('height', '?')} "
             f"at {out.get('fps', '?')} fps, H.264.")
    L.append(f"Recording: {_cell(src.get('file'))}, {round(float(src.get('duration') or 0), 2)} s, "
             f"{src.get('width', '?')}x{src.get('height', '?')} at {src.get('fps_str') or src.get('fps', '?')} fps.")
    L += ["", "## What was done", ""]
    if keep:
        L.append(f"- Timing: kept exactly as you recorded it. Nothing was cut and nothing was sped up; "
                 f"the reel has {out.get('frames', '?')} frames, frame 1 is your frame 1.")
    else:
        rem = report.get("removed") or []
        L.append(f"- Timing: {len(rem)} part(s) taken out ({round(float(out.get('time_removed') or 0), 1)} s in all): "
                 "retakes, stumbles, long pauses and anything you asked to remove.")
        for r in rem[:40]:
            L.append(f"  - {_t(r.get('from'))} to {_t(r.get('to'))} in your recording: {_cell(r.get('reason'))}"
                     + (f' ("{_cell(r.get("text"))[:80]}")' if r.get("text") else ""))
    L.append(f"- Energy: {str(report.get('energy') or 'calm').capitalize()}.")
    rows = report.get("orders") or []
    if rows:
        L += ["", "### Your spoken orders", "", "| In the reel | You said | What happened | Started on | Until |",
              "|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {_t(r.get('at'))} | {_cell(r.get('said'))} | {_cell(r.get('did'))} | {_cell(r.get('on'))} | "
                     f"{_t(r.get('until')) if r.get('until') else ''} |")
    if report.get("colour"):
        L.append("")
        L.append(f"- Colour: {_cell(report['colour']).replace('colour: ', '')}. No extra contrast or saturation, "
                 "no skin smoothing, no vignette.")
    snd = report.get("sound") or {}
    voice = {"clean": "cleaned (rumble and steady background noise down, harsh s sounds softened)",
             "strong": "cleaned strongly (for a noisy room)", "none": "left as recorded"}.get(snd.get("voice"), "cleaned")
    music = {"none": "no music", "soft bed": "a soft music bed made for this reel, dipping under your voice",
             "your file": "your music, dipping under your voice"}.get(snd.get("music"), "no music")
    L.append(f"- Sound: voice {voice}; {music}; sound effects under the voice; the whole mix brought to "
             f"{snd.get('target_lufs', -14)} LUFS.")
    gr = {g["kind"]: g.get("count") for g in report.get("graphics") or [] if "count" in g}
    L.append(f"- Captions: {gr.get('caption', 0)} caption change(s), 1 to 3 words at a time, bold, kept off your face and hands.")
    if gr.get("intro"):
        L.append("- Intro: your name slides in for the first seconds.")
    if gr.get("callout"):
        L.append("- Call to action: shown as a button while you say it.")
    vis = [g for g in report.get("graphics") or [] if "from" in g]
    if vis:
        L.append(f"- Visuals: {len(vis)}: " + ", ".join(f"{_t(g['from'])} {g['kind']}" for g in vis[:12]) + ".")
    h = report.get("hook") or {}
    if h.get("names"):
        L.append(f"- Hooks: {', '.join(h['names'])}.")
    qa = report.get("qa") or {}
    checks = list(qa.get("checks") or [])
    if not checks:
        checks = list((report.get("plan_checks") or {}).get("checks") or []) + list((report.get("final_checks") or {}).get("checks") or [])
    if checks:
        L += ["", "## Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
        for c in checks:
            L.append(f"| {_cell(c.get('check'))} | {STATUS.get(c.get('status'), _cell(c.get('status')))} | {_cell(c.get('detail'))[:220]} |")
        if qa.get("pending"):
            L.append("")
            L.append("The last checks (the words heard again in the finished reel) are still running; these notes update when they finish.")
    fc = report.get("final_checks") or {}
    if fc.get("fix_why"):
        L.append("")
        L.append("Fixed automatically before handing over: " + "; ".join(_cell(x) for x in fc["fix_why"]) + ".")
    warn = [w for w in report.get("warnings") or [] if w]
    if warn:
        L += ["", "## Good to know", ""]
        L += [f"- {_cell(w)}" for w in warn[:30]]
    L.append("")
    return "\n".join(L).replace("—", ",")


def write(report, path):
    txt = build(report)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(txt)
    os.replace(tmp, path)
    return path

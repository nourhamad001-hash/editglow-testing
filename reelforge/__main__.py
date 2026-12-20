"""CLI:  python -m reelforge edit raw.mp4 -o reel.mp4 --preset bold --banner "3 STEPS"
         python -m reelforge clone reference.mp4|URL -o style.json"""
import argparse, json, sys
from . import pipeline, style as stylelib

def main():
    ap = argparse.ArgumentParser(prog="reelforge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("edit"); e.add_argument("input"); e.add_argument("-o", "--output", required=True)
    e.add_argument("--preset", default="clean", choices=list(stylelib.PRESETS))
    e.add_argument("--style", help="style JSON (a preset override or a cloned style)")
    e.add_argument("--banner", help="title banner text"); e.add_argument("--music")
    e.add_argument("--direct", help='instructions, one per line: add b-roll of X when I say "Y" for 3 seconds')
    e.add_argument("--direct-file", help="text file of instructions")
    e.add_argument("--assets", help="folder of generated or supplied pictures and clips")
    e.add_argument("--auto-broll", action="store_true", help="let a language model choose b-roll moments")
    e.add_argument("--transcript", help="saved transcript JSON [[start, end, text], ...] to use instead of transcribing")
    e.add_argument("--hooks", default="auto", help='"auto" (about two, chosen for the recording), "off", or a comma list of '
                                                 'verbal,title,interrupt,rehook')
    c = sub.add_parser("clone"); c.add_argument("reference", help="video file or reel link")
    c.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    if a.cmd == "edit":
        ov = {}
        if a.banner:
            ov["banner"] = {"enabled": True, "text": a.banner}
        if a.music:
            ov["music"] = {"path": a.music}
        st = stylelib.load(a.preset, a.style, ov)
        d = a.direct or (open(a.direct_file, encoding="utf-8").read() if a.direct_file else None)
        hk = None if a.hooks == "off" else {"pick": 0, "types": "auto" if a.hooks == "auto" else
                                            [t.strip() for t in a.hooks.split(",") if t.strip()]}
        rep = pipeline.edit(a.input, a.output, st, transcript=a.transcript, directives=d, assets_dir=a.assets,
                            auto_broll=a.auto_broll, hook=hk)
        print(json.dumps({k: rep[k] for k in ("output", "removed", "warnings", "assets_needed")}, indent=2, ensure_ascii=False))
        if rep.get("hook"):
            print("hooks:", ", ".join(rep["hook"].get("names") or []) or "none")
        for k in rep["qa"]["checks"]:
            print(f'[{k["status"].upper():4}] {k["check"]}: {k["detail"]}')
        sys.exit(1 if rep["qa"]["verdict"] == "fail" else 0)
    else:
        from . import clone
        res = clone.clone(a.reference, a.output)
        print(json.dumps(res["summary"], indent=2))

if __name__ == "__main__":
    main()

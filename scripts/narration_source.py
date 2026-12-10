"""Print the full text of lesson pages, chapter by chapter, exactly as Read aloud would speak it.

Used (1) by script writers, as the complete list of what an Explain script must cover, and (2) by
build_narration_audio.py / check_listen.py, whose fingerprint (sha) tells when recorded audio is out of date.

Usage:  ~/my_env/bin/python scripts/narration_source.py topics/what-is-ml [omics/bulk-de ...] [--json] [--sha]
Needs the local server running (tmux ml-dash:serve -> http://127.0.0.1:8765).
"""
import argparse, glob, hashlib, json, os, sys, pathlib
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from check_pages import routes, BASE  # noqa: E402

EXTRACT = """async () => {
  const m = await import('./js/listen/modes.js');
  const main = document.querySelector('#main');
  const chs = await m.chaptersFor('read', main);
  return chs.map((c) => ({ key: c.key, label: c.label, segments: c.segments().map((s) => s.text) }));
}"""


def sha_of(chapters):
    return hashlib.sha256(json.dumps(chapters, ensure_ascii=False).encode()).hexdigest()[:16]


def extract(keys):
    tab_of = {f"{d}/{i}": t for t, d, i in routes()}
    out = {}
    with sync_playwright() as p:
        exe = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))
        b = p.chromium.launch(executable_path=exe[-1] if exe else None)
        pg = b.new_page(viewport={"width": 1366, "height": 900})
        for k in keys:
            if k not in tab_of: raise SystemExit(f"unknown lesson {k}; use <dir>/<id>, e.g. topics/what-is-ml")
            pg.goto(f"{BASE}#/{tab_of[k]}/{k.split('/')[1]}")
            pg.wait_for_selector("section.chapter", timeout=20000); pg.wait_for_timeout(800)
            chs = pg.evaluate(EXTRACT)
            out[k] = {"sha": sha_of(chs), "chapters": chs}
        b.close()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("keys", nargs="*"); ap.add_argument("--json", action="store_true"); ap.add_argument("--sha", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    keys = [f"{d}/{i}" for _, d, i in routes()] if a.all else a.keys
    res = extract(keys)
    if a.json: print(json.dumps(res, ensure_ascii=False, indent=1)); return
    for k, v in res.items():
        if a.sha: print(k, v["sha"]); continue
        print(f"# {k}  (source sha {v['sha']})\n")
        for i, c in enumerate(v["chapters"]):
            print(f"## Chapter {i + 1}: {c['label']}  [key: {c['key']}]\n")
            for s in c["segments"]: print("- " + s)
            print()


if __name__ == "__main__":
    main()

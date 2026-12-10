"""Check an Explain / Quick revision script (narration/<dir>/<id>.json) against its lesson.

  * structure: modes, chapter keys in arc order, non-empty paragraphs, no unspoken symbols, valid "at" anchors
  * coverage: every number the lesson states (as Read aloud speaks it) must appear in the Explain script.
    Numbers are the most concrete details on a page, so a missing number usually means a missing sentence,
    table row or worked example. Figures for each miss are printed with the sentence they come from.

Usage:  ~/my_env/bin/python scripts/check_narration.py topics/pca [--min 0.95]
Needs the local server running. Exit code 1 if the script fails.
"""
import argparse, json, re, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from narration_source import extract  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARC = ["what", "why", "where", "how", "pitfalls", "recap"]
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
SYMBOLS = re.compile(r"[α-ωΓΔΘΛΠΦΨΩ²³₀-₉→×≥≤≈±−∂√Σ<>|]")


def numbers(text):
    # single digits are mostly step numbers and list counts; years and data tables are not details to narrate
    return [n for n in NUM.findall(text) if len(n.replace(".", "")) >= 2 and not re.fullmatch(r"(19|20)\d\d", n)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("--min", type=float, default=0.95)
    a = ap.parse_args()
    path = ROOT / "narration" / f"{a.key}.json"
    errs = []
    try:
        script = json.loads(path.read_text())
    except Exception as e:
        print(f"FAIL {path}: {e}"); sys.exit(1)
    for mode in ("explain", "revision"):
        if mode not in script: errs.append(f"missing mode '{mode}'"); continue
        keys = list(script[mode])
        if mode == "explain" and keys != ARC: errs.append(f"explain must have all six chapters in order {ARC}, has {keys}")
        if any(k not in ARC for k in keys): errs.append(f"{mode}: unknown chapter keys")
        for k, paras in script[mode].items():
            if not isinstance(paras, list) or not paras: errs.append(f"{mode}.{k}: empty"); continue
            for j, p in enumerate(paras):
                say = p if isinstance(p, str) else (p.get("say") if isinstance(p, dict) else None)
                if not say or not say.strip(): errs.append(f"{mode}.{k}[{j}]: empty paragraph"); continue
                if SYMBOLS.search(say): errs.append(f"{mode}.{k}[{j}]: spell out symbols: {SYMBOLS.findall(say)} in {say[:70]!r}")
                if isinstance(p, dict) and p.get("at") and not re.fullmatch(r"step \d+|[.#][\w-]+.*", p["at"]):
                    errs.append(f"{mode}.{k}[{j}]: 'at' must be 'step N' or a CSS selector")
    src = extract([a.key])[a.key]
    explain_text = " ".join((p if isinstance(p, str) else p.get("say", "")) for ps in script.get("explain", {}).values() for p in ps)
    have = set(numbers(explain_text))
    misses = []
    total = 0
    for ch in src["chapters"]:
        for seg in ch["segments"]:
            if "shown on screen" in seg: continue
            for n in numbers(seg):
                total += 1
                if n not in have: misses.append((ch["key"], n, seg))
    cov = 1 - len(misses) / total if total else 1
    words = len(explain_text.split())
    print(f"{a.key}: explain {words} words (~{words / 150:.0f} min), revision {sum(len((p if isinstance(p, str) else p.get('say', '')).split()) for ps in script.get('revision', {}).values() for p in ps)} words")
    print(f"number coverage: {total - len(misses)}/{total} = {cov:.0%} (need {a.min:.0%})")
    seen = set()
    for k, n, seg in misses:
        if (n, seg) in seen: continue
        seen.add((n, seg)); print(f"  missing {n:>8}  [{k}] {seg[:150]}")
    if cov < a.min: errs.append(f"number coverage {cov:.0%} below {a.min:.0%}")
    for e in errs: print("FAIL", e)
    print("PASS" if not errs else "FAILED")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()

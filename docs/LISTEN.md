# Listen & Learn

Every lesson page can be listened to with headphones. The **Listen** button at the right end of a lesson's chapter strip opens a player bar at the bottom of the window. **Read aloud** uses the browser's own text-to-speech (the Web Speech API), with the voices installed in the reader's browser or operating system. **Explain** and **Quick revision** are written scripts recorded ahead of time as MP3s with a free, open neural voice (Kokoro), and play as ordinary audio. There is no server, no paid service and no API key.

## What the player does

- Play, pause, resume and stop. Resume restarts the interrupted sentence (Read aloud) or paragraph (recorded modes).
- Previous and next chapter. While playing, these jump straight to the chapter. While stopped or paused, they move the cue point.
- Automatic progression through the six chapters of the lesson arc. Optionally, it also continues into the next lesson in the tab.
- Highlighting: the narrated chapter gets an accent bar, its button in the chapter strip is marked, and the paragraph, heading or table row being read is shaded. The page can scroll to follow the narration (a setting).
- Settings: voice (Read aloud only; recorded modes show a note instead), speed (0.75× to 2×), narration mode, continue through chapters, continue to the next lesson, and scroll to follow. These are saved in `localStorage` under `mlatlas-listen`, together with whether the player is open.
- Cleanup: the router stops speech and removes the player before every route change. Closing or reloading the tab cancels speech (Chrome otherwise keeps speaking).
- Unsupported browsers: if the Web Speech API is missing, Read aloud is disabled with an explanation; recorded modes still play. If no voices are installed, or the engine or the audio file fails, playback stops with a message.
- Recorded modes also answer headphone and lock-screen media buttons (Media Session API).

## Narration modes

| Mode | Source | Available on |
|------|--------|--------------|
| **Read aloud** | The lesson's own rendered page | Every lesson (automatic) |
| **Explain** | A teaching script in `narration/<dir>/<id>.json`, recorded as `narration/<dir>/<id>.explain.mp3` | Lessons listed in `narration/index.json` |
| **Quick revision** | A condensed, high-yield script in the same JSON, recorded as `<id>.revision.mp3` | Lessons listed in `narration/index.json` |

Lessons without an entry in `narration/index.json` show those options as "not yet available", and a saved preference for them falls back to Read aloud. A script with no recording (index entry without `audio`) is read by the browser voice instead.

### How Read aloud reads a page

`js/listen/modes.js` walks each `section.chapter` (made by `chapter()` in `js/lib/lesson.js`) and turns it into **segments**: one per paragraph, heading, list item, caption or table row. The lesson title, lede and study card are read as the introduction to chapter 1.

- **Read:** prose, headings, step titles ("Step 2: …"), figure titles and captions, callouts, cards, worked examples, and self-check questions with their answers.
- **Read row by row:** tables, as "row label; column: value; …". Tables with more than 12 rows, or more than 6 mostly numeric rows, are announced as "shown on screen" instead.
- **Not read:** charts, SVG and canvas, sliders and other controls, code boxes, live number readouts, legends, the chapter strip and the pager. Collapsed panels other than quizzes (such as the data peek) are read by title only.
- **Prose numbers:** these are read as they appear on screen. They are computed at render time, so they always match the data.

### Mathematical notation

`speakable()` in `js/listen/speech.js` spells out notation before it reaches the voice:

| Notation | Spoken as |
|----------|-----------|
| Greek letters | "lambda", "IFN gamma" |
| Sub- and superscripts | "beta 0", "R squared", "10 to the power minus 6" |
| `<sub>` / `<sup>` tags | the same, handled in `textOf()` in modes.js |
| Accents | "y hat", "x bar" |
| `× ÷ ± ≈ ≥ ≤ ≠ √ Σ ∂ ∇ ∞` | "times", "divided by", "plus or minus", "approximately", "at least", "at most", "not equal to", "square root of", "the sum of", "partial", "gradient of", "infinity" |
| Absolute values | "absolute z" |
| ASCII `< > = + ^ *` in formulas | "less than", "greater than", "equals", "plus", "to the power", "times" |
| Minus signs | "minus" |
| Number ranges `2–3`, `A–C` | "2 to 3", "A to C" |
| Arrows | "goes to" before a number, "then" between phrases |
| Ratios `∂L/∂w`, `TP/(TP+FN)` | "over" (a slash between words reads "or") |
| Abbreviations | "for example", "that is", "versus" |

Preformatted worked calculations (`.calc`) are read one line per sentence, with `·` read as "times".

## Files

| File | Role |
|------|------|
| `js/listen/speech.js` | `speakable()` (notation → words), `chunk()` (sentence-sized utterances), voice loading and choice, `Speaker` (plays one utterance at a time; generation counter so cancelled utterances never fire late) |
| `js/listen/modes.js` | The three modes, each returning `[{ key, label, el, segments() }]` per chapter; Read aloud DOM extraction |
| `js/listen/player.js` | Player UI and state (chapter, sentence, status), highlighting, preferences, `mountListen()` / `unmountListen()` |
| `narration/<dir>/<id>.json` | Explain and Quick revision scripts for one lesson |
| `narration/<dir>/<id>.<mode>.mp3` | The recordings (48 kbps mono, one file per lesson and mode) |
| `narration/index.json` | Generated: which lessons have scripts and audio, each paragraph's start and end time, and fingerprints of the script and of the lesson text it was written from |
| `scripts/narration_source.py` | Prints a lesson's full text exactly as Read aloud speaks it: the checklist a script must cover |
| `scripts/check_narration.py` | Checks one script: format, arc order, spelled-out symbols, and that every number on the page is in Explain |
| `scripts/build_narration_audio.py` | Records scripts with Kokoro and rewrites `narration/index.json` (incremental) |
| `js/app.js` | Calls `unmountListen()` at the start of every route and `mountListen()` after a lesson renders (3 lines) |
| `css/style.css` | "Listen & Learn" block at the end: player bar, highlight classes, mobile layout |
| `scripts/check_listen.py` | Automated test (see below) |

No lesson file was changed: the player attaches to any page that has a `lessonNav()` strip and `chapter()` sections.

## Adding Explain / Quick revision to a lesson

1. Print the lesson's text: `~/my_env/bin/python scripts/narration_source.py topics/pca` (local server running).
2. Write `narration/<dir>/<id>.json`, where `<dir>/<id>` matches the lesson module:

   ```json
   {
    "explain": {
     "what": ["paragraph", "paragraph"],
     "why": ["..."], "where": ["..."],
     "how": [{"say": "Step 1: ...", "at": "step 1"}, {"say": "...", "at": "step 2"}],
     "pitfalls": ["..."], "recap": ["..."]
    },
    "revision": { "what": ["..."], "how": [{"say": "...", "at": "step 2"}], "pitfalls": ["..."] }
   }
   ```

   Keys are the arc chapter keys from `ARC` in `js/lib/lesson.js`, in that order; Explain has all six, Quick revision may leave chapters out. A paragraph is a string, or `{ "say", "at" }` where `at` is `step N` (the Nth build-up step is highlighted while it plays) or a CSS selector inside the chapter. `narration/topics/what-is-ml.json` is the approved exemplar.
3. `~/my_env/bin/python scripts/check_narration.py topics/pca` must print PASS.
4. Record: `~/storage/ml_dash_tts/.venv/bin/python scripts/build_narration_audio.py topics/pca` (see "Recorded narration").
5. `~/my_env/bin/python scripts/check_listen.py --only pca`.

### Writing scripts

- **Write for the ear.** Use short sentences, one idea each, and signpost ("Step two is…").
- **No tables or lists that only make sense on screen.** Describe what a figure shows instead of pointing at it.
- **Spell out symbols.** `speakable()` is applied as a safety net, but "lambda" in the script reads better than "λ".
- **Cover everything, numbers included.** Explain covers every paragraph, table row, worked example, figure, lab, quiz, pitfall and recap point of the lesson, explained rather than read verbatim, with numbers exactly as the page states them. The lesson computes its numbers from the data (DEV #13), so after regenerating data or editing a lesson, `check_listen.py` reports the narration as out of date: re-check the script and re-record.
- **Tone.** Follow the site's neutral, reference-guide tone (docs/AUTHORING.md, "Audience and tone"). Explain may be conversational, but not jokey.
- **Quick revision** covers only the high-yield points: definitions, the core mechanism, key numbers and the main pitfalls. Aim for about one tenth of Explain.

### Recorded narration

`build_narration_audio.py` runs in its own environment outside the repo (`~/storage/ml_dash_tts/.venv`, with `kokoro-onnx`, `soundfile` and `imageio-ffmpeg`; model files in `~/storage/ml_dash_tts/models`). Voice `af_heart`, 0.6 s between paragraphs, 3 s between chapters. A pronunciation list in the script fixes words the voice gets wrong (AUC, CI, ROC, Seurat). Only scripts whose text or settings changed are re-recorded (`--force` re-records everything; `--index-only` rewrites the index without recording).

## Testing

```bash
~/my_env/bin/python scripts/check_listen.py            # all lessons + controls
~/my_env/bin/python scripts/check_listen.py --only what-is-ml --shots /path/to/dir
```

Headless browsers have no voices, so the test injects a scripted stand-in for `speechSynthesis` that "speaks" each utterance for a fixed time and logs it, and a stand-in for `Audio` that logs each play (file, start time, speed) and whose clock the test moves by hand. The test checks:

- Read aloud plays every lesson to the end with six chapter announcements, no unspoken symbols and no console errors.
- For every lesson with narration, and each mode: the MP3 exists, its paragraph timings match the script, the recording is newer than the script, the lesson text has not changed since the script was written, and in the page the recording plays from the first paragraph, the highlight follows the audio and the end of the file ends the lesson.
- Play, pause, resume, stop, previous and next behave correctly in Read aloud and with a recording, chapter and paragraph highlighting works, and automatic progression continues into the next chapter.
- Voice, speed, mode and the open state persist across a reload, and speed applies to both the browser voice and the recording.
- Switching between Explain and Quick revision mid-play continues in the same chapter.
- Navigation stops the old lesson and leaves exactly one player. "Continue to the next lesson" works.
- Fallbacks: a script without audio is read by the browser voice; without `narration/index.json` only Read aloud is offered; without the Web Speech API, Read aloud is disabled with an explanation but recordings still play.

`scripts/check_pages.py` still covers rendering. Real voices differ between browsers and operating systems, so after changing `speech.js`, listen to a lesson in Chrome and in Safari or Firefox.

## Known limits

- **Read aloud voice quality and choice** depend on the device. "Online" voices (for example Google voices in Chrome) need a network connection.
- **Locked screens and background tabs:** mobile browsers usually stop speech when the screen locks or the tab goes to the background. Desktop browsers keep speaking in a background tab.
- **Headphone media buttons** do not control Read aloud (browsers only route them to `<audio>` / `<video>`); they do control recorded modes.
- **Local preview:** `python3 -m http.server` does not support range requests, so seeking in an MP3 may restart it from the beginning. GitHub Pages supports seeking.
- **Theme toggle:** switching the theme re-renders the page, which stops narration.

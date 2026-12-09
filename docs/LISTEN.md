# Listen & Learn

Every lesson page can be listened to with headphones. The **Listen** button at the right end of a lesson's chapter strip opens a player bar at the bottom of the window. Speech comes from the browser's own text-to-speech (the Web Speech API), so there is no server, no paid service, no API key and no new dependency. The voices are the ones installed in the reader's browser or operating system.

## What the player does

- Play, pause, resume and stop. Pause and resume work at sentence level: resume restarts the interrupted sentence.
- Previous and next chapter. While playing, these jump straight to the chapter. While stopped or paused, they move the cue point.
- Automatic progression through the six chapters of the lesson arc. Optionally, it also continues into the next lesson in the tab.
- Highlighting: the narrated chapter gets an accent bar, its button in the chapter strip is marked, and the paragraph, heading or table row being read is shaded. The page can scroll to follow the narration (a setting).
- Settings: voice, speed (0.75× to 2×), narration mode, continue through chapters, continue to the next lesson, and scroll to follow. These are saved in `localStorage` under `mlatlas-listen`, together with whether the player is open.
- Cleanup: the router stops speech and removes the player before every route change. Closing or reloading the tab cancels speech (Chrome otherwise keeps speaking).
- Unsupported browsers: if the Web Speech API is missing, the player opens with its controls disabled and an explanation. If no voices are installed, or the engine fails, playback stops with a message.

## Narration modes

| Mode | Source | Available on |
|------|--------|--------------|
| **Read aloud** | The lesson's own rendered page | Every lesson (automatic) |
| **Explain** | A conversational teaching script in `js/narration/<dir>/<id>.js` | Lessons listed in `js/narration/index.js` |
| **Quick revision** | A condensed, high-yield script in the same file | Lessons listed in `js/narration/index.js` |

Currently only *What is machine learning?* (`topics/what-is-ml`) has Explain and Quick revision scripts. On other lessons those options are shown as "not yet available", and a saved preference for them falls back to Read aloud.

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
| `js/narration/index.js` | Which lessons have scripted modes (no network probing, so no 404s) |
| `js/narration/topics/what-is-ml.js` | Explain and Quick revision scripts for *What is machine learning?* |
| `js/app.js` | Calls `unmountListen()` at the start of every route and `mountListen()` after a lesson renders (3 lines) |
| `css/style.css` | "Listen & Learn" block at the end: player bar, highlight classes, mobile layout |
| `scripts/check_listen.py` | Automated test (see below) |

No lesson file was changed: the player attaches to any page that has a `lessonNav()` strip and `chapter()` sections.

## Adding Explain / Quick revision to another lesson

1. Create `js/narration/<dir>/<id>.js`, where `<dir>/<id>` matches the lesson module (for example `topics/pca`):

   ```js
   export default {
     explain: {
       what: ['First paragraph.', 'Second paragraph.'],
       why: ['…'],
       where: ['…'],
       how: ['…'],
       pitfalls: ['…'],
       recap: ['…'],
     },
     revision: {
       what: ['…'],
       // a chapter can be left out; the player skips it
     },
   };
   ```

   Keys are the arc chapter keys from `ARC` in `js/lib/lesson.js`. Each value is a list of paragraphs. A paragraph is a segment, and the matching chapter is highlighted while it plays.

2. Register it in `js/narration/index.js`:

   ```js
   'topics/pca': ['explain', 'revision'],
   ```

   List only the modes the file contains.

3. Run `~/my_env/bin/python scripts/check_listen.py --only pca` with the local server running.

### Writing scripts

- **Write for the ear.** Use short sentences, one idea each, and signpost ("Step two is…").
- **No tables or lists that only make sense on screen.** Describe what a figure shows instead of pointing at it.
- **Spell out symbols.** `speakable()` is applied as a safety net, but "lambda" in the script reads better than "λ".
- **No study numbers.** The lesson computes them from the data at render time (DEV #13), so a typed-in number can go stale. Describe the direction and size in words ("close to the true rule"), and leave exact values to Read aloud.
- **Tone.** Follow the site's neutral, reference-guide tone (docs/AUTHORING.md, "Audience and tone"). Explain may be conversational, but not jokey.
- **Quick revision** covers only the high-yield points: definitions, the core mechanism and the main pitfalls. Aim for about one tenth of Explain.

## Testing

```bash
~/my_env/bin/python scripts/check_listen.py            # all lessons + controls
~/my_env/bin/python scripts/check_listen.py --only what-is-ml --shots /path/to/dir
```

Headless browsers have no voices, so the test injects a scripted stand-in for `speechSynthesis` that "speaks" each utterance for a fixed time and logs it. The test checks:

- Read aloud plays every lesson to the end with six chapter announcements, no unspoken symbols and no console errors.
- Play, pause, resume, stop, previous and next behave correctly, chapter and paragraph highlighting works, and automatic progression continues into the next chapter.
- Voice, speed, mode and the open state persist across a reload.
- Explain and Quick revision play their scripts, and switching mode mid-play works.
- Navigation stops the old lesson and leaves exactly one player.
- "Continue to the next lesson" works.
- Without the API, controls are disabled and an explanation is shown.

`scripts/check_pages.py` still covers rendering. Real voices differ between browsers and operating systems, so after changing `speech.js`, listen to a lesson in Chrome and in Safari or Firefox.

## Known limits

- **Voice quality and choice** depend on the device. "Online" voices (for example Google voices in Chrome) need a network connection.
- **Locked screens and background tabs:** mobile browsers usually stop speech when the screen locks or the tab goes to the background. Desktop browsers keep speaking in a background tab.
- **Headphone media buttons** do not control speech synthesis. Browsers only route them to `<audio>` / `<video>` elements.
- **Theme toggle:** switching the theme re-renders the page, which stops narration.

# Gradient Atlas

Gradient Atlas is an interactive textbook on how large language models are built, from data preparation and pre-training through reinforcement learning and inference.

**[Open Gradient Atlas online](https://paolomandica.github.io/gradient-atlas/)**

## Run the course locally

Open [index.html](index.html) directly in a modern browser. All course assets are local. Only the optional source links need internet access.

For consistent progress storage, serve the site from a fixed address using Python 3. From the repository root, run the following command.

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) in your browser. Keep the terminal open while using the course. Press Ctrl+C to stop the server.

If port 8000 is busy, use another port such as 8001 in both the command and the URL. Keep using the same port to see your saved progress.

## Learning paths

- Start at [Foundations](index.html#1/0) for the full course. A correct quiz answer completes a lesson. Bookmarks, the last lesson and quiz completion stay in this browser when local storage is available. File and HTTP origins may have separate progress.
- For reinforcement learning, begin with [policies and trajectories](index.html#9/0), then [PPO](index.html#9/4), [GRPO](index.html#10/0) and [SAO](index.html#10/6). Set all four GRPO rewards to 1 and inspect the advantages. Next increase the KL weight and look for changes in token probabilities.
- Use Ctrl+K or Cmd+K to find a method. Click dotted terms for definitions. The worked example and lab are shared across lessons within each chapter.
- [Compare models](index.html#models) using the two selectors. Chapter 14 is a reference chapter. Its profiles do not count toward the 70 lesson quizzes.

## Interpretation

The examples use small illustrative inputs and local calculations. They do not train a production model. The PyTorch snippets show specific operations and assume the indicated inputs and surrounding model definitions. Check each release's linked sources for training details. Related lesson links provide context and do not establish which algorithms a team used. The model explorer is a static snapshot assembled in December 2026.

## Maintenance and checks

The chapter scripts populate window.course. Each lesson has a short explanation, equation, code example, caveat, source and quiz. Each chapter provides a lab renderer and a four-step example in walkthrough.js. Keep chapter and lesson indices stable to preserve bookmarks. Add release-specific evidence in models.js.

Run the checks from the repository root with Node.js and Python 3. The browser test also needs `playwright-core` and Chromium. To set them up for testing, run

```sh
npm install --no-save --package-lock=false playwright-core
npx playwright-core install chromium
```

If you already have Chrome or Chromium, you can skip the browser download and set `CHROME` to the browser executable path. On Linux, if Chromium reports missing shared libraries, run `npx playwright-core install-deps chromium` to install its system dependencies.

```sh
node tests/content.cjs
node tests/browser.cjs
```

Content checks parse the Python examples, render TeX and validate lesson data and URL syntax. Browser checks cover desktop and phone layouts in Chromium, saved progress, search, comparisons and numerical examples. Neither test checks external link availability.

Third-party assets include Inter, IBM Plex Mono, Lucide icons, KaTeX and Prism. Their licenses are in assets/.

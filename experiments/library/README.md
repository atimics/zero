# ZERO · The Living Library

[Visit the library](https://atimics.github.io/zero/) · [Classic WebAssembly model](https://atimics.github.io/zero/classic.html)

Start a local copy with `python3 -m http.server 8080 -d docs`. Open localhost on port 8080. The first load downloads the site including a 4.7 MB classic transformer. Check **On device** for offline readiness. Conversations persist for up to 40 turns per timeline, person, household seed and mode in this browser's local storage. They are not encrypted. Other scripts on the same origin can access this storage. Use **Erase local history** on shared devices.

## What is learned

- **Converse** matches names, intents and ordinary objects locally. A logistic model ranks which keepsakes a person recalls. Event direction, private history and small rule-based English realizations determine the prose. Meals, object traces and small physical gestures are simulated additions. The speaker can repeat itself, miss questions and give unsupported associations.
- **Compose** generates fresh text from a compact adaptation of #102. It samples learned layouts, pronoun substitutions and short literary fragments. It scores competing lines using a subset of the trained contrastive reader and sparse word counts. This reduced implementation does not reproduce the full Python decoder. Poems can invent facts and repeat fragments.
- **Manuscripts** presents the original #102 first performances in both timelines. The seed control changes domestic objects, not the historical record.
- **Classic** runs the earlier C model directly in WebAssembly. The other modes use local JavaScript. There are no remote inference requests or third-party analytics.

## Training and validation

Run `python3 -B experiments/library/train.py` to reproduce the weights from simulated households. The held-out labels model the likelihood of later recall under explicit assumptions about use, relationships, recency, inheritance, conflict and loss. The held-out log loss is 0.568894 versus 0.671643 for use frequency alone. This does not measure human emotion or writing quality.

To rebuild the compact literary data, extract ZERO-Learned-Expression.zip and run `python3 -B experiments/library/export.py /path/to/extracted`. The files include unedited books plus the compact grammar, learned diction and reader. Attribution and training sources are in corpus/README.md and experiments/expression/README.md. Derived Universal Dependencies English Web Treebank data © 2013–2021 The Board of Trustees of the Leland Stanford Junior University, CC BY-SA 4.0.

Run `node --test experiments/library/*.test.mjs` and `python3 experiments/library/check.py` with Playwright and Chrome. The browser test loads the /zero/ path, blocks the network, reloads the page and checks both runtimes.

## Publishing

After changing assets, run `python3 experiments/library/release.py` and commit
`docs/release.json` and `docs/offline.js` with the change. CI checks both without
rewriting them. All public files except the manifest itself are covered by the
manifest. The worker caches the top-level reader assets. The subword demo,
hidden files and Markdown notes are distributed without offline caching.
Change worker behavior in `experiments/library/worker.js`. A new worker or reader
asset changes the cache key automatically.

After review, propose a pin update in `atimics/atimics.github.io`. The Pages
build checks the pinned files again under the published `/zero/` prefix.

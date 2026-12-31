# The first hatchling

Follow four generations in both river histories. Give each tradition a separate record, then let the authors of the River Archive decide whether to retract a published allegation. Fit on seeds 2–33. Evaluate on seeds 34–41. Freeze before first reading on seed 1. Keep all four scriptures in both histories, every generation, with all decisions including silence. Preserve Mera's original books. No external inference, fixed sentence templates, draft selection or editing.

The pilot produced only six held-out cases (see pilot.json). Before reading seed 1, extend training through 513, excluding pilot test seeds 34–41. Score on untouched seeds 514–769. Keep five passes and the same reward. Compare always correcting when evidence exists and always withholding.

[Read both histories](https://atimics.github.io/zero/index.html?reading=hatch) · [First editions](first113.json) · [Policy weights and scores](../../docs/errata.json)

The dragon remembers a family through four generations. Unpaid rations put its young at risk. Goblin houses inherit deeds, lose shelves in floods and negotiate passage. Each cult predicts a hatch before the outcome. Failed prophecies can split the congregation, changing the next reading of the bell. These are distinct state machines coupled through river events. The dragon begins centuries old. Its simulated memory covers the four cohorts.

The existing testimony model chooses what reaches each page. The archive always retains a rescue deposition. Scripts supply English roles, including literary phrases, a withdrawal act and the threshold mapping for lost standing. ZERO uses the existing learned word ordering and clause composition. No new language model was fitted. No completed sentences were retrieved. The four traditions share a decoder. The prior river decoder now exports two functions, so check the historical 112 file hashes on the 112 revision.

The new seven-weight linear model fits observed utility by online regression. A vote weighted by eyewitness status and date proposes a rival attribution. The decision sees agreement, cost, official support, conflict and provenance. Accuracy enters the training target only. The score is +1 for a true correction, −1 for a false correction, less simulated reputation cost. Silence earns zero. The policy applies only to published Crown rescue claims, always false in this scenario. This is a narrow test of when to accept a replacement. Reputation costs are charged in the score. Corrections do not rewrite earlier books or propagate to another generation.

## Held-out results

504 training seeds produced 16,128 books. 612 credited the Crown for the rescue. 586 had alternatives. In 8,192 test books, 315 cases qualified, six without a proposed alternative. Biographies recur across seeds.

| Policy | Corrections | True | False | Net utility |
|---|---:|---:|---:|---:|
| Publish every alternative | 309 | 287 | 22 | 64.03 |
| Learned | 261 | 256 | 5 | 91.40 |
| Withhold all | 0 | 0 | 0 | 0 |

## Replay from the repository root

~~~sh
sha256sum -c experiments/hatch/freeze.sha256
node experiments/hatch/first.mjs | cmp - experiments/hatch/first113.json
node --test experiments/library/hatch.test.mjs
node experiments/hatch/fit.mjs | cmp - docs/errata.json
~~~

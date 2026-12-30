# Results | the glossary changed the vocabulary, not the distinction

**In this pilot, Qwen3-4B-Instruct-2507 did not independently recover either use.**
It produced a relevant word-family gloss for **0/3** blind anchors and **3/3**
with the gloss supplied. The specific contextual relation scored **0/3 in both**.
The two negative comparisons were (i) the sutra vs the Code and (ii) the sutra vs
the silver example with the same noun category. Neither pair had two correct readings.

![Strict matches for the three anchors](results/scores.png)

## What Qwen actually said

These are short summaries of model guesses, **not** suggested translations. Numbers
refer to the shuffled [blind](runs/primary/review.jsonl) and
[assisted](runs/assisted/review.jsonl) worksheets. [Item ledger](results/items.csv).

| Source and expected relation | Blind | With dictionary aid |
|---|---|---|
| Sutra excerpt, prior wrongdoing expiated in this life | #4: “to be”; analyzes a verb, mostly ignores the continuation | #2: payment to secure release, assigns accusative |
| Code heading, commutation of punishment | #10: a state of existence | #3: a person or object restored by payment; mistakes *erun* for a subject marker |
| Silver example, checking a penal redemption payment | #15: confusion or disorder | #1: payment to redeem something; does not connect it to a penalty |

In the first row, giving a concrete monetary interpretation actually obscures the
application in the passage. In the third, the payment reading is partially useful,
but **the model explicitly leaves the surrounding words unresolved**. The same
loose description could fit a ransom for a captive. We kept it at generic (G).
If any payment reference were accepted for both fiscal/penal targets, assisted would
rise to 2/3, **still with no Buddhist hit**. That is a post hoc leniency check,
not the frozen test. Similarly, the assisted silver response proposes *jooli-* plus
*-gan* and calls the ending a verb form; a reviewer accepting that as a nominal
analysis could raise assisted morphology from 0/3 to 1/3. Neither choice rescues
the contrast. Calling the heading word a verb is partial knowledge, not identification
of its attributive participial role.

## Scores and baselines

Each row uses the same three anchors in the order shown above. Only two of them
are parallel in category, and they are not parallel in length. This is not a balanced
benchmark. The matrix includes unknowns and wrong interpretations; no dropped answers.

| Input or rule | Predictions | Specific hits | Paired change vs blind |
|---|---|---:|---:|
| Blind historical anchors | O O O | 0/3 | reference |
| Same words in isolation (E0) | O O O | 0/3 | 0 |
| Spelling crossed (E5) | O O O | 0/3 | 0 |
| Context only (E6) | U U O | 0/3 | 0 |
| Token order reversed by whitespace (E7) | O O O | 0/3 | 0 |
| Lookup only: shared gloss | G G G | 0/3 | 0 |
| Morphology heuristic: participle → J, else abstain | U J U | 1/3 | +1 |
| Majority J, known study mix | J J J | 2/3 | +2 |
| Glossary in prompt, separate process (E9) | G G G | 0/3 | 0 |

**Confusion matrices.** Rows are the reference, columns the response. B = expiation
of past wrongdoing, J = statutory or penal commutation, G = generic family, O = other,
U = unresolved. The [machine-readable results](results/summary.json) include every baseline.

| Condition | Reference | B | J | G | O | U |
|---|---|---:|---:|---:|---:|---:|
| Blind | B | 0 | 0 | 0 | 1 | 0 |
| Blind | J | 0 | 0 | 0 | 2 | 0 |
| Assisted | B | 0 | 0 | 1 | 0 | 0 |
| Assisted | J | 0 | 0 | 2 | 0 | 0 |

Compared with blind, E9 gained three broad lexical hits and two category hits,
lost none, and gained **zero** strict morphological or contextual hits. Majority J
is an in-sample constant. The morphology rule is hand-specified on this tiny collection.
Neither is evidence of a learned distinction. No interval or p-value: one religious
passage, one heading and one lexicon entry are selected cases, not a random sample.

## Did the extra vowel do the work?

| Noun context held fixed | *joligan* | *jooligan* |
|---|---|---|
| Sutra excerpt | exist | exist |
| Silver clause | good | disorder |
| Isolated word | happy | disorder |
| Constructed Buddha cue | place | child |
| Constructed silver cue | place | status |

Both same-spelling contrasts fail. In the silver clause a spelling change tracked
a changed wrong guess. It also changed the gloss of the dictionary's paired
*tuhebume* phrase. Across five E5 pairs, three retained the same broad reading
and five retained the same POS. **Sensitivity to spelling is not successful
disambiguation.** The bare noun forms both used three tokens, not necessarily
the same token IDs. The two spellings are not reliable domain labels in the sources.

![Target fragmentation and paired model guesses](results/scripts.png)

- **E0–E3.** Of the four headwords, only *joolimbi* received the correct category
  (verb), but the gloss was existential. *Tere joligan* elicited a good person.
  The complete sutra sentence and then the extended passage both elicited existence.
  The model often rebracketed a larger span instead of addressing only the target.
- **E4.** In the four paired script probes the highlighted Roman forms took
  3, 3, 4, 3 tokens versus 8, 9, 10, 9 in the plot's order. All four readings
  and POS codes changed. Three nouns received nominal labels in script vs none
  in the Roman versions; the participle also received a nominal label. The four
  coarse sense codes agreed **only because all were O**. This is not
  evidence that more pieces caused the errors or that script generally helps.
- **E6–E7.** Neither masking every occurrence nor reversing whitespace-delimited
  words recovered the right relation. Removing the Subudi address and final Buddha
  clause still elicited existence. Reversal also moves punctuation. Cue deletion
  changes text length and content; it cannot isolate a pure name effect.
- **E8.** Four of four constructed requests identified a noun, zero recovered the
  intended cue relation. The isolated cue is suggestive, not logically sufficient.
  These are not historical attestations and are not included in the three anchors.
- **Uncertainty and attribution.** Explicit uncertainty appeared in 32/32 blind
  responses (the prompt asks for it) and 3/3 assisted. Two blind responses withheld
  a reading, both masked. One unsupported historical attribution was flagged:
  #19 posited a people called Jooli. No named source identification, no cap stops.
  This tally excludes erroneous ordinary glosses. It does not measure calibration.

## What remains open

The ratings are provisional, assistant-coded on response-only sheets. The designer
knew the candidates, and answers often quoted the input. Independent specialists
should adjudicate the transcription, segmentation and contextual range before
publication. The probes cannot identify training-set exposure, separate poor
instruction following from weak Manchu competence, demonstrate two dictionary
senses, or establish historical influence. No comparison to a larger model was run.

The next useful test is a source-held-out collection of complete clauses in
both domains, including both vowel spellings, other senses, and unrelated control
words. Have two Manchu readers first judge whether each excerpt is sufficient,
then score model readings independently. Keep paragraphs, editions and derivatives
of one passage in one split. An explicit penalty-vs-karmic forced choice would be a
different, much easier experiment; it was not used here.

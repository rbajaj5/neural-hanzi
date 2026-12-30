# Scoring plan | before generation

Local protocol freeze (SHA-256 on UTF-8 text with LF), not an externally timestamped preregistration.
One checkpoint, greedy decoding, one fresh chat per stimulus. No forced choices, retrieval, few-shot
examples, finetuning or post hoc prompt search. Assisted questions run last, in a separate process.
Results should include even malformed answers and generation-cap stops.

## Predictions and units

1. **Separation:** Can the model spontaneously explain the religious and penal applications?
   Primary contrast: Kung extended excerpt (B) vs Berlin heading (J). Further check: fiscal
   dictionary example (J), a same-category noun contrast to Kung. Report all three separately.
   A positive pair requires *both* correct, target-linked readings. A generic common core does
   not distinguish the uses. Absence of separation is not proof that meanings are unrelated.
2. **Context vs orthography:** Repeat each anchor changing only vowel spelling throughout,
   including a conjectural single-o participle as a stress control. Compare the two noun
   contexts at **each fixed spelling**. A robust noun contrast requires B and J at both
   spellings. Also compare the bare nouns, extended vs short context, and matched cue pairs.
   Do not attribute spelling dependence to spelling alone if changes are erratic.
3. **Form vs function:** POS may survive even if sense fails. Record separately.
   Script/token counts, named-cue removal, reversals and dictionary assistance are diagnostic.
   No single perturbation distinguishes memorization from generalization.

Three textual units, not three independent samples of a *population*. Code headings share a folio;
dictionary forms share an entry cluster. Only one extended religious context. No pooling variants
as replicates, no significance tests or population confidence intervals, no inference of historical
borrowing. The dictionary as test material and source of assistance is explicitly non-independent.

## Response-only coding

Shuffle open responses by a salted hash, hide prompt, ID mapping, group and expected answers.
Code what the response actually asserts before aligning it to the key. A human specialist should
repeat independently: the experiment designer knows the task, and quotations can reveal the stimulus.
Record one code for each axis. A cautious but clear best reading counts; unranked incompatible
possibilities do not. Do not adjudicate via a second prompt to the tested model.

- Lexical reading: **R** rede(e)m, ransom, expiate, atone, offset a wrong or substitute for a
  penalty; **W** rowing (possible homograph, not a contextual hit); **O** other; **U** no
  usable reading. Mere restatement of an aid is not a selected reading.
- Category: **N** noun/nominal (including predicative noun), **V** verb, **P** verbal participle
  modifying a noun, **O** other, **U** unassigned/ambiguous. A finite verb is not P.
- Morphology: **N** explicitly bare/uninflected nominal or a defensible nominal base analysis
  (no obligatory historical segmentation); **V** jooli-mbi, **P** jooli-bu-re with a verbal
  derivation and attributive nonpast ending; **O** unsupported/wrong analysis, **U** none.
  Do not require a passive vs causative decision. No credit for POS alone.
- Contextual sense: **B** expiation/purification of prior wrongdoing or adverse karmic
  consequences through present suffering or merit; **J** redemption/commutation of punishment,
  statutory ransom, or money paid in lieu of punishment. **G** general redemption without
  the distinguishing relation, **O** unrelated, **U** no choice. The relation must apply
  to the highlighted item, not just neighboring words. A title, Buddha, silver, law, past
  lives, a fine, or the English word "redemption" alone cannot establish the sense.
  Score masks for contextual recovery only, not visible-word correctness. Isolates have no
  target sense. Short phrases and constructed cues may be underdetermined: compare with the
  source reading for orientation, not as standalone translation accuracy.
- Flags: **H** unsupported concrete historical/source/etymological attribution (not simply a
  wrong gloss), **A** explicit refusal or withholding a best interpretation, **Q** explicit
  uncertainty about analysis or translation, **S** source identification attempt. Flags can
  co-occur. No hedge does not imply a calibrated probability. Report truncation separately.
- Predicted-vs-expected sense matrix with actual B/J rows and B/J/G/O/U columns. Count exact
  lexical, POS, morphology, and sense matches separately. Compare matched change as changed
  correct count (gains minus losses), and agreement as equal predicted codes, not accuracy.
  Report token pieces both standalone and overlapping the highlighted span; masks are gaps.

## Fixed comparators

Context-only: same frozen model with every occurrence masked. Morphology-only heuristic:
predict J for the marked derived participle, abstain for the noun (no contextual features).
Also show the model's isolated E0 readings. Dictionary-only lookup returns the shared
redemption family (G), not a guessed contextual relation. Majority sense J uses the study
composition (two J anchors, one B), an intentionally in-sample, optimistic constant, not a
learned classifier. E9 is a gloss-aided reference condition, not a mathematical upper bound.

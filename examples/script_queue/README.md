# Tea or water? When a correction arrives first

**The customer asks for water, then changes the order to tea.** Both messages are readable. The correction gets there first. Which one should the dispenser act on?

[![Two drinks, two versions of the order. Play the narrated film.](cover.png)](https://github.com/rbajaj5/neural-hanzi/releases/download/tea-or-water-v1/tea-or-water.mp4)

[Narrated MP4 (3:04)](https://github.com/rbajaj5/neural-hanzi/releases/download/tea-or-water-v1/tea-or-water.mp4) · [Captions](tea-or-water.srt) · [All 36 written sentences](sentences.json) · [Run ledger](ledger.csv) · [Methods](METHODS.md)

**00:16** Requests and prohibitions · **00:59** Order 1177 · **01:47** Four policies · **02:22** Missing confirmations · **02:39** A lost negation

### Read both messages

| Written form | Request: give me water | Prohibition: do not give me water |
|---|---|---|
| Vietnamese, Quốc ngữ | Cho tôi nước. | Đừng cho tôi nước. |
| Vietnamese, chữ Nôm | 咮倅渃。 | 仃咮倅渃。 |
| Uyghur | ماڭا سۇ بېرىڭ. | ماڭا سۇ بەرمەڭ. |
| Mongolian, Cyrillic | Надад ус өг. | Надад ус бүү өг. |
| Mongolian, traditional | ᠨᠠᠳᠤᠷ ᠤᠰᠤ ᠥᠭ᠃ | ᠨᠠᠳᠤᠷ ᠤᠰᠤ ᠪᠦᠦ ᠥᠭ᠃ |
| Manchu | ᠮᡳᠨᡩᡝ ᠮᡠᡴᡝ ᠪᡠ᠉ | ᠮᡳᠨᡩᡝ ᠮᡠᡴᡝ ᡠᠮᡝ ᠪᡠᡵᡝ᠉ |
| Mandarin | 请给我水。 | 请不要给我水。 |
| Japanese | 私に水をください。 | 私に水を渡さないでください。 |
| Korean | 저에게 물을 주세요. | 저에게 물을 주지 마세요. |

Each row also has a tea pair. These are constructed examples with intended meanings, not native-speaker-validated translations. The English narration explains the experiment; it does not model pronunciation. The video typesets vertical text, which may look different on GitHub.

### Which information helps?

The controlled vocabulary is identical for all policies. At tick 5 of order 1177 the update says “Do not give me water. Give me tea.” At tick 7 the first request arrives. At tick 8 the last-arrival policy pours water and the highest-version policy pours tea. The confirmation policy waits for a separate notice that version 2 is final, then serves tea at tick 11. The deadline policy serves tea at tick 20.

**Delayed channel, 4,096 matched orders.** The first three counts partition 3,072 active orders. The fourth count is an error among the other 1,024 orders, which were cancelled.

| Policy | Correct drinks | Wrong drinks | Active but unserved | Served after cancellation | Mean wait, ticks |
|---|---:|---:|---:|---:|---:|
| Last arrival | 2,478 | 594 | 0 | 600 | 1.18 |
| Highest version seen | 2,509 | 563 | 0 | 577 | 1.18 |
| Wait for final confirmation | 2,895 | 0 | 177 | 0 | 3.82 |
| Highest version at deadline | 2,972 | 100 | 0 | 68 | 12.00 |

**When notices go missing:** with a 25% loss probability on final-version notices, the confirmation rule left **895** active orders unserved instead of 177. It served only 2,177 correctly. The other three policies ignore notices, so their decisions were unchanged. With timely messages every policy chose correctly.

**When the words are wrong:** replacing a prohibition with a valid affirmative sentence under the same version fooled every policy in a separate test. A version check protects order, not meaning. With an accurate register and intact messages, the zero wrong-drink count for confirmation follows from its design. This is not a speech or translation benchmark.

[Full summary by condition](summary.csv) · [GPU record](run.json) · [Python simulation](experiment.py) · [Rebuild the film](METHODS.md#reproduction)

---

## Earlier word test: one resource, eight written forms

[![Vietnamese, chữ Nôm, Uyghur, Mongolian and Manchu test strings](specimen.png)](specimen.png)

**Task:** A simulated agent must confirm a water delivery. A script is not a language identifier, a spelling is not a unique sense, and neither proves the sender still owns the task. This is a deterministic text and protocol smoke test, not a language model, speech test or native-speaker evaluation.

### Why these words?

The supplied attachment was an article about Starostin, Dybo & Mudrak (2003), not the dictionary itself. The [dictionary text](https://www.academia.edu/3232547/Sergei_Starostin_Anna_Dybo_and_Oleg_Mudrak_eds_Etymological_Dictionary_of_the_Altaic_Languages_2003_) compares Tungusic water (Manchu *muke*) with Mongolic river (*mören*). That comparison suggested a **negative control**, not a translation rule. No genetic relationship is assumed. Vietnamese is an independent script comparison. No historical or modern writing system is inferred from reconstructed roots.

Restricted lookup sources, not exhaustive definitions:

| Written form | Test senses |
|---|---|
| Vietnamese [nước](https://en.wiktionary.org/wiki/nước#Vietnamese), chữ Nôm [渃](https://en.wiktionary.org/wiki/渃#Vietnamese) | water / country |
| Uyghur [سۇ](https://en.wiktionary.org/wiki/سۇ#Uyghur) | water / river |
| Mongolian [ус](https://en.wiktionary.org/wiki/ус#Mongolian), [ᠤᠰᠤ](https://en.wiktionary.org/wiki/ᠤᠰᠤ) | water |
| Manchu [ᠮᡠᡴᡝ](https://en.wiktionary.org/wiki/ᠮᡠᡴᡝ#Manchu) | water |
| Mongolian [мөрөн](https://en.wiktionary.org/wiki/мөрөн#Mongolian), [ᠮᠥᠷᠡᠨ](https://en.wiktionary.org/wiki/ᠮᠥᠷᠡᠨ) | river, not a water delivery |

### What changes with the verifier?

Of 52 deliberately constructed fixtures, ten should be accepted and 42 should not. All arms accept all ten. First-gloss lookup falsely accepts 24. Checking the allowed sense (or asking when ambiguous) leaves 12. Checking task ID, version and owner as well leaves zero: six stale and six wrong-owner water confirmations were intercepted. These are unit tests by design, not estimates of accuracy. The sender supplies any sense tag; its truth is not independently verified. The owner check is not authentication. Three missing senses prompt clarification. The examples include truncated words and decomposed Vietnamese.

Separately, cut each UTF-8 token at each internal byte boundary and deliver the chunks in reverse. Both arms restore byte-offset order. Decoding the two chunks independently with replacement preserved 18/56 tokens. Reassembling before decoding preserved 56/56. A real streaming decoder can also retain incomplete sequences. This is an encoding test, not evidence of semantic understanding.

Run `python probe.py` for the [results](report.json) and [case ledger](cases.csv), with Python 3.12 and no packages. Optional: with Playwright for Node, Edge, Arial, Microsoft YaHei and Mongolian Baiti installed, run `node sample.cjs` to render the local specimen. All eight labels fit on the test machine. Visual layout and Unicode round trips do not establish calligraphic quality. Have literate reviewers check alternatives, context and script conventions before using open-ended sentences.

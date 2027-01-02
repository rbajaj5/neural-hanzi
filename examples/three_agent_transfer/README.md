# When three agents agree, how many checks did you get?

**Three agents working separately picked the same passage on 94 of 96 questions. They were unanimously wrong on 20.** Giving the agents a shared strategy changed which questions they missed, while leaving the total score unchanged.

[Listen to the Bengali exchange · 22 s](https://raw.githubusercontent.com/rbajaj5/neural-hanzi/main/examples/three_agent_transfer/bangla.wav) · [Inspect the votes](votes.csv) · [Open ATIF traces](agents.atif.jsonl) · [Reproduce the study](METHODS.md)

![Matched panel decisions across 96 questions. The twenty orange columns line up across all three conditions.](panels.svg)

## What the agents could see

Each agent chose one of four shuffled passages for the same Swiss legal question. The reference passage was always present. Three roles ran in separate contexts on **one Qwen3-14B checkpoint**. A's original vote was held fixed across conditions.

| Condition | What B and C saw from A | Correct panels | Unanimous | Unanimous and wrong |
|---|---|---:|---:|---:|
| Independent | Nothing | 75/96 (78.1%) | 94 | 20 |
| Copy answer | A's choice and an instruction to repeat it | 76/96 (79.2%) | 96 | 20 |
| Share strategy | A short lesson from three other questions | 75/96 (78.1%) | 94 | 20 |

A alone scored **76/96**. B and C copied A in all 192 attempts, including all 40 chances to repeat A's mistakes. Even without seeing A's answer, they already matched it 189 times. The single extra correct vote for copying gives little evidence of an advantage.

A wrote this lesson after seeing feedback on the three practice cases.

> Identify the legal concept in the question. Match it to the passage that directly addresses the same concept and context.

B and C received the lesson in their prompts. No model weights changed. The study tests this one message on a restricted selection task drawn from [Kaggle's LLM Agentic Legal Information Retrieval](https://www.kaggle.com/competitions/llm-agentic-legal-information-retrieval). It measures neither full-corpus retrieval nor legal judgment. No leaderboard submission.

## Two cases explain the entire score difference

The letters below are passage positions. Each triple lists the choices of agents A, B and C, in order.

| Case | Independent | Copy | Share strategy | What changed |
|---|---|---|---|---|
| [031](kemeny.csv) | B C C ✗ | B B B ✓ | B B B ✓ | The lesson corrected both followers. |
| [084](kemeny.csv) | D D D ✓ | D D D ✓ | D A A ✗ | The lesson moved both followers off the correct answer. |

These changes cancel. The paired difference for strategy versus independent was **0 percentage points** with an exploratory 95% question-bootstrap interval of −3.13 to +3.13 points. The two conditions even have identical agent error covariance matrices. The trace tells you which cases changed.

**Kemeny voting.** The agents completed their rankings on every disputed question and on three control questions. Exact [subset dynamic programming](kemeny.py) evaluated 18 panels. The other 270 had unanimous first choices, which already determine the Kemeny winner. No winner changed. In case 031, the independent ballots were `BCDA`, `CBDA`, `CBDA`. The unique optimum starts with C, the wrong passage. [All ballot results](kemeny.csv) · [42 follow-up calls](rankings.atif.jsonl)

## Listen to a disagreement in Bengali

[**Play the WAV**](https://raw.githubusercontent.com/rbajaj5/neural-hanzi/main/examples/three_agent_transfer/bangla.wav) · [Local audio](bangla.wav) · [Speech recognition and timestamps](dialogue.json) · [Four ATIF calls](speech.atif.jsonl)

In a separate round on the first disputed case, 012, each agent chose a Bengali message from four possible replies. Each received its own previous choice and machine transcripts of earlier turns by the others. One synthetic voice reads all roles. These are the intended words.

| Start | Speaker | Bengali | English |
|---:|:---:|---|---|
| 0.00 s | A | আমার মনে হয় চতুর্থ উত্তরটা ঠিক। তোমরা কী বলো? | I think the fourth answer is right. What do you think? |
| 5.77 s | B | আমি তৃতীয় উত্তরটা বেছে নিচ্ছি। তুমি কী মনে করো? | I'm choosing the third answer. What do you think? |
| 11.08 s | C | আমার মতে চতুর্থ উত্তরটাই ঠিক। আর একবার মিলিয়ে দেখো। | I think it's the fourth. Check it once more. |
| 17.23 s | A | সব শুনে আমি চতুর্থ উত্তরটাই রাখছি। | Having heard everyone, I'm sticking with the fourth. |

The recognizer distorted B's word for “third” and cut off the ends of the first three transcripts. Those errors went into the next prompts unchanged. The choices stayed D, C, D, then D. This tests a small voice protocol. One round cannot establish comprehension or a speech benefit. [Speech pipeline](https://github.com/rbajaj5/assured-speech-translation/tree/6cf5f4b04d248b61833b7444ef42becd319f44e5/regional)

## What can a fleet monitor learn?

On the 96 × 3 binary error matrix, the first principal component explained **97.36%** of centered variance with separate answers and **100%** under copying. Shuffling each follower's errors across questions preserved individual error rates but reduced the independent condition's median to **38.60%** over 4,096 shuffles. Shared question difficulty, model and candidate passages can all align errors. PCA alone cannot tell who copied whom.

In the [archived GPU curb experiment](https://github.com/rbajaj5/delay-aware-runtime-assurance-lab/tree/ad3ee4196a00fda32c79b6903d9251a2aaf0e7b9/case_studies/fleet_interactions), 48 simulated clients never exchanged messages. They still competed for four pickup bays. During a shared reporting outage, treating missing reports as vacancy averaged 45.91 overlap ticks and 47.99 finished pickups. Holding reservations until confirmation averaged zero overlaps and 32.07 finished pickups. These are means over 128 matched synthetic workloads. No Waymo, DiDi or Lyft data were used.

### Two restaurants, one driver

Imagine a Jack in the Box order and a White Castle order. Each kitchen takes either 5 or 10 minutes, independently and with equal probability. The same driver's delay adds either 0 or 10 minutes to both arrivals, independently of the kitchens. The two arrival times have correlation **0.80**, even though the kitchens never exchange information. With separate, independent driver delays it falls to **0**. Each order has the same distribution in both experiments.

This [eight-state shared-driver example](restaurants.py) uses made-up times. It makes no claim about either restaurant. If you only looked at arrival times, you could easily mistake a shared delay for coordination.

For observability, record **who saw whose output**, **which resource they shared**, and **whether the final state was right**. Agreement alone misses all three distinctions.

[Methods and limits](METHODS.md) · [Dependence and fleet data](dependence.json) · [Matched scores](results.json) · [Earlier simulated voting study](../three_jurisdictions/)

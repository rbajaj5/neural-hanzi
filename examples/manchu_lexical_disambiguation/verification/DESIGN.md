# Evidence before playback: follow-up protocol

The [original scores](../larger/README.md) stay fixed. This is a new verifier
experiment, **not** a rescore of the original study. Use the saved 14B blind
and dictionary-assisted replies to the same three passages. The principal
endpoint is release of the three confident, assisted mistakes. Report their
reasons separately: explicit abstention, malformed reply, invalid citation,
or unsupported release. Check acceptance on three authored positive readings
and three reversed-relation controls. Do not pool these as independent texts.
No glossary, title, rating, or expected answer enters the verifier except
what the actual candidate itself says. The same 14B checkpoint may repeat
its own errors.

Ask for a short English justification tied to an exact sequence of 1-8
surrounding Manchu words, or abstention. A quote cannot use the target family.
Require a nonempty explanation. This mechanical test checks extractiveness,
**not** whether the explanation is true. Report individual answers and review
what the evidence says separately. No prompt tuning on these replies.

Replay each candidate in a synthetic single playback slot. Compare immediate
play, a timer that releases unverified work on expiry, a verifier that accepts
the next passing receipt regardless of identity, and a queue that waits for
a matching verified receipt or abstains. Include late receipts, a duplicate
receipt for an earlier revision, and missing receipts. Keep the same event
times across policies. A prior positive control supplies a stale receipt only
if the model actually approved it. Distinguish mistaken releases from
unnecessary holds on the authored positives. Timing is illustrative, not
measured network performance.

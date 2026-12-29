# Non-call exemplar contract | development only

`python3 -B check.py --original` demonstrates the mismatch on serialized donor/dev exemplars (18 failing subtests). `python3 -B check.py` tests `fix-exemplar.patch` in a temporary copy (7 tests, including 42 round trips). It does not update frozen sources, generate evaluation results or read evaluation examples. Incorporate the producer fix and this round-trip test before freezing any future experiment. Do not re-evaluate the opened B3 set; use genuinely new states and group exact duplicates before splitting.

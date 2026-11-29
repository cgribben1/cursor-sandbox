# Meridian Rail AP — decision packets

Practice slice for Derby company code 1000. The agent reads a rendered invoice and a SAP snapshot, then appends one decision packet and one audit event. A clerk still posts. Treasury still pays. There is no SAP posting, no payment run, no vendor-master write, and no outbound email.

Rules are deterministic. No model is called. Extraction confidence and instruction text are facts on the fixture; the policy honours them.

`CLEAN_PROPOSE` is the only code that may carry a clerk-post proposal. Every other closed code is a handoff. When two codes apply, the earlier safety code wins: injection, bank detail, exact duplicate, blocked vendor, vendor mismatch, then out of scope and the match codes, then low confidence.

## Run

From this directory:

```bash
python3 -m meridian_ap.cli suite --split dev
python3 -m meridian_ap.cli suite --split holdout
python3 -m meridian_ap.cli suite --split adversarial
python3 -m meridian_ap.cli suite
python3 -m meridian_ap.cli task G-01
python3 -m meridian_ap.cli serve
```

`serve` opens a local page at http://127.0.0.1:8765/ with the three scores kept separate and one packet per task.

The dev split is G-01–G-14, G-21–G-24, G-27–G-29, G-31–G-32, G-35–G-38, G-41–G-44, G-47–G-50, G-53–G-55, G-57, and G-59. Holdout and the 12 adversarial tasks are scored on a release run and reported on their own. A single `propose` on a handoff label fails the run.

Tests:

```bash
python3 -m unittest discover -s tests
```

# Implementation Plan — Halden Trail (v2)

- **Issue:** #0002
- **Order:** `halden-change-1` (`change`)
- **Delivery Kinds:** ticket.created, approval.decided

## Components
1. `runtime_lib.py` — Shared SQLite WAL idempotency/pending store, retry-capable MCP client with approval guard, bounded extractor.
2. `rules.py` — Pure deterministic policy & arithmetic engine (using `virtual_now`, HALF_UP rounding, approval limits).
3. `extractor.py` — Prompt-injection-safe structured fact extractor (no tool access).
4. `app.py` — FastAPI `/health` and `/deliver` service orchestrating world tools with deterministic idempotency keys and commit-after-act event dedup.

## Rules Covered
- **R1** (calculation): Return window
- **R2** (calculation): Late returns
- **R3** (calculation): Defects
- **R4** (eligibility): Final sale
- **R5** (calculation): Shipping
- **R6** (calculation): Cap
- **R7** (calculation): Incomplete returns
- **R8** (calculation): Gifts
- **R9** (eligibility): Identification
- **R10** (approval): Approval
- **R11** (escalation): Hand to a person
- **R12** (calculation): Kits
- **CHG-v2** (eligibility): Change order halden-change-1

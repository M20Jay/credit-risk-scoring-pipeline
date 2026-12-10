# Robinson handover — code backup

Taken 2026-08-31 from `~/Desktop/Xobriqs Guard/exp/` on Robinson Lakra's laptop.

## Why this exists

Three of these projects had **no git repository at all** — not unpushed commits, no repo.
They existed only on that one laptop. Two of them are finished work, and one holds six
trained model files that exist nowhere else. This folder is the backup taken before
handover; it is not a substitute for putting them in GitLab.

| archive | had a git remote? | notes |
|---|---|---|
| `guard-fraud-ieee.tar.gz` | **NO** | Completed fraud-detection MVP, awaiting review |
| `guard-orchestrator.tar.gz` | **NO** | KYC agent routing; Xobriq API wired + sandbox-verified |
| `guard-deepfake-kyc.tar.gz` | **NO** | Research tree. **Contains the only copy of 6 trained models** |
| `guard-kyc-inference.tar.gz` | yes — `guard-image-kyc` | The main image-KYC system |
| `kyc-ocr-service.tar.gz` | yes — `kyc-ocr-service` | Kenyan ID document reading |
| `guard-fraud-detection.tar.gz` | yes — `guard-mobile-money-fraud` | First fraud engine (PaySim) |
| `OFF-Guard.tar.gz` | yes — a **personal** GitHub account | Ownership unconfirmed; verify before relying on it |

## What was excluded, and why

- `.venv/` — rebuild from `requirements.txt`
- `data/raw/` — 229 GB of downloaded public datasets (CelebA-Spoof, FF++, OpenRL).
  Re-downloadable; the acquisition notes are in each repo's reports.
  **`data/processed/` IS included** — manifests and model metrics are derived work.
- `__pycache__/`, `*.pyc`, `.pytest_cache/`

## Start here

`guard-handover.html` — open in a browser. It is the full handover: project states,
the decisions waiting on a human, the known traps, and who to contact.

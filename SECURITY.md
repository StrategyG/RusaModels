# Security Policy — RusaModels

RusaModels is part of the [StrategyG](https://github.com/StrategyG) ecosystem.
It has been dormant since November 2026 and is **not production-ready**
(see the status note in `README.md`). There is no LICENSE file yet; this
document grants no rights to use, copy, modify, or distribute the code.

## Reporting a vulnerability

- Report privately to the repository owner (StrategyG). Use GitHub's
  "Report a vulnerability" flow if it is available on this repository;
  otherwise contact the owner through a private channel you already have.
- Do not open a public issue containing exploit details, credentials, model
  artifact locations, or data from a real deployment.
- Include the affected component/version, reproduction steps without real
  data or real credentials, the impact you observed, and any suggested
  mitigation.
- Do not test against deployments, databases, or object storage you do not
  own, and do not run disruptive tests (DoS, brute force, spam) without
  prior written permission.
- Because the repository is dormant, there is no response-time SLA.

## Operator practices

- Keep database, S3-compatible storage, and API credentials in environment
  variables or a secret store only. Never commit `.env` files, keys, or
  tokens; `.env.example` files contain placeholder names only.
- Do not expose the Model Server or Quant Server to untrusted networks
  without authentication and TLS in front of them.
- RusaAi integrates through the authenticated Model Server API only; it must
  not receive direct database or object-store credentials (see the
  ecosystem boundary in `README.md`).
- Treat model artifacts and checkpoints as untrusted input until their
  source and checksum are verified.
- If a credential may have leaked, rotate it first, then report.

# Contributing — RusaModels

RusaModels is part of the [StrategyG](https://github.com/StrategyG) ecosystem.
It has been dormant since November 2026 and is **not production-ready**.

## Licence status first

There is **no LICENSE file yet**, so this repository grants no rights to
use, copy, modify, or distribute the code, and it is not yet an open-source
project. Please open an issue to discuss before sending a pull request;
contributions can only be accepted under terms agreed with the owner until
a licence is chosen.

## Rules for agreed contributions

1. Work on a branch and open a pull request; do not push directly to
   `main`, and do not merge or deploy without the owner's explicit approval.
2. Never commit secrets: `.env` files, API keys, tokens, database or
   storage credentials, or real deployment data. Use the `.env.example`
   files as placeholder references only.
3. Keep the existing CI green (`RusaModels CI` in
   `.github/workflows/ci.yml`) and say honestly in the PR what was and was
   not tested. A green CI run on dormant code is not a production claim.
4. Do not change the licence status, the dormant/not-production-ready
   status wording, or the RusaAi ecosystem boundary (authenticated Model
   Server API only, no direct database/object-store credentials) without
   the owner's written decision.
5. Report vulnerabilities privately as described in `SECURITY.md`, not in a
   public issue.

# Guard-NLIP

A Type-3 Security Extension for NLIP (ECMA-430) that checks agent tool calls at the tool/model boundary before they run.

Status: work in progress for the NDSS SafeOSE '27 hackathon. See PLAN.md.

Layout:
- src/guard_nlip/   the security extension
- demo/             end-to-end NLIP agent + tools demo
- eval/             attack and benign datasets, results
- paper/            ACM report
- third_party/      reference clones of nlip_server, nlip_sdk, nlip_client (not committed)

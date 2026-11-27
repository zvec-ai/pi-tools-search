## What

One or two sentences on the change.

## Why

Link the issue, or describe the bug/gap this closes.

## How

Anything a reviewer should know: which layer changed (extension `index.ts` /
index build `zvec-index.ts` / embedder / document rendering / signature / sparse /
fusion / BM25 fallback / packaging / benchmarks / CI), and whether the Pi
`tool_search` contract is affected.

## Checklist

- [ ] `npm run check` passes locally (lint, format, typecheck, unit + integration tests)
- [ ] New behavior has a test at the lowest layer that can express it (`test/unit/` for pure logic, `test/integration/` for the extension and index)
- [ ] The Pi `tool_search` contract is unchanged (name, `model-only`, `reachesTools`, `defaultActive`, parameters) unless the PR intends to change it
- [ ] The fallback chain still degrades to BM25 (or dense-only) and logs rather than throwing
- [ ] The `onnxruntime-node` override in `package.json` is intact
- [ ] `npm run smoke` was run if the embedding or index-build path changed (opt-in; downloads real weights)
- [ ] `README.md` and `README_CN.md` updated if this changes usage, configuration, or behavior
- [ ] `benchmarks/REPORT.md` updated if this changes the benchmark harness or its numbers
- [ ] PR title follows [Conventional Commits](https://www.conventionalcommits.org/) (enforced by CI)

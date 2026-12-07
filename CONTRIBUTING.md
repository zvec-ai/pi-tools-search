# Contributing to pi-tools-search

Thank you for helping make `pi-tools-search` better.

This repository is a [Pi](https://github.com/earendil-works/pi) package:
a TypeScript extension that replaces Pi's built-in `tool_search` with a hybrid
dense + sparse ranker backed by [zvec](https://github.com/alibaba/zvec). There is
no build step — Pi runs the TypeScript directly through `tsx`, and `tsconfig.json`
sets `noEmit`.

## Development setup

Use Node.js 22.19.0 or newer.

```bash
git clone https://github.com/zvec-ai/pi-tools-search.git
cd pi-tools-search
npm install
```

`npm install` pulls the runtime dependencies (`@zvec/zvec`,
`@huggingface/transformers`) and the development toolchain. The unit tests run
without any native library or model download; the integration tests exercise the
real zvec library but still use deterministic, injected embeddings.

## Running the checks

```bash
npm run check     # lint + format:check + typecheck + unit + integration tests
```

Run the pieces individually when iterating:

| Command | What it does |
|---|---|
| `npm run lint` | ESLint over `src`, `test`, `scripts`, `examples`, `benchmarks` |
| `npm run format` / `npm run format:check` | Prettier write / verify |
| `npm run typecheck` | `tsc --noEmit` |
| `npm run test:unit` | Pure-logic tests (no native library, no model) |
| `npm run test:integration` | Extension + index tests against the real zvec library |
| `npm run check:host` | Prints what the ONNX runtime probe reports for this machine and fails if the default model is not one it can run; CI runs it on every runner, where it is the only check that reaches the musl and `darwin-x64` branches for real |
| `npm run smoke` | **Opt-in**, real-model end-to-end; downloads ~470 MB on first run |
| `npm run smoke:package` | **Opt-in**, packs the tarball, installs it as a dependency the way Pi does, runs the real model and exits via `process.exit` |

`npm test` (unit + integration) is what CI runs on every pull request. `npm run
smoke` and `npm run smoke:package` are the only checks that download real model
weights, so they are never part of `npm test`; run them locally before changing the
embedding, the index-build path, or any dependency that pulls in
`onnxruntime-node`.

## Try your change in Pi

The bundled fixture registers 20 deferred stub tools, so you can exercise the whole
flow without an MCP server:

```bash
pi -e ./src/index.ts -e ./examples/tool-fixture.ts -p "email my manager about the login bug"
```

Inside Pi, `/pi-tools-status` prints the active backend, indexed tool count, last build
time and origin, and the on-disk store path — the quickest way to confirm whether a
query used `zvec hybrid` or fell back to `BM25`.

## Project layout

```
src/
  index.ts                the Pi extension: registers tool_search, /pi-tools-status
  zvec-index.ts           build/open the zvec collection; hybrid query + fallback chain
  embedder.ts             dense embeddings via transformers.js (lazy-loaded)
  model.ts                embedding model id + EmbedFn type (the injection seam)
  document.ts             byte-identical port of Pi's createToolSearchDocument
  corpus.ts               the searchable corpus, memoized across calls (Pi returns fresh objects every time)
  signature.ts            corpus signature (the index cache key)
  sparse.ts               TF-IDF + CJK-bigram sparse vectors
  fusion.ts               min-max normalization + weighted score fusion
  bm25.ts                 bundled BM25 fallback ranker
test/unit/                pure-logic tests
test/integration/         extension + index tests against the real zvec library
test/fixtures/            Pi stub, extension harness, and sample tools
benchmarks/               BFCL v3 harness; see benchmarks/REPORT.md
examples/                 a 20-tool demo fixture
scripts/smoke.ts          opt-in real-model smoke test (two processes, repo install)
scripts/smoke-package.ts  opt-in consumer smoke test (packed tarball, process.exit)
```

Keep the pure logic (`signature`, `fusion`, `sparse`, `document`, `corpus`, `bm25`) free of
native-library and network imports so the unit tests stay fast and hermetic. The
embedding function is injected through `IndexBuildOptions.embedFn`, which is how
the tests and benchmarks drive the index with deterministic vectors.

## Conventions that matter here

- **Keep `@huggingface/transformers` at `^4.3.2` or newer.** transformers.js 3.8.x
  pinned `onnxruntime-node` 1.21.0, which aborts (`mutex lock failed`) in a native
  destructor on `process.exit` on macOS; 4.3.2 pins 1.30.0, which is clean. A root
  `overrides` entry cannot fix this for consumers — npm ignores a dependency's
  `overrides`, and Pi installs this package as a dependency of its own
  `pi-extensions` root — so the floor has to live in the dependency range. `npm run
  smoke:package` installs the packed tarball the way Pi does and ends in a
  `process.exit` with a live native collection, so it catches a regression here;
  `npm run smoke` covers the same exit path against the repository install.
- **Keep the tool contract identical to Pi's built-in `tool_search`** — same name,
  `exposure: "model-only"`, `reachesTools: () => "all"`, `defaultActive: false`, and
  the same parameters. The whole point is that it is a drop-in replacement.
- **Keep the corpus stable across a tool load.** Loading a tool must not change the
  indexed corpus, or the signature would change and every `tool_search` that loads
  something would trigger a full rebuild next turn.
- **Preserve the fallback chain.** A failed index build or query must degrade to
  BM25 (or dense-only) and log, never throw at the caller.
- No license headers on source files; the root `LICENSE` is the whole statement.

## Before opening a pull request

- Keep the change focused; one logical change per PR.
- Add or update tests when behavior changes, at the lowest layer that can express it.
- Run `npm run check` and make sure it is green.
- Update `README.md` and `README_CN.md` together when you change the user-facing
  interface, configuration, or behavior. Update `benchmarks/REPORT.md` if you change
  the benchmark harness or its numbers.

Pull request titles must follow
[Conventional Commits](https://www.conventionalcommits.org/) — for example
`feat: add incremental index updates` or `fix: keep corpus stable when a tool loads`.
A CI check enforces this.

For a larger change, open an
[issue](https://github.com/zvec-ai/pi-tools-search/issues) first so the approach
can be discussed.

## Releasing (maintainers)

Publishing is manual, runs from `main`, and happens in two steps: the version
lands on the `next` dist-tag first, and only moves `latest` after the same
artifact has been installed back from the registry and run on Linux, macOS and
Windows. `pi install` and plain `npm install` resolve `latest`, so that tag is
the last thing to move.

1. Bump the version. `npm version <patch|minor|major>` updates `package.json` and
   `package-lock.json`, commits, and creates the `v<version>` tag in one step. All
   three version fields must agree or the workflow fails.
2. Push the commit and the `v<version>` tag to `main`. The tag must point at the
   exact commit being released.
3. Make sure the repository has an `NPM_TOKEN` secret (an npm automation token
   with publish rights for the `@zvec` scope).
4. In **Actions → Publish to npm → Run workflow**, dispatch from `main` with
   `promote` left off. The version now exists as
   `@zvec/pi-tools-search@next`.
5. Look at it: `npm view @zvec/pi-tools-search dist-tags`, then
   `npm install @zvec/pi-tools-search@next` somewhere scratch.
6. Dispatch the same ref again with `promote` enabled. The tarball is
   byte-identical to the published one, so nothing is published twice; the
   registry smoke runs again and `latest` moves only after it passes.

What the workflow actually does, in order: validate the ref, the version fields
and the tag; run `npm run check` (lint, format, typecheck, unit plus integration
tests with the coverage thresholds on `src/`); pack the tarball and assert it
ships `src/index.ts`; compare that tarball's integrity with `dist.integrity` on
the registry — identical bytes mean "reuse", different bytes fail the release,
which is what lets a run that died at the registry smoke be retried without
burning a version number; run the real-model smoke and install the tarball the
way Pi does on Linux, macOS and Windows; publish with `--provenance` under
`next`; install *from the registry* on all three platforms and run it; move
`latest` only if `promote` was set.

npm versions are immutable. A published version that is simply wrong is a new
patch version, never an overwrite — the byte comparison only tolerates re-running
the same artifact. Dispatching an older, still working version with `promote` is
therefore also how a rollback happens, and it goes through the same smoke first.

## Reporting issues

- Bugs and feature requests go in a public issue; use the templates and include the
  output of `/pi-tools-status`, your Node and Pi versions, and your OS.
- Security issues stay private — see [`SECURITY.md`](./SECURITY.md).
- Be decent to each other: argue about the code, not the person.

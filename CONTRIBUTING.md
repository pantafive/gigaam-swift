# Contributing

## Setup

```sh
mise install            # SwiftLint and pre-commit at the pinned versions
pre-commit install      # lint and format checks before each commit
```

The test fixtures live in [gigaam-swift-fixtures](https://github.com/pantafive/gigaam-swift-fixtures).
`scripts/fetch-fixtures.sh` copies them, at the commit pinned in `Tests/fixtures.revision`, into the `Fixtures`
directories of the test targets; run it before the tests and after each change of the pin.

swift-format comes with the Swift toolchain (`swift format`), and other releases may format differently: CI runs
swift-format 6.4.3, so check `swift format --version` before formatting, even though the library builds with
Swift 6.2.

The manifest turns warnings into errors. SwiftPM ignores that setting for every remote dependency, whether it is
required by version, branch or revision, but an app that uses a local checkout through `.package(path:)` builds
the library with warnings as errors.

## Commands

```sh
swift build --build-tests                     # warnings as errors; SwiftPM cannot compile the Metal shaders
xcodebuild test -scheme gigaam-swift -destination platform=macOS -parallel-testing-enabled NO \
    -skip-testing:GigaAMModelTests             # tier 1; tier 2 fails without GIGAAM_MODELS
cd tools && uv run pytest                     # fixture tool tests
cd tools && uv run gigaam-fixtures seeds      # search tiny-model seeds after changing them; pin in tiny.py
cd tools && uv run gigaam-fixtures tiny       # regenerate fixtures from the fetched clips and pinned seeds
cd tools && uv run gigaam-convert --output <dir>  # convert the ai-sage checkpoints; writes catalog.json with digests
cd tools && uv run gigaam-publish --output <dir>  # upload a main conversion to Hugging Face; rewrites ModelCatalog
cd tools && uv run gigaam-reference           # reference transcripts of the real models for GigaAMModelTests
TEST_RUNNER_GIGAAM_MODELS=<dir> xcodebuild test -scheme gigaam-swift -destination platform=macOS \
    -only-testing:GigaAMModelTests             # tier 2 on the models gigaam-convert wrote into <dir>
TEST_RUNNER_GIGAAM_MODEL_STORE=<dir> xcodebuild test -scheme gigaam-swift -destination platform=macOS \
    -only-testing:GigaAMModelTests             # tier 2 on the published releases, downloaded into <dir>
pre-commit run --files <changed files>
swift format --in-place <files>               # apply formatting
```

## Changing fixtures

Regenerated fixtures go to gigaam-swift-fixtures first: copy `Tests/GigaAMTests/Fixtures` (without `.revision`) and
`Tests/GigaAMModelTests/Fixtures` into its `GigaAMTests` and `GigaAMModelTests`, commit and push there, then put the
new commit in `Tests/fixtures.revision` in the same pull request as the change that needs it.

## Rules

- Every public symbol has a documentation comment; internal code has comments only to explain why.
- A change to the public API follows [ARCHITECTURE.md](ARCHITECTURE.md#public-api): no MLX types in signatures,
  typed errors, new options as parameters with defaults.
- Numeric code changes keep the parity tests within their tolerances; tolerances do not grow to make a test pass.
- Pull request titles follow Conventional Commits, for example `feat: streaming for v4 models`.

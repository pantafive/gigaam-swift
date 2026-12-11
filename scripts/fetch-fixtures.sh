#!/usr/bin/env bash
# Copies the test fixtures at the revision in Tests/fixtures.revision into the Fixtures directories of the test
# targets. GIGAAM_FIXTURES_REPOSITORY overrides the repository, for example with a local clone.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repository="${GIGAAM_FIXTURES_REPOSITORY:-https://github.com/pantafive/gigaam-swift-fixtures.git}"
revision="$(tr -d '[:space:]' < "$root/Tests/fixtures.revision")"
marker="$root/Tests/GigaAMTests/Fixtures/.revision"

if [[ -f "$marker" && "$(cat "$marker")" == "$revision" ]]; then
    echo "Fixtures are at $revision"
    exit 0
fi

checkout="$root/.build/fixtures"
mkdir -p "$checkout"
git -C "$checkout" init -q
git -C "$checkout" fetch -q --depth 1 "$repository" "$revision"
git -C "$checkout" checkout -q --detach FETCH_HEAD

if [[ "$(git -C "$checkout" rev-parse HEAD)" != "$revision" ]]; then
    echo "$repository did not give the revision $revision" >&2
    exit 1
fi

for target in GigaAMTests GigaAMModelTests; do
    destination="$root/Tests/$target/Fixtures"
    # The tracked README.md keeps the resource directory in place before the first fetch.
    find "$destination" -mindepth 1 -maxdepth 1 ! -name README.md -exec rm -rf {} +
    cp -R "$checkout/$target/." "$destination/"
done

echo "$revision" > "$marker"
echo "Fetched fixtures at $revision"

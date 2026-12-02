#!/usr/bin/env bash
# Mechanical pull-request checks (.github/workflows/pr-hygiene.yml).
# Environment: BASE and HEAD (commits), BODY (PR description), LABELS
# (space-separated). Locally:
#
#   BASE=origin/main HEAD=HEAD BODY="$(cat description.md)" scripts/ci/pr-hygiene.sh
set -euo pipefail

: "${BASE:?}" "${HEAD:?}"
BODY="${BODY:-}"
LABELS=" ${LABELS:-} "
MAX_LINES=600          # changed source lines before the PR needs `large-change`
MAX_FILE_KB=200        # largest file a PR may add

has_label() { [[ "$LABELS" == *" $1 "* ]]; }
problems=0
fail() { echo "::error::$1"; problems=$((problems + 1)); }

range="$BASE...$HEAD"

# 1. Size: source lines only (tests and docs don't count against it).
lines=$(git diff --numstat "$range" -- src inc CMakeLists.txt Makefile scripts tools \
        | awk '$1 != "-" { n += $1 + $2 } END { print n + 0 }')
echo "changed source lines: $lines (limit $MAX_LINES)"
if [ "$lines" -gt "$MAX_LINES" ] && ! has_label large-change; then
    fail "$lines changed source lines (limit $MAX_LINES). Split the PR, or add the label 'large-change' with the reason in the description."
fi

# 2. Source changed, tests didn't.
if [ -n "$(git diff --name-only "$range" -- src inc)" ] \
   && [ -z "$(git diff --name-only "$range" -- tests)" ] \
   && ! has_label no-test-needed; then
    fail "src/ or inc/ changed but tests/ did not. Add a test, or add the label 'no-test-needed' and say why under 'Not tested'."
fi

# 3. Stray files: new files in the repository root, binaries, big files.
if ! has_label files-ok; then
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        case "$f" in
          */*) ;;
          *) fail "new file in the repository root: $f (data, notes and plots don't belong in the repo; label 'files-ok' if it does)" ;;
        esac
        kb=$(( $(git cat-file -s "$HEAD:$f") / 1024 ))
        if [ "$kb" -gt "$MAX_FILE_KB" ]; then
            fail "$f is $kb KB (limit $MAX_FILE_KB KB; label 'files-ok' to allow)"
        fi
    done < <(git diff --name-only --diff-filter=A "$range")
    while IFS=$'\t' read -r add _ f; do
        [ "$add" = "-" ] && fail "binary file added or changed: $f (label 'files-ok' to allow)"
    done < <(git diff --numstat --diff-filter=AM "$range")
fi

# 4. The description says how the change was verified.
verified=$(printf '%s\n' "$BODY" | tr -d '\r' \
    | awk '/^## How I verified it/ { on = 1; next } /^## / { on = 0 } on' \
    | sed -e 's/<!--.*-->//g' -e '/<!--/,/-->/d' -e 's/^- Tried on:[[:space:]]*$//' \
    | tr -d '[:space:]')
if [ "${#verified}" -lt 20 ]; then
    fail "the 'How I verified it' section of the description is empty. Say what you ran or clicked and what you saw."
fi

if [ "$problems" -gt 0 ]; then
    echo "$problems problem(s)"
    exit 1
fi
echo "ok"

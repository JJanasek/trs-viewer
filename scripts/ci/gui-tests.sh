#!/usr/bin/env bash
# The GUI part of the test suite, on whatever display the environment gives
# (run it through scripts/ci/desktop-session.sh). ctest pins these tests to
# Qt's offscreen platform, so this runs the binaries directly.
#
#   scripts/ci/gui-tests.sh <build dir with -DBUILD_TESTS=ON>
set -uo pipefail

build="${1:?usage: gui-tests.sh <build dir>}"
export TRS_NO_CRASH_HANDLER=1
failed=()

echo "== session: ${XDG_CURRENT_DESKTOP:-?}, QT_QPA_PLATFORM=${QT_QPA_PLATFORM:-unset}"

log="$(mktemp)"
# run <name> <seconds> <command...>: a hang fails the test instead of holding
# the job (ctest's own TIMEOUT doesn't apply to binaries run directly), and a
# failure's last lines go to the checks page.
run() {
    local name="$1" limit="$2" want="${WANT_STATUS:-0}" status
    shift 2
    echo "== $name"
    timeout -k 10 "$limit" "$@" 2>&1 | tee "$log"
    status=${PIPESTATUS[0]}
    [ "$status" -eq "$want" ] && return 0
    failed+=("$name")
    if [ -n "${GITHUB_ACTIONS:-}" ]; then
        echo "::error title=$name (${XDG_CURRENT_DESKTOP:-?}, ${QT_QPA_PLATFORM:-?}) exit $status::$(tail -n 15 "$log" | cut -c1-300 | sed -z 's/%/%25/g; s/\r//g; s/\n/%0A/g')"
    fi
}

# The app itself starts, shows its window and is still alive after 8 s
# (124: timeout had to stop it).
WANT_STATUS=124 run "trs-viewer starts" 8 "$build/trs-viewer"

run test_heatmap 300 "$build/tests/test_heatmap"

# The scenario list comes from ctest, so it can't drift from tests/CMakeLists.txt.
scenarios=$(ctest --test-dir "$build" -N -R '^gui_soak\.' | sed -n 's/.*gui_soak\.//p')
[ -n "$scenarios" ] || failed+=("no gui_soak scenarios found")
for sc in $scenarios; do
    # A session where everything hangs must not eat the whole job.
    if [ ${#failed[@]} -ge 3 ]; then
        failed+=("stopped after 3 failures, the remaining scenarios did not run")
        break
    fi
    run "gui_soak $sc" 180 "$build/tests/gui_soak" --scenario "$sc" --loops 2
done
rm -f "$log"

if [ ${#failed[@]} -gt 0 ]; then
    echo
    echo "FAILED:"
    printf '  %s\n' "${failed[@]}"
    exit 1
fi
echo "all GUI tests passed"

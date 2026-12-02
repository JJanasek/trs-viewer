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

# The app itself starts, shows its window and is still alive after 8 s.
echo "== trs-viewer starts"
timeout 8 "$build/trs-viewer"
[ $? -eq 124 ] || failed+=("trs-viewer start")

echo "== test_heatmap"
"$build/tests/test_heatmap" || failed+=(test_heatmap)

# The scenario list comes from ctest, so it can't drift from tests/CMakeLists.txt.
scenarios=$(ctest --test-dir "$build" -N -R '^gui_soak\.' | sed -n 's/.*gui_soak\.//p')
[ -n "$scenarios" ] || failed+=("no gui_soak scenarios found")
for sc in $scenarios; do
    echo "== gui_soak $sc"
    "$build/tests/gui_soak" --scenario "$sc" --loops 2 || failed+=("gui_soak $sc")
done

if [ ${#failed[@]} -gt 0 ]; then
    echo
    echo "FAILED:"
    printf '  %s\n' "${failed[@]}"
    exit 1
fi
echo "all GUI tests passed"

#!/usr/bin/env bash
# Line coverage of the test suite: builds everything instrumented in
# build-cov/, runs the tests (the GUI soak scenarios included), and writes an
# HTML report (needs gcovr: pip install gcovr) to build-cov/coverage/index.html,
# with a per-file summary on the terminal.
#
#   tools/coverage.sh                 # everything
#   tools/coverage.sh -R ModuleContract   # extra arguments go to ctest
#
# Reuses Eigen and GoogleTest already downloaded by build/ and build-tests/.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

extra=()
[ -d build/_deps/eigen-build ] && extra+=("-DEigen3_DIR=$root/build/_deps/eigen-build")
[ -d build-tests/_deps/googletest-src ] && extra+=("-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=$root/build-tests/_deps/googletest-src")

cmake -S . -B build-cov -DCMAKE_BUILD_TYPE=Debug -DTRS_COVERAGE=ON -DBUILD_TESTS=ON "${extra[@]}" > /dev/null
cmake --build build-cov -j"${TRS_JOBS:-2}"
find build-cov -name '*.gcda' -delete
(cd build-cov && ctest -j"${TRS_JOBS:-2}" --output-on-failure "$@") || echo "some tests failed; the report covers what ran"

if ! command -v gcovr > /dev/null; then
    echo "gcovr not found (pip install gcovr): the raw .gcda files are in build-cov/"
    exit 0
fi
mkdir -p build-cov/coverage
gcovr -r "$root" --filter "$root/src/" --filter "$root/inc/" --filter "$root/modules/" \
      --exclude '.*/tests/.*' --object-directory build-cov \
      --html-details build-cov/coverage/index.html --print-summary --sort-percentage --txt -
echo "Report: build-cov/coverage/index.html"

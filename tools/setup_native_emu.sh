#!/bin/sh
# Get the libraries the native instruction emulator (modules/emu) builds
# against, on a machine without sca-sim-trace: unicorn 2.1.4 (static library
# + headers) and capstone 5.0 from their pip wheels, in a private venv that
# CMake finds by itself. Then reconfigure:  cmake -S . -B build
set -e
VENV="${1:-$HOME/.local/share/trs-viewer/emu-venv}"
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip >/dev/null
"$VENV/bin/python" -m pip install "unicorn==2.1.4" "capstone>=5.0,<5.1"
SITE=$("$VENV/bin/python" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
ls "$SITE/unicorn/lib/libunicorn.a" "$SITE/capstone/lib/libcapstone.so" >/dev/null
echo "Done: $SITE"
echo "Reconfigure trs-viewer (cmake -S . -B build); it should print 'Native emulator: unicorn 2.1.4 ...'."

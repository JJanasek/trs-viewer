# Convenience wrapper around CMake.
#
#   make                  build (Release) into build/
#   sudo make install     install to /usr/local (PREFIX=/usr ... to change)
#   sudo make uninstall   remove what make install put there
#   make test             build and run the unit tests (in build-tests/)
#   make deps             install the build dependencies (scripts/install-deps.sh)
#   make clean            remove build/
#
# Variables: BUILD_DIR, BUILD_TYPE, PREFIX, JOBS (parallel jobs; lower it on
# machines with little memory, e.g. make JOBS=2), CMAKE_ARGS, DESTDIR.

BUILD_DIR  ?= build
TEST_DIR   ?= build-tests
BUILD_TYPE ?= Release
PREFIX     ?= /usr/local
JOBS       ?= $(shell nproc 2>/dev/null || echo 2)
CMAKE      ?= cmake
CMAKE_ARGS ?=

.PHONY: all configure build install uninstall test deps clean distclean help

all: build

configure:
	$(CMAKE) -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DCMAKE_INSTALL_PREFIX=$(PREFIX) $(CMAKE_ARGS)

build: configure
	$(CMAKE) --build $(BUILD_DIR) -j$(JOBS)

# Doesn't rebuild: under sudo a build would leave root-owned files in build/.
install:
	@test -f $(BUILD_DIR)/trs-viewer || { echo "Run 'make' first."; exit 1; }
	$(CMAKE) --install $(BUILD_DIR) --prefix $(PREFIX)
	@# The menu and icon caches: only on this system, not into a package's DESTDIR.
	@if [ -z "$(DESTDIR)" ]; then \
		update-desktop-database -q $(PREFIX)/share/applications 2>/dev/null; \
		gtk-update-icon-cache -q -t $(PREFIX)/share/icons/hicolor 2>/dev/null; \
	fi; true

uninstall:
	@test -f $(BUILD_DIR)/install_manifest.txt || { echo "Nothing installed from $(BUILD_DIR)."; exit 1; }
	xargs -d '\n' rm -f -- < $(BUILD_DIR)/install_manifest.txt

test:
	$(CMAKE) -S . -B $(TEST_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) -DBUILD_TESTS=ON $(CMAKE_ARGS)
	$(CMAKE) --build $(TEST_DIR) -j$(JOBS)
	cd $(TEST_DIR) && QT_QPA_PLATFORM=offscreen ctest --output-on-failure -j$(JOBS)

deps:
	scripts/install-deps.sh

clean:
	rm -rf $(BUILD_DIR)

distclean: clean
	rm -rf $(TEST_DIR)

help:
	@sed -n '3,11p' Makefile | sed 's/^# \{0,1\}//'

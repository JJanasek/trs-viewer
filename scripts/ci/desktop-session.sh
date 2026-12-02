#!/usr/bin/env bash
# Runs a command inside a headless GNOME (mutter) or KDE (kwin) session, so
# the GUI tests meet the real window manager instead of Qt's offscreen
# platform. No screen or GPU needed: works in a container and in CI.
#
#   scripts/ci/desktop-session.sh <session> <command> [args...]
#
# Sessions: gnome-wayland, gnome-xwayland, kde-wayland, kde-xwayland.
# The xwayland ones run the command as an X11 client (QT_QPA_PLATFORM=xcb),
# which is what trs-viewer picks by default on GNOME.
# Exits with the command's exit status.
set -euo pipefail

session="${1:?usage: desktop-session.sh <session> <command> [args...]}"
shift
case "$session" in
  gnome-wayland|gnome-xwayland|kde-wayland|kde-xwayland) ;;
  *) echo "unknown session '$session' (gnome-wayland, gnome-xwayland, kde-wayland, kde-xwayland)" >&2
     exit 2 ;;
esac

if [ -z "${XDG_RUNTIME_DIR:-}" ]; then
    XDG_RUNTIME_DIR="$(mktemp -d)"
    chmod 700 "$XDG_RUNTIME_DIR"
    export XDG_RUNTIME_DIR
fi
work="$(mktemp -d)"
socket="wl-ci-$$"

# The command, wrapped so its exit status and output survive the compositor.
# The compositor and the services it starts log to a file of their own: they
# are noisy, and one of them outliving the session would keep our stdout open.
{
    echo '#!/usr/bin/env bash'
    echo "exec > '$work/out.log' 2>&1"
    printf '%q ' "$@"
    echo
    echo "echo \$? > '$work/status'"
} > "$work/run.sh"
chmod +x "$work/run.sh"
: > "$work/out.log"
tail -n +1 -s 0.2 -f "$work/out.log" &
tail_pid=$!
trap 'kill "$tail_pid" 2>/dev/null' EXIT
exec 3>&1 4>&2 > "$work/compositor.log" 2>&1

case "$session" in
  kde-*)
    export XDG_CURRENT_DESKTOP=KDE XDG_SESSION_TYPE=wayland
    export KWIN_COMPOSE=Q                  # software compositing, no GPU
    kwin_args=(--virtual --width 1920 --height 1080 --socket "$socket"
               --no-lockscreen --no-global-shortcuts --no-kactivities)
    if [ "$session" = kde-xwayland ]; then
        kwin_args+=(--xwayland)
        export QT_QPA_PLATFORM=xcb
    else
        export QT_QPA_PLATFORM=wayland
    fi
    # kwin starts the command itself (with WAYLAND_DISPLAY and DISPLAY set)
    # and exits when it finishes.
    dbus-run-session -- kwin_wayland "${kwin_args[@]}" \
        --exit-with-session "$work/run.sh" || true
    ;;

  gnome-*)
    export XDG_CURRENT_DESKTOP=GNOME XDG_SESSION_TYPE=wayland
    mutter_args=(--headless --virtual-monitor 1920x1080 --wayland-display "$socket")
    [ "$session" = gnome-wayland ] && mutter_args+=(--no-x11)
    export SESSION="$session" SOCKET="$socket" WORK="$work"
    export MUTTER_ARGS="${mutter_args[*]}"
    dbus-run-session -- bash -c '
        # shellcheck disable=SC2086
        mutter $MUTTER_ARGS &
        mutter_pid=$!
        for _ in $(seq 100); do
            [ -S "$XDG_RUNTIME_DIR/$SOCKET" ] && break
            sleep 0.1
        done
        [ -S "$XDG_RUNTIME_DIR/$SOCKET" ] || { echo "mutter did not start" >&2; exit 1; }
        export WAYLAND_DISPLAY="$SOCKET"
        if [ "$SESSION" = gnome-xwayland ]; then
            # mutter starts Xwayland when the first X client connects; it
            # already listens on the newest socket in /tmp/.X11-unix.
            x=$(ls -t /tmp/.X11-unix/ 2>/dev/null | head -1)
            [ -n "$x" ] || { echo "mutter opened no X11 socket" >&2; kill $mutter_pid; exit 1; }
            export DISPLAY=":${x#X}" QT_QPA_PLATFORM=xcb
        else
            export QT_QPA_PLATFORM=wayland
        fi
        "$WORK/run.sh"
        kill $mutter_pid
        wait $mutter_pid 2>/dev/null
        true
    ' || true
    ;;
esac

exec 1>&3 2>&4 3>&- 4>&-
sleep 1                                    # let tail print the last lines
kill "$tail_pid" 2>/dev/null
wait "$tail_pid" 2>/dev/null || true

if [ ! -f "$work/status" ]; then
    echo "$session: the command never finished. Compositor log:" >&2
    tail -n 60 "$work/compositor.log" >&2
    if [ -n "${GITHUB_ACTIONS:-}" ]; then      # also on the checks page
        echo "::error title=$session did not run the tests::$(tail -n 25 "$work/compositor.log" | cut -c1-300 | sed -z 's/%/%25/g; s/\r//g; s/\n/%0A/g')"
    fi
    exit 1
fi
status="$(cat "$work/status")"
rm -rf "$work"
exit "$status"

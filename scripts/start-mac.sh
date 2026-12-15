#!/bin/bash
# MusiFind launcher for macOS (also works on Linux). Double-click "Start MusiFind.command" in the
# main folder instead of running this file directly.
#
# What it does, in order:
#   1. Checks that Python 3.12, Node.js, FFmpeg and Git are installed (offers to install them
#      with Homebrew).
#   2. Downloads the newest version of MusiFind from GitHub if there is one (asks first).
#   3. Runs the one-time setup when it is needed: the first time, or when an update changed
#      what MusiFind needs. Otherwise it skips straight to starting.
#   4. Starts MusiFind and opens it in your browser once it is ready.
#
# Options (from Terminal:  ./"Start MusiFind.command" --no-update):
#   --no-update   do not look for updates
#   --update      download updates without asking
#   --setup       run the setup again even if nothing changed (fixes a broken install)
#   --port 8001   use another port (default 8000)
# Written for the bash 3.2 that ships with macOS.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

PORT=8000; NO_UPDATE=0; UPDATE=0; SETUP=0; ORIG_ARGS=("$@")
while [ $# -gt 0 ]; do
    case "$1" in
        --no-update) NO_UPDATE=1 ;;
        --update)    UPDATE=1 ;;
        --setup)     SETUP=1 ;;
        --port)      shift; PORT="${1:-8000}" ;;
        *) printf 'Unknown option: %s\n' "$1" ;;
    esac
    shift
done

say()  { printf '%s\n' "$1"; }
good() { printf '\033[32m  OK   %s\033[0m\n' "$1"; }
warn() { printf '\033[33m  !    %s\033[0m\n' "$1"; }
step() { printf '\n\033[36m%s\033[0m\n' "$1"; }

# A problem we can explain in plain words. The Terminal window stays open afterwards.
problem() {
    local what="$1"; shift
    printf '\n\033[31m  ============================================================\n'
    printf '   MusiFind could not start\n'
    printf '  ============================================================\033[0m\n\n'
    printf '\033[31m  What went wrong:\033[0m\n    %s\n' "$what"
    if [ $# -gt 0 ]; then
        printf '\n\033[33m  How to fix it:\033[0m\n'
        for line in "$@"; do printf '    %s\n' "$line"; done
    fi
    printf '\n'
    exit 1
}

ask() {  # ask "question" -> 0 for yes (default yes)
    local a
    read -r -p "  $1 [Y/n] " a
    case "$a" in [nN]*) return 1 ;; *) return 0 ;; esac
}

has() { command -v "$1" >/dev/null 2>&1; }
IS_MAC=0; [ "$(uname -s)" = "Darwin" ] && IS_MAC=1

# Homebrew lives in different places on Apple Silicon and Intel Macs; a double-clicked
# Terminal window may not have it on PATH yet.
for b in /opt/homebrew/bin /usr/local/bin; do
    case ":$PATH:" in *":$b:"*) ;; *) [ -d "$b" ] && PATH="$b:$PATH" ;; esac
done
export PATH

find_python() {
    for c in python3.12 python3.13 python3; do
        if has "$c" && "$c" -c 'import sys; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13)) else 1)' 2>/dev/null; then
            echo "$c"; return 0
        fi
    done
    return 1
}

# require NAME CHECK-COMMAND BREW-PACKAGE APT-PACKAGE
require() {
    local name="$1" check="$2" brewpkg="$3" aptpkg="$4"
    if eval "$check"; then good "$name found"; return; fi
    warn "$name is not installed (MusiFind needs it)."
    if [ $IS_MAC = 1 ] && has brew; then
        if ask "Install $name now with Homebrew? It takes a minute or two."; then
            brew install $brewpkg
            hash -r
            if eval "$check"; then good "$name installed"; return; fi
        fi
        problem "$name is not installed." "Open Terminal and run:  brew install $brewpkg" \
            "Then double-click 'Start MusiFind' again."
    elif [ $IS_MAC = 1 ]; then
        problem "$name is not installed, and Homebrew (the Mac installer for such tools) is missing too." \
            "1. Install Homebrew: open https://brew.sh and paste the command shown there into Terminal." \
            "2. Then double-click 'Start MusiFind' again; it offers to install the rest."
    else
        problem "$name is not installed." "Install it with:  sudo apt install $aptpkg" \
            "Then run the launcher again."
    fi
}

file_hash() {  # hash of the given files' contents (line endings ignored)
    local f
    for f in "$@"; do
        printf '%s\n' "${f#$ROOT/}"
        [ -f "$f" ] && tr -d '\r' < "$f"
    done | { if has shasum; then shasum -a 256; else sha256sum; fi; } | cut -c1-64
}

port_used() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
is_musifind() { curl -s --noproxy '*' --max-time 3 "http://127.0.0.1:$1/api/health" 2>/dev/null | grep -q '"services"'; }
open_url() { if [ $IS_MAC = 1 ]; then open "$1"; elif has xdg-open; then xdg-open "$1" >/dev/null 2>&1; else say "  Open $1 in your browser."; fi; }

relaunch() {  # run the (possibly updated) launcher again with extra arguments
    exec bash "$ROOT/scripts/start-mac.sh" "$@"
}

say ""
say "  MusiFind"
say "  --------"
say "  Folder: $ROOT"

if [ $IS_MAC = 1 ] && [ "$(uname -m)" != "arm64" ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" != "1" ]; then
    problem "This is an Intel Mac. The AI library MusiFind uses (PyTorch) is no longer made for Intel Macs." \
        "MusiFind needs a Mac with Apple Silicon (M1 or newer), or a Windows / Linux PC."
fi

# ---------------------------------------------------------------- 1. tools
step "Step 1 of 4: checking the programs MusiFind needs"
require "Python 3.12" "find_python >/dev/null" "python@3.12" "python3.12 python3.12-venv"
require "Node.js" "has node && has npm" "node" "nodejs npm"
require "FFmpeg" "has ffmpeg && has ffprobe" "ffmpeg" "ffmpeg"
require "Git" "has git" "git" "git"
require "curl" "has curl" "curl" "curl"

# ---------------------------------------------------------------- 2. updates
step "Step 2 of 4: looking for a newer version"
if [ $NO_UPDATE = 1 ]; then
    say "  Skipped (--no-update)."
elif [ ! -d "$ROOT/.git" ]; then
    warn "This folder was not downloaded with git, so it cannot update itself."
    say  "       To get updates, download MusiFind again with:"
    say  "       git clone https://github.com/HaywireName/musifind.git"
elif ! git fetch --quiet origin 2>/dev/null; then
    warn "Could not reach GitHub (no internet?). Starting the version you have."
else
    branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null)"
    # The normal version is the "main" branch; a copy on another branch never gets updates.
    if git rev-parse --verify --quiet origin/main >/dev/null && [ "$branch" != "main" ]; then
        if [ "$branch" = "HEAD" ]; then shown="a fixed older version"; else shown="the branch '$branch'"; fi
        warn "This copy is on $shown, not on the normal version ('main'), so it misses updates."
        if [ $UPDATE = 1 ] || ask "Switch to the normal version now? (recommended)"; then
            if git checkout --quiet main; then
                good "Switched to the normal version. Restarting the launcher."
                relaunch "${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}"
            fi
            warn "Could not switch, usually because files in this folder were edited."
            say  "       To see what was changed, run:  git status"
            say  "       To keep your edits aside and switch anyway, run:  git stash   then   git checkout main"
        fi
        branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null)"
    fi
    upstream="$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null)"
    if [ "$branch" = "HEAD" ] || [ -z "$upstream" ]; then
        warn "This copy cannot update itself. To go back to the normal version, run:  git checkout main"
    else
        behind="$(git rev-list --count "HEAD..$upstream")"
        if [ "$behind" = "0" ]; then
            good "You have the newest version ($branch)."
        else
            say "  A newer version of MusiFind is available ($behind change(s) on $upstream)."
            if [ $UPDATE = 1 ] || ask "Download it now?"; then
                before="$(git rev-parse HEAD:scripts/start-mac.sh 2>/dev/null)"
                if git pull --ff-only --quiet; then
                    good "Updated."
                    after="$(git rev-parse HEAD:scripts/start-mac.sh 2>/dev/null)"
                    if [ "$before" != "$after" ]; then
                        say "  The launcher itself was updated; restarting it."
                        relaunch --no-update "${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}"
                    fi
                else
                    warn "The update could not be applied, usually because files in this folder were edited."
                    say  "       Starting the version you have. To see what was changed, run:  git status"
                fi
            else
                say "  Keeping the version you have."
            fi
        fi
    fi
fi

# ---------------------------------------------------------------- 3. setup
step "Step 3 of 4: checking the installation"
VENV="$ROOT/backend/.venv"
PY="$VENV/bin/python"
STAMP="$VENV/musifind-setup.txt"
DIST="$ROOT/frontend/dist"
DIST_STAMP="$DIST/musifind-build.txt"

setup_hash="$(file_hash "$ROOT/scripts/setup-mac.sh" "$ROOT/backend/requirements.txt" \
    $(find "$ROOT/packages" -name 'requirements*.txt' | sort))"
reason=""
if [ ! -x "$PY" ]; then reason="MusiFind has not been set up on this computer yet."
elif [ $SETUP = 1 ]; then reason="You asked for setup to run again (--setup)."
elif [ ! -f "$STAMP" ]; then reason="This installation was made before the launcher existed; checking it once."
elif [ "$(sed -n 's/^hash=//p' "$STAMP")" != "$setup_hash" ]; then reason="The update changed what MusiFind needs."
fi

built=0
if [ -n "$reason" ]; then
    say "  $reason"
    say "  Running setup now. The first time takes 10 to 20 minutes and downloads a few GB."
    say "  Later runs only install what changed. Please leave this window open."
    if ! bash "$ROOT/scripts/setup-mac.sh" || [ ! -x "$PY" ]; then
        problem "Setup did not finish. The red message above this box says which step failed." \
            "Fix that problem (often: no internet, or a program from step 1 is missing)," \
            "then double-click 'Start MusiFind' again. Setup continues where it stopped." \
            "If it keeps failing, copy the text of this window and send it for help."
    fi
    printf 'hash=%s\ndate=%s\n' "$setup_hash" "$(date '+%Y-%m-%dT%H:%M:%S')" > "$STAMP"
    built=1   # setup-mac.sh also builds the web page
    good "Setup finished."
else
    good "Installation is up to date."
fi

# The web page is rebuilt (about a minute) whenever its source changed, e.g. after an update.
fe_hash="$(file_hash "$ROOT/frontend/package-lock.json" "$ROOT/frontend/package.json" \
    "$ROOT/frontend/index.html" "$ROOT/frontend/vite.config.ts" $(find "$ROOT/frontend/src" -type f | sort))"
lock_hash="$(file_hash "$ROOT/frontend/package-lock.json")"
old_fe="$( [ -f "$DIST_STAMP" ] && sed -n 1p "$DIST_STAMP")"
old_lock="$( [ -f "$DIST_STAMP" ] && sed -n 2p "$DIST_STAMP")"
if [ $built = 0 ] && { [ ! -f "$DIST/index.html" ] || [ "$old_fe" != "$fe_hash" ]; }; then
    say "  The web page needs to be (re)built. This takes about a minute."
    if [ ! -d "$ROOT/frontend/node_modules" ] || [ "$old_lock" != "$lock_hash" ]; then
        (cd "$ROOT/frontend" && npm ci) || problem "Installing the web page's parts (npm ci) failed; see the messages above." \
            "Check your internet connection and double-click 'Start MusiFind' again."
    fi
    (cd "$ROOT/frontend" && npm run build) || problem "Building the web page (npm run build) failed; see the messages above." \
        "Run the launcher again with --setup, or send the text of this window for help."
    built=1
fi
if [ $built = 1 ]; then
    printf '%s\n%s\n' "$fe_hash" "$lock_hash" > "$DIST_STAMP"
    good "Web page ready."
fi
[ -f "$DIST/index.html" ] || problem "The web page was not built." "Run the launcher again with --setup."

# Offer a desktop shortcut once.
ASKED="$VENV/musifind-shortcut-asked.txt"
if [ $IS_MAC = 1 ] && [ ! -f "$ASKED" ]; then
    if ask "Put a 'MusiFind' shortcut on your desktop, so you can start it from there next time?"; then
        ln -sf "$ROOT/Start MusiFind.command" "$HOME/Desktop/MusiFind.command" &&
            good "Shortcut created on your desktop: MusiFind"
    fi
    echo asked > "$ASKED"
fi

# ---------------------------------------------------------------- 4. start
step "Step 4 of 4: starting MusiFind"
if is_musifind "$PORT"; then
    good "MusiFind is already running in another window. Opening it in your browser."
    open_url "http://127.0.0.1:$PORT"
    exit 0
fi
if port_used "$PORT"; then
    free=""
    p=$((PORT + 1))
    while [ $p -le $((PORT + 20)) ]; do
        if ! port_used $p; then free=$p; break; fi
        p=$((p + 1))
    done
    [ -n "$free" ] || problem "Port $PORT and the next 20 are used by other programs." \
        "Close other programs or restart the computer, then try again."
    warn "Port $PORT is used by another program; using port $free instead."
    PORT=$free
fi

# Use the virtual environment directly ("activating" it does the same).
export VIRTUAL_ENV="$VENV"
export PATH="$VENV/bin:$PATH"
export MUSIFIND_PIPELINE_PATH="$ROOT/packages"
export MUSIFIND_FRONTEND_DIST="$DIST"
export MUSIFIND_DATA_DIR="${MUSIFIND_DATA_DIR:-$ROOT/backend/data}"
export MUSIFIND_MODEL_DIR="${MUSIFIND_MODEL_DIR:-$ROOT/models}"

URL="http://127.0.0.1:$PORT"
say ""
printf '\033[32m  MusiFind is starting at %s\033[0m\n' "$URL"
say "  Your browser opens by itself as soon as it is ready (loading the AI models can take a minute)."
say "  The first song also downloads about 900 MB of model files; later songs reuse them."
printf '\033[33m  Keep this window open while you use MusiFind. To stop it, close this window or press Ctrl+C.\033[0m\n\n'

# Open the browser once the server answers (it waits for the models to load first).
(
    i=0
    while [ $i -lt 900 ]; do
        if is_musifind "$PORT"; then open_url "$URL"; exit 0; fi
        sleep 2; i=$((i + 1))
    done
) &
WAITER=$!

cd "$ROOT/backend" || exit 1
"$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
code=$?
kill $WAITER 2>/dev/null
# 130 = Ctrl+C, 143 = window closed: normal ways to stop.
if [ $code -ne 0 ] && [ $code -ne 130 ] && [ $code -ne 143 ]; then
    problem "MusiFind stopped with an error (code $code). The messages above say why." \
        "If it mentions a missing module, run the launcher with --setup:" \
        "  open Terminal in this folder and run:  ./\"Start MusiFind.command\" --setup" \
        "Otherwise copy the text of this window and send it for help."
fi
say "  MusiFind has stopped."

#!/bin/bash
# Double-click this file on a Mac to start MusiFind. It checks everything, sets up what is
# missing, starts MusiFind and opens it in your browser. Keep the Terminal window open while
# you use MusiFind; close it to stop.
exec bash "$(cd "$(dirname "$0")" && pwd)/scripts/start-mac.sh" "$@"

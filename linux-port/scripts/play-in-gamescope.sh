#!/bin/sh
# Steam "Play" for Dark Souls PTDE: open the mctde launcher inside gamescope, so the game keeps
# reading the bot's controller while it's tabbed out (2026-11-25). Inside gamescope the game
# always has focus; the bot's focus check knows this (ptde_ai/focus.py: game_in_gamescope).
#
# Steam launch options:   /home/mcroodypoo/Projects/ptde-pvp-bot/scripts/play-in-gamescope.sh %command%
# Steam passes its own command line as arguments; they're ignored on purpose: the mctde launcher
# starts the game through Proton itself, from the ~/Games copy the bot uses.
DATA="$HOME/Games/Dark Souls Prepare to Die Edition/DATA"
# Steam's runtime paths and overlay preload don't belong in gamescope or the launcher
unset LD_PRELOAD LD_LIBRARY_PATH
export SDL_JOYSTICK_HIDAPI_XBOX=0          # (was in the old launch options: BT Xbox pad drops)
cd "$DATA" || exit 1
[ -x ./mctde-launcher ] || exit 1
exec gamescope -W 1920 -H 1080 -w 1920 -h 1080 -f -- ./mctde-launcher

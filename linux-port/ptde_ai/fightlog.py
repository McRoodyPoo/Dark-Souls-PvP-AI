"""Who the bot fought and how it went: records/fights.jsonl, one line per finished fight.

  {"time": "...", "result": "won" | "lost", "steam_id": ..., "steam_name": ..., "char_name": ...,
   "profile": "https://steamcommunity.com/profiles/...", "bot_hp": ..., "their_hp": ..., "secs": ...}

"won" = the opponent's round ended while the bot was still in it (they lost to the bot).
A round ends at 1 HP for most players in the arena (user 2026-11-24: "1HP means round over
for most people"), or at death. Until then only deaths counted, so 0-15 was really ~5-15.
tools/defeated.py lists everyone who has lost to the bot.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "records" / "fights.jsonl"
RETRY_MS = 3000          # look the opponent up again this often until it works
ROUND_OVER_HP = 1        # 1 HP (or dead) = that player's round is over
# Bailing out of a round (user 2026-11-27: "player_f289ef is breaking the bot by restoring his position so that
# he does not register a defeat"). Recording 20261127-133431, the player logged as player_cd98d2: at
# 414 HP, knocked down by his backstab, their HP went to 1,980 in one tick and 0.15 s later they were
# 7.8 m away; at 612 HP they jumped 6.5 m to the same spot, then 21 m out of the arena, and came back
# at 1,980. Their HP never reaches 1, so no round ever ended. A hurt opponent (BAIL_HURT_FRAC of their
# full HP or less) whose HP jumps up BAIL_HEAL_HP in one tick, or who moves BAIL_JUMP_M in one tick, has
# bailed out: the round is over and the bot won it ("how": "bailed" in the row). Counted once per
# beating - they have to take BAIL_REHURT_HP of new damage before another one counts.
BAIL_HEAL_HP = 800
BAIL_JUMP_M = 4.0
BAIL_HURT_FRAC = 0.7
BAIL_REHURT_HP = 100
BAIL_TICK_MS = 300       # "one tick": samples further apart than this prove nothing
# ...but not across a reshuffle of the player table (user 2026-11-27, "Yes, fix it"): all 6 bail wins vs
# player_5f66c9 that day came right after a player left the world - the game renumbers the slots, and for a
# tick the HP / position read was another player's (1,132 -> 2,119 was the next player over). So the
# character has to be the same one on both ticks, and no bail counts for BAIL_WORLD_HOLD_MS after the
# world list shrinks.
BAIL_WORLD_HOLD_MS = 8000


class FightLog:
    def __init__(self, path: Path | None = PATH):
        self.path = path
        self.opponent = None          # players.PlayerId
        self.started = None           # ms
        self.done = False
        self._last_try = -1e9
        self._last = (None, None)     # (bot hp, their hp) last tick
        self.last_row = None          # the last fight written
        self.bail = None              # how the last "won" came about, when they bailed out (a log line)
        self._forget_them()

    def _forget_them(self) -> None:
        self._their_max, self._hurt, self._last_xy, self._last_t = 0, False, None, None
        self._who = None

    def new_fight(self) -> None:
        """Summoned (or back home): forget the last opponent."""
        self.opponent, self.started, self.done = None, None, False
        self._last = (None, None)
        self._forget_them()

    def pause(self) -> None:
        """Not our fight right now (waiting our turn, watching from the dugout): nothing that happens to
        the player we're looking at is a result of ours. 2026-11-27: with three in the world, 24 of 30
        "WON against" lines that day were rounds the other two fought while he sat in the dugout."""
        self._last = (None, None)
        self.started = None
        self._forget_them()

    def retarget(self) -> None:
        """Fighting a different character now: look them up again."""
        self.opponent = None
        self._last = (None, None)
        self._last_try = -1e9
        self._forget_them()

    def want_lookup(self, now_ms: float) -> bool:
        if self.opponent is not None or now_ms - self._last_try < RETRY_MS:
            return False
        self._last_try = now_ms
        return True

    def set_opponent(self, pid) -> str | None:
        if pid is None or (self.opponent and self.opponent.steam_id == pid.steam_id):
            return None
        self.opponent = pid
        name = pid.steam_name + (f" (character {pid.char_name})" if pid.char_name else "")
        return f"opponent: {name}, {pid.profile}"

    def _bailed(self, last_them, their_hp: int, xy, now_ms: float, who=None,
                world_drop_t: float | None = None) -> str | None:
        """They restored their HP or position instead of losing (see BAIL_*): what happened, or None."""
        last_xy, last_t = self._last_xy, self._last_t
        self._last_xy, self._last_t = xy, now_ms
        last_who, self._who = self._who, who
        if last_them is None:
            return None
        if who is not None and last_who is not None and who != last_who:
            # a different character in the slot than last tick: nothing to compare
            self._their_max, self._hurt = their_hp, False
            return None
        if world_drop_t is not None and 0 <= now_ms - world_drop_t < BAIL_WORLD_HOLD_MS:
            return None                            # (the player table is reshuffling)
        self._their_max = max(self._their_max, last_them, their_hp)
        if last_them - their_hp >= BAIL_REHURT_HP:
            self._hurt = True
        if (self.done or not self._hurt or last_them <= ROUND_OVER_HP or last_t is None
                or now_ms - last_t > BAIL_TICK_MS or last_them > BAIL_HURT_FRAC * self._their_max):
            return None
        if their_hp - last_them >= BAIL_HEAL_HP:
            return f"their HP went from {last_them} to {their_hp} in one tick"
        if xy is not None and last_xy is not None:
            jump = ((xy[0] - last_xy[0]) ** 2 + (xy[1] - last_xy[1]) ** 2) ** 0.5
            if BAIL_JUMP_M <= jump < 500.0:
                return f"at {last_them} HP they moved {jump:.1f} m in one tick"
        return None

    def tick(self, bot_hp: int, their_hp: int, now_ms: float, their_xy=None, who=None,
             world_drop_t: float | None = None) -> str | None:
        """Call every engaged tick. Returns "won"/"lost" once when the fight ends."""
        if self.started is None:
            self.started = now_ms
        last_bot, last_them = self._last
        self._last = (bot_hp, their_hp)
        how = self._bailed(last_them, their_hp, their_xy, now_ms, who, world_drop_t)
        if how and bot_hp > ROUND_OVER_HP:
            self._hurt = False
            self.bail = how
            self._write("won", bot_hp, last_them, now_ms, how="bailed")
            self.started = now_ms              # (they're back up already: the next round starts here)
            return "won"
        if self.done and bot_hp > ROUND_OVER_HP and their_hp > ROUND_OVER_HP:
            # both back up (healed for the next round): a new fight. Was once per summon, so in
            # 1 HP rounds only the first round was ever recorded (2026-11-26).
            self.done, self.started = False, now_ms
        if self.done or last_bot is None:
            return None
        result = None
        if their_hp <= ROUND_OVER_HP < last_them and bot_hp > ROUND_OVER_HP:
            result = "won"
        elif bot_hp <= ROUND_OVER_HP < last_bot:
            result = "lost"
        if result:
            self.done, self._hurt, self.bail = True, False, None
            self._write(result, last_bot if bot_hp <= ROUND_OVER_HP else bot_hp, their_hp, now_ms)
        return result

    def _write(self, result: str, bot_hp: int, their_hp: int, now_ms: float, how: str | None = None) -> None:
        o = self.opponent
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "result": result,
               "steam_id": o.steam_id if o else None, "steam_name": o.steam_name if o else None,
               "char_name": o.char_name if o else None, "profile": o.profile if o else None,
               "bot_hp": bot_hp, "their_hp": their_hp,
               "secs": round((now_ms - (self.started or now_ms)) / 1000, 1)}
        if how:
            row["how"] = how
        self.last_row = row
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")


class Identities:
    """Who's who in this world, by ChrIns address (2026-11-26: with two players in the host world
    the target flipped between them; entity_id is 4294967295 for every player, so it can't tell
    them apart, and every switch left the opponent unnamed until a lookup seconds later - results
    and per-opponent learning went to nobody or the wrong one). The address is per character
    while they're in the world; forget everything on a world change."""

    def __init__(self):
        self.by_ci: dict[int, object] = {}

    def clear(self) -> None:
        self.by_ci.clear()

    def remember(self, ci: int | None, pid) -> None:
        if ci and pid is not None:
            self.by_ci[ci] = pid

    def get(self, ci: int | None):
        return self.by_ci.get(ci) if ci else None


class RoundLog:
    """Every round end in the arena (someone's HP from above 1 to 1 or 0), named, as log lines -
    the scoreboard is built from these (2026-11-26)."""
    BOT = "[BOT]King"

    def __init__(self):
        self.prev: dict = {}

    def reset(self) -> None:
        self.prev = {}

    def watch(self, me_hp: int, people: dict, target, name_of) -> list[str]:
        """people: {slot: (hp, inside the arena walls)}; target: our target's slot; name_of(slot)."""
        cur = {"me": me_hp, **{k: hp for k, (hp, _) in people.items()}}
        lines = []
        for k, hp in cur.items():
            before = self.prev.get(k)
            if before is None or not (before > ROUND_OVER_HP >= hp):
                continue
            if k == "me":
                other = (name_of(target) or "an unidentified player") if target is not None else "nobody in reach"
                lines.append(f"round end: {self.BOT} at {hp} HP - lost to {other}")
            elif not people[k][1]:
                continue                                   # (outside the walls: dugout)
            elif k == target:
                lines.append(f"round end: {name_of(k) or 'an unidentified player'} at {hp} HP - {self.BOT} won")
            else:
                lines.append(f"round end: {name_of(k) or 'an unidentified player'} at {hp} HP (not our fight)")
        self.prev = cur
        return lines

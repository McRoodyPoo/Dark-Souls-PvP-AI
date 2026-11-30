# mctde-Hollow

Self-play PvP bots for Dark Souls: Prepare to Die Edition running the mctde mod.

A hollow starts with nothing in its head. These bots are told the facts of the game, read from the
game's own files, and nothing about how to fight. What wins is learned from rounds won and lost:
against each other, against saved past versions, against partners that play like people, and from
recordings of real fights.

This replaces the rule-by-rule approach of the earlier bot ("King", in the Dark-Souls-PvP-AI fork),
whose 185 hand-written rules made a specialist for one build that never learned from being beaten.
`docs/DESIGN.md` says why and how; `docs/ROADMAP.md` says what works today and what is next.

## What is here

| Part | Where | State |
|---|---|---|
| Game interface: read memory (read-only), virtual pad, steering, recorder | `hollow/game/` | carried over from King, verified in live duels there |
| Game data: state machine (ESD), frame data (TAE), params | `hollow/data/` | tested against mctde 0.88's files |
| Weapon move sheets, damage after defense, builds, reach, tiers, techs | `hollow/data/` | tested; some constants unverified (see DESIGN) |
| Latency filter and mctde-Link ping reader | `hollow/latency.py`, `hollow/link.py` | tested offline; Link reader not yet run against Link |
| Action set and pad driver, observations, reward | `hollow/actions.py`, `obs.py`, `reward.py` | tested |
| Learner, experience store, play loop | `hollow/learn/` | tested; first of two candidate methods |
| League, partners, round-result evaluation, build search | `hollow/league.py`, `partners.py`, `evaluate.py`, `buildsearch.py` | tested |
| Recordings -> rounds for both players | `hollow/recordings.py` | tested on synthetic recordings only |
| Live duel backend | `hollow/live.py` | tested against a fake game only: never run in the game |
| Test duel (not Dark Souls) | `hollow/toy.py` | for exercising the stack without the game |

## Running

```bash
python3 -m venv .venv && .venv/bin/pip install numpy torch pytest      # evdev too, on the game machine
.venv/bin/python -m pytest tests -q                                    # no game needed
export PTDE_DATA="/path/to/your/mctde/DATA"                            # the game's files stay on your disk
.venv/bin/python -m hollow.data.weapons --find murakumo                # ids by name
.venv/bin/python -m hollow.data.weapons 451000                         # a weapon's move sheet
.venv/bin/python -m hollow.data.tiers 125                              # data-only tiers at SL 125
.venv/bin/python -m hollow.data.techs                                  # swap escapes
.venv/bin/python -m hollow.data.esd 1:46                               # a state's transitions
.venv/bin/python -m hollow.recordings recordings/*.jsonl.gz --out runs/recordings.pt
.venv/bin/python scripts/train_toy.py --rounds 300                     # the whole stack on the test duel
```

No game files are in this repository, and none should be committed (`.gitignore`). Recordings hold
other players' Steam names and ids: don't publish them.

## Licence

GPL v2 (`LICENSE`). `hollow/game/offsets.py` and `state.py` derive from metal-crow's
Dark-Souls-PvP-AI; see `NOTICE.md`.

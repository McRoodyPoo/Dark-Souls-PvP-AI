# Roadmap

## Works today (tested without the game; data layer tested on mctde 0.88's files)

- Game-data layer: ESD, TAE and param readers; weapon move sheets; damage after defense per type;
  build legality and build sheets; measured reach; data-only tiers; swap-escape and move-swap tables.
- Latency filter, the opponent's view of us, delay lines; mctde-Link message and frame parsing.
- 33-action set, stamina mask, pad driver; observation vector; round reward.
- Learner (recurrent double Q-learning, imitation step), experience store, play loop.
- League with past versions and partners; win-rate intervals; build population.
- Recordings converter (on synthetic recordings); live backend (against a fake game).
- The whole stack on the test duel: `scripts/train_toy.py`.

## Next, in order

1. **Convert the real recordings** (`python -m hollow.recordings`), check the round cutting and the
   choice labels against a fight the user knows, and report how many rounds and visible choices
   there are per weapon class.
2. **Compare the two learning methods on those recordings** (add the second candidate), and train
   the first imitation bots; add cloned partners to the league.
3. **First live runs** of `hollow/live.py` in the arena: check the facing and stick conventions, the
   pad timing, the round start / end detection in 1 HP mode, and Link's ping feed. Add the script
   that runs one bot per game instance and syncs the league between them.
4. **Measure**: the animation-packet interval (5 or 10 frames), the local delay, whether same-machine
   sessions are relayed.
5. **Self-play** between the mid-roll Murakumo and the flip-roll Chaos Blade with injected, varied
   delay; saved versions; human-like partners; regular rounds against humans.
6. **Build loop** between training blocks, from the seed builds.
7. **Later**: menu equipment changes mid-fight (and the move swap); the video pipeline; naming the
   remaining cancel flags; R2 / running / rolling attacks and swing width in the tiers.

## Needed from the user

| What | Why |
|---|---|
| An empty GitHub repository for this project (the session could not create one), and the choice of name and licence | this folder currently sits on a branch of the Dark-Souls-PvP-AI fork |
| The recordings (pushed, or the folder shared) | steps 1 and 2 |
| How many machines and Steam accounts can run the game, and how a round resets in the arena | sets the pace of everything |
| A pass over `docs/KING_RULES.md` marking each row "always" or "Havel Great Club only" | the always-rules list (`hollow/rules.py`) |
| Armour and rings for the two seed builds | `buildsearch.seeds()` leaves armour empty |
| Defenses of builds met in the arena; a check of the damage curve | `data/defense.py` |
| A ranking of the tier criteria, or 5-10 weapons known to be top neutral picks at 125-135 | `data/tiers.py` weights |
| One short clip of the footage (whose view, is Link's overlay visible) | the video pipeline |
| The path to DSAnimStudio's `TAE.Template.DS1.xml` (`PTDE_TAE_TEMPLATE`) | names for the cancel flags |

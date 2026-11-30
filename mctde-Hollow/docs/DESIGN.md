# Design

Decisions made on 2026-11-30, with the reason for each. Quotes are the user's.

## 1. The principle: facts are given, judgment is learned

Split by who actually knows what:

| What | Comes from | Why |
|---|---|---|
| Facts about the game: options, timings, damage, reach, what a build may be | the game's own files, read by `hollow/data/` | no interpretation step to get wrong |
| What is good: when to roll, press, wait, bait | round results, and players who are good | the previous bot's rules for this were an assistant's reading of the user's descriptions, and kept being wrong |
| What the bot is: stays in the arena, bows, heals only when allowed | the user, as a short list (`hollow/rules.py`) | preferences, not facts; experience can't teach them |
| Plumbing: readers, recorders, trainers, tests | the assistant | needs no Dark Souls judgment |

"Why not just tell the bot about its options?" - it is told. Telling a bot that rolling exists, costs
stamina and has i-frames on these frames is not coaching, any more than a new player reading the
controls. "Roll through this attack" is a rule, and is not given.

## 2. Why not carry on with King

- 185 rules, 56 about kicks and 23 about poise or tanking: a playbook for one build (Havel /
  Mask of the Mother Great Club), not for Dark Souls. A different build makes most of them false.
- 255-269 against everyone else and 36-380 against the user on the build the rules were written for.
- His only learning was a score table over five hand-named responses, graded on a reward that was
  redesigned three times in two days and wiped twice. A session the user set up to teach him the
  Falchion produced three rule rewrites in one day and no learning.
- His roll was a script with a trigger; what was wanted is a choice made every frame from what is in
  front of him.

King's rule file is kept (`docs/KING_RULES.md`) as a checklist of situations the learner must
handle and as the baseline to beat, not as code.

## 3. The game's files

All read from the mctde install (its files differ from vanilla); nothing is kept in the repository.

- **ESD** (`chr/c0000.esd`, `hollow/data/esd.py`): the state machine the game consults every frame.
  Two machines side by side: reactions (stuns, knockdowns, deaths; 225 states) and actions (282).
  Each state has an ordered list of "this input AND this window AND this equipment -> that state".
  Memory's `animation_type` is the action state, so a change of state seen in memory or in a
  recording IS a choice.
  - Movement is not in it: walking and running are handled outside the ESD.
  - 100 reaction states (a00_9000-9491, backstab / throw victims) have no transitions in: the engine
    forces them.
  - mctde added item types 69 and 70 with their own states, and rolls need stamina above 10.
- **TAE** (`chr/c0000.anibnd`, `hollow/data/tae.py`): what happens on which frame of each animation:
  hit windows, cancel windows ("jump tables"), turning disabled. 902 animations borrow another's
  events by reference; those are followed.
- **Params** (`hollow/data/param.py`): weapons, armour, rings, attack rows, upgrade tables, scaling.
- **How a state becomes frame data** (Souls Modding Wiki, checked against King's measurements):
  hand (3000 right, 4000 both, 5000 left) + action (000 R1, 100 kick, 300 R2, 500 running,
  600 jumping, 900 after a roll) is the animation number; the weapon's `spAtkcategory` (override) or
  else `wepmotionCategory` is the TAE file. The animation's hit event carries an attack number that,
  with the weapon's `behaviorVariationId`, picks the damage row.
- **Recovery is per weapon**: TAE event 300 opens a cancel early, scaled by `weaponWeightRate`.
- **Missing costs extra on some weapons**: halberds, axes, hammers, the great scythes, Lucerne and
  Crescent Axe have whiff animations (offsets 040-042) that add 333 ms.

Open: the ESD never names a TAE jump table, so which cancel id gates which input is known only for
the weapon swap (32). The others (4, 11, 16, 22, 26, 29, 31) are exposed as "first opens / all open"
and as raw flags. DSAnimStudio's DS1 template, or the earliest exits seen in recordings, would name
them.

## 4. Options (`hollow/actions.py`)

A fixed list of 33 discrete actions: the game's inputs, not a menu of tactics. Movement in eight
directions relative to the opponent, sprint, four rolls and the backstep, R1, R2, guard (with and
without moving), the left-hand special, kick, jumping attack, two-hand toggle, both d-pad swaps,
the item, lock-on.

- Nothing is hidden for being "not available yet": an input during an animation is buffered, and
  buffering is an option (a stored R1 in a roll is the rolling attack). The only mask is stamina.
- When each window opens is an observation instead.
- A pad driver holds taps for two game frames and releases before a repeat.
- Menu equipment changes (move swaps, armour mid-fight) are not in the set yet (section 10).

## 5. What a bot sees (`hollow/obs.py`)

About a hundred numbers a frame, from memory, not the screen: health, stamina, where each stands
relative to the other's facing, each one's kind of animation and how far in, and from the frame data
the earliest its hit can land, when its active frames end, when it can act again, whether the swap
window is open, and a few unnamed TAE flags (still facts a network can use). Plus the connection's
delay and where the bot is on the opponent's screen.

## 6. Latency (`hollow/latency.py`, `hollow/link.py`)

"Latency ... should just be a filter over literally everything ... not per opponent."

- One live number per connection, kept updated through the fight. Source: mctde-Link's ping over
  its local WebSocket (true ping = RTT / 2, measured on a 1 ms thread), plus a fixed local part.
- Used as a number, never as a table per 10 ms (that would split experience twenty ways); 10 ms
  buckets are for logs and for grouping results.
- Two directions: what we see of them is one way old; when they see what we do is one way more.
- Two instances on one machine still show about 15 ms, probably Steam's relay: that is the floor.
- **The animation-packet spread.** "Hit packets arrive every frame ... animation and movement
  packets ... have a lower tick rate. I think it's either every 5 frames or every 10." A swing can
  start anywhere in one interval, so its hit can land up to one interval before the animation shown
  says. King's hit memory against the TAE: in 20 of 24 animations the earliest hit came 1-5 frames
  before the first active frame, never more in the clean cases, and his block timing varied about
  +-66 ms swing to swing; both fit 5 frames. This does not grow with ping (ping delays both alike)
  and no measurement removes it: i-frames must cover the whole window, and a perfect block is a
  gamble by nature. It is also why ghost strikes work, and why facing can be stale.
- Where the opponent sees us is its own input (our own recent past), because that gap is what the
  wake-up fake-out plays with: "run to their back and then fake out to the other side because the
  latency will have them thinking you were in the original place".
- Training plays at varied delay so a real fight only needs the measurement.

## 7. What counts as doing well (`hollow/reward.py`)

Rounds. +1 for winning, -1 for losing, and a round that runs out the clock is a loss for both (or
two bots learn to stand still). Damage dealt and taken counts early and fades to nothing, because a
few thousand win/loss results is too little to start from. A round ends at 1 HP (mctde's 1 HP mode),
so nobody has to die and be re-summoned.

## 8. Learning (`hollow/learn/`)

- PyTorch. Not FANN: an old library for labelled examples with no reinforcement-learning machinery.
- A small network with a recurrent layer: memory of the last several seconds, so it can notice what
  this opponent is doing in this fight.
- The scarce resource is hours of real fighting, so the method keeps a store of every round and
  learns from it many times (off-policy), favouring recent rounds because old ones against weaker
  opponents go stale. The recordings go into the same store, which is how they give a head start.
- First candidate: recurrent double Q-learning over the discrete actions (`dqn.py`), with a step for
  copying recorded choices (`imitate`). A second candidate (a discrete soft actor-critic) should be
  compared on the converted recordings before either is settled on.
- Decisions can be made every frame; the trainer defaults to every third frame, since fewer
  decisions per round make the round result easier to learn from.

Expected order of learning from a cold start (estimates): walk in and R1 within hours; stamina and
spacing next; rolling at the right moment and punishing recovery in tens of hours; backstabs slowly
(several correct steps in a row, almost never by accident); baits and wake-up games last. R1 spam
against R1 spam is a place two bots can get stuck. Starting from recordings skips most of this.

## 9. Self-play (`hollow/league.py`, `hollow/partners.py`, `hollow/evaluate.py`)

"One bot with a mid-roll Murakumo build, and then another bot with a flip-roll Chaos Blade build ...
over time, they start to figure out what earns them wins."

- Two bots alone chase each other in circles, so each also meets saved past versions (its own and
  its rival's) and partners, by fixed shares (half rival, three tenths past versions, two tenths
  partners).
- Partners that play like people matter: a bot reading state every frame with no reaction delay
  doesn't fall for what people fall for, so tricks that beat humans would never pay in training.
  Partners see late (a human reaction on top of the network delay), and once recordings are
  converted, partners cloned from real players join.
- Humans are the test, and can't be skipped: about 100 rounds to know a win rate within 10 points,
  about 400 for 5. The user is the benchmark.
- Every comparison (a version, a build, a setting) is by round results with its interval.
- Honest expectation: better than most players within hundreds of hours is likely; better than the
  best is open. Throughput decides the pace: how many game instances run at once, and how fast a
  round resets.

## 10. Builds (`hollow/data/builds.py`, `hollow/buildsearch.py`, `hollow/data/tiers.py`)

"What if ... I start the bots off as naked and just tell them equipping or switching armor is an
option?" They would find that armour beats naked within hours and almost nothing else, because a
loadout gets one noisy result per round and a build is only as good as the bot's skill with it. So:

- Two loops. Inside, a bot fights with a fixed build long enough to learn it. Outside, between
  training blocks, builds are changed and kept or dropped on round results (a small population).
- The outer loop gets facts, not answers: only legal builds at the level (stat budget, weapon
  requirements with two-handed STR x1.5, equip load and the roll it gives), candidates from the
  data, and random changes.
- Equipment changes happen between rounds. The mid-fight menu comes later, once they fight
  competently; it is also where the move swap lives.
- `tiers.py` is a first sorting from data alone, shaped by the user's corrections: a stat budget
  ("Grant cannot fit in a 125-135 build"), damage after defense per type ("split damage is bad"),
  neutral and backstab as separate lists ("Great club is a backstab stick"), time open after a miss
  ("Halberds all have a whiff animation"), crystal kept in. Its weights are a choice and its reach
  is straight-ahead only, so its spear-heavy top is not a finding.

## 11. Experience, by source

1. **Recordings from memory** (`hollow/recordings.py`): exact, and each fight holds two teachers.
   Each frame becomes what the player could see, what they chose (state changes; movement from
   positions) and how the round went. The user's own play is the most valuable part.
2. **Self-play in the live game** (`hollow/live.py`): unlimited but real-time.
3. **Video** (later): hundreds of gigabytes of footage. Record screen and memory together to get
   labelled frames for free, train a reader from frame to state, run it over the footage, and feed
   the result into the same store. Good for "what did they choose here", not for frame-exact
   timing. mctde-Link's overlay printing HP and ping on screen makes it easier.

Not used: training against the game's enemies (decided against, 2026-11-30).

## 12. Techniques the files show (`hollow/data/techs.py`)

Not tested in game.

- **Swap escapes**: every hit reaction can be left through a weapon change that waits only on the
  swap window. Where TAE opens it early it gains: medium stun 33-67 ms (1.0 s early), long stun one
  frame at 367 ms (1.07 s), front knockback one frame at 1,533 ms (1.9 s), kick stun one frame at
  1,000 ms (5 frames). The d-pad swaps are in the action set and the open window is an observation,
  so this is learnable without being told.
- **Move swap**: a stored attack starts by itself, a menu equip never touches the state machine,
  and the hit looks up its numbers under whatever is in hand on the hit frame: weapon A's motion
  with weapon B's damage, stun and hitbox. `techs.move_swap(a, b)` lists what each stored attack
  becomes and how long there is to swap. Needs the menu, so it waits for section 10's later step.
- **Estus**: the start is fully committed; a second sip chains from the sip or the end with no
  window (1.43 s against about 6.4 s from idle).

## 13. What is not Dark Souls

`hollow/toy.py` is a test duel: a few lines of geometry with the same network picture, so the
learning stack can be run and compared without the game. Nothing learned in it carries over.

## 14. Unverified

| Item | Where | How to settle |
|---|---|---|
| Damage-after-defense curve (from memory) | `data/defense.py` | the TL.net article, or hits in game |
| Reference opponents' defenses (estimates) | `data/defense.py` | defenses of builds met in the arena |
| Equip load = 40 + END, roll thresholds 25% / 50%, Deprived 11s at level 6 | `data/builds.py` | in game |
| Animation packets every 5 frames (or 10) | `latency.py` | recordings, or packet counts in Link |
| Local delay 50 ms; LAN floor relayed or not | `latency.py` | one measurement; a log line in Link |
| Which cancel id gates which input (except 32) | `data/esd.py` | DSAnimStudio template, or recordings |
| Jump table 8 = i-frames | `frames.py` | in game |
| Link WebSocket reader; live backend | `link.py`, `live.py` | first run on the game machine |
| Reach measured in vanilla, straight ahead | `data/reach.csv` | re-measure in mctde if moves differ |

# Notice

mctde-Hollow is a new project, not a fork: its decision-making shares nothing with
[metal-crow/Dark-Souls-PvP-AI](https://github.com/metal-crow/Dark-Souls-PvP-AI) (GPL v2,
Copyright (c) 2015 Giovanni Frank Crisanti) or with the Python port of it that preceded this.

Two files carry his reverse-engineering and are derivative works, which is why this project is
distributed under the GNU General Public License, version 2 (`LICENSE`):

- `hollow/game/offsets.py`: the pointer chains to the characters' and camera's memory;
- `hollow/game/state.py`: reads those chains.

The rest of `hollow/game/` (memory reading through `/proc`, the uinput pad, the real-pad passthrough
and handoff, steering, the recorder) was written for the Linux port and carried over unchanged.
To distribute under another licence, those two files would have to be rewritten independently.

Other sources:

- Souls Modding Wiki (soulsmodding.com): the ESD format notes, the c0000.esd state list, the attack
  animation schema, the weapon motion category list, the stun and damage level table, and TAE event
  300; names taken from it are marked "(wiki)" in `hollow/data/esd.py`.
- `data/reach.csv`: the community sheet "Effective Weapon Ranges"
  (https://docs.google.com/spreadsheets/d/1efEAz6ofer9W-kNd4g1k9Uqt8bBEHrSVWgN4paznSAc).
- The damage curve in `hollow/data/defense.py` is Treehead's community approximation
  ("Dark Souls Stats I: Damage Formula and Analysis", TL.net), written from memory and unverified.
- `docs/KING_RULES.md`: the previous bot's rule file, the user's words with the tests that enforced
  them.

Dark Souls is FromSoftware's and Bandai Namco's. No game files are included.

"""What counts as doing well: winning rounds.

King's learner was graded on short windows of damage or backstabs, the grading was redesigned three
times and it never settled. Here the score is the round:

  * +1 for winning the round, -1 for losing it;
  * a round that runs out the clock is a loss for BOTH, or two bots can learn to stand still;
  * early in training, damage dealt and taken also counts (as a share of max HP), because a few
    thousand win/loss results is too little to start from; that share fades to nothing as rounds
    accumulate, leaving pure wins.

A round ends when either side reaches ROUND_OVER_HP: in mctde's arena a player at 1 HP has lost the
round (the 1 HP mode King's fight log already keyed on), so nobody has to die and be re-summoned.
"""
from __future__ import annotations

from dataclasses import dataclass

ROUND_OVER_HP = 1.0
WIN, LOSS = 1.0, -1.0


@dataclass
class Reward:
    damage_weight_start: float = 1.0     # how much a full health bar of damage is worth at the start...
    fade_rounds: int = 3000              # ...fading linearly to 0 over this many rounds
    rounds: int = 0

    @property
    def damage_weight(self) -> float:
        return self.damage_weight_start * max(0.0, 1.0 - self.rounds / max(1, self.fade_rounds))

    def step(self, my_hp_before: float, my_hp: float, foe_hp_before: float, foe_hp: float, my_max: float,
             foe_max: float) -> float:
        """Reward for one tick that didn't end the round. Healing isn't negative damage."""
        dealt = max(0.0, foe_hp_before - foe_hp) / max(1.0, foe_max)
        taken = max(0.0, my_hp_before - my_hp) / max(1.0, my_max)
        return self.damage_weight * (dealt - taken)

    def end(self, my_hp: float, foe_hp: float, timed_out: bool) -> float:
        """Reward for the tick that ended the round, and count the round."""
        self.rounds += 1
        if timed_out:
            return LOSS
        if my_hp <= ROUND_OVER_HP and foe_hp <= ROUND_OVER_HP:
            return 0.0                                   # a trade that drops both: nobody's round
        return LOSS if my_hp <= ROUND_OVER_HP else WIN


def round_over(my_hp: float, foe_hp: float) -> bool:
    return my_hp <= ROUND_OVER_HP or foe_hp <= ROUND_OVER_HP

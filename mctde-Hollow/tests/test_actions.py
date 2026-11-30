"""The action set, its stamina mask, stick directions and the pad driver's press timing."""
from hollow import actions as A


def test_the_set_is_the_games_inputs():
    names = [a.name for a in A.ACTIONS]
    assert len(names) == len(set(names)) == A.N
    for must in ("stand", "move_toward", "move_away_left", "sprint_toward", "roll_left", "backstep", "r1", "r2", "kick",
                 "jump_attack", "guard", "guard_away", "left_special", "two_hand", "swap_left", "swap_right", "item", "lock"):
        assert must in A.INDEX, must


def test_only_stamina_masks_and_rolls_need_more_than_ten():
    """c0000.esd: rolls and backsteps check stamina > 10; buffering means nothing else is hidden."""
    full, low, none = A.mask(100), A.mask(10), A.mask(0)
    assert all(full) and all(A.mask(None))
    assert not low[A.INDEX["roll_toward"]] and not low[A.INDEX["backstep"]] and low[A.INDEX["r1"]]
    assert not none[A.INDEX["r1"]] and not none[A.INDEX["sprint_left"]]
    for free in ("stand", "move_toward", "guard", "swap_left", "two_hand", "item", "lock"):
        assert none[A.INDEX[free]], free


def test_stick_points_relative_to_the_opponent():
    up = A.stick(0.0, bearing_to_opponent=0.0)           # opponent straight ahead of the camera
    assert up[0] == A.MIDDLE and up[1] < 100
    right = A.stick(90.0, 0.0)
    assert right[0] > 32000 and abs(right[1] - A.MIDDLE) < 5
    away = A.stick(180.0, 0.0)
    assert away[1] > 32000
    assert A.stick(None, 1.0) == (A.MIDDLE, A.MIDDLE)
    # opponent to the camera's right: "toward" is stick right; a mirrored calibration flips it
    assert A.stick(0.0, 1.5708)[0] > 32000 and A.stick(0.0, 1.5708, sign=-1.0)[0] < 100


def test_taps_are_held_two_frames_then_released_before_pressing_again():
    d = A.PadDriver()
    r1 = A.ACTIONS[A.INDEX["r1"]]
    frames = [bool(d.step(r1).buttons & A.R1) for _ in range(7)]
    assert frames == [True, True, False, True, True, False, True]
    d = A.PadDriver()
    stand = A.ACTIONS[A.INDEX["stand"]]
    seq = [d.step(a) for a in (r1, stand, stand, stand)]
    assert [bool(s.buttons & A.R1) for s in seq] == [True, True, False, False]   # held 2 frames even if we move on


def test_held_buttons_follow_the_action_and_kick_is_forward_plus_r1():
    d = A.PadDriver()
    guard, stand = A.ACTIONS[A.INDEX["guard"]], A.ACTIONS[A.INDEX["stand"]]
    assert d.step(guard).buttons & A.L1 and d.step(guard).buttons & A.L1 and not d.step(stand).buttons & A.L1
    k = d.step(A.ACTIONS[A.INDEX["kick"]], bearing_to_opponent=0.0)
    assert k.buttons & A.R1 and k.ly < 100                # stick forward and R1 on the same frame
    s = d.step(A.ACTIONS[A.INDEX["swap_left"]])
    assert s.hat == A.DLEFT and d.step(stand).hat == A.DLEFT and d.step(stand).hat == A.DCENTER


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

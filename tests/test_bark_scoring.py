"""Turning YAMNet's per-window scores into a bark verdict.

YAMNet scores the capture in windows of about one second each. These tests
build those score arrays by hand (15 windows x 521 classes, the size of a
real ~15 s camera capture).
"""

import numpy as np
import pytest

from yamnet_classify import score_clip

ANIMAL, DOMESTIC_ANIMAL, DOG, BARK, SILENCE = 67, 68, 69, 70, 494


def clip(windows=15):
    scores = np.zeros((windows, 521), dtype=np.float32)
    scores[:, SILENCE] = 0.9
    return scores


def test_two_seconds_of_barking_in_a_quiet_clip_is_a_bark():
    # Averaging over the whole clip diluted this to (0.6 + 0.6) / 15 = 0.08,
    # and it was logged as Other Sound.
    scores = clip()
    scores[3:5, SILENCE], scores[3:5, BARK] = 0.2, 0.6

    is_dog, _, _, dog_confidence, dog_windows = score_clip(scores)

    assert is_dog
    assert dog_confidence == pytest.approx(0.6)
    assert dog_windows == 2


def test_generic_dog_class_counts_as_a_dog_sound():
    scores = clip()
    scores[5, DOG] = 0.5
    scores[9, DOG] = 0.5

    is_dog, _, _, _, _ = score_clip(scores)

    assert is_dog


def test_one_strong_window_alone_is_not_a_bark():
    # Pig, cat and rooster calls in labelled test sets spike a single window
    # of the dog classes as high as 0.96; barking spans several windows.
    scores = clip()
    scores[7, DOG] = 0.96

    is_dog, _, _, dog_confidence, dog_windows = score_clip(scores)

    assert not is_dog
    assert dog_confidence == pytest.approx(0.96)
    assert dog_windows == 1


def test_weak_dog_scores_across_windows_are_not_a_bark():
    # 0.33 in a window is where crows, cows and sneezes topped out.
    scores = clip()
    scores[2:6, BARK] = 0.33

    is_dog, _, _, _, dog_windows = score_clip(scores)

    assert not is_dog
    assert dog_windows == 0


def test_non_dog_animal_sounds_are_not_a_bark():
    scores = clip()
    scores[2:5, ANIMAL] = 0.8
    scores[2:5, DOMESTIC_ANIMAL] = 0.6

    is_dog, _, _, dog_confidence, _ = score_clip(scores)

    assert not is_dog
    assert dog_confidence == pytest.approx(0.0)


def test_top_class_is_the_strongest_sound_over_the_whole_clip():
    scores = clip()
    scores[3, SILENCE], scores[3, BARK] = 0.2, 0.6

    _, top_index, top_confidence, _, _ = score_clip(scores)

    assert top_index == SILENCE
    assert top_confidence == pytest.approx((0.9 * 14 + 0.2) / 15)

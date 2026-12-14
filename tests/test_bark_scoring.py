"""Turning YAMNet's per-window scores into a bark verdict.

YAMNet scores each 0.975 s window of the 8 s clip separately. These tests
build those score arrays by hand (8 windows x 521 classes).
"""

import numpy as np
import pytest

from yamnet_classify import score_clip

ANIMAL, DOMESTIC_ANIMAL, DOG, BARK, SILENCE = 67, 68, 69, 70, 494


def clip(windows=8):
    scores = np.zeros((windows, 521), dtype=np.float32)
    scores[:, SILENCE] = 0.9
    return scores


def test_bark_in_one_window_of_eight_is_detected():
    # A bark that ends a second into the capture: averaging over all eight
    # windows diluted this to 0.6 / 8 = 0.075 and logged it as Other Sound.
    scores = clip()
    scores[3, SILENCE], scores[3, BARK] = 0.2, 0.6

    is_dog, _, _, dog_confidence = score_clip(scores)

    assert is_dog
    assert dog_confidence == pytest.approx(0.6)


def test_generic_dog_class_counts_as_a_dog_sound():
    scores = clip()
    scores[5, DOG] = 0.5

    is_dog, _, _, dog_confidence = score_clip(scores)

    assert is_dog
    assert dog_confidence == pytest.approx(0.5)


def test_faint_dog_scores_are_not_a_bark():
    scores = clip()
    scores[:, BARK] = 0.1
    scores[:, DOG] = 0.1

    is_dog, _, _, _ = score_clip(scores)

    assert not is_dog


def test_non_dog_animal_sounds_are_not_a_bark():
    scores = clip()
    scores[2, ANIMAL] = 0.8
    scores[2, DOMESTIC_ANIMAL] = 0.6

    is_dog, _, _, dog_confidence = score_clip(scores)

    assert not is_dog
    assert dog_confidence == pytest.approx(0.0)


def test_top_class_is_the_strongest_sound_over_the_whole_clip():
    scores = clip()
    scores[3, SILENCE], scores[3, BARK] = 0.2, 0.6

    _, top_index, top_confidence, _ = score_clip(scores)

    assert top_index == SILENCE
    assert top_confidence == pytest.approx((0.9 * 7 + 0.2) / 8)

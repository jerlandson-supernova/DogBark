"""Runs the real YAMNet model end to end on WAV files.

Needs yamnet.tflite, which is not committed (the Dockerfile downloads it).
Fetch it into the repo root to run these tests:

    curl -o yamnet.tflite https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite

To check the classifier against real recordings, point BARK_CLIPS_DIR at a
folder of WAV clips that are known barks (for example ones downloaded from
the Audio URL column); every one must still classify as a bark.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

import yamnet_classify

REPO = Path(__file__).resolve().parent.parent
MODEL = Path(os.environ.get("YAMNET_MODEL_PATH", REPO / "yamnet.tflite"))

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason=f"YAMNet model not found at {MODEL}")


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(yamnet_classify, "MODEL_PATH", str(MODEL))
    monkeypatch.setattr(yamnet_classify, "CLASS_MAP_PATH", str(REPO / "yamnet_class_map.csv"))
    monkeypatch.setattr(yamnet_classify, "_interpreter", None)
    monkeypatch.setattr(yamnet_classify, "_class_names", None)


def test_eight_seconds_of_silence_is_not_a_bark(model, tmp_path):
    wav = tmp_path / "silence.wav"
    wavfile.write(wav, 16000, np.zeros(8 * 16000, dtype=np.int16))

    is_dog, top_class, _, dog_confidence, _ = yamnet_classify.is_dog_barking(str(wav))

    assert not is_dog
    assert top_class == "Silence"
    assert dog_confidence < 0.05


def test_stereo_44khz_capture_is_classified(model, tmp_path):
    wav = tmp_path / "stereo.wav"
    wavfile.write(wav, 44100, np.zeros((3 * 44100, 2), dtype=np.int16))

    is_dog, top_class, _, _, _ = yamnet_classify.is_dog_barking(str(wav))

    assert not is_dog
    assert top_class == "Silence"


BARK_CLIPS = sorted(Path(os.environ["BARK_CLIPS_DIR"]).glob("*.wav")) if os.environ.get("BARK_CLIPS_DIR") else []


@pytest.mark.skipif(not BARK_CLIPS, reason="BARK_CLIPS_DIR not set")
@pytest.mark.parametrize("wav", BARK_CLIPS, ids=lambda p: p.name)
def test_known_bark_recording_is_a_bark(model, wav):
    is_dog, top_class, _, dog_confidence, dog_windows = yamnet_classify.is_dog_barking(str(wav))

    assert is_dog, f"top={top_class} dog_score={dog_confidence:.2f} dog_windows={dog_windows}"

"""
Parakeet on Intel's NPU (Intel AI Boost), through OpenVINO.

Used when the device is "npu" and the model is Parakeet. Only the encoder,
nearly all of the work, runs on the NPU: the audio's features and the
decoder stay on the processor in onnx-asr, so Your Words and the alphabet
hold work as they do there. On a Core Ultra X7 358H it transcribed 21 s of
German in 0.48 s against 2.72 s on the processor, word for word the same.

The NPU's compiler takes only fixed shapes, so the encoder is compiled for
30 s of audio and every recording is padded to that. A 3 s clip took 0.19 s
padded to 30 s and 0.13 s to 10 s, too little for a second compiled copy of
1.2 GB. A longer dictation goes in pieces cut at quiet moments, as Parakeet
on the graphics card does (parakeet_gpu.py).

Compiling takes one to two minutes the first time and about 13 s from
OpenVINO's cache after that, so it runs on a thread of its own while the
processor's encoder takes the dictations. Once it's done, the NPU's takes
over and the processor's is let go; if the NPU fails or doesn't answer,
the processor's is loaded again for the rest of the session.
"""
import os
import threading
import time

import numpy as np

from . import npu_runtime
from .audio_pieces import cut_points
from .logger import setup_logger
from .parakeet_engine import ParakeetModel

logger = setup_logger(__name__)

SAMPLE_RATE = 16000
MAX_PIECE_S = 30
MIN_PIECE_S = 20           # a long dictation is cut at its quietest moment after this
# onnx-asr's features: 128 per 10 ms frame, and one more frame, so 30 s is 3001.
FEATURES = 128
PIECE_FRAMES = MAX_PIECE_S * 100 + 1
ENCODER_FILE = "encoder-model.int8.onnx"
# 30 s takes about 0.2 s on the NPU; one that hasn't answered in this long
# won't, and the dictation goes to the processor.
ANSWER_TIMEOUT_MS = 15_000


class NpuFailed(RuntimeError):
    """The NPU didn't take or didn't answer a request."""


class NpuEncoder:
    """Takes the place of onnx-asr's encoder session (its run()) with the
    encoder compiled for the NPU, padding the features to its fixed length."""

    def __init__(self, compiled):
        self._request = compiled.create_infer_request()
        self._outputs = (compiled.output("outputs"), compiled.output("encoded_lengths"))

    def run(self, _names, feeds):
        """onnx-asr's call: the encoder's outputs and their lengths for the
        features of one recording, no longer than PIECE_FRAMES."""
        features = feeds["audio_signal"]
        frames = features.shape[2]
        if frames > PIECE_FRAMES:
            raise NpuFailed(f"{frames} frames is more than the compiled {PIECE_FRAMES}")
        padded = np.zeros((1, FEATURES, PIECE_FRAMES), np.float32)
        padded[:, :, :frames] = features
        self._request.start_async({"audio_signal": padded, "length": feeds["length"]})
        if not self._request.wait_for(ANSWER_TIMEOUT_MS):
            raise NpuFailed(f"the NPU didn't answer within {ANSWER_TIMEOUT_MS // 1000} s")
        return [self._request.get_tensor(output).data.copy() for output in self._outputs]


def compile_encoder(model_dir):
    """The encoder in *model_dir* compiled for the NPU, from OpenVINO's cache
    when it's there. Its constants are folded first: at a fixed length,
    OpenVINO's own compile stops on this model with "m_element_type.is_static()"."""
    openvino, core = npu_runtime.load_openvino()
    model = core.read_model(os.path.join(model_dir, ENCODER_FILE))
    model.reshape({"audio_signal": [1, FEATURES, PIECE_FRAMES], "length": [1]})
    manager = openvino.passes.Manager()
    manager.register_pass(openvino.passes.ConstantFolding())
    manager.run_passes(model)
    return NpuEncoder(core.compile_model(model, "NPU", {
        "CACHE_DIR": npu_runtime.cache_folder(), "PERFORMANCE_HINT": "LATENCY"}))


class ParakeetNpuModel:
    """Parakeet on the processor (a loaded ParakeetModel) that moves its
    encoder to the NPU once it's compiled there (move_to_npu); until then,
    and for good once the NPU fails, the processor's encoder does the work.
    Offers recognize(), set_words() and set_languages(), as ParakeetModel."""

    def __init__(self, processor_model, model_dir):
        self._parakeet = processor_model
        self._dir = model_dir
        self._on_ready = self._on_lost = None
        self._on_npu = False
        self._closed = False
        # Held for a whole dictation, so the encoder isn't swapped under it.
        self._lock = threading.Lock()

    @property
    def on_npu(self) -> bool:
        return self._on_npu

    @property
    def held_back_text(self) -> str:
        """What the alphabet hold held back (ParakeetModel.recognize)."""
        return self._parakeet.held_back_text

    def set_words(self, words) -> None:
        self._parakeet.set_words(words)

    def set_languages(self, languages) -> None:
        self._parakeet.set_languages(languages)

    def _asr(self):
        """onnx-asr's model inside, whose encoder is swapped."""
        return self._parakeet._model.asr

    def move_to_npu(self, on_ready=None, on_lost=None):
        """Compile the encoder for the NPU on a thread of its own. *on_ready*
        is called when the NPU takes over, *on_lost* when it can't (the
        compile failed) or stops (a dictation failed on it): Parakeet is on
        the processor from then on. Both are called outside the lock."""
        self._on_ready, self._on_lost = on_ready, on_lost
        threading.Thread(target=self._compile, name="parakeet-npu", daemon=True).start()

    def _compile(self):
        """Compile the encoder for the NPU, then put it in the processor's place."""
        started = time.monotonic()
        try:
            encoder = compile_encoder(self._dir)
        except (RuntimeError, OSError) as e:
            logger.warning(f"Parakeet can't run on the NPU: {e}; it stays on the processor")
            _call(self._on_lost)
            return
        with self._lock:
            if self._closed:
                return
            # The processor's encoder session goes with it, about 650 MB.
            self._asr()._encoder = encoder
            self._on_npu = True
        logger.info(f"Parakeet moved to the NPU, {time.monotonic() - started:.0f} s after loading")
        _call(self._on_ready)

    def recognize(self, audio_f32) -> str:
        """The text of 16 kHz mono float32 audio: on the NPU in pieces of up
        to MAX_PIECE_S, or on the processor, there for good once the NPU fails."""
        with self._lock:
            if not self._on_npu:
                return self._parakeet.recognize(audio_f32)
            try:
                return self._recognize_pieces(audio_f32)
            except RuntimeError as e:
                logger.warning(f"Parakeet failed on the NPU: {e}; "
                               "moving it to the processor for the rest of this session")
            # Should the processor's encoder not load, this dictation fails and
            # the next one tries the NPU again.
            self._asr()._encoder = ParakeetModel(self._dir)._model.asr._encoder
            self._on_npu = False
            text = self._parakeet.recognize(audio_f32)
        _call(self._on_lost)
        return text

    def _recognize_pieces(self, audio_f32):
        """recognize() on the NPU, a piece at a time; held_back_text is all
        the pieces' together."""
        texts, held = [], []
        for start, end in cut_points(audio_f32, SAMPLE_RATE, MIN_PIECE_S, MAX_PIECE_S):
            texts.append(self._parakeet.recognize(audio_f32[start:end]))
            held.append(self._parakeet.held_back_text)
        self._parakeet.held_back_text = "".join(held)
        return " ".join(text for text in texts if text)

    def close(self):
        """Power Saving lets the model go: a compile still running is dropped."""
        with self._lock:
            self._closed = True


def _call(callback):
    if callback is not None:
        callback()

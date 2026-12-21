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

Compiling takes one to two minutes, so it is done once and the compiled
copy saved: a later start loads that onto the NPU in about a second, where
OpenVINO's own cache took 13 s to read and fold the model before it could
look. Either way it runs on a thread of its own while the processor's
encoder takes the dictations. Then the NPU's takes over and the
processor's is let go; if the NPU fails or doesn't answer, the processor's
is loaded again for the rest of the session.
"""
import contextlib
import os
import threading
import time

import numpy as np

from . import npu_runtime
from .audio_pieces import cut_points
from .download_utils import remove_tree
from .i18n import tr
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
    encoder compiled for the NPU, padding the features to its fixed length.
    *saved* is the mapped file it was loaded from: imported as shared memory,
    the NPU may read it for as long as the encoder is in use."""

    def __init__(self, compiled, saved=None):
        self._saved = saved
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
            self._request.cancel()      # or the next dictation finds it still busy
            raise NpuFailed(f"the NPU didn't answer within {ANSWER_TIMEOUT_MS // 1000} s")
        return [self._request.get_tensor(output).data.copy() for output in self._outputs]


def load_encoder(model_dir):
    """The encoder in *model_dir* on the NPU: the copy compiled at an earlier
    start, or compiled now and saved for the next one. A saved copy the NPU
    won't take (a firmware update, another computer's) is compiled again."""
    openvino, core = npu_runtime.load_openvino()
    path = _compiled_path(model_dir)
    if os.path.isfile(path):
        try:
            # Copy-on-write: import_model refuses a read-only buffer, and
            # reading the 1.2 GB first would hold it in memory twice.
            saved = np.memmap(path, dtype=np.uint8, mode="c")
            encoder = NpuEncoder(core.import_model(openvino.Tensor(saved, shared_memory=True),
                                                   "NPU"), saved)
            logger.info("Parakeet's compiled copy loaded onto the NPU")
            return encoder
        except (RuntimeError, ValueError) as e:
            logger.warning(f"The NPU wouldn't take Parakeet's compiled copy ({e}); compiling again")
    compiled = _compile(openvino, core, model_dir)
    _save(compiled, path)
    return NpuEncoder(compiled)


def _compiled_path(model_dir):
    """Where the compiled copy of *model_dir*'s encoder is kept. Its name says
    what it was compiled from: the length, the encoder (Parakeet Ultra's and
    the original v3's differ in size), OpenVINO and the NPU's compiler."""
    size = os.path.getsize(os.path.join(model_dir, ENCODER_FILE))
    return os.path.join(npu_runtime.cache_folder(),
                        f"parakeet-{PIECE_FRAMES}-{size}-openvino-{npu_runtime.OPENVINO_VERSION}"
                        f"-npu-{npu_runtime.DRIVER_VERSION}.blob")


def _compile(openvino, core, model_dir):
    """The encoder compiled for the NPU. Its constants are folded first: at a
    fixed length, OpenVINO's own compile stops on this model with
    "m_element_type.is_static()"."""
    started = time.monotonic()
    model = core.read_model(os.path.join(model_dir, ENCODER_FILE))
    model.reshape({"audio_signal": [1, FEATURES, PIECE_FRAMES], "length": [1]})
    manager = openvino.passes.Manager()
    manager.register_pass(openvino.passes.ConstantFolding())
    manager.run_passes(model)
    compiled = core.compile_model(model, "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    logger.info(f"Parakeet compiled for the NPU in {time.monotonic() - started:.0f} s")
    return compiled


def _save(compiled, path):
    """Keep *compiled* at *path* for the next start, and nothing else in its
    folder: an earlier pin's copy, OpenVINO's cache from before, a save cut
    off part-way. One that can't be saved (a full disk) is compiled again
    next time."""
    folder = os.path.dirname(path)
    partial = f"{path}.{os.getpid()}.part"
    try:
        os.makedirs(folder, exist_ok=True)
        with open(partial, "wb") as out:
            out.write(compiled.export_model().getbuffer())
        os.replace(partial, path)
    except OSError as e:
        logger.warning(f"Couldn't keep Parakeet's compiled copy for the NPU: {e}")
        with contextlib.suppress(OSError):
            os.remove(partial)
        return
    try:
        for entry in os.scandir(folder):
            if entry.path == path:
                continue
            if entry.is_dir(follow_symlinks=False):
                remove_tree(entry.path)
            else:
                os.remove(entry.path)
    except OSError as e:        # only space taken: the NPU is ready all the same
        logger.warning(f"Couldn't remove an earlier compiled copy for the NPU: {e}")


class ParakeetNpuModel:
    """Parakeet on the processor (a loaded ParakeetModel) that moves its
    encoder to the NPU once it's compiled there (move_to_npu); until then,
    and for good once the NPU fails, the processor's encoder does the work.
    With *fallback()* False (the npu_fallback setting), a dictation the NPU
    fails fails instead, and the next one tries the NPU again. Offers
    recognize(), set_words() and set_languages(), as ParakeetModel."""

    def __init__(self, processor_model, model_dir, fallback=lambda: True):
        self._parakeet = processor_model
        self._dir = model_dir
        self._fallback = fallback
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
        """Load the encoder onto the NPU on a thread of its own. *on_ready*
        is called when the NPU takes over, *on_lost* when it can't (the
        compile failed) or stops (a dictation failed on it): Parakeet is on
        the processor from then on. Both are called outside the lock."""
        self._on_ready, self._on_lost = on_ready, on_lost
        threading.Thread(target=self._move, name="parakeet-npu", daemon=True).start()

    def _move(self):
        """Load the encoder onto the NPU, then put it in the processor's place."""
        started = time.monotonic()
        try:
            encoder = load_encoder(self._dir)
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
                if not self._fallback():
                    logger.warning(f"Parakeet failed on the NPU: {e}; not on the processor, "
                                   "as set")
                    raise RuntimeError(tr("Parakeet failed on the NPU. If it keeps happening, "
                                          "choose Restart Service in the TuxTalk menu.")) from e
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

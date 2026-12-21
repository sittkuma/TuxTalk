"""Parakeet on Intel's NPU (parakeet_npu.py): the processor dictates until
the NPU's encoder is compiled, a long dictation goes to it in pieces, and a
failure moves Parakeet back to the processor. onnx-asr and OpenVINO are
stand-ins here; the encoder that comes back is what the tests watch."""
import io
import os
import threading
import types

import numpy as np
import pytest

from tuxtalk import config, engine, model_helper, npu_runtime, parakeet_npu

SECOND = parakeet_npu.SAMPLE_RATE


class Encoder:
    """An encoder session, named for where it runs, noting each piece it's
    given (in seconds); *fails* makes it fail as a broken NPU would."""

    def __init__(self, where, fails=False):
        self.where, self.fails, self.pieces = where, fails, []

    def run(self, _names, feeds):
        if self.fails:
            raise RuntimeError("the NPU stopped")
        self.pieces.append(len(feeds) / SECOND)
        return self.where


class Parakeet:
    """ParakeetModel as parakeet_npu sees it: onnx-asr's model inside, whose
    encoder writes "<where it ran>" for each recording."""

    def __init__(self, encoder=None):
        self._model = types.SimpleNamespace(asr=types.SimpleNamespace(
            _encoder=encoder or Encoder("processor")))
        self.held_back_text = ""
        self.words = self.languages = None

    def recognize(self, audio):
        self.held_back_text = "Ж"
        return self._model.asr._encoder.run(["outputs"], audio)

    def set_words(self, words):
        self.words = words

    def set_languages(self, languages):
        self.languages = languages


@pytest.fixture
def npu(monkeypatch):
    """The NPU's encoder, as load_encoder hands it over."""
    encoder = Encoder("NPU")
    monkeypatch.setattr(parakeet_npu, "load_encoder", lambda model_dir: encoder)
    return encoder


def _moved(model):
    """*model* once its move to the NPU is done; (ready, lost) counts."""
    told = {"ready": 0, "lost": 0}
    model._on_ready = lambda: told.__setitem__("ready", told["ready"] + 1)
    model._on_lost = lambda: told.__setitem__("lost", told["lost"] + 1)
    model._move()
    return told


def test_dictations_stay_on_the_processor_until_the_npu_is_ready(npu):
    model = parakeet_npu.ParakeetNpuModel(Parakeet(), "/model")
    assert model.recognize(np.zeros(3 * SECOND)) == "processor"
    told = _moved(model)
    assert told == {"ready": 1, "lost": 0} and model.on_npu
    assert model.recognize(np.zeros(3 * SECOND)) == "NPU"


def test_a_long_dictation_goes_to_the_npu_in_pieces_it_was_compiled_for(npu):
    model = parakeet_npu.ParakeetNpuModel(Parakeet(), "/model")
    _moved(model)
    text = model.recognize(np.zeros(75 * SECOND))
    assert sum(npu.pieces) == 75 and max(npu.pieces) <= parakeet_npu.MAX_PIECE_S
    assert text == " ".join(["NPU"] * len(npu.pieces))


def test_what_the_alphabet_hold_held_back_is_every_pieces_not_the_last_ones(npu):
    parakeet = Parakeet()
    model = parakeet_npu.ParakeetNpuModel(parakeet, "/model")
    _moved(model)
    model.recognize(np.zeros(75 * SECOND))
    assert len(npu.pieces) > 1 and model.held_back_text == "Ж" * len(npu.pieces)


def test_your_words_and_languages_reach_parakeet():
    parakeet = Parakeet()
    model = parakeet_npu.ParakeetNpuModel(parakeet, "/model")
    model.set_words(["TuxTalk"])
    model.set_languages(["de"])
    assert parakeet.words == ["TuxTalk"] and parakeet.languages == ["de"]


def test_a_compile_that_fails_leaves_parakeet_on_the_processor(monkeypatch):
    def fails(model_dir):
        raise RuntimeError("Compilation failed: ZE_RESULT_ERROR_UNSUPPORTED_FEATURE")
    monkeypatch.setattr(parakeet_npu, "load_encoder", fails)
    model = parakeet_npu.ParakeetNpuModel(Parakeet(), "/model")
    assert _moved(model) == {"ready": 0, "lost": 1} and not model.on_npu
    assert model.recognize(np.zeros(SECOND)) == "processor"


def test_a_dictation_that_fails_on_the_npu_is_typed_from_the_processor(monkeypatch):
    broken = Encoder("NPU", fails=True)
    monkeypatch.setattr(parakeet_npu, "load_encoder", lambda model_dir: broken)
    monkeypatch.setattr(parakeet_npu, "ParakeetModel", lambda model_dir: Parakeet())
    model = parakeet_npu.ParakeetNpuModel(Parakeet(), "/model")
    told = _moved(model)
    assert model.recognize(np.zeros(SECOND)) == "processor"
    assert told == {"ready": 1, "lost": 1} and not model.on_npu
    assert model.recognize(np.zeros(SECOND)) == "processor"     # and the next one


def test_with_the_fallback_off_a_dictation_the_npu_fails_fails_and_the_next_tries_again(
        monkeypatch):
    broken = Encoder("NPU", fails=True)
    monkeypatch.setattr(parakeet_npu, "load_encoder", lambda model_dir: broken)
    monkeypatch.setattr(parakeet_npu, "ParakeetModel", _never_loaded)
    model = parakeet_npu.ParakeetNpuModel(Parakeet(), "/model", fallback=lambda: False)
    told = _moved(model)
    with pytest.raises(RuntimeError, match="Restart Service"):
        model.recognize(np.zeros(SECOND))
    assert model.on_npu and told["lost"] == 0
    broken.fails = False                 # the NPU answers again
    assert model.recognize(np.zeros(SECOND)) == "NPU"


def _never_loaded(model_dir):
    raise AssertionError("the processor's encoder was loaded with the fallback off")


def test_power_saving_drops_a_compile_still_running(npu):
    parakeet = Parakeet()
    model = parakeet_npu.ParakeetNpuModel(parakeet, "/model")
    model.close()
    _moved(model)
    assert not model.on_npu and parakeet._model.asr._encoder.where == "processor"


def test_the_compile_runs_beside_the_dictations(monkeypatch):
    go, done = threading.Event(), threading.Event()

    def slow(model_dir):
        go.wait(10)
        return Encoder("NPU")
    monkeypatch.setattr(parakeet_npu, "load_encoder", slow)
    model = parakeet_npu.ParakeetNpuModel(Parakeet(), "/model")
    model.move_to_npu(on_ready=done.set)
    assert model.recognize(np.zeros(SECOND)) == "processor"
    go.set()
    assert done.wait(10) and model.recognize(np.zeros(SECOND)) == "NPU"


class Compiled:
    """OpenVINO's compiled encoder: *answers* False is an NPU that doesn't."""

    def __init__(self, answers=True):
        self.answers, self.given = answers, None

    def create_infer_request(self):
        return self

    def output(self, name):
        return name

    def start_async(self, inputs):
        self.given = inputs

    def wait_for(self, timeout_ms):
        return self.answers

    def cancel(self):
        self.cancelled = True

    def get_tensor(self, name):
        return types.SimpleNamespace(data=np.array([1.0 if name == "outputs" else 2]))


def test_the_npu_gets_every_recording_padded_to_its_one_length():
    compiled = Compiled()
    parakeet_npu.NpuEncoder(compiled).run(None, {
        "audio_signal": np.ones((1, parakeet_npu.FEATURES, 31), np.float32),
        "length": np.array([30])})
    padded = compiled.given["audio_signal"]
    assert padded.shape == (1, parakeet_npu.FEATURES, parakeet_npu.PIECE_FRAMES)
    assert padded[:, :, :31].all() and not padded[:, :, 31:].any()
    assert list(compiled.given["length"]) == [30]


def test_an_npu_that_doesnt_answer_counts_as_failed_and_is_freed_for_the_next():
    compiled = Compiled(answers=False)
    encoder = parakeet_npu.NpuEncoder(compiled)
    with pytest.raises(parakeet_npu.NpuFailed, match="didn't answer"):
        encoder.run(None, {"audio_signal": np.ones((1, 128, 31), np.float32),
                           "length": np.array([30])})
    assert compiled.cancelled


class Core:
    """OpenVINO's Core with the NPU as a stand-in: notes what it compiled and
    imported; *refuses* makes it refuse a saved copy, as after a firmware
    update."""

    def __init__(self, refuses=False):
        self.refuses, self.compiled, self.imported = refuses, 0, []

    def read_model(self, path):
        return types.SimpleNamespace(reshape=lambda shapes: None)

    def compile_model(self, model, device, config):
        self.compiled += 1
        compiled = Compiled()
        compiled.export_model = lambda: io.BytesIO(b"compiled for the NPU")
        return compiled

    def import_model(self, saved, device):
        if self.refuses:
            raise RuntimeError("blob was compiled for another platform")
        self.imported.append(bytes(saved))
        return Compiled()


@pytest.fixture
def openvino(tmp_path, monkeypatch):
    """parakeet_npu.load_encoder's OpenVINO, Core and folders, as stand-ins."""
    core = Core()
    passes = types.SimpleNamespace(Manager=lambda: types.SimpleNamespace(
        register_pass=lambda p: None, run_passes=lambda m: None), ConstantFolding=lambda: None)
    module = types.SimpleNamespace(passes=passes, Tensor=lambda data, shared_memory: data)
    monkeypatch.setattr(npu_runtime, "load_openvino", lambda: (module, core))
    monkeypatch.setattr(npu_runtime, "cache_folder", lambda: str(tmp_path / "compiled"))
    model_dir = tmp_path / "parakeet"
    model_dir.mkdir()
    (model_dir / parakeet_npu.ENCODER_FILE).write_bytes(b"encoder")
    return core, str(model_dir), tmp_path / "compiled"


def test_parakeet_is_compiled_for_the_npu_once_and_loaded_from_then_on(openvino):
    core, model_dir, folder = openvino
    parakeet_npu.load_encoder(model_dir)
    assert core.compiled == 1 and len(os.listdir(folder)) == 1
    parakeet_npu.load_encoder(model_dir)
    assert core.compiled == 1 and core.imported == [b"compiled for the NPU"]


def test_a_copy_the_npu_wont_take_is_compiled_again(openvino):
    core, model_dir, _folder = openvino
    parakeet_npu.load_encoder(model_dir)
    core.refuses = True
    parakeet_npu.load_encoder(model_dir)
    assert core.compiled == 2


def test_saving_the_copy_clears_out_earlier_ones(openvino):
    _core, model_dir, folder = openvino
    folder.mkdir()
    (folder / "parakeet-3001-1-openvino-2026.0.0-npu-1.30.0.blob").write_bytes(b"old")
    (folder / "openvino_cache_entry.blob").write_bytes(b"OpenVINO's cache")
    parakeet_npu.load_encoder(model_dir)
    assert os.listdir(folder) == [os.path.basename(parakeet_npu._compiled_path(model_dir))]


def test_a_copy_that_cant_be_saved_still_runs_on_the_npu(openvino, monkeypatch):
    core, model_dir, folder = openvino
    monkeypatch.setattr(parakeet_npu.os, "replace", _refuse)
    assert isinstance(parakeet_npu.load_encoder(model_dir), parakeet_npu.NpuEncoder)
    assert core.compiled == 1 and os.listdir(folder) == []     # no part-written copy left


def _refuse(*args):
    raise OSError(28, "No space left on device")


# --- The dictation service -----------------------------------------------------

@pytest.fixture
def service_loads(monkeypatch, npu):
    """engine.build with Parakeet "downloaded" and loading as a stand-in,
    the NPU's files there or not; returns what the service recorded."""
    monkeypatch.setattr(engine, "_running_engine", None)
    monkeypatch.setattr("tuxtalk.notify.notify", lambda *a: None)
    monkeypatch.setattr(engine, "notify_tray", lambda: None)
    monkeypatch.setattr(engine, "cached_model_dir", lambda: "/model")
    asked = []

    def download(name, device, **k):
        asked.append(device)
        return Parakeet() if name == "parakeet-v3" else name
    monkeypatch.setattr(model_helper, "download_model_with_progress", download)
    started = []
    monkeypatch.setattr(parakeet_npu.ParakeetNpuModel, "move_to_npu",
                        lambda self, on_ready, on_lost: started.append((self, on_ready)))

    def load(model, device, files=True, **settings):
        monkeypatch.setattr(npu_runtime, "is_installed", lambda: files)
        built = engine.build(config.Settings(model=model, device=device, **settings))
        load.asked = asked
        return built, started
    return load


def test_parakeet_set_to_the_npu_starts_on_the_processor_and_moves(service_loads):
    built, started = service_loads("parakeet-v3", "npu")
    assert isinstance(built, parakeet_npu.ParakeetNpuModel) and started[0][0] is built
    assert engine.running() == ("parakeet-v3", "cpu")
    started[0][1]()                    # the NPU took over
    assert engine.running() == ("parakeet-v3", "npu")


def test_without_the_npus_files_parakeet_just_runs_on_the_processor(service_loads):
    built, started = service_loads("parakeet-v3", "npu", files=False)
    assert isinstance(built, Parakeet) and not started
    assert engine.running() == ("parakeet-v3", "cpu")


def test_a_whisper_model_with_the_npu_chosen_runs_on_the_processor(service_loads):
    built, started = service_loads("small", "npu")
    assert built == "small" and not started
    assert engine.running() == ("small", "cpu")


def test_with_the_fallback_off_parakeet_loads_without_its_processor_encoder(service_loads):
    built, started = service_loads("parakeet-v3", "npu", npu_fallback=False)
    assert service_loads.asked == ["npu"]           # model_helper leaves the encoder out
    assert isinstance(built, parakeet_npu.ParakeetNpuModel) and started
    assert engine.running() is None                 # nothing runs until the NPU does
    started[0][1]()
    assert engine.running() == ("parakeet-v3", "npu")


# --- Without the processor's encoder (the npu_fallback setting off) --------------

def _npu_only(monkeypatch, fallback=False):
    """Parakeet loaded without its processor encoder; loading one fails the test."""
    monkeypatch.setattr(parakeet_npu, "ParakeetModel", _never_loaded)
    return parakeet_npu.ParakeetNpuModel(Parakeet(Encoder("nowhere", fails=True)), "/model",
                                         fallback=lambda: fallback, on_processor=False)


def test_a_dictation_before_parakeet_is_on_the_npu_waits_for_it(npu, monkeypatch):
    model = _npu_only(monkeypatch)
    with pytest.raises(RuntimeError, match="isn't on the NPU yet"):
        model.recognize(np.zeros(SECOND))
    _moved(model)
    assert model.recognize(np.zeros(SECOND)) == "NPU"


def test_with_no_npu_and_no_processor_encoder_dictation_says_to_restart(monkeypatch):
    def fails(model_dir):
        raise RuntimeError("Compilation failed")
    monkeypatch.setattr(parakeet_npu, "load_encoder", fails)
    model = _npu_only(monkeypatch)
    assert _moved(model) == {"ready": 0, "lost": 1}
    with pytest.raises(RuntimeError, match="couldn't start on the NPU"):
        model.recognize(np.zeros(SECOND))


def test_the_fallback_turned_on_since_loads_the_processor_encoder_when_needed(monkeypatch):
    model = _npu_only(monkeypatch, fallback=True)
    monkeypatch.setattr(parakeet_npu, "ParakeetModel", lambda model_dir: Parakeet())
    assert model.recognize(np.zeros(SECOND)) == "processor"


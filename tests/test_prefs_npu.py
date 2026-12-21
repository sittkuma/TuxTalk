"""Preferences' NPU choice: listed on a computer with an Intel NPU, kept
only once its files are here, and honest about what it can't run."""
import pytest
from gi.repository import Gtk

from tuxtalk import npu_runtime, prefs_speech
from tuxtalk.prefs_speech import device_label, model_setting_warning


@pytest.fixture
def speech(prefs_window, monkeypatch):
    """The Speech section of Preferences on a computer with an Intel NPU
    (or, with *offered* False, without one), and the messages it shows."""
    shown = []

    def build(offered=True, answer=Gtk.ResponseType.YES, **settings):
        monkeypatch.setattr(npu_runtime, "is_offered", lambda: offered)
        monkeypatch.setattr(prefs_speech, "show_message", lambda parent, kind, title, text,
                            **k: shown.append((title, text)) or answer)
        return prefs_window(**settings).dictation_tab.speech, shown
    return build


def _devices(section):
    return [row[1] for row in section.device_combo.get_model()]


def test_the_npu_is_listed_where_there_is_one(speech):
    assert "npu" in _devices(speech()[0])
    assert "npu" not in _devices(speech(offered=False)[0])


def test_a_saved_npu_stays_listed_without_one(speech):
    """A backup from another computer, say: the dropdown still shows the setting."""
    section, _shown = speech(offered=False, device="npu")
    assert "npu" in _devices(section)


def test_choosing_the_npu_with_its_files_here_keeps_it(speech, monkeypatch):
    monkeypatch.setattr(npu_runtime, "has_level_zero", lambda: True)
    monkeypatch.setattr(npu_runtime, "is_installed", lambda: True)
    section, shown = speech()
    section._finish_switch_to_npu()
    assert section.config["device"] == "npu" and not shown


def test_without_level_zero_the_npu_isnt_kept_and_the_package_is_named(speech, monkeypatch):
    monkeypatch.setattr(npu_runtime, "has_level_zero", lambda: False)
    section, shown = speech()
    section._finish_switch_to_npu()
    assert section.config["device"] == "cpu"
    assert "oneapi-level-zero" in shown[0][1] and "libze1" in shown[0][1]


@pytest.mark.parametrize("answer,arrived,device", [
    (Gtk.ResponseType.NO, True, "cpu"),        # the download refused
    (Gtk.ResponseType.YES, None, "cpu"),       # failed
    (Gtk.ResponseType.YES, True, "npu"),
])
def test_the_npu_is_kept_only_once_its_download_arrived(speech, monkeypatch, answer, arrived,
                                                        device):
    monkeypatch.setattr(npu_runtime, "has_level_zero", lambda: True)
    monkeypatch.setattr(npu_runtime, "is_installed", lambda: False)
    monkeypatch.setattr(prefs_speech, "run_downloads", lambda *a, **k: arrived)
    section, _shown = speech(answer=answer)
    section._finish_switch_to_npu()
    assert section.config["device"] == device


def test_the_fallback_tickbox_shows_only_with_the_npu_chosen_and_sets_the_setting(speech):
    section, _shown = speech(device="npu")
    assert section.npu_fallback.get_visible()
    tickbox = section.npu_fallback.get_children()[0]
    tickbox.set_active(False)
    assert section.config["npu_fallback"] is False
    section.device_combo.set_active_id("cpu")
    assert not section.npu_fallback.get_visible()


def test_the_npu_entry_names_its_download_until_its_files_are_here(monkeypatch):
    monkeypatch.setattr(npu_runtime, "is_installed", lambda: False)
    assert npu_runtime.DOWNLOAD_SIZE_TEXT in device_label("npu", "parakeet-v3", False)
    monkeypatch.setattr(npu_runtime, "is_installed", lambda: True)
    assert device_label("npu", "parakeet-v3", False) == "NPU (Intel, Parakeet only)"


def test_whisper_with_the_npu_chosen_says_it_runs_on_the_processor():
    assert "Only Parakeet can use the NPU" in model_setting_warning("small", "npu", "auto", "")
    assert model_setting_warning("small", "cpu", "auto", "") == ""

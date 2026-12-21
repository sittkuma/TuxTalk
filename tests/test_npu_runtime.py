"""Intel's NPU: finding one, and the download that runs Parakeet on it
(npu_runtime.py). The downloads are served from files here, built as
PyPI's wheel and Intel's release are: a zip, and a tarball of .deb files."""
import hashlib
import io
import os
import sys
import tarfile
import threading
import types
import zipfile

import pytest

from tuxtalk import npu_runtime

LIBS = "usr/lib/x86_64-linux-gnu/"


def _deb(files):
    """A .deb (an ar archive) whose data.tar.gz holds *files*: path ->
    bytes, or ("link", target) for a symbolic link."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for path, content in files.items():
            info = tarfile.TarInfo("./" + path)
            if isinstance(content, tuple):
                info.type, info.linkname = tarfile.SYMTYPE, content[1]
                tar.addfile(info)
            else:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    out = b"!<arch>\n"
    for name, body in (("debian-binary", b"2.0\n"), ("control.tar.gz", b""),
                       ("data.tar.gz", data.getvalue())):
        out += f"{name:<16}{0:<12}{0:<6}{0:<6}{100644:<8}{len(body):<10}`\n".encode() + body
        out += b"\n" if len(body) % 2 else b""
    return out


def _served(path):
    """A Download of the file at *path*, as the pins describe one."""
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return npu_runtime.Download("file://" + str(path), digest, os.path.getsize(path))


@pytest.fixture
def release(tmp_path, monkeypatch):
    """Intel's release and OpenVINO's wheel as files, pinned in their place;
    returns the release's .deb files to change before a download."""
    debs = {
        "intel-level-zero-npu_1.39.1_amd64.deb": {
            LIBS + "libze_intel_npu.so.1.39.1": b"driver",
            LIBS + "libze_intel_npu.so.1": ("link", "libze_intel_npu.so.1.39.1")},
        "intel-driver-compiler-npu_1.39.1_amd64.deb": {
            LIBS + "libopenvino_intel_npu_compiler_loader.so": b"loader",
            LIBS + "libopenvino_intel_npu_compiler.so": b"compiler"},
        "intel-fw-npu_1.39.1_amd64.deb": {"lib/firmware/updates/intel/vpu/vpu_50xx.bin": b"fw"},
    }
    wheel = tmp_path / "openvino.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("openvino/__init__.py", "")
        archive.writestr("openvino/libs/libopenvino.so", "runtime")
        archive.writestr("openvino-2026.4.1.dist-info/METADATA", "Requires-Dist: openvino-telemetry")
    monkeypatch.setattr(npu_runtime, "OPENVINO_WHEELS", {npu_runtime.python_tag(): _served(wheel)})

    def pin():
        archive = tmp_path / "driver.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name, files in debs.items():
                body = _deb(files)
                info = tarfile.TarInfo("./" + name)
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
        monkeypatch.setattr(npu_runtime, "DRIVER", _served(archive))
    pin()
    return debs, pin


def _download():
    reports = []
    done = npu_runtime.make_download_func()(lambda text, percent: reports.append((text, percent)),
                                            threading.Event())
    return done, reports[-1]


def test_the_download_brings_openvino_and_intels_driver_and_compiler(release):
    assert not npu_runtime.is_installed()
    assert _download() == (True, ("Done", 100))
    assert npu_runtime.is_installed()
    driver = os.path.join(npu_runtime.folder(), "driver")
    assert sorted(os.listdir(driver)) == [
        "libopenvino_intel_npu_compiler.so", "libopenvino_intel_npu_compiler_loader.so",
        "libze_intel_npu.so.1", "libze_intel_npu.so.1.39.1"]
    assert os.readlink(os.path.join(driver, "libze_intel_npu.so.1")) == "libze_intel_npu.so.1.39.1"


def test_only_openvinos_own_package_is_unpacked_not_what_pulls_in_its_telemetry(release):
    _download()
    assert os.listdir(os.path.join(npu_runtime.folder(), "python")) == ["openvino"]


def test_a_second_download_finds_it_there(release):
    _download()
    assert _download() == (True, ("Already downloaded", 100))


def test_a_file_that_doesnt_match_its_pin_is_never_used(release, monkeypatch):
    monkeypatch.setattr(npu_runtime, "DRIVER", npu_runtime.DRIVER._replace(sha256="0" * 64))
    done, (text, percent) = _download()
    assert not done and percent == 0 and "Download failed" in text
    assert not npu_runtime.is_installed() and not os.path.exists(npu_runtime.folder())


def test_a_release_without_the_compiler_isnt_put_in_place(release):
    debs, pin = release
    del debs["intel-driver-compiler-npu_1.39.1_amd64.deb"]
    pin()
    assert _download() == (False, ("Could not unpack the download", 0))
    assert not os.path.exists(npu_runtime.folder())


def test_a_link_in_a_package_can_only_point_at_a_library_beside_it(release):
    debs, pin = release
    debs["intel-level-zero-npu_1.39.1_amd64.deb"].update({
        LIBS + "libze_out.so": ("link", "../../../etc/passwd"),
        LIBS + "libze_parent.so": ("link", "..")})
    pin()
    _download()
    driver = os.path.join(npu_runtime.folder(), "driver")
    assert "libze_out.so" not in os.listdir(driver)
    assert "libze_parent.so" not in os.listdir(driver)


def test_an_earlier_pins_folder_goes_once_this_one_is_in(release):
    old = os.path.join(npu_runtime._root(), "openvino-2025.1.0-cp310-driver-1.30.0")
    other_python = os.path.join(npu_runtime._root(), npu_runtime._name().replace(
        npu_runtime.python_tag(), "cp399"))
    for folder in (old, other_python):
        os.makedirs(folder)
    _download()
    assert not os.path.exists(old)
    assert os.path.isdir(other_python)       # an AppImage's, beside a distro package's


def test_an_intel_npu_is_found_by_its_kernel_driver(tmp_path):
    sys_root, dev_root = tmp_path / "sys", tmp_path / "dev"
    dev_root.mkdir()
    for name, driver in (("accel0", "habanalabs"), ("accel1", "intel_vpu")):
        (tmp_path / "drivers" / driver).mkdir(parents=True)
        (sys_root / name / "device").mkdir(parents=True)
        os.symlink(tmp_path / "drivers" / driver, sys_root / name / "device" / "driver")
        (dev_root / name).touch()
    assert npu_runtime.find_npu(str(sys_root), str(dev_root)) == str(dev_root / "accel1")


def test_no_npu_without_its_device_node(tmp_path):
    """The Flatpak: the kernel has the NPU, the sandbox has no /dev/accel."""
    (tmp_path / "drivers" / "intel_vpu").mkdir(parents=True)
    (tmp_path / "sys" / "accel0" / "device").mkdir(parents=True)
    os.symlink(tmp_path / "drivers" / "intel_vpu", tmp_path / "sys" / "accel0" / "device" / "driver")
    assert npu_runtime.find_npu(str(tmp_path / "sys"), str(tmp_path / "dev")) is None
    assert npu_runtime.find_npu(str(tmp_path / "nothing"), str(tmp_path / "dev")) is None


@pytest.fixture
def fake_openvino(monkeypatch):
    """An installed set whose openvino is a stand-in: its Core sees the
    devices in the returned list, and notes the driver it was pointed at."""
    folder = npu_runtime.folder()
    for path in (("python", "openvino", "__init__.py"), ("driver", npu_runtime.DRIVER_LIBRARY),
                 ("driver", "libopenvino_intel_npu_compiler_loader.so")):
        os.makedirs(os.path.join(folder, *path[:-1]), exist_ok=True)
        open(os.path.join(folder, *path), "w").close()
    devices, seen = ["CPU", "NPU"], []

    class Core:
        @property
        def available_devices(self):
            seen.append(os.environ.get("ZE_ENABLE_ALT_DRIVERS"))
            return list(devices)
    module = types.ModuleType("openvino")
    module.Core = Core
    module.passes = types.ModuleType("openvino.passes")
    monkeypatch.setitem(sys.modules, "openvino", module)
    monkeypatch.setitem(sys.modules, "openvino.passes", module.passes)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delenv("ZE_ENABLE_ALT_DRIVERS", raising=False)
    return devices, seen


def test_level_zero_is_pointed_at_the_downloaded_driver_only_while_openvino_starts(fake_openvino):
    """Otherwise an app opened by voice would get it too, and lose its own
    graphics drivers."""
    _devices, seen = fake_openvino
    npu_runtime.load_openvino()
    assert seen == [os.path.join(npu_runtime.folder(), "driver", npu_runtime.DRIVER_LIBRARY)]
    assert "ZE_ENABLE_ALT_DRIVERS" not in os.environ


def test_openvino_that_doesnt_see_the_npu_is_an_error(fake_openvino):
    devices, _seen = fake_openvino
    devices.remove("NPU")
    with pytest.raises(RuntimeError, match="doesn't see the NPU"):
        npu_runtime.load_openvino()


def test_nothing_is_loaded_before_the_download():
    with pytest.raises(RuntimeError, match="aren't downloaded"):
        npu_runtime.load_openvino()

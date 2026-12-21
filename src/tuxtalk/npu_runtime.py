"""Intel's NPU (Intel AI Boost) for Parakeet: finding one, and getting what
runs on it into TuxTalk's data folder.

Two pinned downloads, each checked against its SHA256, unpacked into one
folder that replaces the old one only once it's complete:
- OpenVINO, Intel's inference runtime, from PyPI. Only its own package:
  OpenVINO's separate telemetry package, which pings Google Analytics
  when OpenVINO is imported, is never downloaded.
- Intel's NPU driver and its model compiler, the libraries of two of the
  .deb files in Intel's linux-npu-driver release. Distro packages often
  ship the driver without the compiler (Fedora's does), and without one
  nothing compiles for the NPU. The kernel side (intel_vpu and its
  firmware) and the Level Zero loader come from the distro.

load_openvino() points Level Zero at the downloaded driver. Parakeet on the
NPU itself is parakeet_npu.py.
"""
import contextlib
import ctypes.util
import io
import os
import sys
import tarfile
import threading
import zipfile
from typing import NamedTuple

from . import config
from .download_utils import (DownloadError, download_area, fetch_file, install_turn,
                             recover_cut_off_swaps, remove_tree, replace_folder,
                             restore_cut_off_swap, space_problem, with_retries)
from .i18n import tr
from .logger import setup_logger

logger = setup_logger(__name__)


class Download(NamedTuple):
    """One pinned file, with the SHA256 and size it has where it's published."""
    url: str
    sha256: str
    size: int


# OpenVINO 2026.4.1, the newest release with a package for Python 3.10 (the
# AppImage's). Its wheels differ only in the Python they're built for. To move
# on, take each wheel's URL, SHA256 and size from
# https://pypi.org/pypi/openvino/<version>/json, and dictate on an NPU with it.
OPENVINO_VERSION = "2026.4.1"
_PYPI = "https://files.pythonhosted.org/packages/"
OPENVINO_WHEELS = {
    "cp310": Download(_PYPI + "c4/57/b2d53cfb56be03449a95df18a76fe443ae94b16b3ae15128ca65e08dcd91/"
                      "openvino-2026.4.1-22982-cp310-cp310-manylinux_2_28_x86_64.whl",
                      "47dcccbab40a23aed1dc4af7c43a9c813cc61f684d66498e1627d407d5f2770b", 59122954),
    "cp311": Download(_PYPI + "dc/12/dcfe1316704aa47767352001b7351df90b71592bc1ee76a9852bf9850219/"
                      "openvino-2026.4.1-22982-cp311-cp311-manylinux_2_28_x86_64.whl",
                      "2d22b1da03f7caf74df30e9f6417d0ab2f637e4a38e08e1dcd294d2c37407aaf", 59130756),
    "cp312": Download(_PYPI + "ec/3a/2a173ac1ad749ff0b041788eefc1ade0d410231fedfc43f77474f3b806cc/"
                      "openvino-2026.4.1-22982-cp312-cp312-manylinux_2_28_x86_64.whl",
                      "6b4375c17ddcac83a5180349e2e2bb811185c261066e2a920659892d58ef0e3b", 59144434),
    "cp313": Download(_PYPI + "7f/8b/d2fb2611cd8160cb4c0e5401b9d87312961d77891eade431381e396a8d83/"
                      "openvino-2026.4.1-22982-cp313-cp313-manylinux_2_28_x86_64.whl",
                      "a9b637846c579d7b81b17b6585e0c7b1947574e8d13cf83d7307ce50cd2c352e", 59142703),
    "cp314": Download(_PYPI + "77/cf/830aff97404d73b8ada3ba3f02a626089a384299322cb94b52c37eaebd18/"
                      "openvino-2026.4.1-22982-cp314-cp314-manylinux_2_28_x86_64.whl",
                      "3631dd889dccf3d5087775948590a6609a662f90c24a9cf85bb4dfa0cdd7fd2f", 59145072),
}

# Intel's NPU driver v1.39.1. The compiler in it must suit the NPU's firmware,
# which comes with the kernel: a firmware much older than the release gives
# "MAPPED_INFERENCE_VERSION is NOT compatible" and Parakeet stays on the
# processor.
DRIVER_VERSION = "1.39.1"
DRIVER = Download("https://github.com/intel/linux-npu-driver/releases/download/v1.39.1/"
                  "linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2404.tar.gz",
                  "884a461b152281f259cd6759a8ae17a77968712b939543607360ec562d4741fc", 65168309)
# The release's packages whose libraries TuxTalk takes: the user-space driver
# and the compiler. Its firmware package is the kernel's business.
_DRIVER_PACKAGES = ("intel-level-zero-npu_", "intel-driver-compiler-npu_")
DRIVER_LIBRARY = "libze_intel_npu.so.1"
_COMPILER_LIBRARY = "libopenvino_intel_npu_compiler_loader.so"

# The download's size as Preferences and Help give it ("124 MB").
DOWNLOAD_SIZE_TEXT = f"{round((OPENVINO_WHEELS['cp310'].size + DRIVER.size) / 1e6)} MB"
# Room for both downloads and what they unpack to (OpenVINO about 190 MB,
# the driver and compiler about 155 MB), in MB.
_NEEDS_MB = 500
_LOCK = "npu-runtime"

DRIVER_NAME = "intel_vpu"          # the kernel's driver for Intel's NPU


# --- Is there an NPU? ------------------------------------------------------------

def find_npu(sys_root="/sys/class/accel", dev_root="/dev/accel"):
    """The device node of an Intel NPU this user can open ("/dev/accel/accel0"),
    or None. Inside the Flatpak /dev/accel isn't there: its sandbox shares
    only the graphics devices."""
    try:
        names = sorted(os.listdir(sys_root))
    except OSError:
        return None
    for name in names:
        driver = os.path.join(sys_root, name, "device", "driver")
        node = os.path.join(dev_root, name)
        if (os.path.basename(os.path.realpath(driver)) == DRIVER_NAME
                and os.access(node, os.R_OK | os.W_OK)):
            return node
    return None


def has_level_zero() -> bool:
    """Whether the distro's Level Zero loader (libze_loader), which OpenVINO
    reaches the NPU through, is installed."""
    return ctypes.util.find_library("ze_loader") is not None


def python_tag():
    """The tag of the OpenVINO wheel for the Python running now ("cp310")."""
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def is_offered() -> bool:
    """Show the NPU as a device choice? An Intel NPU this user can open, on a
    Python OpenVINO has a package for."""
    return python_tag() in OPENVINO_WHEELS and find_npu() is not None


# --- Where things live -------------------------------------------------------------

def _root():
    return os.path.join(config.get_data_dir(), "npu")


def _name():
    """The folder this set unpacks into: a new pin is a new folder, and the
    Python is part of it because OpenVINO's package is built for one."""
    return f"openvino-{OPENVINO_VERSION}-{python_tag()}-driver-{DRIVER_VERSION}"


def folder():
    return os.path.join(_root(), _name())


def cache_folder():
    """Where Parakeet compiled for the NPU is kept (parakeet_npu.load_encoder),
    so only the first start compiles: about 1.2 GB."""
    return os.path.join(_root(), "compiled")


def is_installed(where=None) -> bool:
    """Whether this set is downloaded and complete (in *where*, default folder())."""
    where = where or folder()
    return all(os.path.isfile(os.path.join(where, *path)) for path in (
        ("python", "openvino", "__init__.py"),
        ("driver", DRIVER_LIBRARY), ("driver", _COMPILER_LIBRARY)))


# --- Using it ----------------------------------------------------------------------

_load_lock = threading.Lock()


def load_openvino():
    """The downloaded OpenVINO, with a Core that sees the NPU through the
    downloaded driver; raises RuntimeError when it isn't downloaded or the
    NPU can't be reached.

    Level Zero takes ZE_ENABLE_ALT_DRIVERS as the one driver to use, and reads
    it once, when OpenVINO first asks for its devices. It is set only for that
    moment: programs the dictation service starts (an app opened by voice)
    would otherwise get it too and lose their own graphics drivers."""
    if not is_installed():
        raise RuntimeError("the NPU's files aren't downloaded")
    with _load_lock:
        python = os.path.join(folder(), "python")
        if python not in sys.path:
            sys.path.insert(0, python)
        # For a telemetry package installed elsewhere on the system, which the
        # dev version (with the system's site-packages) would find.
        os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
        before = os.environ.get("ZE_ENABLE_ALT_DRIVERS")
        os.environ["ZE_ENABLE_ALT_DRIVERS"] = os.path.join(folder(), "driver", DRIVER_LIBRARY)
        try:
            import openvino.passes    # downloaded at runtime, so it's found only now
            core = openvino.Core()
            devices = core.available_devices
        except ImportError as e:
            raise RuntimeError(f"the downloaded OpenVINO won't load: {e}") from e
        finally:
            if before is None:
                del os.environ["ZE_ENABLE_ALT_DRIVERS"]
            else:
                os.environ["ZE_ENABLE_ALT_DRIVERS"] = before
    if "NPU" not in devices:
        raise RuntimeError(f"OpenVINO doesn't see the NPU (it sees {', '.join(devices)})")
    return openvino, core


# --- The download ------------------------------------------------------------------

def _ar_members(data):
    """(name, bytes) of each member of an ar archive, which a .deb is."""
    if not data.startswith(b"!<arch>\n"):
        raise ValueError("not a .deb package")
    position = 8
    while position + 60 <= len(data):
        header = data[position:position + 60]
        name = header[:16].decode().strip().rstrip("/")
        size = int(header[48:58].decode().strip())
        position += 60
        yield name, data[position:position + size]
        position += size + size % 2         # members are padded to an even length


def _unpack_deb_libraries(data, target):
    """Write the shared libraries of one .deb into *target*, by their file
    names alone; a link only as a link to a file beside it (libfoo.so.1 ->
    libfoo.so.1.2.3). Returns their names."""
    written = []
    for member, payload in _ar_members(data):
        if not member.startswith("data.tar"):
            continue
        with tarfile.open(fileobj=io.BytesIO(payload)) as tar:
            for entry in tar.getmembers():
                name = os.path.basename(entry.name)
                if ".so" not in name or name in (".", ".."):
                    continue
                path = os.path.join(target, name)
                if entry.issym() and "/" not in entry.linkname and ".so" in entry.linkname:
                    os.symlink(entry.linkname, path)
                elif entry.isfile():
                    with tar.extractfile(entry) as source, open(path, "wb") as out:
                        out.write(source.read())
                else:
                    continue
                written.append(name)
    return written


def _unpack_driver(archive, target):
    """The driver's and compiler's libraries from Intel's release *archive*
    into *target*."""
    os.makedirs(target)
    with tarfile.open(archive) as tar:
        for entry in tar.getmembers():
            name = os.path.basename(entry.name)
            if entry.isfile() and name.endswith(".deb") and name.startswith(_DRIVER_PACKAGES):
                with tar.extractfile(entry) as deb:
                    libraries = _unpack_deb_libraries(deb.read(), target)
                logger.info(f"Unpacked {name}: {', '.join(sorted(libraries))}")


def _unpack_openvino(wheel, target):
    """OpenVINO's own package from its *wheel* into *target*: nothing else
    the wheel holds (its metadata), and zipfile keeps every path inside."""
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.namelist():
            if member.startswith("openvino/"):
                archive.extract(member, target)


def _fetch(download, path, report, start, share, cancel_event):
    """Fetch *download* to *path*, its progress *start* to *start* + *share* %."""

    def hook(done, total):
        if total:
            report(tr("Downloading the NPU's files..."), start + done * share // total)
    with_retries(lambda: fetch_file(download.url, path, timeout=60, cancel_event=cancel_event,
                                    progress_hook=hook, expected_sha256=download.sha256),
                 os.path.basename(download.url), cancel_event)


def make_download_func():
    """DownloadTask function: fetch, check and unpack OpenVINO and Intel's
    driver into folder(), unless they're there already."""
    def download(report, cancel_event):
        """True once the set is in place; a failure's reason is its last
        report, at 0 %."""
        parent, name = _root(), _name()
        recover_cut_off_swaps(parent, (name,), _LOCK, tr("the NPU's files"))
        if is_installed():
            report(tr("Already downloaded"), 100)
            return True
        problem = space_problem(parent, _NEEDS_MB, tr("the NPU's files"))
        if problem:
            logger.error(problem)
            report(problem, 0)
            return False
        with download_area(parent, name) as (wheel, area):
            staging = os.path.join(area, name)
            try:
                os.makedirs(area)
                driver = os.path.join(area, "driver.tar.gz")
                _fetch(OPENVINO_WHEELS[python_tag()], wheel, report, 0, 45, cancel_event)
                _fetch(DRIVER, driver, report, 45, 50, cancel_event)
                report(tr("Unpacking..."), 96)
                _unpack_openvino(wheel, os.path.join(staging, "python"))
                _unpack_driver(driver, os.path.join(staging, "driver"))
            except InterruptedError:
                return False
            except DownloadError as e:
                report(tr("Download failed: {error}").format(error=e), 0)
                return False
            except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as e:
                logger.error(f"Couldn't unpack the NPU's files: {e}")
                report(tr("Could not unpack the download"), 0)
                return False
            if not is_installed(staging):
                logger.error("The NPU's download lacked the driver or the compiler")
                report(tr("Could not unpack the download"), 0)
                return False
            try:
                with install_turn(_LOCK, tr("the NPU's files")):
                    target, old = folder(), os.path.join(parent, f".{name}.old")
                    restore_cut_off_swap(target, old)
                    if not is_installed():
                        replace_folder(staging, target, old)
            except OSError as e:
                logger.error(f"Couldn't put the NPU's files in place: {e}")
                report(tr("Could not put it in place: {error}").format(error=e), 0)
                return False
        _remove_other_versions(parent)
        logger.info(f"NPU files downloaded: OpenVINO {OPENVINO_VERSION}, "
                    f"Intel NPU driver {DRIVER_VERSION}")
        report(tr("Done"), 100)
        return True
    return download


def _remove_other_versions(parent):
    """Earlier pins' folders, now that this pin is in place. Another Python's
    copy of this pin stays (an AppImage and a distro package can share the
    data folder), and so does the compiled copy, which parakeet_npu names by
    version and replaces itself."""
    pinned = (f"openvino-{OPENVINO_VERSION}-", f"-driver-{DRIVER_VERSION}")
    with contextlib.suppress(FileNotFoundError):
        for entry in os.scandir(parent):
            if (entry.is_dir(follow_symlinks=False) and entry.name.startswith("openvino-")
                    and not (entry.name.startswith(pinned[0]) and entry.name.endswith(pinned[1]))):
                remove_tree(entry.path)

"""The update check: what it asks GitHub and what it makes of the answer."""

from __future__ import annotations

from pathlib import Path

import pytest

from process_studio import __version__
from process_studio.worker import update
from process_studio.worker.errors import InvalidRequest, WorkerError


def test_the_asset_follows_the_platform():
    """One edition is built, for two platforms."""
    assert update.asset_name("win32") == "ProcessStudio-Windows.zip"
    assert update.asset_name("darwin") == "ProcessStudio-macOS.zip"
    assert update.asset_name("linux") is None


def test_versions_compare_numerically():
    assert update.version_tuple("v0.10.0") > update.version_tuple("0.9.9")
    assert update.version_tuple("0.6.0-rc1") == (0, 6, 0)


def test_a_beta_comes_before_its_release_and_the_old_numbering_before_all():
    order = [
        "0.9.8", "0.1.0", "0.1.2", "0.1.3-beta.1", "0.1.3-beta.2", "0.1.3-beta.10", "v0.1.3",
        "0.1.3.1-beta.1", "0.1.3.1", "0.1.4-beta.1", "0.10.0",
    ]
    assert sorted(order, key=update.version_key) == order
    assert update.channel_of("0.1.3-beta.2") == "beta" and update.channel_of("0.1.3") == "stable"


def _release(tag, *, prerelease=False, published="2026-10-01T00:00:00Z", commit="c1", draft=False):
    return {
        "tag_name": tag,
        "prerelease": prerelease,
        "draft": draft,
        "published_at": published,
        "target_commitish": commit,
        "html_url": f"https://github.com/lisiyuan2005/process-studio/releases/tag/{tag}",
        "body": "notes",
        "assets": [
            {"name": "ProcessStudio-macOS.zip", "browser_download_url": "m", "size": 1},
            {"name": "ProcessStudio-Windows.zip", "browser_download_url": "w", "size": 123},
        ],
    }


def test_a_release_is_described_against_this_build(monkeypatch):
    monkeypatch.setattr(update, "asset_name", lambda *args: "ProcessStudio-Windows.zip")
    described = update.describe_release(_release("v9.0.0"))
    assert described["version"] == "9.0.0" and described["channel"] == "stable"
    assert described["available"]
    assert described["asset"] == {"name": "ProcessStudio-Windows.zip", "url": "w", "sizeBytes": 123}
    assert not update.describe_release(_release("v0.0.1"))["available"]
    assert not update.describe_release(_release(f"v{__version__}"))["available"]
    assert update.describe_release(_release(f"v{__version__}"))["installed"]
    assert not update.describe_release(_release("v0.0.1"))["installed"]
    # the numbering was reset: a machine on 0.9.8 is offered 0.1.x
    assert update.describe_release(_release("v0.1.2"), current="0.9.8")["available"]


def test_the_newest_stable_and_the_newest_beta_are_found_with_where_the_stable_came_from():
    releases = [
        _release("v0.1.4-beta.1", prerelease=True, published="2026-10-05T00:00:00Z", commit="c4"),
        _release("v0.1.3", published="2026-10-04T00:00:00Z", commit="c3"),
        _release("v0.1.3-beta.2", prerelease=True, published="2026-10-03T00:00:00Z", commit="c3"),
        _release("v0.1.3-beta.1", prerelease=True, published="2026-10-02T00:00:00Z", commit="c2"),
        _release("v0.1.5", draft=True, published="2026-10-06T00:00:00Z", commit="c5"),
        _release("v0.1.2", published="2026-10-01T00:00:00Z", commit="c1"),
    ]
    found = update.describe_releases(releases, current="0.1.3-beta.2")
    assert found["currentChannel"] == "beta"
    assert found["stable"]["version"] == "0.1.3" and found["stable"]["basedOn"] == "0.1.3-beta.2"
    assert found["beta"]["version"] == "0.1.4-beta.1" and found["beta"]["channel"] == "beta"
    # the beta tester is offered both: the release their beta became, and the next beta
    assert found["stable"]["available"] and found["beta"]["available"]
    on_stable = update.describe_releases(releases, current="0.1.3")
    assert not on_stable["stable"]["available"] and on_stable["beta"]["available"]
    # once a beta is promoted, it is the stable release that is offered, not both
    promoted = update.describe_releases(releases[1:], current="0.1.2")
    assert promoted["stable"]["available"] and not promoted["beta"]["available"]
    # a beta tester is not offered an older stable release
    ahead = update.describe_releases(releases, current="0.1.4-beta.1")
    assert not ahead["stable"]["available"] and not ahead["beta"]["available"]


def test_check_update_reads_both_channels(monkeypatch):
    monkeypatch.setattr(update, "fetch_releases", lambda: [_release("v0.0.1")])
    found = update.check_update()
    assert found["stable"]["version"] == "0.0.1" and found["beta"] is None
    monkeypatch.setattr(update, "fetch_releases", list)
    with pytest.raises(WorkerError):
        update.check_update()


def test_only_the_repository_pages_can_be_opened(monkeypatch):
    opened = []
    monkeypatch.setattr(update.webbrowser, "open", lambda url: opened.append(url) or True)
    update.open_url("https://github.com/lisiyuan2005/process-studio/releases/tag/v1")
    assert opened == ["https://github.com/lisiyuan2005/process-studio/releases/tag/v1"]
    with pytest.raises(InvalidRequest):
        update.open_url("https://example.com/")
    with pytest.raises(InvalidRequest):
        update.open_url(None)
    monkeypatch.setattr(update.webbrowser, "open", lambda url: False)
    with pytest.raises(WorkerError):
        update.open_url("https://github.com/lisiyuan2005/process-studio/")


def test_the_release_archive_is_unpacked_beside_the_application(tmp_path, monkeypatch):
    import zipfile

    monkeypatch.setattr(update.sys, "platform", "win32")
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("ProcessStudio.exe", b"app")
        bundle.writestr("resources/worker/process-studio-worker.exe", b"worker")
    staged = update.stage_update(archive, tmp_path / "unpacked")
    assert (staged / "ProcessStudio.exe").read_bytes() == b"app"
    assert (staged / "resources" / "worker" / "process-studio-worker.exe").is_file()
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as bundle:
        bundle.writestr("../escape.exe", b"x")
    with pytest.raises(WorkerError, match="unsafe"):
        update.stage_update(bad, tmp_path / "unpacked2")


def test_the_updater_script_waits_copies_and_restarts(tmp_path, monkeypatch):
    app = tmp_path / "ProcessStudio"
    app.mkdir()
    staged = tmp_path / "work" / "unpacked"
    staged.mkdir(parents=True)
    monkeypatch.setattr(update.sys, "platform", "win32")
    command, log = update.write_updater(app, staged, [11, 22])
    script = (tmp_path / "process-studio-update.cmd").read_text()
    assert command[0] == "cmd.exe" and log.parent == tmp_path
    assert "PID eq 11" in script and "PID eq 22" in script and "robocopy" in script
    # `resources` is mirrored, so a previous version's worker cannot linger
    # there and be picked ahead of the one that just arrived; everything
    # else is merged, leaving whatever the user keeps beside the app.
    assert "/MIR" in script and "/XD" in script and "resources" in script
    # The script runs detached and with no console, where `timeout` fails at
    # once ("input redirection is not supported"). It used to be the whole
    # wait, so the copy started while the application was still running and
    # every file it needed was locked: nothing was replaced and the unpacked
    # build stayed behind as a new folder beside the old version.
    assert "timeout" not in script and "ping -n" in script
    # A failed copy has to look different from a successful one, or the old
    # version is restarted as if it had been updated.
    assert "if errorlevel 8 goto failed" in script and ":failed" in script
    # The log has to say which application was being written over.
    assert f'application: "{app}"' in script
    monkeypatch.setattr(update.sys, "platform", "darwin")
    bundle = tmp_path / "Process Studio.app"
    command, _ = update.write_updater(bundle, staged, [33])
    script = (tmp_path / ".process-studio-update.sh").read_text()
    assert command[0] == "/bin/bash" and "kill -0 33" in script and "ditto" in script and "open '" in script
    # The bundle is only thrown away once its replacement is in place.
    assert f"mv '{bundle}' '{bundle}.previous'" in script
    assert f"mv '{bundle}.previous' '{bundle}'" in script


def test_the_updater_restarts_the_application_not_the_uninstaller(tmp_path, monkeypatch):
    # an installed copy holds the installer's uninstall.exe beside the app
    app = tmp_path / "Process Studio"
    app.mkdir()
    (app / "uninstall.exe").write_bytes(b"")
    (app / "ProcessStudio.exe").write_bytes(b"")
    staged = tmp_path / "work" / "unpacked"
    staged.mkdir(parents=True)
    monkeypatch.setattr(update.sys, "platform", "win32")
    update.write_updater(app, staged, [11])
    script = (tmp_path / "process-studio-update.cmd").read_text()
    assert f'start "" "{app / "ProcessStudio.exe"}"' in script
    assert "uninstall.exe" not in script


def test_installing_needs_a_packaged_application_and_the_repository_url():
    with pytest.raises(WorkerError, match="source checkout"):
        update.install_update("https://github.com/lisiyuan2005/process-studio/releases/download/v1/x.zip")
    with pytest.raises(InvalidRequest):
        update.download("https://example.com/x.zip", Path("/nonexistent/x.zip"))
    assert update.application_root() is None


def test_application_root_takes_the_shells_override_first(monkeypatch, tmp_path):
    # The Windows shell running an embeddable Python is never sys.frozen, so
    # it hands the app root down itself instead.
    monkeypatch.setenv("PROCESS_STUDIO_APP_ROOT", str(tmp_path))
    assert update.application_root() == tmp_path


def test_a_failed_update_leaves_a_folder_that_the_next_one_clears(tmp_path):
    # The visible symptom of a failed update: the unpacked build stays put
    # beside the application instead of replacing it. Starting another
    # update sweeps them, so they cannot pile up at a build apiece.
    app = tmp_path / "ProcessStudio"
    app.mkdir()
    wreck = tmp_path / f"{update.STAGING_PREFIX}abcd"
    (wreck / "unpacked").mkdir(parents=True)
    (wreck / "unpacked" / "ProcessStudio.exe").write_bytes(b"old attempt")
    keep = tmp_path / "my notes"
    keep.mkdir()
    update.clear_stale_staging(tmp_path)
    assert not wreck.exists() and keep.exists() and app.exists()


def test_the_update_check_verifies_against_the_system_trust_store():
    """A packaged worker has no CA bundle of its own.

    Its OpenSSL was built on a machine that is not the user's, so the path
    to a bundle compiled into it points at nothing and every check dies
    with "unable to get local issuer certificate". The operating system's
    store is the right place to look: it is what the machine's browser
    trusts, including the root a company's inspecting proxy needs.
    """
    import ssl

    context = update.verifier()
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
    # The same context every time; building one reads a certificate store.
    assert update.verifier() is context


def test_the_bundle_is_the_fallback_when_the_system_store_is_unreachable(monkeypatch):
    import builtins
    import ssl

    real_import = builtins.__import__

    def without_truststore(name, *args, **kwargs):
        if name == "truststore":
            raise ImportError("no truststore here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_truststore)
    update.verifier.cache_clear()
    try:
        context = update.verifier()
        assert isinstance(context, ssl.SSLContext) and context.check_hostname
        assert context.get_ca_certs(), "the fallback has to carry authorities of its own"
    finally:
        monkeypatch.undo()
        update.verifier.cache_clear()


def test_a_certificate_failure_says_what_it_is_about():
    """The raw OpenSSL line tells a user nothing they can act on."""
    import ssl
    import urllib.error

    verify = urllib.error.URLError(
        ssl.SSLCertVerificationError(1, "unable to get local issuer certificate")
    )
    message = str(update._unreachable(verify))
    assert "certificate" in message and "not about the network" in message
    # Anything else keeps the plain wording.
    assert "Could not reach GitHub" in str(update._unreachable(urllib.error.URLError("refused")))


def test_the_updater_does_not_hand_a_frozen_build_s_state_to_the_next_application():
    environ = {
        "HOME": "/Users/me",
        "_PYI_APPLICATION_HOME_DIR": "/var/folders/x/T/_MEI123",
        "_PYI_PARENT_PROCESS_LEVEL": "1",
        "_PYI_ARCHIVE_FILE": "/Applications/Process Studio.app/worker",
        "_MEIPASS2": "/var/folders/x/T/_MEI123",
        "LD_LIBRARY_PATH": "/var/folders/x/T/_MEI123",
        "LD_LIBRARY_PATH_ORIG": "/usr/local/lib",
    }
    clean = update.updater_environment(environ)
    assert clean == {"HOME": "/Users/me", "LD_LIBRARY_PATH": "/usr/local/lib"}


def test_a_worker_removes_what_dead_workers_unpacked_and_leaves_the_rest(tmp_path):
    import os
    import time as clock

    from process_studio.worker import update

    def unpacked(name: str, *, ours: bool = True, pid: int | None = None, age: float = 0) -> Path:
        path = tmp_path / name
        for package in (("gdstk", "trimesh", "certifi") if ours else ("numpy",)):
            (path / package).mkdir(parents=True)
        if pid is not None:
            (path / update.UNPACKED_MARKER).write_text(str(pid))
        stamp = clock.time() - age
        os.utime(path, (stamp, stamp))
        return path

    own = unpacked("_MEIown", pid=os.getpid())
    dead = unpacked("_MEIdead", pid=999_999_999)
    alive = unpacked("_MEIalive", pid=os.getpid())
    legacy_old = unpacked("_MEIlegacyold", age=update.STALE_AFTER_SECONDS + 60)
    legacy_new = unpacked("_MEIlegacynew", age=60)
    other_app = unpacked("_MEIother", ours=False, age=update.STALE_AFTER_SECONDS + 60)

    removed = update.sweep_unpacked(own)
    assert sorted(path.name for path in removed) == ["_MEIdead", "_MEIlegacyold"]
    assert not dead.exists() and not legacy_old.exists()
    assert own.exists() and alive.exists() and legacy_new.exists() and other_app.exists()
    assert update.sweep_unpacked(None) == []


def test_housekeeping_clears_a_failed_update_and_a_bundle_moved_aside(tmp_path, monkeypatch):
    import os
    import time as clock

    from process_studio.worker import update

    app = tmp_path / "Process Studio.app"
    app.mkdir()
    monkeypatch.setenv("PROCESS_STUDIO_APP_ROOT", str(app))
    monkeypatch.setattr(update.sys, "platform", "darwin")
    old_staging = tmp_path / f"{update.STAGING_PREFIX}old"
    new_staging = tmp_path / f"{update.STAGING_PREFIX}new"
    for path in (old_staging, new_staging):
        path.mkdir()
    stamp = clock.time() - update.STALE_AFTER_SECONDS - 60
    os.utime(old_staging, (stamp, stamp))
    previous = tmp_path / "Process Studio.app.previous"
    previous.mkdir()
    log = tmp_path / "process-studio-update.log"
    log.write_text("x" * (update.UPDATE_LOG_LIMIT + 1))

    update.housekeeping()
    assert not old_staging.exists() and new_staging.exists()
    assert not previous.exists() and app.exists()
    assert log.read_text() == ""


def test_the_windows_updater_stops_what_still_runs_from_the_application(tmp_path, monkeypatch):
    """Windows will not replace a file a process has open, and every worker
    is a python.exe: the updater waits half a minute for anything running
    from inside the application, then stops it, before it copies."""
    app = tmp_path / "Process Studio"
    app.mkdir()
    (app / "ProcessStudio.exe").write_bytes(b"")
    staged = tmp_path / "staged" / "unpacked"
    staged.mkdir(parents=True)
    monkeypatch.setattr(update.sys, "platform", "win32")
    command, _ = update.write_updater(app, staged, [11])
    script = Path(command[-1]).read_text(encoding="utf-8")
    stop = next(line for line in script.splitlines() if line.startswith("powershell"))
    assert f"$root = '{app}\\'" in stop
    assert "Stop-Process" in stop and "AddSeconds(30)" in stop
    # a batch file eats % and a double quote would end the argument
    body = stop.split('-Command "', 1)[1].rsplit('" >>', 1)[0]
    assert "%" not in body and '"' not in body
    assert script.index("powershell") < script.index("robocopy")


def test_the_last_update_s_failure_is_read_back(tmp_path):
    """The updater runs after the application has quit; its log is how the
    next start learns that it failed, and why."""
    app = tmp_path / "Process Studio"
    app.mkdir()
    log = tmp_path / "process-studio-update.log"
    assert update.last_update(app) is None
    log.write_text(
        "\n==== Mon 12/01/2026 10:00:00.00\n  application: x\n  updated\n"
        "\n==== Thu 12/04/2026  9:12:03.51\n  application: x\n"
        "  stopping 4242 C:\\Process Studio\\resources\\python\\python.exe\n"
        "\t2026/12/04 09:12:40 ERROR 32 (0x00000020) Copying File python312.dll\n"
        "  FAILED: could not write into x.\n",
        encoding="utf-8",
    )
    report = update.last_update(app)
    assert report["failed"] is True and report["ok"] is False
    assert report["when"].startswith("Thu 12/04/2026")
    assert any("ERROR 32" in line and "python312.dll" in line for line in report["problems"])
    assert any(line.startswith("stopping 4242") for line in report["problems"])
    log.write_text(log.read_text() + "\n==== Thu 12/04/2026 10:00:00.00\n  updated\n", encoding="utf-8")
    assert update.last_update(app)["ok"] is True

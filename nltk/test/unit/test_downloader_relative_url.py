"""
A package url in the data index may be relative to the index itself, as in a
mirror of nltk_data that is served from another host or path.  The downloader
resolves it against the index URL (like a browser resolves a link against its
page), keeps an absolute url as it is, and still checks the resolved URL with
pathsec.urlopen before anything is fetched.

These tests run nltk's own Downloader against a loopback HTTP server.
"""

import os
import pathlib

import pytest

from nltk import downloader
from nltk.test.unit.test_attack_downloader_zip_expanded import (  # noqa: F401  (the fixture: a private root, an outside dir, a server)
    box,
    make_index,
    package_attrs,
    run_download,
    tiny_package,
)


def unwrapped(output):
    """The downloader's messages, without the [nltk_data] line wrapping."""
    return " ".join(output.replace("[nltk_data]", " ").split())


def serve_index(server, index_path, url, pid="tiny"):
    """Serve an index at *index_path* whose one package has *url*; return the
    index URL and the package bytes."""
    blob = tiny_package(pid)
    server.body(index_path, make_index([package_attrs(pid, blob, url)]))
    return server.url(index_path), blob


@pytest.mark.parametrize(
    "url, served_at",
    [
        ("packages/corpora/tiny.zip", "/mirror/packages/corpora/tiny.zip"),
        ("./packages/corpora/tiny.zip", "/mirror/packages/corpora/tiny.zip"),
        ("../elsewhere/tiny.zip", "/elsewhere/tiny.zip"),
        ("/root/tiny.zip", "/root/tiny.zip"),
    ],
)
def test_relative_package_url_resolves_against_the_index_url(box, url, served_at):
    root, outside, dl, server = box
    index_url, blob = serve_index(server, "/mirror/index.xml", url)
    server.body(served_at, blob)

    d = downloader.Downloader(server_index_url=index_url, download_dir=str(dl))
    assert d.info("tiny").url == server.url(served_at)

    result, output = run_download(index_url, dl, "tiny")
    assert result is True, output
    assert served_at in server.hits
    assert (dl / "corpora" / "tiny" / "words.txt").is_file()


def test_absolute_package_url_is_kept_as_it_is(box):
    root, outside, dl, server = box
    absolute = server.url("/pkgs/tiny.zip")
    index_url, blob = serve_index(server, "/mirror/index.xml", absolute)
    server.body("/pkgs/tiny.zip", blob)

    d = downloader.Downloader(server_index_url=index_url, download_dir=str(dl))
    assert d.info("tiny").url == absolute

    result, output = run_download(index_url, dl, "tiny")
    assert result is True, output


def test_package_url_follows_a_changed_index_url(box):
    """The same relative url resolves against whichever index it came from."""
    root, outside, dl, server = box
    first, blob = serve_index(server, "/a/index.xml", "tiny.zip")
    second, _ = serve_index(server, "/b/index.xml", "tiny.zip")

    d = downloader.Downloader(server_index_url=first, download_dir=str(dl))
    assert d.info("tiny").url == server.url("/a/tiny.zip")
    d.url = second
    assert d.info("tiny").url == server.url("/b/tiny.zip")


@pytest.mark.parametrize(
    "url",
    [
        # a relative url cannot reach what an absolute one could not:
        # resolved, it is checked like any other URL before the fetch
        "//169.254.169.254/latest/tiny.zip",
        "//10.0.0.1/tiny.zip",
        "//[::1]/tiny.zip",
        # an absolute url with another scheme is kept, and refused as before
        "file:///etc/passwd",
        "ftp://127.0.0.1/tiny.zip",
    ],
)
def test_resolved_package_url_is_still_checked_before_the_fetch(box, url):
    root, outside, dl, server = box
    index_url, _ = serve_index(server, "/mirror/index.xml", url)

    result, output = run_download(index_url, dl, "tiny")
    assert result is False
    assert "Error downloading" in output
    assert "Security Violation" in unwrapped(output)
    assert not (dl / "corpora" / "tiny.zip").exists()
    # nothing but the index was fetched from the test server
    assert server.hits == ["/mirror/index.xml"]


def test_relative_package_url_in_a_local_file_index(box):
    """A copy of nltk_data on disk works as it is: the index's relative urls
    resolve to files beside it, which pathsec still checks like any path."""
    root, outside, dl, server = box
    mirror = root / "mirror"
    (mirror / "packages" / "corpora").mkdir(parents=True)
    blob = tiny_package()
    (mirror / "packages" / "corpora" / "tiny.zip").write_bytes(blob)
    (mirror / "index.xml").write_bytes(
        make_index([package_attrs("tiny", blob, "packages/corpora/tiny.zip")])
    )
    index_url = (mirror / "index.xml").as_uri()

    d = downloader.Downloader(server_index_url=index_url, download_dir=str(dl))
    assert d.info("tiny").url == (mirror / "packages/corpora/tiny.zip").as_uri()

    result, output = run_download(index_url, dl, "tiny")
    assert result is True, output
    assert (dl / "corpora" / "tiny" / "words.txt").is_file()


def test_relative_package_url_in_a_local_file_index_cannot_leave_the_root(box):
    root, outside, dl, server = box
    blob = tiny_package()
    (outside / "tiny.zip").write_bytes(blob)
    mirror = root / "mirror"
    mirror.mkdir()
    # a relative url that climbs out of the root to a file it may not read
    escape = pathlib.Path(os.path.relpath(outside / "tiny.zip", mirror)).as_posix()
    assert escape.startswith("../")
    (mirror / "index.xml").write_bytes(
        make_index([package_attrs("tiny", blob, escape)])
    )

    result, output = run_download((mirror / "index.xml").as_uri(), dl, "tiny")
    assert result is False
    assert "Error downloading" in output
    assert "Security Violation" in unwrapped(output)
    assert not (dl / "corpora" / "tiny.zip").exists()

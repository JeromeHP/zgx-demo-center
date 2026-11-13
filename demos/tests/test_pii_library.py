"""PII agent: "My documents", the one place a presenter's files are kept.

It writes customer documents to disk, so the tests are about not writing them
anywhere else: no path traversal, no overwrites, readable types only, and a
folder git can never pick up.
"""

from __future__ import annotations

import subprocess

import pytest

from _pii_import import DEMO, load

library, documents = load("backend.library", "backend.documents")


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "LIBRARY_DIR", tmp_path)
    return tmp_path


def test_save_list_read_delete(lib):
    f = library.save("Q3 intake.txt", b"Patient Ana Ferreira, (303) 555-0177.")
    assert f["name"] == "Q3 intake.txt" and f["kind"] == "txt"
    assert [x["name"] for x in library.list_files()] == ["Q3 intake.txt"]
    assert library.read("Q3 intake.txt").startswith(b"Patient")
    library.delete("Q3 intake.txt")
    assert library.list_files() == []


def test_never_overwrites(lib):
    a = library.save("report.pdf", b"%PDF-1.7 a")
    b = library.save("report.pdf", b"%PDF-1.7 b")
    assert (a["name"], b["name"]) == ("report.pdf", "report (2).pdf")
    assert library.read("report.pdf") == b"%PDF-1.7 a"


@pytest.mark.parametrize("name", ["../../etc/passwd.txt", "/etc/hosts.txt", "..\\..\\x.txt", "sub/dir/x.txt"])
def test_names_cannot_escape_the_folder(lib, name):
    saved = library.save(name, b"hello there")
    assert "/" not in saved["name"] and "\\" not in saved["name"]
    assert (lib / saved["name"]).is_file()
    outside = lib.parent / f"outside-{lib.name}.txt"
    outside.write_text("not yours")
    for sneaky in (f"../{outside.name}", str(outside), f"..%2F{outside.name}"):
        with pytest.raises(library.LibraryError):
            library.read(sneaky)
        with pytest.raises(library.LibraryError):
            library.delete(sneaky)
    assert outside.exists()


def test_rejects_unreadable_types_empty_and_oversize(lib, monkeypatch):
    with pytest.raises(library.LibraryError):
        library.save("macro.xlsm", b"PK")
    with pytest.raises(library.LibraryError):
        library.save("empty.pdf", b"")
    monkeypatch.setattr(documents, "MAX_UPLOAD_BYTES", 10)
    with pytest.raises(library.LibraryError):
        library.save("big.txt", b"x" * 11)


def test_unavailable_when_folder_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "LIBRARY_DIR", tmp_path / "nope")
    assert not library.available() and library.list_files() == []
    with pytest.raises(library.LibraryError):
        library.save("a.txt", b"hello")


def test_folder_is_git_ignored():
    probe = DEMO / "my-documents" / "customer.pdf"
    r = subprocess.run(["git", "check-ignore", "-q", str(probe)], cwd=DEMO)
    assert r.returncode == 0, "my-documents/ must be git-ignored: it holds customer files"


def test_api_round_trip(lib):
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient
    (main,) = load("backend.main")
    main.library.LIBRARY_DIR = lib          # main imported its own copy of the module
    c = TestClient(main.app)
    assert c.get("/api/library").json() == {"available": True, "files": [], "max_mb": 15}
    r = c.post("/api/library", files=[("files", ("a.txt", b"Call Ana at (303) 555-0177.", "text/plain")),
                                      ("files", ("b.exe", b"MZ", "application/octet-stream"))])
    body = r.json()
    assert [f["name"] for f in body["saved"]] == ["a.txt"] and len(body["errors"]) == 1
    assert c.get("/api/library/a.txt/file").content.startswith(b"Call Ana")
    assert c.get("/api/library/..%2F..%2Fetc%2Fpasswd/file").status_code == 404
    assert c.delete("/api/library/a.txt").json() == {"deleted": "a.txt"}
    assert c.post("/api/runs", data={"library_file": "a.txt"}).status_code == 404


def test_frontend_assets_are_versioned_and_revalidated():
    """A label fix once never reached the presenter: index.html was re-fetched,
    but the browser kept running a heuristically cached app.js/app.css."""
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient
    (main,) = load("backend.main")
    c = TestClient(main.app)
    page = c.get("/app/")
    assert page.headers["cache-control"] == "no-cache"
    assert 'href="app.css?v=' in page.text and 'src="app.js?v=' in page.text
    asset = c.get("/app/app.js")
    assert asset.status_code == 200 and asset.headers["cache-control"] == "no-cache"

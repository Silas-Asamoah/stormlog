"""A bundle is publishable only with no secret left in it."""

from __future__ import annotations

from pathlib import Path

from stormlog.infer.sanitize import sanitize_bundle

SECRET = "plantedSecretValue-0123"


def test_a_clean_bundle_is_publishable(tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "commands.sh").write_text("TOKEN=${TOKEN} vllm serve m\n")
    report = sanitize_bundle(tmp_path, [SECRET])
    assert report == {
        "publishable": True,
        "files_scanned": 1,
        "secrets_checked": 1,
        "hits": [],
    }


def test_planted_secrets_and_token_shapes_are_found_by_file_and_line(
    tmp_path: Path,
) -> None:
    (tmp_path / "server.log").write_text(f"starting\nkey is {SECRET}\n")
    (tmp_path / "c1.jsonl").write_text(
        '{"a": 1}\n{"headers": "Authorization: Bearer abcdefghijk12345"}\n'
    )
    (tmp_path / "env.txt").write_text(
        "HF=hf_abcdefghijklmnopqrstuvwxyz\nKEY=sk-abcdefghijklmnopqrstuvwx\n"
    )
    report = sanitize_bundle(tmp_path, [SECRET])
    found = {(hit["file"], hit["line"], hit["kind"]) for hit in report["hits"]}
    assert report["publishable"] is False
    assert found == {
        ("server.log", 2, "secret_value"),
        ("c1.jsonl", 2, "bearer"),
        ("env.txt", 1, "huggingface_token"),
        ("env.txt", 2, "sk_key"),
    }
    # A hit never repeats the value it found.
    assert SECRET not in str(report)


def test_multiline_and_transformed_credentials_block_publication(
    tmp_path: Path,
) -> None:
    import base64
    import gzip
    import urllib.parse

    multiline_secret = "lineOneSecret\nlineTwoSecret"
    (tmp_path / "multiline.txt").write_text(f"prefix\n{multiline_secret}\nsuffix\n")
    (tmp_path / "pem.txt").write_text(
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw\n-----END PRIVATE KEY-----\n"
    )
    (tmp_path / "json-escaped.jsonl").write_text(
        '{"key": "\\u0068f_abcdefghijklmnopqrstuvwxyz"}\n'
        '{"pem": "-----BEGIN RSA PRIVATE KEY-----\\nabcdef\\n-----END RSA PRIVATE KEY-----"}\n'
    )
    (tmp_path / "urlencoded.log").write_text(
        "q=" + urllib.parse.quote(f"Bearer {SECRET}", safe="") + "\n"
    )
    (tmp_path / "b64.log").write_text(
        base64.b64encode(SECRET.encode()).decode("ascii") + "\n"
    )
    (tmp_path / "hex.log").write_text(SECRET.encode().hex() + "\n")
    with gzip.open(tmp_path / "trace.json.gz", "wt", encoding="utf-8") as handle:
        handle.write(f'{{"note": "{SECRET}"}}\n')

    report = sanitize_bundle(tmp_path, [SECRET, multiline_secret])
    assert report["publishable"] is False
    by_file = {hit["file"] for hit in report["hits"]}
    assert by_file == {
        "multiline.txt",
        "pem.txt",
        "json-escaped.jsonl",
        "urlencoded.log",
        "b64.log",
        "hex.log",
        "trace.json.gz",
    }
    assert SECRET not in str(report)
    assert "lineOneSecret" not in str(report)


def test_corrupt_gzip_file_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "broken.gz").write_bytes(b"\x1f\x8bnot-valid-gzip")
    report = sanitize_bundle(tmp_path, [SECRET])
    assert report["publishable"] is False
    assert any(hit["kind"].startswith("unscannable_gzip") for hit in report["hits"])

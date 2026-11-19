"""Bounded-download and checksum checks without contacting data providers."""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import prepare_data as api


class FakeResponse(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status, self.headers = status, headers
        self.bytes_read = 0

    def read(self, size=-1):
        data = super().read(size)
        self.bytes_read += len(data)
        return data


def fixture():
    text = b"date,runoff\n2008-01-01,3.5\n"
    member = "forcing/site.txt"
    compressor = zlib.compressobj(wbits=-15)
    payload = compressor.compress(text) + compressor.flush()
    crc = zlib.crc32(text)
    header = struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, 8, 0, 0,
                         crc, len(payload), len(text), len(member), 0)
    data = header + member.encode() + payload
    row = dict(path="camels/site.txt", bytes=len(text), sha256=hashlib.sha256(text).hexdigest(),
        bundled=False, url="https://example.invalid/archive.zip", archive_bytes=10000,
        zip_member=dict(name=member, flags=0, method=8, crc32=crc, compressed=len(payload), size=len(text), offset=123),
        suggested_range=dict(start=123, end_inclusive=122 + len(data), response_bytes=len(data)))
    return text, data, row


class DataPreparationTests(unittest.TestCase):
    def test_cli_sibling_metadata_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "raw"
            relative = os.path.relpath(root, api.ROOT)
            command = [sys.executable, "-I", "-B", str(Path(api.__file__).resolve())]
            copied = subprocess.run(
                command + ["copy-metadata", "--raw-root", relative],
                cwd=api.ROOT, text=True, capture_output=True, timeout=30,
            )
            self.assertEqual(copied.returncode, 0, copied.stderr)
            self.assertEqual(json.loads(copied.stdout), {"metadata_files": 7, "network_used": False})
            checked = subprocess.run(
                command + ["verify", "--raw-root", relative],
                cwd=api.ROOT, text=True, capture_output=True, timeout=30,
            )
            self.assertEqual(checked.returncode, 2, checked.stderr)
            report = json.loads(checked.stdout)
            self.assertEqual(report["verified_files"], 7)
            self.assertEqual(len(report["missing"]), 130)
            self.assertEqual(report["changed"], [])

    def test_cli_rejects_path_resolving_inside_the_repository(self):
        relative = "../" + api.ROOT.name + "/unused-raw-directory"
        result = subprocess.run(
            [sys.executable, "-I", "-B", str(Path(api.__file__).resolve()),
             "copy-metadata", "--raw-root", relative],
            cwd=api.ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Use a raw directory separate", result.stderr)
        self.assertFalse((api.ROOT / "unused-raw-directory").exists())

    def test_exact_range_extracts_expected_member(self):
        text, data, row = fixture()
        response = FakeResponse(data, 206, {"Content-Range": f"bytes 123-{122 + len(data)}/10000"})
        result, count = api.download(row, opener=lambda request, timeout: response)
        self.assertEqual(result, text)
        self.assertEqual(count, len(data))

    def test_full_archive_fallback_is_rejected_before_body_read(self):
        _, _, row = fixture()
        response = FakeResponse(b"do not read", 200, {})
        with self.assertRaisesRegex(ValueError, "no full-archive fallback"):
            api.download(row, opener=lambda request, timeout: response)
        self.assertEqual(response.bytes_read, 0)

    def test_wrong_range_is_rejected_before_body_read(self):
        _, data, row = fixture()
        response = FakeResponse(data, 206, {"Content-Range": f"bytes 0-{len(data)-1}/10000"})
        with self.assertRaises(ValueError):
            api.download(row, opener=lambda request, timeout: response)
        self.assertEqual(response.bytes_read, 0)

    def test_zip_checksum_and_length_mismatch_are_rejected(self):
        _, data, row = fixture()
        with self.assertRaises(ValueError):
            api.decode_member(data, dict(row, sha256="0" * 64))
        with self.assertRaises(ValueError):
            api.decode_member(data, dict(row, bytes=2))

    def test_extra_direct_response_is_bounded_and_rejected(self):
        response = FakeResponse(b"x" * 1000, 200, {})
        row = dict(url="https://example.invalid/chunk", bytes=4)
        with self.assertRaises(ValueError):
            api.download(row, opener=lambda request, timeout: response)
        self.assertEqual(response.bytes_read, 5)

    def test_cached_wrong_file_is_not_replaced(self):
        text, _, row = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.txt"
            path.write_bytes(b"original")
            with self.assertRaises(ValueError):
                api.save_new(path, text, row)
            self.assertEqual(path.read_bytes(), b"original")

    def test_source_path_must_stay_in_raw_root(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("../escape", str(Path(directory).resolve() / "absolute"), "x/../../escape"):
                with self.assertRaises(ValueError):
                    api.local(Path(directory), name)


if __name__ == "__main__":
    unittest.main()

"""Check distribution paths and portable tool discovery without network access."""
import json
import os
from pathlib import Path, PureWindowsPath
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import verify_repository as repository
from runoff_response.gefs_streaming import HttpRanges


class DistributionPathTests(unittest.TestCase):
    def test_detects_paths_in_source_json_and_documentation(self):
        absolute = str(Path(__file__).resolve())
        examples = [
            ("source.py", "raw = " + repr(absolute)),
            ("source.py", "# Source: " + absolute),
            ("recipe.json", json.dumps({"raw": absolute})),
            ("README.md", "Read `" + absolute + "`."),
        ]
        for name, text in examples:
            with self.subTest(name=name, text=text):
                self.assertTrue(repository.scan_text(name, text))

    def test_detects_windows_paths_and_local_file_uris(self):
        drive = str(PureWindowsPath("Z:" + chr(92), "runoff", "input.json"))
        for value in (drive, Path(__file__).resolve().as_uri()):
            self.assertTrue(repository.scan_text("README.md", "Read `" + value + "`."))

    def test_accepts_web_addresses_and_repository_paths(self):
        text = "[Data](https://example.org/source/a.json) and `recipe/layout/source.json`."
        self.assertEqual(repository.scan_text("README.md", text), [])
        self.assertEqual(repository.scan_text("source.py", 'value = "../runoff-data"'), [])
        self.assertEqual(repository.scan_text(".gitignore", os.sep + "tmp/\n"), [])

    def test_distinguishes_relative_suffixes_from_rooted_fstrings(self):
        suffix = os.sep + "configuration" + os.sep
        source = "\n".join([
            "prefix = 'run'",
            "joined = prefix + " + repr(suffix),
            "branch = prefix + (" + repr(suffix) + " if ready else 'results')",
            "part = prefix.split(" + repr(suffix) + ")[0]",
            "formatted = f'{prefix}" + suffix + "{name}'",
        ])
        self.assertEqual(repository.scan_text("source.py", source), [])
        absolute = Path(__file__).resolve().as_posix()
        self.assertTrue(repository.scan_text("source.py", 'value = f"' + absolute + '/{name}"'))


class CurlDiscoveryTests(unittest.TestCase):
    def test_missing_tool_does_not_reserve_a_transfer(self):
        with tempfile.TemporaryDirectory() as directory:
            ranges = HttpRanges(directory)
            with patch("runoff_response.gefs_streaming.shutil.which", return_value=None), \
                    patch("runoff_response.gefs_streaming.subprocess.run") as request:
                with self.assertRaisesRegex(RuntimeError, "available on PATH"):
                    ranges.fetch({"id": "member-00"})
            request.assert_not_called()
            self.assertEqual(ranges.reserved, 0)
            self.assertEqual(ranges.charged, 0)
            self.assertFalse(list(Path(directory).rglob("attempt-*.json")))

    def test_discovered_tool_preserves_range_contract_and_cache_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = str(root / "tools" / "curl")
            ranges = HttpRanges(root / "responses")
            job = dict(id="member-00", range=(0, 3), object_size_bytes=4,
                       url="https://example.invalid/forecast.grib2", etag='"fixture"')

            def response(command, **kwargs):
                self.assertEqual(command[0], executable)
                self.assertEqual(command[command.index("--range") + 1], "0-3")
                self.assertEqual(command[command.index("--max-filesize") + 1], "4")
                self.assertEqual(command[command.index("--proto") + 1], "=https")
                body = Path(command[command.index("--output") + 1])
                headers = Path(command[command.index("--dump-header") + 1])
                body.write_bytes(b"data")
                headers.write_text('HTTP/2 206\nETag: "fixture"\nContent-Range: bytes 0-3/4\n')
                fields = dict(http_code=206, url_effective=job["url"], size_download=4,
                              size_header=headers.stat().st_size)
                return subprocess.CompletedProcess(command, 0, json.dumps(fields), "")

            with patch("runoff_response.gefs_streaming.shutil.which", return_value=executable) as discover, \
                    patch("runoff_response.gefs_streaming.subprocess.run", side_effect=response) as request:
                result = ranges.fetch(job)
            discover.assert_called_once_with("curl")
            request.assert_called_once()
            self.assertTrue(result["committed"])
            self.assertEqual(Path(result["payload_path"]).read_bytes(), b"data")
            self.assertEqual(ranges.reserved, 0)
            with patch("runoff_response.gefs_streaming.shutil.which", side_effect=AssertionError("Cached reads need no tool")):
                self.assertTrue(ranges.fetch(job)["cache_reused"])


if __name__ == "__main__":
    unittest.main()

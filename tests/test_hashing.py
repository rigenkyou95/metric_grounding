import hashlib
import tempfile
import unittest
from pathlib import Path

from metric_grounding.utils.hashing import sha256_bytes, sha256_file, sha256_lines

# NIST FIPS 180-2 test vector for "abc".
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


class TestHashing(unittest.TestCase):
    def test_known_vector(self):
        self.assertEqual(sha256_bytes(b"abc"), ABC_SHA256)

    def test_file_matches_bytes_across_chunk_boundaries(self):
        data = bytes(range(256)) * 41  # 10496 bytes, not a multiple of the chunk size
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "blob.bin"
            p.write_bytes(data)
            expected = hashlib.sha256(data).hexdigest()
            for chunk in (1, 7, 1024, 1 << 20):
                self.assertEqual(sha256_file(p, chunk_bytes=chunk), expected)

    def test_invalid_chunk(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x"
            p.write_bytes(b"x")
            with self.assertRaises(ValueError):
                sha256_file(p, chunk_bytes=0)

    def test_lines_canonical_form_and_order(self):
        frames = ["0000000000", "0000000001"]
        self.assertEqual(sha256_lines(frames),
                         sha256_bytes(b"0000000000\n0000000001\n"))
        self.assertNotEqual(sha256_lines(frames), sha256_lines(frames[::-1]))
        self.assertEqual(sha256_lines([]), sha256_bytes(b""))

    def test_lines_reject_newlines(self):
        with self.assertRaises(ValueError):
            sha256_lines(["a\nb"])


if __name__ == "__main__":
    unittest.main()

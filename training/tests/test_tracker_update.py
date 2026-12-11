import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from causalvc import voice, weights

OLD, NEW, OTHER = b"old shared tracker", b"updated tracker", b"someone's own tracker"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TrackerUpdateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.wdir = self.tmp / "weights"
        self.served = self.tmp / "served" / "pitch.pt"
        self.served.parent.mkdir()
        self.served.write_bytes(NEW)
        self.patches = [
            patch.object(weights, "FOLDER", self.wdir),
            patch.object(weights, "TRACKER_URL", self.served.as_uri()),
            patch.object(weights, "TRACKER_SHA", sha(NEW)),
            patch.object(weights, "OLD_TRACKERS", (sha(OLD),)),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def base(self, name: str, tracker: bytes) -> Path:
        folder = weights.base_folder(name)
        folder.mkdir(parents=True)
        (folder / "pitch.pt").write_bytes(tracker)
        return folder

    def test_old_trackers_are_replaced_in_every_official_base_and_others_kept(self):
        default, v4, aa = self.base("default", OLD), self.base("v4", OLD), self.base("v4-aa", OTHER)
        with patch.object(weights, "download", wraps=weights.download) as fetch:
            weights.refresh_tracker()
        self.assertEqual(fetch.call_count, 1)  # once, copied to both
        self.assertEqual((default / "pitch.pt").read_bytes(), NEW)
        self.assertEqual((v4 / "pitch.pt").read_bytes(), NEW)
        self.assertEqual((aa / "pitch.pt").read_bytes(), OTHER)
        self.assertEqual(sorted(p.name for p in self.wdir.rglob("*") if p.is_file()), ["pitch.pt"] * 3)  # nothing left over

    def test_nothing_is_downloaded_once_up_to_date(self):
        self.base("default", NEW)
        with patch.object(weights, "download", side_effect=AssertionError("nothing should be downloaded")):
            weights.refresh_tracker()

    def test_offline_or_a_bad_download_keeps_the_old_tracker(self):
        default = self.base("default", OLD)
        with patch.object(weights, "TRACKER_URL", (self.tmp / "missing.pt").as_uri()):
            weights.refresh_tracker()  # no exception
        self.assertEqual((default / "pitch.pt").read_bytes(), OLD)
        with patch.object(weights, "TRACKER_SHA", sha(b"something else")):
            weights.refresh_tracker()
        self.assertEqual((default / "pitch.pt").read_bytes(), OLD)
        self.assertEqual([p.name for p in self.wdir.rglob("*") if p.is_file()], ["pitch.pt"])

    def test_a_cut_off_download_or_a_folder_in_use_never_stops_setup(self):
        import http.client
        default, v4 = self.base("default", OLD), self.base("v4", OLD)
        with patch.object(weights, "download", side_effect=http.client.IncompleteRead(b"")):
            weights.refresh_tracker()
        self.assertEqual((default / "pitch.pt").read_bytes(), OLD)
        real = weights.os.replace

        def locked(src, dst):  # the default base's file is in use; v4's is not
            if Path(dst).parent == default:
                raise PermissionError("in use")
            return real(src, dst)

        with patch.object(weights.os, "replace", side_effect=locked):
            weights.refresh_tracker()
        self.assertEqual((default / "pitch.pt").read_bytes(), OLD)
        self.assertEqual((v4 / "pitch.pt").read_bytes(), NEW)
        self.assertEqual(sorted(p.name for p in self.wdir.rglob("*") if p.is_file()), ["pitch.pt"] * 2)
        weights.refresh_tracker()  # next launch
        self.assertEqual((default / "pitch.pt").read_bytes(), NEW)

    def test_turned_off_with_an_empty_address(self):
        default = self.base("default", OLD)
        with patch.object(weights, "TRACKER_URL", ""):
            weights.refresh_tracker()
        self.assertEqual((default / "pitch.pt").read_bytes(), OLD)

    def test_a_voice_built_on_the_old_shared_tracker_does_not_carry_it(self):
        decoder = self.tmp / "decoder.pt"
        torch.save({"encoder": None}, decoder)
        old, own = self.tmp / "old.pt", self.tmp / "own.pt"
        old.write_bytes(OLD)
        own.write_bytes(OTHER)
        self.assertEqual(voice.own_parts({"pitch": str(old)}, [self.tmp], decoder), {})
        self.assertEqual(voice.own_parts({"pitch": str(own)}, [self.tmp], decoder), {"pitch": own})


if __name__ == "__main__":
    unittest.main()

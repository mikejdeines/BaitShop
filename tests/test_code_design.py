import csv
import json
import tempfile
import unittest
from pathlib import Path

from baitshop.code_design import download_ljcr_csv


class DownloadLjcrCsvTests(unittest.TestCase):
    def test_selects_cover_and_writes_headerless_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            cover_path = Path(directory) / "covers.json"
            output_path = Path(directory) / "cover.csv"
            rows = [[1, 2, 3], [1, 2, 4], [1, 3, 4]]
            cover_path.write_text(json.dumps({"C(4,3,2)": rows, "C(5,3,2)": [[1, 4, 5]]}, indent=2))
            download_ljcr_csv(4, 3, 2, output_path, cover_path)
            with output_path.open(newline="") as source:
                self.assertEqual(list(csv.reader(source)), [[str(i) for i in row] for row in rows])

    def test_invalid_covers_leave_existing_output_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            cover_path = Path(directory) / "covers.json"
            output_path = Path(directory) / "cover.csv"
            output_path.write_text("existing output\n")
            for covers in ([], {}, {"C(4,3,2)": []}, {"C(4,3,2)": [[1, 2]]},
                           {"C(4,3,2)": [[1, 2, 5]]}, {"C(4,3,2)": [[1, 1, 2]]},
                           {"C(4,3,2)": [[1, 2, "3"]]}):
                with self.subTest(covers=covers):
                    cover_path.write_text(json.dumps(covers, indent=2))
                    with self.assertRaises(ValueError):
                        download_ljcr_csv(4, 3, 2, output_path, cover_path)
                    self.assertEqual(output_path.read_text(), "existing output\n")


if __name__ == "__main__":
    unittest.main()

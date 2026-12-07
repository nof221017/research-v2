import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from freetext_capture import parse_args, read_freetext, video_output_path


class FreeTextCaptureTests(unittest.TestCase):
    def test_video_output_path_uses_free_text_filename(self):
        path = video_output_path(3, 12, "validation/probe")

        self.assertEqual(path.name, "s03_f12.mp4")
        self.assertEqual(
            path.parent,
            PROJECT_ROOT / "data" / "validation" / "probe",
        )

    def test_invalid_save_directory_is_rejected(self):
        with self.assertRaises(ValueError):
            video_output_path(3, 1, "tmp")

    def test_parse_args_defaults_to_collected(self):
        with patch.object(
            sys,
            "argv",
            ["freetext_capture.py", "3", "1"],
        ):
            args = parse_args()

        self.assertEqual(args.subject_index, 3)
        self.assertEqual(args.recording_index, 1)
        self.assertEqual(args.save_dir, "collected")

    def test_read_freetext_inserts_newlines_and_supports_backspace(self):
        keys = ["日", "本", "語", "\x08", "文", "\r", "改", "行", "\x1b"]
        with (
            patch("freetext_capture.msvcrt.getwch", side_effect=keys),
            patch("builtins.print") as print_mock,
        ):
            answer = read_freetext()

        self.assertEqual(answer, "日本文\n改行")
        rendered_text = "".join(
            str(call.args[0])
            for call in print_mock.call_args_list
            if call.args
        )
        self.assertNotIn("自由入力（Enterで確定", rendered_text)

    def test_cursor_navigation_edits_text_at_cursor(self):
        keys = [
            "a", "b", "c", "d",
            "\xe0", "K",
            "\xe0", "K",
            "X",
            "\xe0", "G",
            ">",
            "\xe0", "O",
            "<",
            "\x1b",
        ]
        with (
            patch("freetext_capture.msvcrt.getwch", side_effect=keys),
            patch("builtins.print"),
        ):
            answer = read_freetext()

        self.assertEqual(answer, ">abXcd<")

    def test_up_and_down_arrows_move_between_lines(self):
        keys = [
            "a", "b", "c", "d", "\r", "e", "f",
            "\xe0", "H",
            "X",
            "\xe0", "P",
            "Y",
            "\x1b",
        ]
        with (
            patch("freetext_capture.msvcrt.getwch", side_effect=keys),
            patch("builtins.print"),
        ):
            answer = read_freetext()

        self.assertEqual(answer, "abXcd\nefY")


if __name__ == "__main__":
    unittest.main()

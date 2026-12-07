"""Capture free-form text input and its corresponding webcam video."""

import argparse
import msvcrt
import unicodedata
from pathlib import Path

from experiment_utils import validate_index
from prompt_capture import SAVE_DIRECTORIES, ensure_video_output_available
from video_recorder import CameraRecorder, PROJECT_ROOT


def video_output_path(
    subject_index: int,
    recording_index: int,
    save_dir: str,
) -> Path:
    if save_dir not in SAVE_DIRECTORIES:
        raise ValueError(f"無効な保存先です: {save_dir}")

    filename = f"s{subject_index:02d}_f{recording_index:02d}.mp4"
    return PROJECT_ROOT / "data" / save_dir / filename


def display_width(text: str) -> int:
    width = 0
    for character in text:
        if unicodedata.combining(character):
            continue
        width += (
            2
            if unicodedata.east_asian_width(character) in ("F", "W")
            else 1
        )
    return width


def render_freetext(
    answer: str,
    cursor: int,
    previous_line_count: int,
) -> int:
    lines = answer.split("\n")
    output = ["\033[2J" if previous_line_count == 0 else "", "\033[H"]

    for row in range(max(previous_line_count, len(lines))):
        output.append(f"\033[{row + 1};1H\033[2K")
    for row, line in enumerate(lines, start=1):
        output.append(f"\033[{row};1H{line}")

    before_cursor = answer[:cursor]
    cursor_row = before_cursor.count("\n") + 1
    cursor_column = display_width(before_cursor.rsplit("\n", 1)[-1]) + 1
    output.append(f"\033[{cursor_row};{cursor_column}H")
    print("".join(output), end="", flush=True)
    return len(lines)


def move_cursor_vertically(
    answer: str,
    cursor: int,
    direction: int,
) -> int:
    current_line_start = answer.rfind("\n", 0, cursor) + 1
    current_line_end = answer.find("\n", cursor)
    if current_line_end == -1:
        current_line_end = len(answer)
    column = cursor - current_line_start

    if direction < 0:
        if current_line_start == 0:
            return cursor
        target_line_end = current_line_start - 1
        target_line_start = answer.rfind("\n", 0, target_line_end) + 1
    else:
        if current_line_end == len(answer):
            return cursor
        target_line_start = current_line_end + 1
        target_line_end = answer.find("\n", target_line_start)
        if target_line_end == -1:
            target_line_end = len(answer)

    return target_line_start + min(column, target_line_end - target_line_start)


def read_freetext() -> str:
    """Read editable multiline text until Escape is pressed."""
    answer = ""
    cursor = 0
    previous_line_count = 0
    previous_line_count = render_freetext(
        answer,
        cursor,
        previous_line_count,
    )

    while True:
        character = msvcrt.getwch()

        if character == "\x1b":
            cursor = len(answer)
            render_freetext(answer, cursor, previous_line_count)
            print()
            return answer

        if character in ("\r", "\n"):
            answer = answer[:cursor] + "\n" + answer[cursor:]
            cursor += 1
            previous_line_count = render_freetext(
                answer,
                cursor,
                previous_line_count,
            )
            continue

        if character in ("\x00", "\xe0"):
            key = msvcrt.getwch()
            if key == "K":
                cursor = max(0, cursor - 1)
            elif key == "M":
                cursor = min(len(answer), cursor + 1)
            elif key == "H":
                cursor = move_cursor_vertically(answer, cursor, -1)
            elif key == "P":
                cursor = move_cursor_vertically(answer, cursor, 1)
            elif key == "G":
                cursor = answer.rfind("\n", 0, cursor) + 1
            elif key == "O":
                next_newline = answer.find("\n", cursor)
                cursor = len(answer) if next_newline == -1 else next_newline
            elif key == "S" and cursor < len(answer):
                answer = answer[:cursor] + answer[cursor + 1:]
            previous_line_count = render_freetext(
                answer,
                cursor,
                previous_line_count,
            )
            continue

        if character == "\x08":
            if cursor > 0:
                answer = answer[:cursor - 1] + answer[cursor:]
                cursor -= 1
                previous_line_count = render_freetext(
                    answer,
                    cursor,
                    previous_line_count,
                )
            continue

        if character.isprintable():
            answer = answer[:cursor] + character + answer[cursor:]
            cursor += 1
            previous_line_count = render_freetext(
                answer,
                cursor,
                previous_line_count,
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="自由入力とWebカメラ映像を同時に収集します。",
    )
    parser.add_argument("subject_index", type=int, help="被験者のインデックス")
    parser.add_argument(
        "recording_index",
        type=int,
        help="自由入力録画のインデックス",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="使用するカメラ番号（既定値: 0）",
    )
    parser.add_argument(
        "--save-dir",
        choices=SAVE_DIRECTORIES,
        default="collected",
        help="動画の保存先（既定値: collected）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="同名の既存動画を上書きする",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        validate_index("被験者番号", args.subject_index)
        validate_index("録画番号", args.recording_index)
        video_path = video_output_path(
            args.subject_index,
            args.recording_index,
            args.save_dir,
        )
        ensure_video_output_available(video_path, force=args.force)
    except (FileExistsError, ValueError) as error:
        raise SystemExit(f"エラー: {error}") from error

    recorder = CameraRecorder(
        output_path=video_path,
        camera_index=args.camera_index,
        show_window=False,
        quiet=True,
    )
    recorder.start()

    if not recorder.wait_until_ready():
        recorder.stop()
        recorder.join()
        raise recorder.error or RuntimeError(
            "カメラを起動できなかったため、入力を開始できません。"
        )

    try:
        answer = read_freetext()
    finally:
        recorder.stop()
        recorder.join()

    print(f"入力を終了しました（{len(answer)}文字）。")


if __name__ == "__main__":
    main()

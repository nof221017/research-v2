"""Webカメラのライブ映像を表示します。"""

import argparse


def show_webcam(camera_index: int = 0) -> None:
    import cv2

    capture = cv2.VideoCapture(camera_index)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"カメラを開けませんでした: index={camera_index}")

        while True:
            success, frame = capture.read()
            if not success:
                raise RuntimeError(
                    f"カメラから映像を取得できませんでした: index={camera_index}"
                )

            cv2.imshow("Webcam Preview", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Webカメラのライブ映像をウィンドウに表示します。"
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="使用するカメラ番号（既定値: 0）",
    )
    args = parser.parse_args()

    try:
        show_webcam(args.camera_index)
    except RuntimeError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

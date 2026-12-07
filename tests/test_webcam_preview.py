import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from webcam_preview import show_webcam


class WebcamPreviewTests(unittest.TestCase):
    def test_displays_frames_and_releases_camera_without_recording(self):
        cv2 = MagicMock()
        capture = cv2.VideoCapture.return_value
        capture.isOpened.return_value = True
        frame = object()
        capture.read.return_value = (True, frame)
        cv2.waitKey.return_value = ord("q")

        with patch.dict(sys.modules, {"cv2": cv2}):
            show_webcam(camera_index=2)

        cv2.VideoCapture.assert_called_once_with(2)
        cv2.imshow.assert_called_once_with("Webcam Preview", frame)
        cv2.VideoWriter.assert_not_called()
        capture.release.assert_called_once_with()
        cv2.destroyAllWindows.assert_called_once_with()

    def test_releases_camera_when_it_cannot_be_opened(self):
        cv2 = MagicMock()
        capture = cv2.VideoCapture.return_value
        capture.isOpened.return_value = False

        with patch.dict(sys.modules, {"cv2": cv2}):
            with self.assertRaisesRegex(RuntimeError, "index=0"):
                show_webcam()

        capture.release.assert_called_once_with()
        cv2.destroyAllWindows.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()

"""Failure and shutdown handling, with fake workers: no models, camera or GPU.

Only the standard library is imported at module level so spawned fake workers stay light.
"""
import multiprocessing as mp
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _fake(stage, stop, display_stop=None):
    mode = os.environ.get(f"FAKE_{stage}", "run")
    if mode == "raise":
        raise MemoryError(f"fake {stage} crash")
    if mode == "return":
        return
    if mode == "quit":
        time.sleep(1)
        display_stop.value = True
        return
    while mode == "hang" or not stop.value:
        time.sleep(0.05)


def fake_capture(**kw):
    _fake("capture", kw["capture_stop"])


def fake_yolo(**kw):
    _fake("yolo", kw["yolo_stop"])


def fake_tracker(**kw):
    _fake("tracker", kw["track_stop"])


def fake_display(**kw):
    _fake("display", kw["display_stop"], kw["display_stop"])


def fake_single_cam(**kw):
    if kw["cam_id"] == "bad":
        raise SystemExit(1)
    time.sleep(2)
    Path(os.environ["FAKE_MARKER"]).write_text("finished")


class RecordedProcess(mp.Process):
    """Remembers every instance, so tests can check each started worker was reaped."""
    made = []
    fail_start_for = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        RecordedProcess.made.append(self)

    def start(self):
        if self._target is RecordedProcess.fail_start_for:
            raise OSError("fake start failure")
        super().start()


class Base(unittest.TestCase):
    def setUp(self):
        self.old_cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        os.chdir(self.tmp.name)  # keeps test log files out of the project
        self.env = mock.patch.dict(os.environ)
        self.env.start()
        RecordedProcess.made, RecordedProcess.fail_start_for = [], None

    def tearDown(self):
        self.env.stop()
        os.chdir(self.old_cwd)
        self.tmp.cleanup()


class SingleCam(Base):
    def setUp(self):
        super().setUp()
        import main_single_cam_function as m
        self.m = m
        self.nvml = mock.MagicMock()
        self.nvml.NVMLError = RuntimeError
        self.nvml.nvmlDeviceGetHandleByIndex.side_effect = RuntimeError("no GPU in tests")
        patcher = mock.patch.multiple(
            m, capture_video=fake_capture, yolo_worker=fake_yolo, tracker_worker=fake_tracker,
            display_worker=fake_display, Process=RecordedProcess, pynvml=self.nvml, JOIN_TIMEOUT=3)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_cam(self, **modes):
        os.environ.update({f"FAKE_{k}": v for k, v in modes.items()})
        self.m.single_cam("unused", "vid", "test", use_face=False)

    def assert_all_reaped(self):
        for p in RecordedProcess.made:
            if p.pid is not None:
                self.assertIsNotNone(p.exitcode, f"{p.name} still running")

    def assert_fails(self, **modes):
        with self.assertRaises(SystemExit) as ctx:
            self.run_cam(**modes)
        self.assertEqual(ctx.exception.code, 1)
        self.assert_all_reaped()

    def test_worker_crash_at_startup(self):
        self.assert_fails(tracker="raise")

    def test_unexpected_exit_code_zero(self):
        self.assert_fails(yolo="return")

    def test_display_exit_without_q(self):
        self.assert_fails(display="return")

    def test_capture_failure(self):
        self.assert_fails(capture="raise")

    def test_normal_end_of_video(self):
        self.run_cam(capture="return")
        self.assert_all_reaped()

    def test_q_quits_cleanly(self):
        self.run_cam(display="quit")
        self.assert_all_reaped()

    def test_hung_worker_is_terminated_and_joined(self):
        self.run_cam(capture="return", yolo="hang")
        self.assert_all_reaped()
        self.assertNotEqual(RecordedProcess.made[1].exitcode, 0)  # yolo had to be terminated

    def test_start_failure_cleans_up_started_workers(self):
        RecordedProcess.fail_start_for = fake_tracker
        with self.assertRaises(OSError):
            self.run_cam()
        self.assertEqual(sum(p.pid is not None for p in RecordedProcess.made), 2)
        self.assert_all_reaped()

    def test_monitor_failure_does_not_stop_the_pipeline(self):
        self.nvml.nvmlInit.side_effect = RuntimeError("fake NVML failure")
        self.run_cam(capture="return")
        self.assert_all_reaped()

    def test_setup_failure_after_start_cleans_up(self):
        with mock.patch.object(self.m.logging, "FileHandler", side_effect=RuntimeError("fake setup failure")):
            with self.assertRaisesRegex(RuntimeError, "fake setup"):
                self.run_cam()
        self.assertEqual(sum(p.pid is not None for p in RecordedProcess.made), 4)
        self.assert_all_reaped()


class Capture(Base):
    def test_ready_timeout(self):
        from capture import capture_video
        with self.assertRaises(TimeoutError):
            capture_video("unused", None, mp.Value("b", False), "test", "vid",
                          ready=mp.Value("i", 0), n_ready=1, ready_timeout=0.3)

    def test_error_inside_loop_is_raised_and_container_closed(self):
        import capture
        container = mock.MagicMock()
        container.streams.video[0].average_rate = 24
        container.demux.side_effect = ValueError("fake decode error")
        with mock.patch.object(capture.av, "open", return_value=container):
            with self.assertRaisesRegex(ValueError, "fake decode"):
                capture.capture_video("unused", None, mp.Value("b", False), "test", "vid")
        container.close.assert_called_once()


class MultiCam(Base):
    def test_one_camera_fails_while_other_finishes(self):
        import main_multi_cam
        for name in ("bad.mp4", "good.mp4"):
            Path(name).touch()
        os.environ["FAKE_MARKER"] = str(Path("marker.txt").resolve())
        with mock.patch.object(main_multi_cam, "single_cam", fake_single_cam):
            with self.assertRaises(SystemExit) as ctx:
                main_multi_cam.main(["--source", "bad.mp4", "--source", "good.mp4"])
        self.assertIn("bad.mp4", str(ctx.exception))
        self.assertNotIn("good.mp4", str(ctx.exception))
        self.assertTrue(Path("marker.txt").exists())


if __name__ == "__main__":
    unittest.main()

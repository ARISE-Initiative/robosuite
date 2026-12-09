"""
opencv renderer class.
"""
import platform
import queue
import threading

import cv2
import numpy as np


class _DisplayThread:
    """One process-wide thread that owns every fast-mode OpenCV window.

    OpenCV's Qt and GTK backends stay bound to the first thread that opened a window, so a second
    display thread (e.g. for the viewer robosuite recreates on every hard reset) shows nothing and
    blocks. This thread is started once and outlives the viewers; viewers hand it their newest
    frame or a request to destroy their window.
    """

    _instance = None
    _instance_lock = threading.Lock()

    @classmethod
    def get(cls):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._frames = {}  # window name -> (newest unshown frame, key queue of its viewer)
        self._destroy = []  # (window name, event set once it is destroyed)
        self._windows = set()
        threading.Thread(target=self._loop, name="opencv-viewer", daemon=True).start()

    def show(self, name, im, keys):
        with self._lock:
            self._frames[name] = (im, keys)  # replaces a frame not shown yet
        self._wake.set()

    def destroy(self, name):
        done = threading.Event()
        with self._lock:
            self._frames.pop(name, None)
            self._destroy.append((name, done))
        self._wake.set()
        done.wait(timeout=1.0)

    def _loop(self):
        """Flip, show and poll the windows. Only ever touches finished numpy frames."""
        while True:
            self._wake.wait(timeout=0.1)
            self._wake.clear()
            with self._lock:
                frames, self._frames = self._frames, {}
                destroy, self._destroy = self._destroy, []
            for name, done in destroy:
                if name in self._windows:
                    cv2.destroyWindow(name)
                    self._windows.discard(name)
                done.set()
            keys = None
            for name, (im, keys) in frames.items():
                cv2.imshow(name, cv2.cvtColor(cv2.flip(im, 0), cv2.COLOR_RGB2BGR))
                if name not in self._windows:
                    cv2.moveWindow(name, 0, 0)
                    self._windows.add(name)
            if self._windows or destroy:
                key = cv2.pollKey()
                if key != -1 and keys is not None:
                    keys.put(key)


class OpenCVViewer:
    def __init__(self, sim, fast=False):
        """
        Args:
            sim (MjSim): simulation to render from.
            fast (bool): show frames from a background display thread. The frame is still rendered
                on the calling thread (all OpenGL work stays there); the display thread only flips,
                shows and polls the window, which takes several ms per frame and releases the GIL.
                render() then costs about the offscreen render alone, so a real-time control loop
                is not slowed down by the window. Key presses are still delivered to
                keypress_callback on the calling thread, from render(). All fast viewers in a
                process share one display thread, so viewers recreated on hard resets keep
                showing. Ignored on macOS, where OpenCV windows must be driven from the main
                thread. Do not mix fast and non-fast viewers in one process: OpenCV's GUI backend
                stays bound to the first thread that opened a window.
        """
        # TODO: update this appropriately - need to get screen dimensions
        self.width = 1280
        self.height = 800

        self.sim = sim
        self.set_camera(camera_id=0)
        self._window_name = "offscreen render"
        self._has_window = False
        self.keypress_callback = None

        self.fast = bool(fast) and platform.system() != "Darwin"
        self._keys = queue.Queue()  # keys read by the display thread, delivered from render()
        self._shown = False  # a frame was handed to the display thread

    def set_camera(self, camera_id=None, camera_name=None, width=None, height=None):
        """
        Set the camera view to the specified camera ID.

        Args:
            camera_id (int or list): id(s) of the camera to set the current viewer to
            camera_name (str or list or None): name(s) of the camera to set the current viewer to
        """

        # enforce exactly one arg
        assert (camera_id is not None) or (camera_name is not None)
        assert (camera_id is None) or (camera_name is None)

        # set width and height
        if width is not None:
            self.width = width
        if height is not None:
            self.height = height

        if camera_id is not None:
            if isinstance(camera_id, int):
                camera_id = [camera_id]
            self.camera_names = [self.sim.model.camera_id2name(cam_id) for cam_id in camera_id]
        else:
            if isinstance(camera_name, str):
                camera_name = [camera_name]
            self.camera_names = list(camera_name)

    def render(self):
        if self.fast:
            # raw RGB frames; the display thread does the flip and the BGR conversion
            im = [
                self.sim.render(camera_name=cam_name, height=self.height, width=self.width)
                for cam_name in self.camera_names
            ]
            self._render_fast(im[0] if len(im) == 1 else np.concatenate(im, axis=1))
            return

        # get frame with offscreen renderer (assumes that the renderer already exists)
        im = [
            self.sim.render(camera_name=cam_name, height=self.height, width=self.width)[..., ::-1]
            for cam_name in self.camera_names
        ]
        im = np.concatenate(im, axis=1)  # concatenate horizontally

        # write frame to window
        im = np.flip(im, axis=0)
        cv2.imshow(self._window_name, im)
        if (platform.system() != "Darwin") and (not self._has_window):
            # move window to top left of screen, and ensure we only move window on creation
            cv2.moveWindow(self._window_name, 0, 0)
        key = cv2.waitKey(1)
        if self.keypress_callback is not None:
            self.keypress_callback(key)
        self._has_window = True

    def _render_fast(self, im):
        """Hand the frame (RGB, OpenGL row order) to the display thread and deliver queued keys."""
        _DisplayThread.get().show(self._window_name, im, self._keys)
        self._shown = True
        while not self._keys.empty():
            key = self._keys.get_nowait()
            if self.keypress_callback is not None:
                self.keypress_callback(key)

    def add_keypress_callback(self, keypress_callback):
        self.keypress_callback = keypress_callback

    def close_window(self):
        """
        Helper method to close the active window.
        """
        if self._shown:
            # the shared display thread owns the window
            _DisplayThread.get().destroy(self._window_name)
            self._shown = False
            return
        if self._has_window:
            cv2.destroyWindow(self._window_name)
            cv2.waitKey(1)
        self._has_window = False

    def close(self):
        """
        Any cleanup to close renderer.
        """

        # NOTE: assume that @sim will get cleaned up outside the renderer - just delete the reference
        self.sim = None

        # close window
        self.close_window()

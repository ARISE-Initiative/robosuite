"""
opencv renderer class.
"""
import platform
import queue
import threading

import cv2
import numpy as np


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
                keypress_callback on the calling thread, from render(). Ignored on macOS, where
                OpenCV windows must be driven from the main thread. Do not mix fast and non-fast
                viewers in one process: OpenCV's GTK backend stays bound to the first thread that
                opened a window.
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
        self._frames = queue.Queue(maxsize=1)  # newest frame only; render() replaces an unshown one
        self._keys = queue.Queue()  # keys read by the display thread, delivered from render()
        self._stop = threading.Event()
        self._display_thread = None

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
        if self._display_thread is None:
            self._stop.clear()
            self._display_thread = threading.Thread(target=self._display_loop, name="opencv-viewer", daemon=True)
            self._display_thread.start()
        try:
            self._frames.put_nowait(im)
        except queue.Full:
            try:
                self._frames.get_nowait()  # drop the frame the display thread has not shown yet
            except queue.Empty:
                pass
            self._frames.put_nowait(im)
        while not self._keys.empty():
            key = self._keys.get_nowait()
            if self.keypress_callback is not None:
                self.keypress_callback(key)

    def _display_loop(self):
        """Owns the window: flip, show and poll it. Only ever touches finished numpy frames."""
        while not self._stop.is_set():
            try:
                im = self._frames.get(timeout=0.1)
            except queue.Empty:
                continue
            cv2.imshow(self._window_name, cv2.cvtColor(cv2.flip(im, 0), cv2.COLOR_RGB2BGR))
            if not self._has_window:
                cv2.moveWindow(self._window_name, 0, 0)
                self._has_window = True
            key = cv2.pollKey()
            if key != -1:
                self._keys.put(key)
        if self._has_window:
            cv2.destroyWindow(self._window_name)
            cv2.pollKey()
        self._has_window = False

    def add_keypress_callback(self, keypress_callback):
        self.keypress_callback = keypress_callback

    def close_window(self):
        """
        Helper method to close the active window.
        """
        if self._display_thread is not None:
            # the display thread owns the window, so it destroys it on its way out
            self._stop.set()
            self._display_thread.join(timeout=1.0)
            self._display_thread = None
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

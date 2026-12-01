"""
Tests EGLGLContext.free() and MjRenderContext.__del__() context preservation.
"""

import ctypes
import importlib
import importlib.util
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


class _FakeEGLHandle:
    """Minimal EGL context handle exposing an integer .address attribute."""

    def __init__(self, address):
        self.address = address

    def __bool__(self):
        return self.address != 0

    def __eq__(self, other):
        return isinstance(other, _FakeEGLHandle) and self.address == other.address


class _FakeEGLState:
    """In-memory EGL state tracker simulating MakeCurrent, DestroyContext, and ReleaseThread."""

    def __init__(self):
        self.NO_CONTEXT = _FakeEGLHandle(0)
        self.NO_DISPLAY = _FakeEGLHandle(0)
        self.NO_SURFACE = _FakeEGLHandle(0)
        self.DISPLAY = _FakeEGLHandle(999)
        self.current_context = self.NO_CONTEXT
        self.next_ctx_id = 1
        self.destroyed = []
        self.make_current_calls = []

    def build_egl_module(self):
        egl = types.ModuleType("mujoco.egl.egl_ext")
        egl.EGL_NO_CONTEXT = self.NO_CONTEXT
        egl.EGL_NO_DISPLAY = self.NO_DISPLAY
        egl.EGL_NO_SURFACE = self.NO_SURFACE
        egl.EGL_SUCCESS = 0
        egl.EGL_TRUE = 1
        egl.EGL_PLATFORM_DEVICE_EXT = 1
        egl.EGL_RED_SIZE = 1
        egl.EGL_GREEN_SIZE = 2
        egl.EGL_BLUE_SIZE = 3
        egl.EGL_ALPHA_SIZE = 4
        egl.EGL_DEPTH_SIZE = 5
        egl.EGL_STENCIL_SIZE = 6
        egl.EGL_COLOR_BUFFER_TYPE = 7
        egl.EGL_RGB_BUFFER = 8
        egl.EGL_SURFACE_TYPE = 9
        egl.EGL_PBUFFER_BIT = 10
        egl.EGL_RENDERABLE_TYPE = 11
        egl.EGL_OPENGL_BIT = 12
        egl.EGL_NONE = 13
        egl.EGL_OPENGL_API = 14
        egl.EGLConfig = lambda: MagicMock()

        state = self

        def eglQueryDevicesEXT():
            return [_FakeEGLHandle(100)]

        def eglGetPlatformDisplayEXT(*_args):
            return state.DISPLAY

        def eglInitialize(*_args):
            return egl.EGL_TRUE

        def eglGetError():
            return egl.EGL_SUCCESS

        def eglChooseConfig(_display, _attrs, _cfg, _size, num_configs):
            num_configs.value = 1
            return egl.EGL_TRUE

        def eglBindAPI(_api):
            return egl.EGL_TRUE

        def eglCreateContext(_display, _cfg, _share, _attribs):
            handle = _FakeEGLHandle(state.next_ctx_id)
            state.next_ctx_id += 1
            return handle

        def eglMakeCurrent(_display, _draw, _read, ctx):
            state.make_current_calls.append(ctx)
            state.current_context = ctx
            return egl.EGL_TRUE

        def eglGetCurrentContext():
            return state.current_context

        def eglDestroyContext(_display, ctx):
            state.destroyed.append(ctx)
            return egl.EGL_TRUE

        def eglReleaseThread():
            state.current_context = state.NO_CONTEXT
            return egl.EGL_TRUE

        def eglTerminate(_display):
            return egl.EGL_TRUE

        egl.eglQueryDevicesEXT = eglQueryDevicesEXT
        egl.eglGetPlatformDisplayEXT = eglGetPlatformDisplayEXT
        egl.eglInitialize = eglInitialize
        egl.eglGetError = eglGetError
        egl.eglChooseConfig = eglChooseConfig
        egl.eglBindAPI = eglBindAPI
        egl.eglCreateContext = eglCreateContext
        egl.eglMakeCurrent = eglMakeCurrent
        egl.eglGetCurrentContext = eglGetCurrentContext
        egl.eglDestroyContext = eglDestroyContext
        egl.eglReleaseThread = eglReleaseThread
        egl.eglTerminate = eglTerminate
        return egl


_MISSING = object()


@pytest.fixture
def fake_egl_env(monkeypatch):
    """Install fake mujoco, PyOpenGL, and optional modules and restore module cache on teardown."""
    target_modules = (
        ("robosuite.renderers.context.egl_context", "robosuite.renderers.context", "egl_context"),
        ("robosuite.utils.binding_utils", "robosuite.utils", "binding_utils"),
    )
    saved_modules = {mod_name: sys.modules.get(mod_name, _MISSING) for mod_name, _, _ in target_modules}
    saved_pkg_attrs = {}
    for _, pkg_name, attr_name in target_modules:
        pkg = sys.modules.get(pkg_name)
        if pkg is not None:
            saved_pkg_attrs[(pkg_name, attr_name)] = getattr(pkg, attr_name, _MISSING)

    state = _FakeEGLState()
    egl_ext_mod = state.build_egl_module()

    for mod_name in ("termcolor", "cv2", "h5py", "pynput", "hid", "numba"):
        if importlib.util.find_spec(mod_name) is None and mod_name not in sys.modules:
            stub = types.ModuleType(mod_name)
            if mod_name == "termcolor":
                stub.colored = lambda text, *args, **kwargs: text
            elif mod_name == "numba":
                stub.jit = lambda *args, **kwargs: lambda fn: fn
            monkeypatch.setitem(sys.modules, mod_name, stub)

    mujoco_mod = types.ModuleType("mujoco")
    mujoco_mod.__file__ = ""
    mujoco_mod.MjModel = MagicMock
    mujoco_mod.MjData = MagicMock
    mujoco_mod.mjr_readPixels = MagicMock()
    mujoco_mod.MjrRect = MagicMock(return_value=SimpleNamespace())
    mujoco_egl_mod = types.ModuleType("mujoco.egl")
    mujoco_egl_mod.egl_ext = egl_ext_mod
    mujoco_mod.egl = mujoco_egl_mod
    mujoco_viewer_mod = types.ModuleType("mujoco.viewer")
    mujoco_mod.viewer = mujoco_viewer_mod
    monkeypatch.setitem(sys.modules, "mujoco", mujoco_mod)
    monkeypatch.setitem(sys.modules, "mujoco.egl", mujoco_egl_mod)
    monkeypatch.setitem(sys.modules, "mujoco.egl.egl_ext", egl_ext_mod)
    monkeypatch.setitem(sys.modules, "mujoco.viewer", mujoco_viewer_mod)
    monkeypatch.setattr(ctypes, "WinDLL", MagicMock())

    opengl_mod = types.ModuleType("OpenGL")
    opengl_error_mod = types.ModuleType("OpenGL.error")
    opengl_error_mod.GLError = RuntimeError
    opengl_mod.error = opengl_error_mod
    monkeypatch.setitem(sys.modules, "OpenGL", opengl_mod)
    monkeypatch.setitem(sys.modules, "OpenGL.error", opengl_error_mod)
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")

    try:
        for mod_name, _, _ in target_modules:
            sys.modules.pop(mod_name, None)

        egl_context_mod = importlib.import_module("robosuite.renderers.context.egl_context")
        binding_utils_mod = importlib.import_module("robosuite.utils.binding_utils")
        yield state, egl_context_mod, binding_utils_mod
    finally:
        for mod_name, pkg_name, attr_name in target_modules:
            prev_mod = saved_modules[mod_name]
            if prev_mod is _MISSING:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev_mod

            pkg = sys.modules.get(pkg_name)
            if pkg is not None:
                prev_attr = saved_pkg_attrs.get((pkg_name, attr_name), _MISSING)
                if prev_attr is _MISSING:
                    if hasattr(pkg, attr_name):
                        delattr(pkg, attr_name)
                else:
                    setattr(pkg, attr_name, prev_attr)


def test_egl_free_non_current_context_preserves_active_context(fake_egl_env):
    """Freeing an inactive EGLGLContext must not unbind the currently active EGL context."""
    state, egl_context_mod, _ = fake_egl_env
    ctx_old = egl_context_mod.EGLGLContext(64, 64, device_id=0)
    ctx_new = egl_context_mod.EGLGLContext(64, 64, device_id=0)
    ctx_new.make_current()
    assert state.current_context == ctx_new._context

    ctx_old.free()

    assert state.current_context == ctx_new._context


def test_mj_render_context_del_frees_own_context_and_restores_current(fake_egl_env):
    """MjRenderContext.__del__ must free con under its own GL context and restore the active one."""
    state, egl_context_mod, binding_utils_mod = fake_egl_env
    ctx_old = egl_context_mod.EGLGLContext(64, 64, device_id=0)
    old_handle = ctx_old._context
    ctx_new = egl_context_mod.EGLGLContext(64, 64, device_id=0)
    ctx_new.make_current()

    free_context_seen = []

    class _FakeMjrContext:
        def free(self):
            free_context_seen.append(state.current_context)

    render_ctx = binding_utils_mod.MjRenderContext.__new__(binding_utils_mod.MjRenderContext)
    render_ctx.gl_ctx = ctx_old
    render_ctx.con = _FakeMjrContext()
    render_ctx.scn = MagicMock()
    render_ctx.cam = MagicMock()
    render_ctx.vopt = MagicMock()
    render_ctx.pert = MagicMock()

    render_ctx.__del__()

    assert free_context_seen == [old_handle]
    assert state.current_context == ctx_new._context


def test_mj_render_context_del_handles_partial_init(fake_egl_env):
    """MjRenderContext.__del__ must not raise AttributeError if __init__ failed before setting con."""
    _, _, binding_utils_mod = fake_egl_env
    render_ctx = binding_utils_mod.MjRenderContext.__new__(binding_utils_mod.MjRenderContext)
    render_ctx.__del__()

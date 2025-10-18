# author: laowan, v: wx_wanda, date: 2025-10-17

import time

import cv2
import numexpr as ne
import numpy as np
# Helper: Color compression and related controls are handled below; no extra imports needed.
from xlib import avecl as lib_cl
from xlib import os as lib_os
from xlib.image import ImageProcessor
from xlib.image import color_transfer as lib_ct
from xlib.mp import csw as lib_csw
from xlib.python import all_is_not_None

from .BackendBase import (BackendConnection, BackendDB, BackendHost,
                          BackendSignal, BackendWeakHeap, BackendWorker,
                          BackendWorkerState)
# Teeth helper may live either beside FaceMerger.py or under backend/face_merger/Teeth.py
try:
    from .Teeth import build_teeth_mask  # same folder
except Exception:
    try:
        from .face_merger.Teeth import build_teeth_mask  # subfolder package
    except Exception:
        # Fallback: load by filesystem path to avoid package init issues on some installs
        import importlib.util, os
        _fm_dir = os.path.dirname(__file__)
        _teeth_path = os.path.join(_fm_dir, 'face_merger', 'Teeth.py')
        _spec = importlib.util.spec_from_file_location('apps.DeepFaceLive.backend.face_merger.Teeth', _teeth_path)
        if _spec is None or _spec.loader is None:
            raise
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        build_teeth_mask = _mod.build_teeth_mask

# Dynamic eyes helper (landmark-driven eyes mask)
try:
    from .face_merger.Eyes import build_dynamic_eye_mask  # preferred (package)
except Exception:
    try:
        # Fallback to filesystem path to avoid package init issues
        import importlib.util, os
        _fm_dir = os.path.dirname(__file__)
        _eyes_path = os.path.join(_fm_dir, 'face_merger', 'Eyes.py')
        _spec = importlib.util.spec_from_file_location('apps.DeepFaceLive.backend.face_merger.Eyes', _eyes_path)
        if _spec is None or _spec.loader is None:
            raise
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        build_dynamic_eye_mask = _mod.build_dynamic_eye_mask
    except Exception:
        build_dynamic_eye_mask = None


class FaceMerger(BackendHost):

    def __init__(self, weak_heap : BackendWeakHeap, reemit_frame_signal : BackendSignal, bc_in : BackendConnection, bc_out  : BackendConnection, backend_db : BackendDB = None):
        super().__init__(backend_db=backend_db,
                         sheet_cls=Sheet,
                         worker_cls=FaceMergerWorker,
                         worker_state_cls=WorkerState,
                         worker_start_args=[weak_heap, reemit_frame_signal, bc_in, bc_out] )

    def get_control_sheet(self) -> 'Sheet.Host': return super().get_control_sheet()


class FaceMergerWorker(BackendWorker):
    def get_state(self) -> 'WorkerState': return super().get_state()
    def get_control_sheet(self) -> 'Sheet.Worker': return super().get_control_sheet()

    def on_start(self, weak_heap : BackendWeakHeap, reemit_frame_signal : BackendSignal, bc_in : BackendConnection, bc_out : BackendConnection):
        self.weak_heap = weak_heap
        self.reemit_frame_signal = reemit_frame_signal
        self.bc_in = bc_in
        self.bc_out = bc_out
        self.pending_bcd = None
        self.out_merged_frame = None
        self._dpm_dbg_mask = None
        self._dpm_dbg_pts  = None

        lib_os.set_timer_resolution(1)

        state, cs = self.get_state(), self.get_control_sheet()
        cs.device.call_on_selected(self.on_cs_device)
        cs.face_x_offset.call_on_number(self.on_cs_face_x_offset)
        cs.face_y_offset.call_on_number(self.on_cs_face_y_offset)
        cs.face_scale.call_on_number(self.on_cs_face_scale)

        cs.face_mask_source.call_on_flag(self.on_cs_face_mask_source)
        cs.face_mask_celeb.call_on_flag(self.on_cs_face_mask_celeb)
        cs.face_mask_lmrks.call_on_flag(self.on_cs_face_mask_lmrks)

        cs.face_mask_erode.call_on_number(self.on_cs_mask_erode)
        cs.face_mask_blur.call_on_number(self.on_cs_mask_blur)

        cs.color_compression.call_on_number(self.on_cs_color_compression)
        cs.eyes_scale.call_on_number(self.on_cs_eyes_scale)
        cs.eyes_feather.call_on_number(self.on_cs_eyes_feather)
        cs.mouth_feather.call_on_number(self.on_cs_mouth_feather)
        cs.face_opacity.call_on_number(self.on_cs_face_opacity)
        cs.mouth_ellipse_width.call_on_number(self.on_cs_mouth_ellipse_width)
        cs.mouth_ellipse_height.call_on_number(self.on_cs_mouth_ellipse_height)

        # === preserve mouth/teeth controls ===
        cs.preserve_mouth.call_on_flag(self.on_cs_preserve_mouth)
        if hasattr(cs, 'preserve_teeth'):
            cs.preserve_teeth.call_on_flag(self.on_cs_preserve_teeth)
        # 动态保留嘴巴 / 调试叠加
        if hasattr(cs, 'dynamic_preserve_mouth'):
            cs.dynamic_preserve_mouth.call_on_flag(self.on_cs_dynamic_preserve_mouth)
        if hasattr(cs, 'debug_preserve_mouth_overlay'):
            cs.debug_preserve_mouth_overlay.call_on_flag(self.on_cs_debug_preserve_mouth_overlay)
        # 动态保留眼睛
        if hasattr(cs, 'dynamic_preserve_eyes'):
            cs.dynamic_preserve_eyes.call_on_flag(self.on_cs_dynamic_preserve_eyes)

        cs.mouth_radius.call_on_number(self.on_cs_mouth_radius)
        cs.mouth_x.call_on_number(self.on_cs_mouth_x)
        cs.mouth_y.call_on_number(self.on_cs_mouth_y)

        cs.device.enable()
        cs.device.set_choices( ['CPU'] + lib_cl.get_available_devices_info(), none_choice_name='@misc.menu_select')
        cs.device.select(state.device if state.device is not None else 'CPU')

    def on_cs_device(self, idxs, device : lib_cl.DeviceInfo):
        state, cs = self.get_state(), self.get_control_sheet()
        if device is not None and state.device == device:
            if device != 'CPU':
                dev = lib_cl.get_device(device)
                dev.set_target_memory_usage(mb=512)
                lib_cl.set_default_device(dev)

            cs.face_x_offset.enable()
            cs.face_x_offset.set_config(lib_csw.Number.Config(min=-0.5, max=0.5, step=0.001, decimals=3, allow_instant_update=True))
            cs.face_x_offset.set_number(state.face_x_offset if state.face_x_offset is not None else 0.0)

            cs.face_y_offset.enable()
            cs.face_y_offset.set_config(lib_csw.Number.Config(min=-0.5, max=0.5, step=0.001, decimals=3, allow_instant_update=True))
            cs.face_y_offset.set_number(state.face_y_offset if state.face_y_offset is not None else 0.0)

            cs.face_scale.enable()
            cs.face_scale.set_config(lib_csw.Number.Config(min=0.5, max=1.5, step=0.01, decimals=2, allow_instant_update=True))
            cs.face_scale.set_number(state.face_scale if state.face_scale is not None else 1.0)

            cs.face_mask_source.enable()
            cs.face_mask_source.set_flag(state.face_mask_source if state.face_mask_source is not None else True)
            cs.face_mask_celeb.enable()
            cs.face_mask_celeb.set_flag(state.face_mask_celeb if state.face_mask_celeb is not None else True)
            cs.face_mask_lmrks.enable()
            cs.face_mask_lmrks.set_flag(state.face_mask_lmrks if state.face_mask_lmrks is not None else False)

            cs.face_mask_erode.enable()
            cs.face_mask_erode.set_config(lib_csw.Number.Config(min=-400, max=400, step=1, decimals=0, allow_instant_update=True))
            cs.face_mask_erode.set_number(state.face_mask_erode if state.face_mask_erode is not None else 5.0)

            cs.face_mask_blur.enable()
            cs.face_mask_blur.set_config(lib_csw.Number.Config(min=0, max=400, step=1, decimals=0, allow_instant_update=True))
            cs.face_mask_blur.set_number(state.face_mask_blur if state.face_mask_blur is not None else 25.0)

            cs.color_transfer.call_on_selected(self.on_cs_color_transfer)
            cs.color_transfer.enable()
            cs.color_transfer.set_choices(['none','rct'])
            cs.color_transfer.select(state.color_transfer if state.color_transfer is not None else 'rct')

            cs.interpolation.call_on_selected(self.on_cs_interpolation)
            cs.interpolation.enable()
            cs.interpolation.set_choices(['bilinear','bicubic','lanczos4'], none_choice_name=None)
            cs.interpolation.select(state.interpolation if state.interpolation is not None else 'bilinear')

            cs.color_compression.enable()
            cs.color_compression.set_config(lib_csw.Number.Config(min=0.0, max=127.0, step=0.1, decimals=1, allow_instant_update=True))
            cs.color_compression.set_number(state.color_compression if state.color_compression is not None else 1.0)


            cs.face_opacity.enable()
            cs.face_opacity.set_config(lib_csw.Number.Config(min=0.0, max=1.0, step=0.01, decimals=2, allow_instant_update=True))
            cs.face_opacity.set_number(state.face_opacity if state.face_opacity is not None else 1.0)

            # === New: feather + mouth ellipse aspect ===
            cs.eyes_feather.enable(); cs.eyes_feather.set_config(lib_csw.Number.Config(min=0, max=50, step=1, decimals=0, allow_instant_update=True))
            cs.eyes_feather.set_number(state.eyes_feather if state.eyes_feather is not None else 12)

            # eyes scale (controls dynamic eyes ellipse size)
            if hasattr(cs, 'eyes_scale'):
                cs.eyes_scale.enable()
                cs.eyes_scale.set_config(lib_csw.Number.Config(min=0.80, max=1.80, step=0.01, decimals=2, allow_instant_update=True))
                cs.eyes_scale.set_number(state.eyes_scale if state.eyes_scale is not None else 1.15)

            cs.mouth_feather.enable(); cs.mouth_feather.set_config(lib_csw.Number.Config(min=0, max=50, step=1, decimals=0, allow_instant_update=True))
            cs.mouth_feather.set_number(state.mouth_feather if state.mouth_feather is not None else 10)

            # mouth ellipse aspect
            cs.mouth_ellipse_width.enable(); cs.mouth_ellipse_width.set_config(lib_csw.Number.Config(min=0.5, max=2.5, step=0.05, decimals=2, allow_instant_update=True))
            cs.mouth_ellipse_width.set_number(state.mouth_ellipse_width if state.mouth_ellipse_width is not None else 1.40)
            cs.mouth_ellipse_height.enable(); cs.mouth_ellipse_height.set_config(lib_csw.Number.Config(min=0.0, max=2.0, step=0.05, decimals=2, allow_instant_update=True))
            cs.mouth_ellipse_height.set_number(state.mouth_ellipse_height if state.mouth_ellipse_height is not None else 1.00)

            cs.mouth_feather.enable(); cs.mouth_feather.set_config(lib_csw.Number.Config(min=0, max=50, step=1, decimals=0, allow_instant_update=True))
            cs.mouth_feather.set_number(state.mouth_feather if state.mouth_feather is not None else 10)

            # mouth ellipse aspect
            cs.mouth_ellipse_width.enable(); cs.mouth_ellipse_width.set_config(lib_csw.Number.Config(min=0.5, max=2.5, step=0.05, decimals=2, allow_instant_update=True))
            cs.mouth_ellipse_width.set_number(state.mouth_ellipse_width if state.mouth_ellipse_width is not None else 1.40)
            cs.mouth_ellipse_height.enable(); cs.mouth_ellipse_height.set_config(lib_csw.Number.Config(min=0.0, max=2.0, step=0.05, decimals=2, allow_instant_update=True))
            cs.mouth_ellipse_height.set_number(state.mouth_ellipse_height if state.mouth_ellipse_height is not None else 1.00)

            # === Enable and configure preserve mouth/teeth controls ===
            cs.preserve_mouth.enable()
            if hasattr(cs, 'preserve_teeth'):
                try:
                    cs.preserve_teeth.enable()
                except Exception:
                    pass
            cs.mouth_radius.enable(); cs.mouth_x.enable(); cs.mouth_y.enable()

            cs.preserve_mouth.set_flag(state.preserve_mouth if state.preserve_mouth is not None else False)
            if hasattr(cs, 'preserve_teeth'):
                try:
                    cs.preserve_teeth.set_flag(getattr(state, 'preserve_teeth', False) if state.preserve_teeth is not None else False)
                except Exception:
                    pass

            # 动态保留嘴巴 UI 启用与默认值
            if hasattr(cs, 'dynamic_preserve_mouth'):
                try:
                    cs.dynamic_preserve_mouth.enable()
                    cs.dynamic_preserve_mouth.set_flag(getattr(state, 'dynamic_preserve_mouth', False) or False)
                except Exception:
                    pass

            # 动态保留眼睛 UI 启用与默认值
            if hasattr(cs, 'dynamic_preserve_eyes'):
                try:
                    cs.dynamic_preserve_eyes.enable()
                    cs.dynamic_preserve_eyes.set_flag(getattr(state, 'dynamic_preserve_eyes', False) or False)
                except Exception:
                    pass

            # 调试叠加
            if hasattr(cs, 'debug_preserve_mouth_overlay'):
                try:
                    cs.debug_preserve_mouth_overlay.enable()
                    cs.debug_preserve_mouth_overlay.set_flag(getattr(state, 'debug_preserve_mouth_overlay', False) or False)
                except Exception:
                    pass


            cs.mouth_radius.set_config(lib_csw.Number.Config(min=0.04, max=0.40, step=0.005, decimals=3, allow_instant_update=True))
            cs.mouth_radius.set_number(state.mouth_radius if state.mouth_radius is not None else 0.14)

            cs.mouth_x.set_config(lib_csw.Number.Config(min=0.35, max=0.65, step=0.005, decimals=3, allow_instant_update=True))
            cs.mouth_x.set_number(state.mouth_x if state.mouth_x is not None else 0.50)

            cs.mouth_y.set_config(lib_csw.Number.Config(min=0.55, max=0.80, step=0.005, decimals=3, allow_instant_update=True))
            cs.mouth_y.set_number(state.mouth_y if state.mouth_y is not None else 0.66)
        else:
            state.device = device
            self.save_state()
            self.restart()

    def on_cs_face_x_offset(self, face_x_offset):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_x_offset.get_config()
        face_x_offset = state.face_x_offset = float(np.clip(face_x_offset, cfg.min, cfg.max))
        cs.face_x_offset.set_number(face_x_offset)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_y_offset(self, face_y_offset):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_y_offset.get_config()
        face_y_offset = state.face_y_offset = float(np.clip(face_y_offset, cfg.min, cfg.max))
        cs.face_y_offset.set_number(face_y_offset)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_scale(self, face_scale):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_scale.get_config()
        face_scale = state.face_scale = float(np.clip(face_scale, cfg.min, cfg.max))
        cs.face_scale.set_number(face_scale)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_mask_source(self, face_mask_source):
        state, cs = self.get_state(), self.get_control_sheet()
        state.face_mask_source = face_mask_source
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_mask_celeb(self, face_mask_celeb):
        state, cs = self.get_state(), self.get_control_sheet()
        state.face_mask_celeb = face_mask_celeb
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_face_mask_lmrks(self, face_mask_lmrks):
        state, cs = self.get_state(), self.get_control_sheet()
        state.face_mask_lmrks = face_mask_lmrks
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_mask_erode(self, face_mask_erode):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_mask_erode.get_config()
        face_mask_erode = state.face_mask_erode = int(np.clip(face_mask_erode, cfg.min, cfg.max))
        cs.face_mask_erode.set_number(face_mask_erode)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_mask_blur(self, face_mask_blur):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_mask_blur.get_config()
        face_mask_blur = state.face_mask_blur = int(np.clip(face_mask_blur, cfg.min, cfg.max))
        cs.face_mask_blur.set_number(face_mask_blur)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_color_transfer(self, idx, color_transfer):
        state, cs = self.get_state(), self.get_control_sheet()
        state.color_transfer = color_transfer
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_interpolation(self, idx, interpolation):
        state, cs = self.get_state(), self.get_control_sheet()
        state.interpolation = interpolation
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_color_compression(self, v):
        st, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.color_compression.get_config()
        st.color_compression = float(np.clip(v, cfg.min, cfg.max))
        cs.color_compression.set_number(st.color_compression)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_eyes_scale(self, v):
        st, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.eyes_scale.get_config()
        st.eyes_scale = float(np.clip(v, cfg.min, cfg.max))
        cs.eyes_scale.set_number(st.eyes_scale)
        self.save_state(); self.reemit_frame_signal.send()


    def on_cs_face_opacity(self, face_opacity):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.face_opacity.get_config()
        face_opacity = state.face_opacity = float(np.clip(face_opacity, cfg.min, cfg.max))
        cs.face_opacity.set_number(face_opacity)
        self.save_state()
        self.reemit_frame_signal.send()


    def on_cs_preserve_mouth(self, v):
        st = self.get_state()
        st.preserve_mouth = bool(v)
        if st.preserve_mouth:
            # 互斥：开启手动保留时，关闭动态保留
            st.dynamic_preserve_mouth = False
        self.save_state(); self.reemit_frame_signal.send()

    def on_cs_dynamic_preserve_mouth(self, v):
        st = self.get_state()
        st.dynamic_preserve_mouth = bool(v)
        if st.dynamic_preserve_mouth:
            # 互斥：开启动态保留时，关闭手动保留
            st.preserve_mouth = False
        self.save_state(); self.reemit_frame_signal.send()

    def on_cs_dynamic_preserve_eyes(self, v):
        st = self.get_state()
        st.dynamic_preserve_eyes = bool(v)
        self.save_state(); self.reemit_frame_signal.send()

    def on_cs_preserve_teeth(self, v):
        st = self.get_state()
        st.preserve_teeth = bool(v)
        self.save_state(); self.reemit_frame_signal.send()


    def on_cs_mouth_radius(self, v):
        st, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.mouth_radius.get_config()
        st.mouth_radius = float(np.clip(v, cfg.min, cfg.max)); cs.mouth_radius.set_number(st.mouth_radius)
        self.save_state(); self.reemit_frame_signal.send()

    def on_cs_mouth_x(self, v):
        st, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.mouth_x.get_config()
        st.mouth_x = float(np.clip(v, cfg.min, cfg.max)); cs.mouth_x.set_number(st.mouth_x)
        self.save_state(); self.reemit_frame_signal.send()

    def on_cs_mouth_y(self, v):
        st, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.mouth_y.get_config()
        st.mouth_y = float(np.clip(v, cfg.min, cfg.max)); cs.mouth_y.set_number(st.mouth_y)
        self.save_state(); self.reemit_frame_signal.send()

    def on_cs_eyes_feather(self, v):
        st, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.eyes_feather.get_config()
        st.eyes_feather = int(np.clip(v, cfg.min, cfg.max)); cs.eyes_feather.set_number(st.eyes_feather)
        self.save_state(); self.reemit_frame_signal.send()

    def on_cs_mouth_feather(self, v):
        st, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.mouth_feather.get_config()
        st.mouth_feather = int(np.clip(v, cfg.min, cfg.max)); cs.mouth_feather.set_number(st.mouth_feather)
        self.save_state(); self.reemit_frame_signal.send()

    def on_cs_mouth_ellipse_width(self, v):
        st, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.mouth_ellipse_width.get_config()
        st.mouth_ellipse_width = float(np.clip(v, cfg.min, cfg.max)); cs.mouth_ellipse_width.set_number(st.mouth_ellipse_width)
        self.save_state(); self.reemit_frame_signal.send()

    def on_cs_mouth_ellipse_height(self, v):
        st, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.mouth_ellipse_height.get_config()
        st.mouth_ellipse_height = float(np.clip(v, cfg.min, cfg.max)); cs.mouth_ellipse_height.set_number(st.mouth_ellipse_height)
        self.save_state(); self.reemit_frame_signal.send()

    def on_cs_debug_preserve_mouth_overlay(self, v):
        st = self.get_state()
        st.debug_preserve_mouth_overlay = bool(v)
        self.save_state(); self.reemit_frame_signal.send()

    @staticmethod
    def _ellipse_mask(h, w, cx, cy, rx, ry):
        yy, xx = np.ogrid[:h, :w]
        return (((xx - cx)**2)/(rx*rx + 1e-6) + ((yy - cy)**2)/(ry*ry + 1e-6) <= 1.0).astype(np.float32)

    def _extract_pts_from_obj(self, cand):
        # 1) Try common array-returning callables
        try:
            for attr in ('to_np','as_np','as_numpy','numpy','get_points','points','asarray','to_array','to_numpy'):
                if hasattr(cand, attr):
                    fn = getattr(cand, attr)
                    arr = fn() if callable(fn) else fn
                    arr = np.asarray(arr)
                    if isinstance(arr, np.ndarray):
                        if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 3:
                            arr = arr.T
                        if arr.ndim >= 2 and arr.shape[-1] == 2:
                            return arr.astype(np.float32).reshape(-1,2)
        except Exception:
            pass

        # 2) Try common attributes directly
        for name in ('pts','pts_xy','xy','lmrks','ulmrks','landmarks','data','array','values'):
            try:
                if hasattr(cand, name):
                    arr = getattr(cand, name)
                    arr = np.asarray(arr)
                    if isinstance(arr, np.ndarray):
                        if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 3:
                            arr = arr.T
                        if arr.ndim >= 2 and arr.shape[-1] == 2:
                            return arr.astype(np.float32).reshape(-1,2)
            except Exception:
                pass

        # 3) Iterable of point-like items (tuple/list/dict or objects with .x/.y)
        try:
            if hasattr(cand, '__iter__') and not isinstance(cand, (str, bytes)):
                tmp = []
                for i, p in enumerate(cand):
                    if i > 1024:
                        break
                    # object with attributes x,y
                    if hasattr(p, 'x') and hasattr(p, 'y'):
                        try:
                            tmp.append([float(p.x), float(p.y)])
                            continue
                        except Exception:
                            pass
                    # mapping with keys 'x','y'
                    if isinstance(p, dict) and 'x' in p and 'y' in p:
                        try:
                            tmp.append([float(p['x']), float(p['y'])])
                            continue
                        except Exception:
                            pass
                    # indexable pair/sequence
                    try:
                        if isinstance(p, (list, tuple, np.ndarray)) and len(p) >= 2:
                            x, y = float(p[0]), float(p[1])
                            tmp.append([x, y])
                            continue
                    except Exception:
                        pass
                if len(tmp) >= 3:
                    return np.asarray(tmp, dtype=np.float32).reshape(-1,2)
        except Exception:
            pass

        # 4) Scan public attributes for an Nx2 array (last resort)
        try:
            for name in dir(cand):
                if name.startswith('_'):
                    continue
                try:
                    val = getattr(cand, name)
                    arr = np.asarray(val)
                except Exception:
                    continue
                if isinstance(arr, np.ndarray):
                    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 3:
                        arr = arr.T
                    if arr.ndim >= 2 and arr.shape[-1] == 2 and 10 <= arr.shape[0] <= 1000:
                        return arr.astype(np.float32).reshape(-1,2)
        except Exception:
            pass

        # 5) Try cand itself
        try:
            arr = np.asarray(cand)
            if isinstance(arr, np.ndarray):
                if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 3:
                    arr = arr.T
                if arr.ndim >= 2 and arr.shape[-1] == 2:
                    return arr.astype(np.float32).reshape(-1,2)
        except Exception:
            pass

        # 6) Indexed accessor (get/at)
        try:
            if hasattr(cand,'get') and hasattr(cand,'__len__'):
                n = int(min(1024, max(0,len(cand))))
                tmp = []
                for i in range(n):
                    p = cand.get(i)
                    if hasattr(p,'x') and hasattr(p,'y'):
                        tmp.append([float(p.x), float(p.y)])
                    elif isinstance(p, dict) and 'x' in p and 'y' in p:
                        tmp.append([float(p['x']), float(p['y'])])
                if len(tmp) >= 3:
                    return np.asarray(tmp, dtype=np.float32).reshape(-1,2)
        except Exception:
            pass

        return None

    def _debug_dump_landmarks_structure(self, obj, tag='FL2D'):
        # Respect debug flag: do nothing unless overlay/debug is enabled
        try:
            st = self.get_state()
            if not bool(getattr(st, 'debug_preserve_mouth_overlay', False)):
                return
        except Exception:
            pass
        def _safe(s):
            try:
                return str(s)
            except Exception:
                return '<unrepr>'
        try:
            print(f"[DPM] === dump {tag} type={type(obj).__name__} ===")
            # len / size / shape
            try:
                if hasattr(obj, '__len__'):
                    print(f"[DPM] {tag}.len={len(obj)}")
            except Exception:
                pass
            for name in ('shape','size','dtype'):
                try:
                    if hasattr(obj, name):
                        print(f"[DPM] {tag}.{name}={getattr(obj,name)}")
                except Exception:
                    pass
            # public attributes (head)
            try:
                names = [n for n in dir(obj) if not n.startswith('_')]
                print(f"[DPM] {tag}.dir(head)={names[:60]}")
            except Exception:
                pass
            # Probe common attrs / zero-arg callables
            probed = []
            cand_names = ['to_np','as_np','as_numpy','numpy','get_points','points','asarray','to_array','to_numpy',
                          'pts','pts_xy','xy','lmrks','ulmrks','landmarks','data','array','values']
            for n in cand_names:
                if hasattr(obj, n):
                    try:
                        v = getattr(obj, n)
                        v = v() if callable(v) else v
                        a = np.asarray(v)
                        print(f"[DPM] {tag}.{n}: type={type(v).__name__} shape={getattr(a,'shape',None)}")
                        probed.append(n)
                    except Exception as e:
                        print(f"[DPM] {tag}.{n}: <err {e.__class__.__name__}>")
            # Iterable probe (x,y) or dicts
            try:
                if hasattr(obj, '__iter__') and not isinstance(obj,(str,bytes)):
                    sample = []
                    it = iter(obj)
                    for i in range(8):
                        try:
                            p = next(it)
                        except StopIteration:
                            break
                        if hasattr(p,'x') and hasattr(p,'y'):
                            sample.append((float(p.x), float(p.y)))
                        elif isinstance(p, dict) and 'x' in p and 'y' in p:
                            sample.append((float(p['x']), float(p['y'])))
                        else:
                            try:
                                pv = list(p) if not isinstance(p,(list,tuple,np.ndarray)) else p
                                if isinstance(pv,(list,tuple,np.ndarray)) and len(pv)>=2:
                                    sample.append((float(pv[0]), float(pv[1])))
                            except Exception:
                                sample.append(_safe(p)[:40])
                    if sample:
                        print(f"[DPM] {tag} iterable sample={sample}")
            except Exception:
                pass
            # Indexed accessor (get/at) if exists
            try:
                if hasattr(obj,'get') and hasattr(obj,'__len__'):
                    n = min(len(obj), 5)
                    demo = []
                    for i in range(n):
                        p = obj.get(i)
                        if hasattr(p,'x') and hasattr(p,'y'):
                            demo.append((float(p.x), float(p.y)))
                        else:
                            demo.append(_safe(p)[:40])
                    print(f"[DPM] {tag}.get(0..{n-1})={demo}")
            except Exception:
                pass
        except Exception:
            pass

    def _build_keep_mask(self, face_resolution, fsi, face_align_img=None, face_align_lmrks_mask_img=None):
        st = self.get_state()
        self._dpm_dbg_mask = None
        self._dpm_dbg_pts  = None
        h = w = int(face_resolution)
        keep_mask = np.ones((h, w), np.float32)

        # 节流日志时间戳
        if not hasattr(self, '_dpm_log_last'):
            self._dpm_log_last = 0.0

        def _feather(mask, radius):
            if radius <= 0:
                return mask
            k = int(max(1, radius*2) // 2 * 2 + 1)  # odd kernel
            try:
                mask = cv2.GaussianBlur(mask, (k, k), 0, borderType=cv2.BORDER_REPLICATE)
            except Exception:
                pass
            return np.clip(mask, 0.0, 1.0)

        def _poly_mask(pts):
            m = np.zeros((h, w), np.float32)
            try:
                pts_i32 = np.round(np.asarray(pts, dtype=np.float32)).astype(np.int32)
                if pts_i32.ndim == 2:
                    pts_i32 = pts_i32.reshape((-1,1,2))
                cv2.fillConvexPoly(m, pts_i32, 1.0)
            except Exception:
                return None
            return m

        def _dlog(msg, thr=0.25, force=False):
            # Only emit logs when debug overlay is enabled
            try:
                st = self.get_state()
            except Exception:
                st = None
            if not bool(getattr(st, 'debug_preserve_mouth_overlay', False)):
                return
            now = time.time()
            if force or (now - self._dpm_log_last > thr):
                self._dpm_log_last = now
                try:
                    print(msg)
                except Exception:
                    pass

        _dlog(f"[DPM] flags dyn_mouth={getattr(st,'dynamic_preserve_mouth',False)} manual_mouth={getattr(st,'preserve_mouth',False)} dyn_eyes={getattr(st,'dynamic_preserve_eyes',False)}")
        # === Dynamic eyes keep-out (based on aligned landmarks) ===
        if bool(getattr(st, 'dynamic_preserve_eyes', False)) and callable(build_dynamic_eye_mask):
            try:
                feather = int(getattr(st, 'eyes_feather', 0) or 0)
                scale   = float(getattr(st, 'eyes_scale', 1.15) or 1.15)

                # Resolve aligned landmarks (N,2) in pixel coordinates within (w,h)
                pts = None
                # Fast path: ndarray (2,N) or (N,2)
                try:
                    cand0 = getattr(fsi, 'face_align_ulmrks', None)
                    if isinstance(cand0, np.ndarray):
                        a = np.asarray(cand0)
                        if a.ndim == 2:
                            if a.shape[0] == 2 and a.shape[1] >= 3:
                                pts = a.T.astype(np.float32)
                            elif a.shape[1] == 2 and a.shape[0] >= 3:
                                pts = a.astype(np.float32)
                except Exception:
                    pts = None
                # Object with to-numpy like
                if pts is None:
                    try:
                        cand0 = getattr(fsi, 'face_align_ulmrks', None)
                        if hasattr(cand0, 'as_numpy'):
                            a = np.asarray(cand0.as_numpy())
                            if a.ndim == 2:
                                if a.shape[0] == 2 and a.shape[1] >= 3:
                                    pts = a.T.astype(np.float32)
                                elif a.shape[1] == 2 and a.shape[0] >= 3:
                                    pts = a.astype(np.float32)
                    except Exception:
                        pass
                # Generic extractor
                if pts is None:
                    for name in ('face_align_ulmrks','face_ulmrks','ulmrks','lmrks','face_align_lmrks','aligned_ulmrks','aligned_lmrks'):
                        if hasattr(fsi, name):
                            try:
                                pts_try = self._extract_pts_from_obj(getattr(fsi, name))
                                if isinstance(pts_try, np.ndarray) and pts_try.ndim == 2 and pts_try.shape[1] == 2:
                                    pts = pts_try.astype(np.float32)
                                    break
                            except Exception:
                                pass
                # Scale normalized [0..1] -> pixel
                if isinstance(pts, np.ndarray) and pts.size >= 6:
                    try:
                        mx = float(np.max(pts[:,0])); my = float(np.max(pts[:,1]))
                        if mx <= 1.5 and my <= 1.5:
                            pts = np.stack([pts[:,0]*w, pts[:,1]*h], axis=1).astype(np.float32)
                    except Exception:
                        pass

                if isinstance(pts, np.ndarray) and pts.size >= 6:
                    eyes_mask_u8 = build_dynamic_eye_mask((h, w), pts, scale=scale, feather=feather, debug=False)
                    eyes_mask = np.clip((eyes_mask_u8.astype(np.float32) / 255.0), 0.0, 1.0)
                    keep_mask *= (1.0 - eyes_mask)
                    # Debug overlay and stats only when enabled
                    if bool(getattr(st, 'debug_preserve_mouth_overlay', False)):
                        try:
                            if isinstance(getattr(self,'_dpm_dbg_mask',None), np.ndarray):
                                self._dpm_dbg_mask = np.maximum(self._dpm_dbg_mask, eyes_mask)
                            else:
                                self._dpm_dbg_mask = eyes_mask.copy()
                        except Exception:
                            pass
                        try:
                            ys, xs = np.where(eyes_mask > 0.5)
                            if len(xs) > 0:
                                area = int(len(xs))
                                _dlog(f"[DPEyes] mask area={area} bbox=({np.min(xs):.1f},{np.min(ys):.1f})-({np.max(xs):.1f},{np.max(ys):.1f})", thr=0.1, force=True)
                            else:
                                _dlog('[DPEyes] mask empty', thr=0.2, force=True)
                        except Exception:
                            pass
                else:
                    _dlog('[DPEyes] landmarks unresolved; skip eye mask', thr=0.2, force=True)
            except Exception as e:
                _dlog(f'[DPEyes] build failed: {e}', thr=0.2, force=True)

        # === Dynamic mouth keep-out (based on aligned landmarks) ===
        use_dynamic = bool(getattr(st, 'dynamic_preserve_mouth', False))
        if use_dynamic:
            H, W = h, w
            _dlog(f"[DPM] enter dynamic: fa_img={'Y' if face_align_img is not None else 'N'} lm_mask={'Y' if face_align_lmrks_mask_img is not None else 'N'} HxW={H}x{W}")
            # --- hard fallback: face_align_ulmrks is ndarray (2,N) ---
            try:
                cand0 = getattr(fsi,'face_align_ulmrks', None)
                if isinstance(cand0, np.ndarray) and cand0.ndim==2 and cand0.shape[0]==2 and cand0.shape[1]>=3:
                    pts = cand0.T.astype(np.float32)
                    self._dpm_dbg_pts = pts.copy()
                    _dlog(f"[DPM] fast-path face_align_ulmrks ndarray (2,N)->(N,2) shape={pts.shape}", force=True)
                else:
                    pts = None
            except Exception:
                pts = None
            # --- fast path: FLandmarks2D exposes as_numpy() ---
            if pts is None:
                try:
                    cand0 = getattr(fsi,'face_align_ulmrks', None)
                    if hasattr(cand0, 'as_numpy'):
                        arr = cand0.as_numpy()
                        a = np.asarray(arr)
                        if isinstance(a, np.ndarray):
                            if a.ndim == 2 and a.shape[0] == 2 and a.shape[1] >= 3:
                                a = a.T
                            if a.ndim >= 2 and a.shape[-1] == 2 and a.shape[0] >= 3:
                                pts = a.astype(np.float32).reshape(-1,2)
                                self._dpm_dbg_pts = pts.copy()
                                _minx,_miny = float(np.min(pts[:,0])), float(np.min(pts[:,1]))
                                _maxx,_maxy = float(np.max(pts[:,0])), float(np.max(pts[:,1]))
                                _dlog(f"[DPM] fast-path as_numpy -> pts shape={list(pts.shape)} range x[{_minx:.3f},{_maxx:.3f}] y[{_miny:.3f},{_maxy:.3f}]", force=True)
                except Exception:
                    pass
            cand_names = (
                'face_align_ulmrks', 'face_ulmrks', 'ulmrks', 'lmrks',
                'face_align_lmrks', 'aligned_ulmrks', 'aligned_lmrks'
            )
            try:
                avail = [n for n in cand_names if hasattr(fsi, n)]
                _dlog(f"[DPM] fsi landmark fields present: {avail}")
            except Exception:
                pass

            if pts is None:
                for name in cand_names:
                    if not hasattr(fsi, name):
                        continue
                    cand = getattr(fsi, name)
                    try:
                        _dlog(f"[DPM] cand {name} type={type(cand).__name__}", thr=0.15)
                    except Exception:
                        pass
                    try:
                        arr = None
                        # weak_heap 键名
                        if isinstance(cand, str) and hasattr(self, 'weak_heap') and hasattr(self.weak_heap, 'get'):
                            try:
                                arr = self.weak_heap.get(cand)
                                _dlog(f"[DPM] resolve weak_heap key='{name}' ok={arr is not None}")
                            except Exception:
                                arr = None
                        if arr is None:
                            pts_try = self._extract_pts_from_obj(cand)
                            if pts_try is not None:
                                pts = pts_try
                                try:
                                    self._dpm_dbg_pts = pts.copy()
                                    _minx,_miny = float(np.min(pts[:,0])), float(np.min(pts[:,1]))
                                    _maxx,_maxy = float(np.max(pts[:,0])), float(np.max(pts[:,1]))
                                    _dlog(f"[DPM] pts range x[{_minx:.3f},{_maxx:.3f}] y[{_miny:.3f},{_maxy:.3f}]", force=True)
                                except Exception:
                                    self._dpm_dbg_pts = None
                                _dlog(f"[DPM] {name} -> pts shape={list(pts.shape)}")
                                break
                        else:
                            pts_try = self._extract_pts_from_obj(arr)
                            if pts_try is not None:
                                pts = pts_try
                                try:
                                    self._dpm_dbg_pts = pts.copy()
                                    _minx,_miny = float(np.min(pts[:,0])), float(np.min(pts[:,1]))
                                    _maxx,_maxy = float(np.max(pts[:,0])), float(np.max(pts[:,1]))
                                    _dlog(f"[DPM] pts range x[{_minx:.3f},{_maxx:.3f}] y[{_miny:.3f},{_maxy:.3f}]", force=True)
                                except Exception:
                                    self._dpm_dbg_pts = None
                                _dlog(f"[DPM] {name} (from weak_heap) -> pts shape={list(pts.shape)}")
                                break
                    except Exception:
                        pass

            # 兜底：如果有 landmarks 掩膜图，从掩膜提取点
            if face_align_lmrks_mask_img is not None and pts is None:
                try:
                    mask = face_align_lmrks_mask_img
                    if mask.ndim == 3:
                        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
                    ys, xs = np.where(mask > 0)
                    _dlog(f"[DPM] lm_mask shape={list(mask.shape)} nz={len(xs)}")
                    if len(xs) > 0:
                        pts = np.stack([xs, ys], axis=1).astype(np.float32)
                        try:
                            self._dpm_dbg_pts = pts.copy()
                            _minx,_miny = float(np.min(pts[:,0])), float(np.min(pts[:,1]))
                            _maxx,_maxy = float(np.max(pts[:,0])), float(np.max(pts[:,1]))
                            _dlog(f"[DPM] pts range x[{_minx:.3f},{_maxx:.3f}] y[{_miny:.3f},{_maxy:.3f}]", force=True)
                        except Exception:
                            self._dpm_dbg_pts = None
                        _dlog(f"[DPM] pts from lmrks_mask: {len(pts)}")
                except Exception:
                    pass

            if pts is None:
                if not hasattr(self, '_dpm_dumped_once'):
                    self._dpm_dumped_once = True
                    try:
                        if hasattr(fsi, 'face_align_ulmrks'):
                            self._debug_dump_landmarks_structure(getattr(fsi,'face_align_ulmrks'), tag='face_align_ulmrks')
                    except Exception:
                        pass
                try:
                    names = [n for n in dir(fsi.face_align_ulmrks) if not n.startswith('_')][:50]
                    _dlog('[DPM] FL2D dir(head)= '+str(names))
                except Exception:
                    pass
                _dlog('[DPM] no landmarks resolved from fsi or mask. keys=' + str([k for k in dir(fsi) if 'lmrk' in k or 'ulmrk' in k]))
            else:
                # Scale normalized points if needed
                try:
                    mx = float(np.max(pts[:,0])); my = float(np.max(pts[:,1]))
                    if mx <= 1.5 and my <= 1.5:
                        # assume normalized [0,1] -> scale to aligned W,H
                        pts = np.stack([pts[:,0]*W, pts[:,1]*H], axis=1).astype(np.float32)
                        self._dpm_dbg_pts = pts.copy()
                        _minx,_miny = float(np.min(pts[:,0])), float(np.min(pts[:,1]))
                        _maxx,_maxy = float(np.max(pts[:,0])), float(np.max(pts[:,1]))
                        _dlog(f"[DPM] pts range x[{_minx:.3f},{_maxx:.3f}] y[{_miny:.3f},{_maxy:.3f}]", force=True)
                        _dlog('[DPM] pts normalized -> scaled to aligned size')
                except Exception:
                    pass
                # 直接用 Google FaceMesh(468) 嘴部索引：合并“上/下、外/内”四个子环，得到完整嘴巴区域
                MOUTH_OUTER_UPPER = [61,185,40,39,37,0,267,269,270,409,291]
                MOUTH_OUTER_LOWER = [61,146,91,181,84,17,314,405,321,375,291]
                MOUTH_INNER_UPPER = [78,191,80,81,82,13,312,311,310,415,308]
                MOUTH_INNER_LOWER = [78,95,88,178,87,14,317,402,318,324,308]
                # 去重保持顺序
                def _uniq(seq):
                    seen=set(); out=[]
                    for v in seq:
                        if v not in seen:
                            out.append(v); seen.add(v)
                    return out
                MOUTH_OUTER = _uniq(MOUTH_OUTER_UPPER + MOUTH_OUTER_LOWER)
                MOUTH_INNER = _uniq(MOUTH_INNER_UPPER + MOUTH_INNER_LOWER)

                used_outer = []
                used_inner = []
                try:
                    for idx in MOUTH_OUTER:
                        if 0 <= idx < len(pts):
                            used_outer.append(pts[idx])
                    for idx in MOUTH_INNER:
                        if 0 <= idx < len(pts):
                            used_inner.append(pts[idx])
                except Exception:
                    used_outer, used_inner = [], []

                m = None
                if len(used_outer) >= 3:
                    try:
                        outer = np.array(used_outer, dtype=np.float32)
                        outer_hull = cv2.convexHull(outer)
                        m_outer = _poly_mask(outer_hull)
                    except Exception:
                        m_outer = None
                else:
                    m_outer = None

                if len(used_inner) >= 3:
                    try:
                        inner = np.array(used_inner, dtype=np.float32)
                        inner_hull = cv2.convexHull(inner)
                        m_inner = _poly_mask(inner_hull)
                    except Exception:
                        m_inner = None
                else:
                    m_inner = None

                if m_outer is not None:
                    # 使用外唇区域作为排除区域（包含上下嘴唇与内部）。
                    m = m_outer.copy()
                    # 保险起见，若有内唇，取两者并集（等价于外唇，但可避免数值空洞）。
                    if m_inner is not None:
                        m = np.clip(np.maximum(m, m_inner), 0.0, 1.0)

                    # 轻度扩张让覆盖更稳（包含唇线厚度）。扩张量与羽化半径相关。
                    try:
                        dilate_px = int(max(0, int(st.mouth_feather or 0) // 2))
                        if dilate_px > 0:
                            k = dilate_px*2+1
                            kernel = np.ones((k, k), np.uint8)
                            m = cv2.dilate(m.astype(np.float32), kernel, iterations=1)
                    except Exception:
                        pass

                if m is None:
                    # 兜底：若索引方式失败，退回旧的窗口筛选方法
                    cx, cy = 0.5*W, 0.66*H
                    y_lo, y_hi = int(0.45*H), int(0.95*H)
                    x_half     = int(0.28*W)
                    sel = (pts[:,1] >= y_lo) & (pts[:,1] <= y_hi) & (pts[:,0] >= cx - x_half) & (pts[:,0] <= cx + x_half)
                    mouth_pts = pts[sel]
                    if mouth_pts is not None and len(mouth_pts) >= 3:
                        try:
                            hull = cv2.convexHull(mouth_pts.astype(np.float32))
                            m = np.zeros((H, W), np.float32)
                            cv2.fillConvexPoly(m, hull.astype(np.int32), 1.0)
                            _dlog(f"[DPM] fallback mouth win hull_n={len(hull)}")
                        except Exception as e:
                            _dlog(f"[DPM] fallback hull error: {e}")

                if m is not None:
                    # 羽化并应用：排除嘴巴区域（只减掉嘴形，保留其余面部）
                    m = _feather(m.astype(np.float32), int(st.mouth_feather or 0))
                    keep_mask *= (1.0 - m)
                    self._dpm_dbg_mask = m.copy()
                    # 日志
                    try:
                        ys, xs = np.where(m > 0.5)
                        if len(xs) > 0:
                            _dlog(f"[DPM] dynamic mouth OUTER applied, bbox=({np.min(xs):.1f},{np.min(ys):.1f})-({np.max(xs):.1f},{np.max(ys):.1f}), outer_n={len(used_outer)} inner_n={len(used_inner)}")
                        else:
                            _dlog(f"[DPM] dynamic mouth OUTER applied, empty mask? outer_n={len(used_outer)} inner_n={len(used_inner)}")
                    except Exception:
                        pass
                    return keep_mask
                else:
                    _dlog('[DPM] dynamic mouth failed to build mask; will fall back to manual if enabled')
            # 若失败，将继续执行下面的固定椭圆嘴巴逻辑

        # (Manual mouth ellipse logic removed.)

        # === Preserve teeth (exclude only the inner teeth area) ===
        if bool(getattr(st, 'preserve_teeth', False)):
            _dlog('[TEETH] enter preserve_teeth', thr=0.1)
            # Try to resolve aligned landmarks (N,2) in pixel coordinates
            pts = None
            try:
                cand0 = getattr(fsi, 'face_align_ulmrks', None)
                if isinstance(cand0, np.ndarray) and cand0.ndim == 2 and cand0.shape[0] == 2 and cand0.shape[1] >= 3:
                    pts = cand0.T.astype(np.float32)
                elif hasattr(cand0, 'as_numpy'):
                    arr = np.asarray(cand0.as_numpy())
                    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] >= 3:
                        pts = arr.T.astype(np.float32)
                    elif arr.ndim >= 2 and arr.shape[-1] == 2:
                        pts = arr.astype(np.float32).reshape(-1, 2)
            except Exception:
                pts = None
            if pts is None:
                for name in ('face_align_ulmrks','face_ulmrks','ulmrks','lmrks','face_align_lmrks','aligned_ulmrks','aligned_lmrks'):
                    if hasattr(fsi, name):
                        try:
                            pts_try = self._extract_pts_from_obj(getattr(fsi, name))
                            if pts_try is not None:
                                pts = pts_try; break
                        except Exception:
                            pass
            if pts is not None:
                # Scale normalized landmarks if needed
                try:
                    mx, my = float(np.max(pts[:,0])), float(np.max(pts[:,1]))
                    if mx <= 1.5 and my <= 1.5:
                        pts = np.stack([pts[:,0]*w, pts[:,1]*h], axis=1).astype(np.float32)
                except Exception:
                    pass
                try:
                    _minx,_miny = float(np.min(pts[:,0])), float(np.min(pts[:,1]))
                    _maxx,_maxy = float(np.max(pts[:,0])), float(np.max(pts[:,1]))
                    _dlog(f"[TEETH] pts resolved: n={len(pts)} bbox=({_minx:.1f},{_miny:.1f})-({_maxx:.1f},{_maxy:.1f}) HxW={h}x{w}", thr=0.1, force=True)
                    self._dpm_dbg_pts = pts.copy()
                except Exception:
                    pass
            else:
                _dlog('[TEETH] pts unresolved', thr=0.1, force=True)
            # Prefer using the same manual mouth ellipse geometry when available
            mouth_ellipse = None
            try:
                cx = float(st.mouth_x * w); cy = float(st.mouth_y * h)
                width_k  = st.mouth_ellipse_width  if getattr(st, 'mouth_ellipse_width',  None) is not None else 1.40
                height_k = st.mouth_ellipse_height if getattr(st, 'mouth_ellipse_height', None) is not None else 1.00
                rx = float(st.mouth_radius * w * float(width_k))
                ry = float(st.mouth_radius * h * float(height_k))
                ry = max(ry, 1.0)
                mouth_ellipse = ((cx, cy), (2.0*rx, 2.0*ry), 0.0)
            except Exception:
                mouth_ellipse = None
            if mouth_ellipse is not None:
                try:
                    (ecx, ecy), (ew, eh), eang = mouth_ellipse
                    _dlog(f"[TEETH] using mouth_ellipse cx,cy=({ecx:.1f},{ecy:.1f}) w,h=({ew:.1f},{eh:.1f}) ang={eang:.1f}", thr=0.1, force=True)
                except Exception:
                    pass
            else:
                _dlog('[TEETH] mouth_ellipse=None (will estimate from landmarks)', thr=0.1, force=True)
            try:
                tmask_u8 = build_teeth_mask((h, w), landmarks=(pts if pts is not None else np.empty((0,2), np.float32)),
                                            mouth_ellipse=mouth_ellipse,
                                            shrink_w=0.85, shrink_h=0.85,
                                            offset_xy=(0.0, 0.0), feather=int(st.mouth_feather or 0))
                tmask = (tmask_u8 > 0).astype(np.float32)
                # Debug stats & overlay
                try:
                    ys, xs = np.where(tmask_u8 > 0)
                    if len(xs) > 0:
                        area = int(len(xs))
                        _dlog(f"[TEETH] mask area={area} bbox=({np.min(xs):.1f},{np.min(ys):.1f})-({np.max(xs):.1f},{np.max(ys):.1f})", thr=0.1, force=True)
                    else:
                        _dlog('[TEETH] mask empty', thr=0.1, force=True)
                    self._dpm_dbg_mask = tmask  # allow edge overlay drawing
                except Exception:
                    pass
                keep_mask *= (1.0 - tmask)
            except Exception:
                pass
        return keep_mask

    _cpu_interp = {'bilinear' : ImageProcessor.Interpolation.LINEAR,
                   'bicubic'  : ImageProcessor.Interpolation.CUBIC,
                   'lanczos4' : ImageProcessor.Interpolation.LANCZOS4}

    def _merge_on_cpu(self, frame_image, face_resolution, face_align_img, face_align_mask_img, face_align_lmrks_mask_img, face_swap_img, face_swap_mask_img, image_to_align_uni_mat, aligned_to_source_uni_mat, frame_width, frame_height, fsi):
        state = self.get_state()

        interpolation = self._cpu_interp[state.interpolation]

        frame_image = ImageProcessor(frame_image).to_ufloat32().get_image('HWC')

        masks = []
        if state.face_mask_source:
            masks.append( ImageProcessor(face_align_mask_img).to_ufloat32().get_image('HW') )
        if state.face_mask_celeb:
            masks.append( ImageProcessor(face_swap_mask_img).to_ufloat32().get_image('HW') )
        if state.face_mask_lmrks:
            masks.append( ImageProcessor(face_align_lmrks_mask_img).to_ufloat32().get_image('HW') )

        masks_count = len(masks)
        if masks_count == 0:
            face_mask = np.ones(shape=(face_resolution, face_resolution), dtype=np.float32)
        else:
            face_mask = masks[0]
            for i in range(1, masks_count):
                face_mask *= masks[i]

        # Combine face mask
        face_mask = ImageProcessor(face_mask).erode_blur(state.face_mask_erode, state.face_mask_blur, fade_to_border=True).get_image('HWC')
        # Apply eye/mouth/teeth keep-out mask in aligned space
        if (state.preserve_mouth or bool(getattr(state, 'dynamic_preserve_mouth', False))
            or bool(getattr(state, 'preserve_teeth', False))
            or bool(getattr(state, 'dynamic_preserve_eyes', False))):
            keep_mask = self._build_keep_mask(face_resolution, fsi, face_align_img=face_align_img, face_align_lmrks_mask_img=face_align_lmrks_mask_img)
            face_mask = (face_mask * keep_mask[..., None]).astype(np.float32)
        frame_face_mask = ImageProcessor(face_mask).warp_affine(aligned_to_source_uni_mat, frame_width, frame_height).clip2( (1.0/255.0), 0.0, 1.0, 1.0).get_image('HWC')

        face_swap_ip = ImageProcessor(face_swap_img).to_ufloat32()

        if state.color_transfer == 'rct':
            face_swap_img = face_swap_ip.rct(like=face_align_img, mask=face_mask, like_mask=face_mask)

        frame_face_swap_img = face_swap_ip.warp_affine(aligned_to_source_uni_mat, frame_width, frame_height, interpolation=interpolation).get_image('HWC')

        # Color compression (reduce chroma / compress color differences) — cheap and branchless
        cc = state.color_compression if getattr(state, 'color_compression', None) is not None else 0.0
        if cc and cc > 0.0:
            f = np.float32(1.0 / (1.0 + cc / 32.0))
            mean = np.mean(frame_face_swap_img, axis=2, keepdims=True)
            frame_face_swap_img = mean + (frame_face_swap_img - mean) * f
            frame_face_swap_img = np.clip(frame_face_swap_img, 0.0, 1.0)

        # Combine final frame
        opacity = np.float32(state.face_opacity)
        one_f = np.float32(1.0)
        if opacity == 1.0:
            out_merged_frame = ne.evaluate('frame_image*(one_f-frame_face_mask) + frame_face_swap_img*frame_face_mask')
        else:
            out_merged_frame = ne.evaluate('frame_image*(one_f-frame_face_mask) + frame_image*frame_face_mask*(one_f-opacity) + frame_face_swap_img*frame_face_mask*opacity')

        # 调试叠加
        if bool(getattr(state,'debug_preserve_mouth_overlay',False)) and isinstance(getattr(self,'_dpm_dbg_mask',None), np.ndarray):
            try:
                edge = (cv2.Sobel(self._dpm_dbg_mask, cv2.CV_32F,1,0,ksize=3)!=0) | (cv2.Sobel(self._dpm_dbg_mask, cv2.CV_32F,0,1,ksize=3)!=0)
                edge = edge.astype(np.float32)
                edge3 = np.stack([edge, np.zeros_like(edge), np.zeros_like(edge)], axis=2)
                edge3 = ImageProcessor(edge3).warp_affine(aligned_to_source_uni_mat, frame_width, frame_height, interpolation=ImageProcessor.Interpolation.NEAREST).get_image('HWC')
                out_merged_frame = np.clip(out_merged_frame + edge3*0.8, 0.0, 1.0)
            except Exception:
                pass
            # optional: draw raw landmark points (green)
            try:
                pts_local = getattr(self, '_dpm_dbg_pts', None)
                if isinstance(pts_local, np.ndarray) and pts_local.size >= 2 and isinstance(getattr(self,'_dpm_dbg_mask',None), np.ndarray):
                    pts_mask = np.zeros_like(self._dpm_dbg_mask, dtype=np.float32)
                    psi = np.round(pts_local).astype(np.int32)
                    psi[:,0] = np.clip(psi[:,0], 0, pts_mask.shape[1]-1)
                    psi[:,1] = np.clip(psi[:,1], 0, pts_mask.shape[0]-1)
                    pts_mask[psi[:,1], psi[:,0]] = 1.0
                    pts_rgb = np.stack([np.zeros_like(pts_mask), pts_mask, np.zeros_like(pts_mask)], axis=2)
                    pts_rgb = ImageProcessor(pts_rgb).warp_affine(aligned_to_source_uni_mat, frame_width, frame_height, interpolation=ImageProcessor.Interpolation.NEAREST).get_image('HWC')
                    out_merged_frame = np.clip(out_merged_frame + pts_rgb*0.6, 0.0, 1.0)
            except Exception:
                pass

        return out_merged_frame

    _gpu_interp = {'bilinear' : lib_cl.EInterpolation.LINEAR,
                   'bicubic'  : lib_cl.EInterpolation.CUBIC,
                   'lanczos4' : lib_cl.EInterpolation.LANCZOS4}

    _n_mask_multiply_op_text = [ f"float X = {'*'.join([f'(((float)I{i}) / 255.0)' for i in range(n)])}; O = (X <= 0.5 ? 0 : 1);" for n in range(5) ]

    def _merge_on_gpu(self, frame_image, face_resolution, face_align_img, face_align_mask_img, face_align_lmrks_mask_img, face_swap_img, face_swap_mask_img, image_to_align_uni_mat, aligned_to_source_uni_mat, frame_width, frame_height, fsi):
        state = self.get_state()
        interpolation = self._gpu_interp[state.interpolation]

        masks = []
        if state.face_mask_source:
            masks.append( lib_cl.Tensor.from_value(face_align_mask_img) )
        if state.face_mask_celeb:
            masks.append( lib_cl.Tensor.from_value(face_swap_mask_img) )
        if state.face_mask_lmrks:
            masks.append( lib_cl.Tensor.from_value(face_align_lmrks_mask_img) )

        masks_count = len(masks)
        if masks_count == 0:
            face_mask_t = lib_cl.Tensor(shape=(face_resolution, face_resolution), dtype=np.float32, initializer=lib_cl.InitConst(1.0))
        else:
            face_mask_t = lib_cl.any_wise(FaceMergerWorker._n_mask_multiply_op_text[masks_count], *masks, dtype=np.uint8).transpose( (2,0,1) )

        face_mask_t = lib_cl.binary_morph(face_mask_t, state.face_mask_erode, state.face_mask_blur, fade_to_border=True, dtype=np.float32)
        if (state.preserve_mouth or bool(getattr(state, 'dynamic_preserve_mouth', False))
            or bool(getattr(state, 'preserve_teeth', False))
            or bool(getattr(state, 'dynamic_preserve_eyes', False))):
            keep_mask = self._build_keep_mask(face_resolution, fsi, face_align_img=face_align_img, face_align_lmrks_mask_img=face_align_lmrks_mask_img)
            keep_mask_t = lib_cl.Tensor.from_value(keep_mask).reshape((1, keep_mask.shape[0], keep_mask.shape[1]), np.float32)
            face_mask_t = lib_cl.any_wise('O = I0 * I1', face_mask_t, keep_mask_t, dtype=np.float32)

        face_swap_img_t  = lib_cl.Tensor.from_value(face_swap_img ).transpose( (2,0,1), op_text='O = ((O_TYPE)I) / 255.0', dtype=np.float32)

        if state.color_transfer == 'rct':
            face_align_img_t = lib_cl.Tensor.from_value(face_align_img).transpose( (2,0,1), op_text='O = ((O_TYPE)I) / 255.0', dtype=np.float32)
            face_swap_img_t = lib_cl.rct(face_swap_img_t, face_align_img_t, target_mask_t=face_mask_t, source_mask_t=face_mask_t)

        frame_face_mask_t     = lib_cl.remap_np_affine(face_mask_t,     aligned_to_source_uni_mat, interpolation=lib_cl.EInterpolation.LINEAR,  output_size=(frame_height, frame_width), post_op_text='O = (O <= (1.0/255.0) ? 0.0 : O > 1.0 ? 1.0 : O);' )
        frame_face_swap_img_t = lib_cl.remap_np_affine(face_swap_img_t, aligned_to_source_uni_mat, interpolation=interpolation,                   output_size=(frame_height, frame_width), post_op_text='O = clamp(O, 0.0, 1.0);' )

        # Color compression (GPU->CPU small op ->GPU)
        cc = state.color_compression if getattr(state, 'color_compression', None) is not None else 0.0
        if cc and cc > 0.0:
            try:
                f = np.float32(1.0 / (1.0 + cc / 32.0))
                face_np = frame_face_swap_img_t.transpose((1,2,0)).np()  # HWC [0,1]
                mean_np = np.mean(face_np, axis=2, keepdims=True).astype(np.float32)
                face_np = mean_np + (face_np - mean_np) * f
                face_np = np.clip(face_np, 0.0, 1.0).astype(np.float32)
                frame_face_swap_img_t = lib_cl.Tensor.from_value(face_np).transpose((2,0,1), dtype=np.float32)
            except Exception:
                pass

        frame_image_t = lib_cl.Tensor.from_value(frame_image).transpose( (2,0,1),
                                                                         op_text='O = ((float)I) / 255.0;' if frame_image.dtype == np.uint8 else None,
                                                                         dtype=np.float32 if frame_image.dtype == np.uint8 else None)

        opacity = state.face_opacity
        if opacity == 1.0:
            frame_final_t = lib_cl.any_wise('O = I0*(1.0-I1) + I2*I1', frame_image_t, frame_face_mask_t, frame_face_swap_img_t, dtype=np.float32)
        else:
            frame_final_t = lib_cl.any_wise('O = I0*(1.0-I1) + I0*I1*(1.0-I3) + I2*I1*I3', frame_image_t, frame_face_mask_t, frame_face_swap_img_t, np.float32(opacity), dtype=np.float32)

        out_np = frame_final_t.transpose( (1,2,0) ).np()
        if bool(getattr(state,'debug_preserve_mouth_overlay',False)) and isinstance(getattr(self,'_dpm_dbg_mask',None), np.ndarray):
            try:
                edge = (cv2.Sobel(self._dpm_dbg_mask, cv2.CV_32F,1,0,ksize=3)!=0) | (cv2.Sobel(self._dpm_dbg_mask, cv2.CV_32F,0,1,ksize=3)!=0)
                edge = edge.astype(np.float32)
                edge3 = np.stack([edge, np.zeros_like(edge), np.zeros_like(edge)], axis=2)
                edge3 = ImageProcessor(edge3).warp_affine(aligned_to_source_uni_mat, frame_width, frame_height, interpolation=ImageProcessor.Interpolation.NEAREST).get_image('HWC')
                out_np = np.clip(out_np + edge3*0.8, 0.0, 1.0)
            except Exception:
                pass
            # optional: draw raw landmark points (green)
            try:
                pts_local = getattr(self, '_dpm_dbg_pts', None)
                if isinstance(pts_local, np.ndarray) and pts_local.size >= 2 and isinstance(getattr(self,'_dpm_dbg_mask',None), np.ndarray):
                    pts_mask = np.zeros_like(self._dpm_dbg_mask, dtype=np.float32)
                    psi = np.round(pts_local).astype(np.int32)
                    psi[:,0] = np.clip(psi[:,0], 0, pts_mask.shape[1]-1)
                    psi[:,1] = np.clip(psi[:,1], 0, pts_mask.shape[0]-1)
                    pts_mask[psi[:,1], psi[:,0]] = 1.0
                    pts_rgb = np.stack([np.zeros_like(pts_mask), pts_mask, np.zeros_like(pts_mask)], axis=2)
                    pts_rgb = ImageProcessor(pts_rgb).warp_affine(aligned_to_source_uni_mat, frame_width, frame_height, interpolation=ImageProcessor.Interpolation.NEAREST).get_image('HWC')
                    out_np = np.clip(out_np + pts_rgb*0.6, 0.0, 1.0)
            except Exception:
                pass
        return out_np

    def on_tick(self):
        state, cs = self.get_state(), self.get_control_sheet()

        if self.pending_bcd is None:
            self.start_profile_timing()

            bcd = self.bc_in.read(timeout=0.005)
            if bcd is not None:
                bcd.assign_weak_heap(self.weak_heap)

                frame_image_name = bcd.get_frame_image_name()
                merged_frame = bcd.get_image(frame_image_name)

                if merged_frame is not None:
                    fsi_list = bcd.get_face_swap_info_list()
                    fsi_list_len = len(fsi_list)
                    has_merged_faces = False

                    for fsi_id, fsi in enumerate(fsi_list):

                        face_anim_img             = bcd.get_image(fsi.face_anim_image_name)
                        if face_anim_img is not None:
                            has_merged_faces = True
                            merged_frame = face_anim_img
                        else:

                            image_to_align_uni_mat = fsi.image_to_align_uni_mat
                            face_resolution        = fsi.face_resolution

                            face_align_img            = bcd.get_image(fsi.face_align_image_name)
                            face_align_lmrks_mask_img = bcd.get_image(fsi.face_align_lmrks_mask_name)
                            face_align_mask_img       = bcd.get_image(fsi.face_align_mask_name)
                            face_swap_img             = bcd.get_image(fsi.face_swap_image_name)
                            face_swap_mask_img        = bcd.get_image(fsi.face_swap_mask_name)

                            # 合并用图像兜底
                            if hasattr(fsi, 'face_merge_image_name') and hasattr(fsi, 'face_merge_mask_name'):
                                face_swap_img        = bcd.get_image(fsi.face_merge_image_name)
                                face_swap_mask_img   = bcd.get_image(fsi.face_merge_mask_name)
                            else:
                                face_swap_img        = bcd.get_image(fsi.face_swap_image_name)
                                face_swap_mask_img   = bcd.get_image(fsi.face_swap_mask_name)

                            if all_is_not_None(face_resolution, face_align_img, face_align_mask_img, face_swap_img, face_swap_mask_img, image_to_align_uni_mat):
                                has_merged_faces = True
                                face_height, face_width = face_align_img.shape[:2]
                                frame_height, frame_width = merged_frame.shape[:2]
                                aligned_to_source_uni_mat = image_to_align_uni_mat.invert()
                                aligned_to_source_uni_mat = aligned_to_source_uni_mat.source_translated(-state.face_x_offset, -state.face_y_offset)
                                aligned_to_source_uni_mat = aligned_to_source_uni_mat.source_scaled_around_center(state.face_scale,state.face_scale)
                                aligned_to_source_uni_mat = aligned_to_source_uni_mat.to_exact_mat (face_width, face_height, frame_width, frame_height)

                                if state.device == 'CPU':
                                    merged_frame = self._merge_on_cpu(merged_frame, face_resolution,
                                                                     face_align_img, face_align_mask_img,
                                                                     face_align_lmrks_mask_img, face_swap_img,
                                                                     face_swap_mask_img, image_to_align_uni_mat,
                                                                     aligned_to_source_uni_mat, frame_width, frame_height,
                                                                     fsi=fsi)
                                else:
                                    merged_frame = self._merge_on_gpu(merged_frame, face_resolution,
                                                                     face_align_img, face_align_mask_img,
                                                                     face_align_lmrks_mask_img, face_swap_img,
                                                                     face_swap_mask_img, image_to_align_uni_mat,
                                                                     aligned_to_source_uni_mat, frame_width, frame_height,
                                                                     fsi=fsi)

                    if has_merged_faces:
                        # keep image in float32 in order not to extra load FaceMerger
                        merged_image_name = f'{frame_image_name}_merged'
                        bcd.set_merged_image_name(merged_image_name)
                        bcd.set_image(merged_image_name, merged_frame)

                self.stop_profile_timing()
                self.pending_bcd = bcd

        if self.pending_bcd is not None:
            if self.bc_out.is_full_read(1):
                self.bc_out.write(self.pending_bcd)
                self.pending_bcd = None
            else:
                time.sleep(0.001)


class Sheet:
    class Host(lib_csw.Sheet.Host):
        def __init__(self):
            super().__init__()
            self.device = lib_csw.DynamicSingleSwitch.Client()
            self.face_x_offset = lib_csw.Number.Client()
            self.face_y_offset = lib_csw.Number.Client()
            self.face_scale = lib_csw.Number.Client()
            self.face_mask_source = lib_csw.Flag.Client()
            self.face_mask_celeb = lib_csw.Flag.Client()
            self.face_mask_lmrks = lib_csw.Flag.Client()

            self.face_mask_x_offset = lib_csw.Number.Client()
            self.face_mask_y_offset = lib_csw.Number.Client()
            self.face_mask_scale = lib_csw.Number.Client()
            self.face_mask_erode = lib_csw.Number.Client()
            self.face_mask_blur = lib_csw.Number.Client()
            self.color_transfer = lib_csw.DynamicSingleSwitch.Client()
            self.interpolation = lib_csw.DynamicSingleSwitch.Client()
            self.color_compression = lib_csw.Number.Client()
            self.face_opacity = lib_csw.Number.Client()

            # new: feather + mouth ellipse aspect
            self.eyes_feather = lib_csw.Number.Client()
            self.eyes_scale = lib_csw.Number.Client()
            self.mouth_feather = lib_csw.Number.Client()
            self.mouth_ellipse_width  = lib_csw.Number.Client()
            self.mouth_ellipse_height = lib_csw.Number.Client()

            # preserve mouth controls
            self.preserve_mouth = lib_csw.Flag.Client()
            self.preserve_teeth = lib_csw.Flag.Client()
            self.mouth_radius = lib_csw.Number.Client()
            self.mouth_x = lib_csw.Number.Client()
            self.mouth_y = lib_csw.Number.Client()
            self.dynamic_preserve_mouth = lib_csw.Flag.Client()
            self.debug_preserve_mouth_overlay = lib_csw.Flag.Client()
            self.dynamic_preserve_eyes = lib_csw.Flag.Client()

    class Worker(lib_csw.Sheet.Worker):
        def __init__(self):
            super().__init__()
            self.device = lib_csw.DynamicSingleSwitch.Host()
            self.face_x_offset = lib_csw.Number.Host()
            self.face_y_offset = lib_csw.Number.Host()
            self.face_scale = lib_csw.Number.Host()
            self.face_mask_source = lib_csw.Flag.Host()
            self.face_mask_celeb = lib_csw.Flag.Host()
            self.face_mask_lmrks = lib_csw.Flag.Host()

            self.face_mask_erode = lib_csw.Number.Host()
            self.face_mask_blur = lib_csw.Number.Host()
            self.color_transfer = lib_csw.DynamicSingleSwitch.Host()
            self.interpolation = lib_csw.DynamicSingleSwitch.Host()
            self.color_compression = lib_csw.Number.Host()
            self.face_opacity = lib_csw.Number.Host()

            # new: feather + mouth ellipse aspect
            self.eyes_feather = lib_csw.Number.Host()
            self.eyes_scale = lib_csw.Number.Host()
            self.mouth_feather = lib_csw.Number.Host()
            self.mouth_ellipse_width  = lib_csw.Number.Host()
            self.mouth_ellipse_height = lib_csw.Number.Host()

            # preserve mouth controls
            self.preserve_mouth = lib_csw.Flag.Host()
            self.preserve_teeth = lib_csw.Flag.Host()
            self.mouth_radius = lib_csw.Number.Host()
            self.mouth_x = lib_csw.Number.Host()
            self.mouth_y = lib_csw.Number.Host()
            self.dynamic_preserve_mouth = lib_csw.Flag.Host()
            self.debug_preserve_mouth_overlay = lib_csw.Flag.Host()
            self.dynamic_preserve_eyes = lib_csw.Flag.Host()


class WorkerState(BackendWorkerState):
    device : lib_cl.DeviceInfo = None
    face_x_offset : float = None
    face_y_offset : float = None
    face_scale : float = None

    face_mask_source : bool = None
    face_mask_celeb : bool = None
    face_mask_lmrks : bool = None

    face_mask_erode : int = None
    face_mask_blur : int = None
    color_transfer = None
    interpolation = None
    color_compression : float = None
    face_opacity : float = None

    eyes_feather : int = None
    eyes_scale : float = None
    mouth_feather : int = None
    mouth_ellipse_width  : float = None
    mouth_ellipse_height : float = None

    # preserve mouth/teeth
    preserve_mouth : bool = None
    preserve_teeth : bool = None
    mouth_radius : float = None
    mouth_x : float = None
    mouth_y : float = None

    dynamic_preserve_mouth : bool = None
    dynamic_preserve_eyes : bool = None
    debug_preserve_mouth_overlay : bool = None

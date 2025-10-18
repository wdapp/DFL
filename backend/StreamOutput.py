from enum import IntEnum
from pathlib import Path
from typing import List

import cv2
import numpy as np
from xlib import cv as lib_cv
from xlib import logic as lib_logic
from xlib import os as lib_os
from xlib import time as lib_time
from xlib.image import ImageProcessor

import os, subprocess, sys, time

try:
    import pyvirtualcam
except Exception:
    pyvirtualcam = None
from xlib.mp import csw as lib_csw
from xlib.streamer import FFMPEGStreamer

from .BackendBase import (BackendConnection, BackendDB, BackendHost,
                          BackendSignal, BackendWeakHeap, BackendWorker,
                          BackendWorkerState)


class StreamOutput(BackendHost):
    """
    Bufferizes and shows the stream in separated window.
    """
    def __init__(self, weak_heap : BackendWeakHeap,
                       reemit_frame_signal : BackendSignal,
                       bc_in : BackendConnection,
                       save_default_path : Path = None,
                       backend_db : BackendDB = None):

        super().__init__(backend_db=backend_db,
                         sheet_cls=Sheet,
                         worker_cls=StreamOutputWorker,
                         worker_state_cls=WorkerState,
                         worker_start_args=[weak_heap, reemit_frame_signal, bc_in, save_default_path] )

    def get_control_sheet(self) -> 'Sheet.Host': return super().get_control_sheet()

class SourceType(IntEnum):
    SOURCE_FRAME = 0
    ALIGNED_FACE = 1
    SWAPPED_FACE = 2
    MERGED_FRAME = 3
    MERGED_FRAME_OR_SOURCE_FRAME = 4
    SOURCE_N_MERGED_FRAME = 5
    SOURCE_N_MERGED_FRAME_OR_SOURCE_FRAME = 6
    ALIGNED_N_SWAPPED_FACE = 7

ViewModeNames = ['@StreamOutput.SourceType.SOURCE_FRAME',
                 '@StreamOutput.SourceType.ALIGNED_FACE',
                 '@StreamOutput.SourceType.SWAPPED_FACE',
                 '@StreamOutput.SourceType.MERGED_FRAME',
                 '@StreamOutput.SourceType.MERGED_FRAME_OR_SOURCE_FRAME',
                 '@StreamOutput.SourceType.SOURCE_N_MERGED_FRAME',
                 '@StreamOutput.SourceType.SOURCE_N_MERGED_FRAME_OR_SOURCE_FRAME',
                 '@StreamOutput.SourceType.ALIGNED_N_SWAPPED_FACE',
                 ]



class StreamOutputWorker(BackendWorker):
    def get_state(self) -> 'WorkerState': return super().get_state()
    def get_control_sheet(self) -> 'Sheet.Worker': return super().get_control_sheet()

    def on_start(self, weak_heap : BackendWeakHeap, reemit_frame_signal : BackendSignal,
                       bc_in : BackendConnection,
                       save_default_path : Path):
        self.weak_heap = weak_heap
        self.reemit_frame_signal = reemit_frame_signal
        self.bc_in = bc_in

        self.fps_counter = lib_time.FPSCounter()

        self.buffered_frames = lib_logic.DelayedBuffers()
        self.is_show_window = False

        self.prev_frame_num = -1

        self._wnd_name = 'DeepFaceLive output'
        self._wnd_showing = False

        self._streamer = FFMPEGStreamer()
        # FPS hint for virtual camera
        self._last_fps = 30
        # Adaptive FPS tracking for virtual camera
        self._vcam_cam_fps = None          # last opened camera fps
        self._vcam_ema_fps = 30.0          # smoothed app fps
        self._vcam_last_fps_adjust_ts = 0  # last time we changed cam fps (sec)

        # Virtual camera state
        self._vcam_enabled = False
        self._vcam = None  # pyvirtualcam.Camera instance when active

        # OBS autostart state
        self._obs_proc = None
        self._obs_started_by_me = False

        # DShow (FFmpeg) pusher state
        self._dshow_proc = None
        self._dshow_stdin = None
        self._vcam_mode = 'pyvcam'  # 'pyvcam' or 'dshow'

        lib_os.set_timer_resolution(1)

        state, cs = self.get_state(), self.get_control_sheet()

        cs.source_type.call_on_selected(self.on_cs_source_type)
        cs.show_hide_window.call_on_signal(self.on_cs_show_hide_window_signal)
        cs.aligned_face_id.call_on_number(self.on_cs_aligned_face_id)
        cs.target_delay.call_on_number(self.on_cs_target_delay)
        cs.save_sequence_path.call_on_paths(self.on_cs_save_sequence_path)
        cs.save_fill_frame_gap.call_on_flag(self.on_cs_save_fill_frame_gap)
        cs.is_streaming.call_on_flag(self.on_cs_is_streaming)
        cs.stream_addr.call_on_text(self.on_cs_stream_addr)
        cs.stream_port.call_on_number(self.on_cs_stream_port)
        cs.virtual_camera.call_on_flag(self.on_cs_virtual_camera)
        cs.obs_autostart.call_on_flag(self.on_cs_obs_autostart)
        cs.obs_path.call_on_text(self.on_cs_obs_path)

        cs.source_type.enable()
        cs.source_type.set_choices(SourceType, ViewModeNames, none_choice_name='@misc.menu_select')
        cs.source_type.select(state.source_type)

        cs.target_delay.enable()
        cs.target_delay.set_config(lib_csw.Number.Config(min=0, max=5000, step=100, decimals=0, allow_instant_update=True))
        cs.target_delay.set_number(state.target_delay if state.target_delay is not None else 500)

        cs.avg_fps.enable()
        cs.avg_fps.set_config(lib_csw.Number.Config(min=0, max=240, decimals=1, read_only=True))
        cs.avg_fps.set_number(0)

        cs.show_hide_window.enable()
        self.hide_window()

        if state.is_showing_window is None:
            state.is_showing_window = False

        if state.is_showing_window:
            state.is_showing_window = not state.is_showing_window
            cs.show_hide_window.signal()

        cs.save_sequence_path.enable()
        cs.save_sequence_path.set_config( lib_csw.Paths.Config.Directory('Choose output sequence directory', directory_path=save_default_path) )
        cs.save_sequence_path.set_paths(state.sequence_path)

        cs.save_fill_frame_gap.enable()
        cs.save_fill_frame_gap.set_flag(state.save_fill_frame_gap if state.save_fill_frame_gap is not None else True )

        cs.virtual_camera.enable()
        cs.virtual_camera.set_flag(state.virtual_camera if state.virtual_camera is not None else False)
        cs.obs_autostart.enable()
        cs.obs_autostart.set_flag(False if state.obs_autostart is None else state.obs_autostart)
        cs.obs_path.enable()
        cs.obs_path.set_text(state.obs_path if state.obs_path is not None else '')

        cs.is_streaming.enable()
        cs.is_streaming.set_flag(state.is_streaming if state.is_streaming is not None else False )

        cs.stream_addr.enable()
        cs.stream_addr.set_text(state.stream_addr if state.stream_addr is not None else '127.0.0.1')

        cs.stream_port.enable()
        cs.stream_port.set_config(lib_csw.Number.Config(min=1, max=9999, decimals=0, allow_instant_update=True))
        cs.stream_port.set_number(state.stream_port if state.stream_port is not None else 1234)

    def on_stop(self):
        self._stop_virtual_cam()
        self._stop_dshow_pusher()
        self._streamer.stop()

    def on_cs_virtual_camera(self, enabled: bool):
        state, cs = self.get_state(), self.get_control_sheet()
        state.virtual_camera = bool(enabled)
        self.save_state()
        if state.virtual_camera:
            # Force pyvirtualcam mode only. DShow (ffmpeg) output on Windows is input-only and unreliable as an output sink.
            self._vcam_mode = 'pyvcam'
            print('[DFL][VCam] Enabling pyvirtualcam mode')
            self._start_virtual_cam()
        else:
            print('[DFL][VCam] Disabling virtual camera')
            self._stop_virtual_cam()
            self._stop_dshow_pusher()

    def _start_virtual_cam(self):
        # Lazy-open on first frame to match the frame size
        self._vcam_enabled = True
        # Do not create Camera here; we don't know frame size yet.

    def _stop_virtual_cam(self):
        self._vcam_enabled = False
        if self._vcam is not None:
            try:
                self._vcam.close()
            except Exception:
                pass
            self._vcam = None

    def on_cs_obs_autostart(self, enabled: bool):
        state, _ = self.get_state(), self.get_control_sheet()
        state.obs_autostart = bool(enabled)
        self.save_state()

    def on_cs_obs_path(self, text: str):
        state, _ = self.get_state(), self.get_control_sheet()
        state.obs_path = text or ''
        self.save_state()

    def _ffmpeg_path(self):
        import shutil
        exe_dir = os.path.dirname(sys.executable)  # ...\_internal\python
        candidates = [
            os.path.normpath(os.path.join(exe_dir, '..', 'ffmpeg', 'ffmpeg.exe')),  # ...\_internal\ffmpeg\ffmpeg.exe
            os.path.join(exe_dir, 'ffmpeg.exe'),
            os.path.join(exe_dir, 'bin', 'ffmpeg.exe'),
            'ffmpeg'
        ]
        for p in candidates:
            if os.path.isabs(p) and os.path.isfile(p):
                return p
            if p == 'ffmpeg' and shutil.which('ffmpeg'):
                return 'ffmpeg'
        return None

    def _start_dshow_pusher(self, width: int = None, height: int = None, fps: int = 30):
        print('[DFL][VCam] _start_dshow_pusher called (no-op for Windows output)')
        if self._dshow_proc is not None and self._dshow_proc.poll() is None:
            return
        ff = self._ffmpeg_path()
        if not ff:
            return
        # Defer width/height until first frame if not provided
        self._dshow_pending_open = {'fps': fps} if (width is None or height is None) else None
        if width is not None and height is not None:
            self._open_dshow_proc(ff, width, height, fps)

    def _open_dshow_proc(self, ff, w, h, fps):
        args = [
            ff, '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(max(1,int(fps))),
            '-i', '-', '-f', 'dshow',
            '-pix_fmt', 'yuv420p', '-vf', 'format=yuv420p',
            'video=OBS Virtual Camera'
        ]
        try:
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            self._dshow_proc = subprocess.Popen(args, stdin=subprocess.PIPE, startupinfo=si, creationflags=0x08000000)
            self._dshow_stdin = self._dshow_proc.stdin
        except Exception:
            self._dshow_proc = None
            self._dshow_stdin = None

    def _stop_dshow_pusher(self):
        if self._dshow_stdin is not None:
            try:
                self._dshow_stdin.close()
            except Exception:
                pass
            self._dshow_stdin = None
        if self._dshow_proc is not None:
            try:
                self._dshow_proc.terminate()
            except Exception:
                pass
            self._dshow_proc = None

    def _push_virtual_cam(self, frame_bgr, fps_hint: int = 30):
        # frame_bgr: np.ndarray in HWC, dtype=uint8 (BGR)
        if self._vcam_mode == 'dshow':
            # Ensure even dimensions
            img = frame_bgr
            if img.dtype != np.uint8:
                img = ImageProcessor(img).to_uint8().get_image('HWC')
            h, w = img.shape[:2]
            if (w % 2) != 0 or (h % 2) != 0:
                img = img[:h - (h % 2), :w - (w % 2), :]
                h, w = img.shape[:2]
            if self._dshow_proc is None or self._dshow_proc.poll() is not None:
                self._start_dshow_pusher(w, h, fps_hint)
                if (self._dshow_proc is None or self._dshow_proc.poll() is not None):
                    return
            try:
                self._dshow_stdin.write(img.tobytes())
            except Exception:
                self._stop_dshow_pusher()
            return
        else:
            if not self._vcam_enabled or pyvirtualcam is None:
                return
            img = frame_bgr
            if img.dtype != np.uint8:
                img = ImageProcessor(img).to_uint8().get_image('HWC')
            h, w = img.shape[:2]
            if (w % 2) != 0 or (h % 2) != 0:
                img = img[:h - (h % 2), :w - (w % 2), :]
                h, w = img.shape[:2]
            # Adaptive reopen logic for pyvirtualcam
            target_fps = int(max(1, min(120, round(self._vcam_ema_fps if self._vcam_ema_fps else fps_hint))))
            reopen_needed = False
            if self._vcam is None:
                reopen_needed = True
            elif self._vcam_cam_fps is not None:
                # if deviation > 15% and at least 2s since last change, adapt
                if self._vcam_cam_fps > 0:
                    dev = abs(self._vcam_cam_fps - target_fps) / float(self._vcam_cam_fps)
                    if dev > 0.15 and (time.time() - self._vcam_last_fps_adjust_ts) > 2.0:
                        reopen_needed = True
            if reopen_needed:
                # Close previous camera if any
                if self._vcam is not None:
                    try:
                        self._vcam.close()
                    except Exception:
                        pass
                    self._vcam = None
                created = False
                # First try default constructor (let backend pick format)
                try:
                    self._vcam = pyvirtualcam.Camera(width=w, height=h, fps=target_fps)
                    print(f'[DFL][VCam] pyvirtualcam opened {w}x{h}@{target_fps}')
                    created = True
                except Exception as e:
                    self._vcam = None
                    print(f'[DFL][VCam] default open failed: {e}')
                if not created:
                    for fmt in (
                        getattr(pyvirtualcam.PixelFormat, 'RGB', None),
                        getattr(pyvirtualcam.PixelFormat, 'YUY2', None),
                        getattr(pyvirtualcam.PixelFormat, 'I420', None),
                    ):
                        if fmt is None:
                            continue
                        try:
                            self._vcam = pyvirtualcam.Camera(width=w, height=h, fps=target_fps, fmt=fmt)
                            print(f'[DFL][VCam] pyvirtualcam opened {w}x{h}@{target_fps} fmt={fmt}')
                            created = True
                            break
                        except Exception as e:
                            self._vcam = None
                            print(f'[DFL][VCam] open failed fmt={fmt}: {e}')
                if not created:
                    return
                self._vcam_cam_fps = target_fps
                self._vcam_last_fps_adjust_ts = time.time()
            try:
                rgb = img[..., ::-1]
                self._vcam.send(rgb)
                self._vcam.sleep_until_next_frame()
            except Exception as e:
                print(f'[DFL][VCam] send failed: {e}')
                self._stop_virtual_cam()

    def _default_obs_path(self) -> str:
        # Common Windows install path; extend if you package a portable OBS
        candidates = [
            r"C:\Program Files\obs-studio\bin\64bit\obs64.exe",
            r"C:\Program Files (x86)\obs-studio\bin\64bit\obs64.exe",
        ]
        for p in candidates:
            if os.path.isfile(p):
                return p
        return None

    def _is_obs_running(self) -> bool:
        try:
            # Lightweight check on Windows
            out = subprocess.run(["tasklist"], capture_output=True, text=True, creationflags=0x08000000)
            return ("obs64.exe" in out.stdout) or ("obs32.exe" in out.stdout)
        except Exception:
            return False

    def _start_obs_virtualcam_bg(self, custom_path: str = None):
        if self._obs_proc is not None and self._obs_proc.poll() is None:
            return  # already started by us
        if self._is_obs_running():
            return  # respect existing user session

        obs_exe = custom_path or self._default_obs_path()
        if not obs_exe or not os.path.isfile(obs_exe):
            return  # no OBS found; skip silent

        # Try to start OBS minimized and start virtual camera
        args = [obs_exe, "--startvirtualcam"]
        # Optional niceties if supported by user config (no harm if unknown)
        # args += ["--minimize-to-tray"]

        # Hide the window on launch (best-effort; OBS is a GUI app)
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0  # SW_HIDE
        CREATE_NO_WINDOW = 0x08000000

        try:
            self._obs_proc = subprocess.Popen(args, startupinfo=si, creationflags=CREATE_NO_WINDOW)
            self._obs_started_by_me = True
        except Exception:
            self._obs_proc = None
            self._obs_started_by_me = False

    def _maybe_stop_obs_started_by_me(self):
        if self._obs_proc is not None and self._obs_started_by_me:
            try:
                # Graceful terminate; if it fails, ignore
                self._obs_proc.terminate()
            except Exception:
                pass
            self._obs_proc = None
            self._obs_started_by_me = False

    def on_cs_source_type(self, idx, source_type):
        state, cs = self.get_state(), self.get_control_sheet()
        if source_type in [SourceType.ALIGNED_FACE, SourceType.ALIGNED_N_SWAPPED_FACE]:
            cs.aligned_face_id.enable()
            cs.aligned_face_id.set_config(lib_csw.Number.Config(min=0, max=16, step=1, allow_instant_update=True))
            cs.aligned_face_id.set_number(state.aligned_face_id or 0)
        else:
            cs.aligned_face_id.disable()
        state.source_type = source_type

        self.save_state()
        self.reemit_frame_signal.send()

    def show_window(self):
        state, cs = self.get_state(), self.get_control_sheet()
        cv2.namedWindow(self._wnd_name)
        self._wnd_showing = True

    def hide_window(self):
        state, cs = self.get_state(), self.get_control_sheet()
        if self._wnd_showing:
            cv2.destroyAllWindows()
            self._wnd_showing = False

    def on_cs_show_hide_window_signal(self,):
        state, cs = self.get_state(), self.get_control_sheet()

        state.is_showing_window = not state.is_showing_window
        if state.is_showing_window:
            cv2.namedWindow(self._wnd_name)
        else:
            cv2.destroyAllWindows()
        self.save_state()
        self.reemit_frame_signal.send()


    def on_cs_aligned_face_id(self, aligned_face_id):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.aligned_face_id.get_config()
        aligned_face_id = state.aligned_face_id = np.clip(aligned_face_id, cfg.min, cfg.max)
        cs.aligned_face_id.set_number(aligned_face_id)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_target_delay(self, target_delay):
        state, cs = self.get_state(), self.get_control_sheet()
        cfg = cs.target_delay.get_config()
        target_delay = state.target_delay = int(np.clip(target_delay, cfg.min, cfg.max))
        self.buffered_frames.set_target_delay(target_delay / 1000.0)
        cs.target_delay.set_number(target_delay)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_save_sequence_path(self, paths : List[Path], prev_paths):
        state, cs = self.get_state(), self.get_control_sheet()
        cs.save_sequence_path_error.set_error(None)
        sequence_path = paths[0] if len(paths) != 0 else None

        if sequence_path is None or sequence_path.exists():
            state.sequence_path = sequence_path
            cs.save_sequence_path.set_paths(sequence_path, block_event=True)
        else:
            cs.save_sequence_path_error.set_error(f'{sequence_path} does not exist.')
            cs.save_sequence_path.set_paths(prev_paths, block_event=True)
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_save_fill_frame_gap(self, save_fill_frame_gap):
        state, cs = self.get_state(), self.get_control_sheet()
        state.save_fill_frame_gap = save_fill_frame_gap
        self.save_state()

    def on_cs_is_streaming(self, is_streaming):
        state, cs = self.get_state(), self.get_control_sheet()
        state.is_streaming = is_streaming
        self.save_state()

    def on_cs_stream_addr(self, stream_addr):
        state, cs = self.get_state(), self.get_control_sheet()
        state.stream_addr = stream_addr
        self.save_state()
        self._streamer.set_addr_port(state.stream_addr, state.stream_port)

    def on_cs_stream_port(self, stream_port):
        state, cs = self.get_state(), self.get_control_sheet()
        state.stream_port = stream_port
        self.save_state()
        self._streamer.set_addr_port(state.stream_addr, state.stream_port)

    def on_tick(self):
        cs, state = self.get_control_sheet(), self.get_state()

        bcd = self.bc_in.read(timeout=0.005)
        if bcd is not None:
            bcd.assign_weak_heap(self.weak_heap)
            _fps_now = self.fps_counter.step()
            cs.avg_fps.set_number(_fps_now)
            if _fps_now > 0:
                self._last_fps = _fps_now
                # Exponential moving average to avoid jitter and lock-in
                self._vcam_ema_fps = 0.2 * _fps_now + 0.8 * self._vcam_ema_fps

            prev_frame_num = self.prev_frame_num
            frame_num = self.prev_frame_num = bcd.get_frame_num()
            if frame_num < prev_frame_num:
                prev_frame_num = self.prev_frame_num = -1

            source_type = state.source_type
            if source_type is not None and \
                (state.is_showing_window or \
                 state.sequence_path is not None or \
                 state.is_streaming):
                buffered_frames = self.buffered_frames

                view_image = None

                if source_type == SourceType.SOURCE_FRAME:
                    view_image = bcd.get_image(bcd.get_frame_image_name())
                elif source_type in [SourceType.MERGED_FRAME, SourceType.MERGED_FRAME_OR_SOURCE_FRAME]:
                    view_image = bcd.get_image(bcd.get_merged_image_name())
                    if view_image is None and source_type == SourceType.MERGED_FRAME_OR_SOURCE_FRAME:
                        view_image = bcd.get_image(bcd.get_frame_image_name())

                elif source_type == SourceType.ALIGNED_FACE:
                    aligned_face_id = state.aligned_face_id
                    for i, fsi in enumerate(bcd.get_face_swap_info_list()):
                        if aligned_face_id == i:
                            view_image = bcd.get_image(fsi.face_align_image_name)
                            break

                elif source_type == SourceType.SWAPPED_FACE:
                    for fsi in bcd.get_face_swap_info_list():
                        view_image = bcd.get_image(fsi.face_swap_image_name)
                        if view_image is not None:
                            break

                elif source_type in [SourceType.SOURCE_N_MERGED_FRAME, SourceType.SOURCE_N_MERGED_FRAME_OR_SOURCE_FRAME]:
                    source_frame = bcd.get_image(bcd.get_frame_image_name())
                    if source_frame is not None:
                        source_frame = ImageProcessor(source_frame).to_ufloat32().get_image('HWC')

                    merged_frame = bcd.get_image(bcd.get_merged_image_name())

                    if merged_frame is None and source_type == SourceType.SOURCE_N_MERGED_FRAME_OR_SOURCE_FRAME:
                        merged_frame = source_frame

                    if source_frame is not None and merged_frame is not None:
                        view_image = np.concatenate( (source_frame, merged_frame), 1 )

                elif source_type == SourceType.ALIGNED_N_SWAPPED_FACE:
                    aligned_face_id = state.aligned_face_id
                    aligned_face = None
                    swapped_face = None
                    for i, fsi in enumerate(bcd.get_face_swap_info_list()):
                        if aligned_face_id == i:
                            aligned_face = bcd.get_image(fsi.face_align_image_name)
                            break

                    for fsi in bcd.get_face_swap_info_list():
                        swapped_face = bcd.get_image(fsi.face_swap_image_name)
                        if swapped_face is not None:
                            break

                    if aligned_face is not None and swapped_face is not None:
                        view_image = np.concatenate( (aligned_face, swapped_face), 1 )


                if view_image is not None:
                    buffered_frames.add_buffer( bcd.get_frame_timestamp(), view_image )

                    if state.sequence_path is not None:
                        img = ImageProcessor(view_image, copy=True).to_uint8().get_image('HWC')

                        file_ext, cv_args = '.jpg', [int(cv2.IMWRITE_JPEG_QUALITY), 90]

                        frame_diff = abs(frame_num - prev_frame_num) if state.save_fill_frame_gap else 1
                        for i in range(frame_diff):
                            n = frame_num - i
                            filename = f'{n:06}'
                            lib_cv.imwrite(state.sequence_path / (filename+file_ext), img, cv_args)

                pr = buffered_frames.process()

                img = pr.new_data
                if img is not None:
                    need_u8 = state.is_streaming or state.virtual_camera or state.is_showing_window
                    u8 = ImageProcessor(img).to_uint8().get_image('HWC') if need_u8 else None

                    if state.is_streaming and u8 is not None:
                        self._streamer.push_frame(u8)
                    if state.virtual_camera and u8 is not None:
                        self._push_virtual_cam(u8, fps_hint=int(max(1, min(120, round(self._vcam_ema_fps)))))
                    if state.is_showing_window and u8 is not None:
                        cv2.imshow(self._wnd_name, u8)

        if state.is_showing_window:
            cv2.waitKey(1)

class Sheet:
    class Host(lib_csw.Sheet.Host):
        def __init__(self):
            super().__init__()
            self.source_type = lib_csw.DynamicSingleSwitch.Client()
            self.aligned_face_id = lib_csw.Number.Client()
            self.target_delay = lib_csw.Number.Client()
            self.avg_fps = lib_csw.Number.Client()
            self.show_hide_window = lib_csw.Signal.Client()
            self.save_sequence_path = lib_csw.Paths.Client()
            self.save_sequence_path_error = lib_csw.Error.Client()
            self.save_fill_frame_gap = lib_csw.Flag.Client()
            self.virtual_camera = lib_csw.Flag.Client()
            self.obs_autostart = lib_csw.Flag.Client()
            self.obs_path = lib_csw.Text.Client()
            self.is_streaming = lib_csw.Flag.Client()
            self.stream_addr = lib_csw.Text.Client()
            self.stream_port = lib_csw.Number.Client()

    class Worker(lib_csw.Sheet.Worker):
        def __init__(self):
            super().__init__()
            self.source_type = lib_csw.DynamicSingleSwitch.Host()
            self.aligned_face_id = lib_csw.Number.Host()
            self.target_delay = lib_csw.Number.Host()
            self.avg_fps = lib_csw.Number.Host()
            self.show_hide_window = lib_csw.Signal.Host()
            self.save_sequence_path = lib_csw.Paths.Host()
            self.save_sequence_path_error = lib_csw.Error.Host()
            self.save_fill_frame_gap = lib_csw.Flag.Host()
            self.virtual_camera = lib_csw.Flag.Host()
            self.obs_autostart = lib_csw.Flag.Host()
            self.obs_path = lib_csw.Text.Host()
            self.is_streaming = lib_csw.Flag.Host()
            self.stream_addr = lib_csw.Text.Host()
            self.stream_port = lib_csw.Number.Host()

class WorkerState(BackendWorkerState):
    source_type : SourceType = None
    is_showing_window : bool = None
    aligned_face_id : int = None
    target_delay : int = None
    sequence_path : Path = None
    save_fill_frame_gap : bool = None
    virtual_camera : bool = None
    obs_autostart : bool = None
    obs_path : str = None
    is_streaming : bool = None
    stream_addr : str = None
    stream_port : int = None

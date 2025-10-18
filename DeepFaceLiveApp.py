# author: laowan, v: wx_wanda, date: 2025-10-17

from pathlib import Path
from typing import List

import subprocess, sys

from localization import L, Localization
from resources.fonts import QXFontDB
from resources.gfx import QXImageDB
from xlib import os as lib_os
from xlib import qt as qtx
from xlib.qt.widgets.QXLabel import QXLabel

from . import backend
from .ui.QCameraSource import QCameraSource
from .ui.QFaceAligner import QFaceAligner
from .ui.QFaceAnimator import QFaceAnimator
from .ui.QFaceDetector import QFaceDetector
from .ui.QFaceMarker import QFaceMarker
from .ui.QFaceMerger import QFaceMerger
from .ui.QFaceSwapInsight import QFaceSwapInsight
from .ui.QFaceSwapDFM import QFaceSwapDFM
from .ui.QFaceSoundPicture import QFaceSoundPicture
from .ui.QFileSource import QFileSource
from .ui.QFrameAdjuster import QFrameAdjuster
from .ui.QStreamOutput import QStreamOutput
from .ui.widgets.QBCFaceAlignViewer import QBCFaceAlignViewer
from .ui.widgets.QBCFaceSwapViewer import QBCFaceSwapViewer
from .ui.widgets.QBCFrameViewer import QBCFrameViewer
from .ui.widgets.QBCMergedFrameViewer import QBCMergedFrameViewer
from .ui.QFaceBeautifier import QFaceBeautifier
from .backend.FaceBeautifier import FaceBeautifier
from .backend.FaceSoundPicture import FaceSoundPicture


class QLiveSwap(qtx.QXWidget):
    def __init__(self, userdata_path : Path,
                       settings_dirpath : Path):
        super().__init__()

        dfm_models_path = userdata_path / 'dfm_models'
        dfm_models_path.mkdir(parents=True, exist_ok=True)

        animatables_path = userdata_path / 'animatables'
        animatables_path.mkdir(parents=True, exist_ok=True)

        output_sequence_path = userdata_path / 'output_sequence'
        output_sequence_path.mkdir(parents=True, exist_ok=True)

        # 添加遮擋模型路徑
        occlusion_models_path = userdata_path / 'occlusion_models'
        occlusion_models_path.mkdir(parents=True, exist_ok=True)

        # Construct backend config
        backend_db          = self.backend_db          = backend.BackendDB( settings_dirpath / 'states.dat' )
        backend_weak_heap   = self.backend_weak_heap   = backend.BackendWeakHeap(size_mb=2048)
        reemit_frame_signal = self.reemit_frame_signal = backend.BackendSignal()

        multi_sources_bc_out  = backend.BackendConnection(multi_producer=True)
        face_detector_bc_out  = backend.BackendConnection()
        face_marker_bc_out    = backend.BackendConnection()
        face_beautifier_bc_out = backend.BackendConnection()
        face_aligner_bc_out   = backend.BackendConnection()
        face_swapper_bc_out   = backend.BackendConnection()
        frame_adjuster_bc_out = backend.BackendConnection()
        face_merger_bc_out    = backend.BackendConnection()

        file_source    = self.file_source    = backend.FileSource   (weak_heap=backend_weak_heap, reemit_frame_signal=reemit_frame_signal, bc_out=multi_sources_bc_out, backend_db=backend_db)
        camera_source  = self.camera_source  = backend.CameraSource (weak_heap=backend_weak_heap, bc_out=multi_sources_bc_out, backend_db=backend_db)
        face_detector  = self.face_detector  = backend.FaceDetector (weak_heap=backend_weak_heap, reemit_frame_signal=reemit_frame_signal, bc_in=multi_sources_bc_out, bc_out=face_detector_bc_out, backend_db=backend_db )
        # 修改 face_marker 的输入连接
        face_marker = self.face_marker = backend.FaceMarker(
            weak_heap=backend_weak_heap,
            reemit_frame_signal=reemit_frame_signal,
            bc_in=face_beautifier_bc_out,
            bc_out=face_marker_bc_out,
            backend_db=backend_db
        )
        # 在 face_detector 和 face_marker 之间
        face_beautifier = self.face_beautifier = FaceBeautifier(
            weak_heap=backend_weak_heap,
            reemit_frame_signal=reemit_frame_signal,
            bc_in=face_detector_bc_out,
            bc_out=face_beautifier_bc_out,
            backend_db=backend_db
        )
        face_aligner   = self.face_aligner   = backend.FaceAligner  (weak_heap=backend_weak_heap, reemit_frame_signal=reemit_frame_signal, bc_in=face_marker_bc_out, bc_out=face_aligner_bc_out, backend_db=backend_db )
        face_animator  = self.face_animator  = backend.FaceAnimator (weak_heap=backend_weak_heap, reemit_frame_signal=reemit_frame_signal, bc_in=face_aligner_bc_out, bc_out=face_merger_bc_out, animatables_path=animatables_path, backend_db=backend_db )
        face_swap_insight  = self.face_swap_insight  = backend.FaceSwapInsight (weak_heap=backend_weak_heap, reemit_frame_signal=reemit_frame_signal, bc_in=face_aligner_bc_out, bc_out=face_swapper_bc_out, faces_path=animatables_path, backend_db=backend_db )
        face_sound_picture  = self.face_sound_picture  = FaceSoundPicture(
            weak_heap=backend_weak_heap,
            reemit_frame_signal=reemit_frame_signal,
            bc_in=face_aligner_bc_out,
            bc_out=backend.BackendConnection(),
            faces_path=animatables_path,
            backend_db=backend_db
        )
        face_swap_dfm = self.face_swap_dfm = backend.FaceSwapDFM(
            weak_heap=backend_weak_heap,
            reemit_frame_signal=reemit_frame_signal,
            bc_in=face_aligner_bc_out,
            bc_out=face_swapper_bc_out,
            dfm_models_path=dfm_models_path,
            occlusion_models_path=occlusion_models_path,  # 添加遮擋模型路徑
            backend_db=backend_db
        )
        frame_adjuster = self.frame_adjuster = backend.FrameAdjuster(weak_heap=backend_weak_heap, reemit_frame_signal=reemit_frame_signal, bc_in=face_swapper_bc_out, bc_out=frame_adjuster_bc_out, backend_db=backend_db )
        face_merger    = self.face_merger    = backend.FaceMerger   (weak_heap=backend_weak_heap, reemit_frame_signal=reemit_frame_signal, bc_in=frame_adjuster_bc_out, bc_out=face_merger_bc_out, backend_db=backend_db )
        stream_output  = self.stream_output  = backend.StreamOutput (weak_heap=backend_weak_heap, reemit_frame_signal=reemit_frame_signal, bc_in=face_merger_bc_out, save_default_path=userdata_path, backend_db=backend_db)

        self.all_backends : List[backend.BackendHost] = [
            file_source, camera_source,
            face_detector,
            face_beautifier,
            face_marker,
            face_aligner,
            face_animator,
            face_swap_insight,
            face_sound_picture,
            face_swap_dfm,
            frame_adjuster,
            face_merger,
            stream_output
        ]

        self.q_file_source    = QFileSource(self.file_source)
        self.q_camera_source  = QCameraSource(self.camera_source)
        self.q_face_detector  = QFaceDetector(self.face_detector)
        self.q_face_marker    = QFaceMarker(self.face_marker)
        self.q_face_aligner   = QFaceAligner(self.face_aligner)
        # self.q_face_animator  = QFaceAnimator(self.face_animator, animatables_path=animatables_path)
        # self.q_face_swap_insight = QFaceSwapInsight(self.face_swap_insight, faces_path=animatables_path)
        self.q_face_sound_picture = QFaceSoundPicture(self.face_sound_picture, faces_path=animatables_path)
        self.q_face_swap_dfm  = QFaceSwapDFM(self.face_swap_dfm, dfm_models_path=dfm_models_path)
        self.q_frame_adjuster = QFrameAdjuster(self.frame_adjuster)
        self.q_face_merger    = QFaceMerger(self.face_merger)
        self.q_stream_output  = QStreamOutput(self.stream_output)

        self.q_ds_frame_viewer = QBCFrameViewer(backend_weak_heap, multi_sources_bc_out)
        self.q_ds_fa_viewer    = QBCFaceAlignViewer(backend_weak_heap, face_aligner_bc_out, preview_width=256)
        self.q_ds_fc_viewer    = QBCFaceSwapViewer(backend_weak_heap, face_merger_bc_out, preview_width=256)
        self.q_ds_merged_frame_viewer = QBCMergedFrameViewer(backend_weak_heap, face_merger_bc_out)

        # 在其他 UI 组件初始化后添加
        self.q_face_beautifier = QFaceBeautifier(self.face_beautifier)

        q_nodes = qtx.QXWidgetHBox([    qtx.QXWidgetVBox([self.q_file_source, self.q_camera_source], spacing=5, fixed_width=256),
                                        qtx.QXWidgetVBox([
                                            self.q_face_detector,
                                            self.q_face_beautifier,
                                            self.q_face_aligner,
                                            ], spacing=5, fixed_width=256),
                                        qtx.QXWidgetVBox([self.q_face_marker, self.q_frame_adjuster, self.q_face_sound_picture, self.q_face_swap_dfm], spacing=5, fixed_width=256),
                                        qtx.QXWidgetVBox([self.q_face_merger, self.q_stream_output], spacing=5, fixed_width=256),
                                    ], spacing=5, size_policy=('fixed', 'fixed') )

        q_view_nodes = qtx.QXWidgetHBox([   (qtx.QXWidgetVBox([self.q_ds_frame_viewer], fixed_width=256), qtx.AlignTop),
                                            (qtx.QXWidgetVBox([self.q_ds_fa_viewer], fixed_width=256), qtx.AlignTop),
                                            (qtx.QXWidgetVBox([self.q_ds_fc_viewer], fixed_width=256), qtx.AlignTop),
                                            (qtx.QXWidgetVBox([self.q_ds_merged_frame_viewer], fixed_width=256), qtx.AlignTop),
                                        ], spacing=5, size_policy=('fixed', 'fixed') )

        self.setLayout(qtx.QXVBoxLayout( [ (qtx.QXWidgetVBox([q_nodes, q_view_nodes], spacing=5), qtx.AlignCenter) ]))

        self._timer = qtx.QXTimer(interval=5, timeout=self._on_timer_5ms, start=True)

    def _process_messages(self):
        self.backend_db.process_messages()
        for backend in self.all_backends:
            backend.process_messages()

    def _on_timer_5ms(self):
        self._process_messages()

    def clear_backend_db(self):
        self.backend_db.clear()

    def initialize(self):
        for bcknd in self.all_backends:
            default_state = True
            if isinstance(bcknd, (backend.CameraSource, backend.FaceAnimator, backend.FaceSwapInsight, backend.FaceSoundPicture) ):
                default_state = False
            bcknd.restore_on_off_state(default_state=default_state)

    def finalize(self):
        # Gracefully stop the backend
        for backend in self.all_backends:
            while backend.is_starting() or backend.is_stopping():
                self._process_messages()

            backend.save_on_off_state()
            backend.stop()

        while not all( x.is_stopped() for x in self.all_backends ):
            self._process_messages()

        self.backend_db.finish_pending_jobs()

        self.q_ds_frame_viewer.clear()
        self.q_ds_fa_viewer.clear()

class QDFLAppWindow(qtx.QXWindow):

    def __init__(self, userdata_path, settings_dirpath):
        super().__init__(save_load_state=True, size_policy=('minimum', 'minimum') )

        self._userdata_path = userdata_path
        self._settings_dirpath = settings_dirpath

        menu_bar = qtx.QXMenuBar( font=QXFontDB.get_default_font(size=10), size_policy=('fixed', 'minimumexpanding') )
        menu_file = menu_bar.addMenu( L('@QDFLAppWindow.file') )
        menu_language = menu_bar.addMenu( L('@QDFLAppWindow.language') )

        menu_file_action_reinitialize = menu_file.addAction( L('@QDFLAppWindow.reinitialize') )
        menu_file_action_reinitialize.triggered.connect(lambda: qtx.QXMainApplication.inst.reinitialize() )

        menu_file_action_reset_settings = menu_file.addAction( L('@QDFLAppWindow.reset_modules_settings') )
        menu_file_action_reset_settings.triggered.connect(self._on_reset_modules_settings)

        menu_file_action_quit = menu_file.addAction( L('@QDFLAppWindow.quit') )
        menu_file_action_quit.triggered.connect(lambda: qtx.QXMainApplication.quit() )

        menu_language_action_english = menu_language.addAction('English' )
        menu_language_action_english.triggered.connect(lambda: (qtx.QXMainApplication.inst.set_language('en-US'), qtx.QXMainApplication.inst.reinitialize()) )

        menu_language_action_spanish = menu_language.addAction('Español' )
        menu_language_action_spanish.triggered.connect(lambda: (qtx.QXMainApplication.inst.set_language('es-ES'), qtx.QXMainApplication.inst.reinitialize()) )

        menu_language_action_italian = menu_language.addAction('Italiano' )
        menu_language_action_italian.triggered.connect(lambda: (qtx.QXMainApplication.inst.set_language('it-IT'), qtx.QXMainApplication.inst.reinitialize()) )

        menu_language_action_russian = menu_language.addAction('Русский')
        menu_language_action_russian.triggered.connect(lambda: (qtx.QXMainApplication.inst.set_language('ru-RU'), qtx.QXMainApplication.inst.reinitialize()) )

        menu_language_action_chinese = menu_language.addAction('汉语')
        menu_language_action_chinese.triggered.connect(lambda: (qtx.QXMainApplication.inst.set_language('zh-CN'), qtx.QXMainApplication.inst.reinitialize()) )

        menu_language_action_chinese = menu_language.addAction('日本語')
        menu_language_action_chinese.triggered.connect(lambda: (qtx.QXMainApplication.inst.set_language('ja-JP'), qtx.QXMainApplication.inst.reinitialize()) )

        menu_help = menu_bar.addMenu('教程')
        menu_help_action_github = menu_help.addAction('程序员老万AI工具箱')
        menu_help_action_github.triggered.connect(lambda: qtx.QDesktopServices.openUrl(qtx.QUrl('https://lwl464svbu2.feishu.cn/docx/JBgUdBhZFoFudExKwaHcsGSGnZf' )))

        # 新增：恢复/保存配置参数
        menu_help_action_restore = menu_help.addAction('恢复保存的配置参数')
        menu_help_action_restore.triggered.connect(self._on_restore_saved_config)

        menu_help_action_save = menu_help.addAction('保存当前配置参数')
        menu_help_action_save.triggered.connect(self._on_save_current_config)

        self.q_live_swap = None
        self.q_live_swap_container = qtx.QXWidget()

        self.content_l = qtx.QXVBoxLayout()

        cb_process_priority = self._cb_process_priority = qtx.QXSaveableComboBox(
                                                db_key = '_QDFLAppWindow_process_priority',
                                                choices=[lib_os.ProcessPriority.NORMAL, lib_os.ProcessPriority.IDLE],
                                                default_choice=lib_os.ProcessPriority.NORMAL,
                                                choices_names=[ L('@QDFLAppWindow.process_priority.normal'), L('@QDFLAppWindow.process_priority.lowest') ],
                                                on_choice_selected=self._on_cb_process_priority_choice)

        menu_bar_tail = qtx.QXFrameHBox([10, QXLabel(text=L('@QDFLAppWindow.process_priority')), 4, cb_process_priority], size_policy=('fixed', 'fixed'))

        self.setLayout( qtx.QXVBoxLayout([  qtx.QXWidgetHBox([menu_bar, menu_bar_tail, qtx.QXFrame() ], size_policy=('minimumexpanding', 'fixed')),
                                            5,
                                            qtx.QXWidget(layout=self.content_l)
                                         ]))

        self.call_on_closeEvent(self._on_closeEvent)

        q_live_swap = self.q_live_swap = QLiveSwap(userdata_path=self._userdata_path, settings_dirpath=self._settings_dirpath)
        q_live_swap.initialize()
        self.content_l.addWidget(q_live_swap)
    def _app_base_dir(self) -> Path:
        # 以当前工作目录为基准（与 DeepFaceLive.bat 同级）
        return Path.cwd()

    def _ensure_save_batch(self):
        """如果没有保存参数.bat 则创建一份，逻辑：
        复制 当前目录/userdata/settings 到 当前目录/settings（存在则先删除后覆盖）。
        """
        bat_path = self._app_base_dir() / '保存参数.bat'
        if bat_path.exists():
            return
        # Windows 批处理，使用 %~dp0 获取脚本所在目录
        content = (
            "@echo off\r\n"
            "setlocal enableextensions enabledelayedexpansion\r\n"
            "set BASE=%~dp0\r\n"
            "set SRC=\"%BASE%userdata\\settings\"\r\n"
            "set DST=\"%BASE%settings\"\r\n"
            "echo 保存当前配置参数...\r\n"
            "if exist %DST% (\r\n"
            "  echo 删除已存在的 settings...\r\n"
            "  rmdir /s /q %DST%\r\n"
            ")\r\n"
            "echo 复制 userdata\\settings 到 settings...\r\n"
            "xcopy %SRC% %DST% /E /I /Y >nul\r\n"
            "echo 完成。\r\n"
            "endlocal\r\n"
        )
        try:
            with open(bat_path, 'w', encoding='utf-8') as f:
                f.write(content)
        except Exception:
            # 回退：尝试不带编码（在极端编码环境下）
            with open(bat_path, 'w') as f:
                f.write(content)

    def _run_batch(self, filename: str, wait: bool = False):
        bat_path = self._app_base_dir() / filename
        if not bat_path.exists():
            # 如果是保存脚本不存在，先生成
            if filename == '保存参数.bat':
                self._ensure_save_batch()
            # 再检查一次
            if not bat_path.exists():
                qtx.QXMessageBox.information(self, '提示', f'找不到脚本：{filename}')
                return
        try:
            # 使用 cmd /c 执行，确保 .bat 在独立 shell 中运行
            if wait:
                subprocess.run(['cmd', '/c', str(bat_path)], cwd=str(self._app_base_dir()), check=True)
            else:
                subprocess.Popen(['cmd', '/c', str(bat_path)], cwd=str(self._app_base_dir()))
        except Exception as e:
            qtx.QXMessageBox.critical(self, '错误', f'执行 {filename} 失败：{e}')

    def _on_restore_saved_config(self):
        # 1) 先安全停止所有后台并清理（关闭当前 DeepFaceLive，不重启）
        try:
            self.finalize()
        except Exception:
            pass
        try:
            # 2) 在独立 cmd 窗口里延迟 2 秒后执行配置脚本，脚本执行完窗口会自动关闭
            # 使用 start 打开新窗口；cmd /c 运行后自动退出
            delayed_cmd = 'timeout /t 2 >nul && call 配置参数.bat'
            subprocess.Popen(['cmd', '/c', 'start', '', 'cmd', '/c', delayed_cmd], cwd=str(self._app_base_dir()))
        except Exception as e:
            qtx.QXMessageBox.critical(self, '错误', f'恢复参数失败：{e}')
            # 即使失败也尝试退出，避免半关闭状态
        # 3) 退出当前应用；用户手动再次打开 DeepFaceLive
        qtx.QXMainApplication.quit()

    def _on_save_current_config(self):
        # 生成并调用 保存参数.bat
        self._ensure_save_batch()
        self._run_batch('保存参数.bat')

    def _on_reset_modules_settings(self):
        if self.q_live_swap is not None:
            self.q_live_swap.clear_backend_db()
            qtx.QXMainApplication.inst.reinitialize()

    def _on_cb_process_priority_choice(self, prio : lib_os.ProcessPriority, _):
        lib_os.set_process_priority(prio)

        if self.q_live_swap is not None:
            qtx.QXMainApplication.inst.reinitialize()

    def finalize(self):
        self.q_live_swap.finalize()

    def _on_closeEvent(self):
        self.finalize()


class DeepFaceLiveApp(qtx.QXMainApplication):
    def __init__(self, userdata_path):
        self.userdata_path = userdata_path
        settings_dirpath = self.settings_dirpath =  userdata_path / 'settings'
        if not settings_dirpath.exists():
            settings_dirpath.mkdir(parents=True)
        super().__init__(app_name='DeepFaceLiveUltra - 程序员老万 - 开发定制版0828 - 定制最新高清直播模型加V: wx_wanda', settings_dirpath=settings_dirpath)

        self.setFont( QXFontDB.get_default_font() )
        self.setWindowIcon( QXImageDB.app_icon().as_QIcon() )

        splash_wnd = self.splash_wnd =\
            qtx.QXSplashWindow(layout=qtx.QXVBoxLayout([ (qtx.QXLabel(image=QXImageDB.splash_deepfacelive()), qtx.AlignCenter)
                                                       ], contents_margins=20))
        splash_wnd.show()
        splash_wnd.center_on_screen()

        self._dfl_wnd = None
        self._t = qtx.QXTimer(interval=1666, timeout=self._on_splash_wnd_expired, single_shot=True, start=True)
        self.initialize()

    def init_widgets(self):
        # ... 其他代码 ...

        # 在控制面板部分添加美颜模块
        controls_l = lib_qt.QXVBoxLayout(spacing=5)
        # ... 其他控制面板 ...

        # 添加美颜控制面板（在适当的位置，通常在 FaceDetector 之后）
        self.face_beautifier_panel = QFaceBeautifier(self.backend)
        controls_l.addWidget(self.face_beautifier_panel)

        # ... 其他代码 ...

    def on_reinitialize(self):
        self.finalize()

        import gc
        gc.collect()
        gc.collect()

        self.initialize()
        self._dfl_wnd.show()

    def initialize(self):
        Localization.set_language( self.get_language() )

        if self._dfl_wnd is None:
            self._dfl_wnd = QDFLAppWindow(userdata_path=self.userdata_path, settings_dirpath=self.settings_dirpath)

    def finalize(self):
        if self._dfl_wnd is not None:
            self._dfl_wnd.close()
            self._dfl_wnd.deleteLater()
            self._dfl_wnd = None

    def _on_splash_wnd_expired(self):
        self._dfl_wnd.show()

        if self.splash_wnd is not None:
            self.splash_wnd.hide()
            self.splash_wnd.deleteLater()
            self.splash_wnd = None

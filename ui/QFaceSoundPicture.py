# author: laowan, v: wx_wanda, date: 2025-10-17

from pathlib import Path

from localization import L
from resources.gfx import QXImageDB
from xlib import qt as qtx


from .widgets.QBackendPanel import QBackendPanel
from .widgets.QComboBoxCSWDynamicSingleSwitch import \
    QComboBoxCSWDynamicSingleSwitch
from .widgets.QLabelPopupInfo import QLabelPopupInfo
from .widgets.QSliderCSWNumber import QSliderCSWNumber
from .widgets.QSpinBoxCSWNumber import QSpinBoxCSWNumber


class QFaceSoundPicture(QBackendPanel):
    def __init__(self, backend, faces_path : Path):
        self._faces_path = faces_path

        cs = backend.get_control_sheet()

        # === AV Sync (声画同步) controls ===
        # 所有控件均做 hasattr 守护，便于后端逐步接入
        q_sync_mode_label = q_sync_mode = None
        if hasattr(cs, 'sync_mode'):
            q_sync_mode_label = QLabelPopupInfo(label='同步模式')
            q_sync_mode       = QComboBoxCSWDynamicSingleSwitch(cs.sync_mode, reflect_state_widgets=[q_sync_mode_label])

        # 延迟效果开关（默认关闭）
        q_av_delay_enable_label = q_av_delay_enable = None
        if hasattr(cs, 'av_delay_enable'):
            q_av_delay_enable_label = QLabelPopupInfo(label='延迟开关')
            q_av_delay_enable       = QComboBoxCSWDynamicSingleSwitch(cs.av_delay_enable, reflect_state_widgets=[q_av_delay_enable_label])

        q_av_delay_label = q_av_delay = None
        if hasattr(cs, 'av_delay_ms'):
            q_av_delay_label = QLabelPopupInfo(label='延迟 (ms)')
            q_av_delay       = QSpinBoxCSWNumber(cs.av_delay_ms, reflect_state_widgets=[q_av_delay_label])

        # 设备选择（Windows）
        q_mic_label = q_mic = None
        if hasattr(cs, 'mic_device'):
            q_mic_label = QLabelPopupInfo(label='麦克风源')
            q_mic       = QComboBoxCSWDynamicSingleSwitch(cs.mic_device, reflect_state_widgets=[q_mic_label])

        q_spk_label = q_spk = None
        if hasattr(cs, 'spk_device'):
            q_spk_label = QLabelPopupInfo(label='扬声器输出')
            q_spk       = QComboBoxCSWDynamicSingleSwitch(cs.spk_device, reflect_state_widgets=[q_spk_label])


        q_lipsens_label = q_lipsens = None
        if hasattr(cs, 'lipsync_sensitivity'):
            q_lipsens_label = QLabelPopupInfo(label='口型灵敏度')
            q_lipsens       = QSliderCSWNumber(cs.lipsync_sensitivity, reflect_state_widgets=[q_lipsens_label])

        q_jitter_label = q_jitter = None
        if hasattr(cs, 'jitter_smooth'):
            q_jitter_label = QLabelPopupInfo(label='抖动平滑')
            q_jitter       = QSliderCSWNumber(cs.jitter_smooth, reflect_state_widgets=[q_jitter_label])

        q_timebase_label = q_timebase = None
        if hasattr(cs, 'timebase_comp'):
            q_timebase_label = QLabelPopupInfo(label='时基补偿 (%)')
            q_timebase       = QSliderCSWNumber(cs.timebase_comp, reflect_state_widgets=[q_timebase_label])

        grid_l = qtx.QXGridLayout(spacing=5)
        row = 0
        if q_sync_mode and q_sync_mode_label:
            grid_l.addWidget(q_sync_mode_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_sync_mode,       row, 1)
            row += 1

        if q_mic and q_mic_label:
            grid_l.addWidget(q_mic_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_mic,       row, 1)
            row += 1
        if q_spk and q_spk_label:
            grid_l.addWidget(q_spk_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_spk,       row, 1)
            row += 1

        if q_av_delay_enable and q_av_delay_enable_label:
            grid_l.addWidget(q_av_delay_enable_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_av_delay_enable,       row, 1)
            row += 1
        if q_av_delay and q_av_delay_label:
            grid_l.addWidget(q_av_delay_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_av_delay,       row, 1)
            row += 1
        if q_lipsens and q_lipsens_label:
            grid_l.addWidget(q_lipsens_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_lipsens,       row, 1)
            row += 1
        if q_jitter and q_jitter_label:
            grid_l.addWidget(q_jitter_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_jitter,       row, 1)
            row += 1
        if q_timebase and q_timebase_label:
            grid_l.addWidget(q_timebase_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_timebase,       row, 1)
            row += 1


        super().__init__(backend, '声画同步',
                         layout=qtx.QXVBoxLayout([grid_l]) )

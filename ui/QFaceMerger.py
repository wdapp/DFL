# author: laowan, v: wx_wanda, date: 2025-10-17

from localization import L
from xlib import qt as qtx

from .widgets.QBackendPanel import QBackendPanel
from .widgets.QCheckBoxCSWFlag import QCheckBoxCSWFlag
from .widgets.QComboBoxCSWDynamicSingleSwitch import \
    QComboBoxCSWDynamicSingleSwitch
from .widgets.QLabelPopupInfo import QLabelPopupInfo
from .widgets.QSliderCSWNumber import QSliderCSWNumber
from .widgets.QSpinBoxCSWNumber import QSpinBoxCSWNumber


class QFaceMerger(QBackendPanel):
    def __init__(self, backend):
        cs = backend.get_control_sheet()

        q_device_label = QLabelPopupInfo(label=L('@common.device'), popup_info_text=L('@common.help.device'))
        q_device       = QComboBoxCSWDynamicSingleSwitch(cs.device, reflect_state_widgets=[q_device_label])

        q_face_x_offset_label = QLabelPopupInfo(label=L('@QFaceMerger.face_x_offset'))
        q_face_x_offset       = QSpinBoxCSWNumber(cs.face_x_offset, reflect_state_widgets=[q_face_x_offset_label])

        q_face_y_offset_label = QLabelPopupInfo(label=L('@QFaceMerger.face_y_offset'))
        q_face_y_offset       = QSpinBoxCSWNumber(cs.face_y_offset, reflect_state_widgets=[q_face_y_offset_label])

        q_face_scale_label = QLabelPopupInfo(label=L('@QFaceMerger.face_scale') )
        q_face_scale       = QSpinBoxCSWNumber(cs.face_scale, reflect_state_widgets=[q_face_scale_label])

        q_face_mask_type_label = QLabelPopupInfo(label=L('@QFaceMerger.face_mask_type') )
        q_face_mask_source_label = QLabelPopupInfo(label='SRC')
        q_face_mask_source       = QCheckBoxCSWFlag(cs.face_mask_source, reflect_state_widgets=[q_face_mask_type_label, q_face_mask_source_label])
        q_face_mask_celeb_label  = QLabelPopupInfo(label='CELEB')
        q_face_mask_celeb        = QCheckBoxCSWFlag(cs.face_mask_celeb, reflect_state_widgets=[q_face_mask_celeb_label, q_face_mask_source_label])
        q_face_mask_lmrks_label  = QLabelPopupInfo(label='LMRKS')
        q_face_mask_lmrks        = QCheckBoxCSWFlag(cs.face_mask_lmrks, reflect_state_widgets=[q_face_mask_lmrks_label, q_face_mask_source_label])

        q_face_mask_erode_label = QLabelPopupInfo(label=L('@QFaceMerger.face_mask_erode') )
        q_face_mask_erode       = QSpinBoxCSWNumber(cs.face_mask_erode, reflect_state_widgets=[q_face_mask_erode_label])

        q_face_mask_blur_label = QLabelPopupInfo(label=L('@QFaceMerger.face_mask_blur') )
        q_face_mask_blur       = QSpinBoxCSWNumber(cs.face_mask_blur, reflect_state_widgets=[q_face_mask_blur_label])

        q_color_transfer_label = QLabelPopupInfo(label=L('@QFaceMerger.color_transfer'), popup_info_text=L('@QFaceMerger.help.color_transfer'))
        q_color_transfer       = QComboBoxCSWDynamicSingleSwitch(cs.color_transfer, reflect_state_widgets=[q_color_transfer_label])

        q_interpolation_label = QLabelPopupInfo(label=L('@QFaceMerger.interpolation') )
        q_interpolation       = QComboBoxCSWDynamicSingleSwitch(cs.interpolation, reflect_state_widgets=[q_interpolation_label])

        # 颜色压缩
        q_color_compression_label = q_color_compression = None
        if hasattr(cs, 'color_compression'):
            q_color_compression_label = QLabelPopupInfo(label=L('@QFaceMerger.color_compression'))
            q_color_compression       = QSliderCSWNumber(cs.color_compression, reflect_state_widgets=[q_color_compression_label])

        q_face_opacity_label = QLabelPopupInfo(label=L('@QFaceMerger.face_opacity') )
        q_face_opacity       = QSliderCSWNumber(cs.face_opacity, reflect_state_widgets=[q_face_opacity_label])

        # === Preserve eyes / mouth controls ===
        # 动态保留眼睛（根据关键点自动定位/缩放）
        q_dynamic_preserve_eyes_label = q_dynamic_preserve_eyes = None
        if hasattr(cs, 'dynamic_preserve_eyes'):
            q_dynamic_preserve_eyes_label = QLabelPopupInfo(
                label='动态保留眼睛',
                popup_info_text='自动根据人脸关键点实时调整眼睛保留区域的位置与大小；勾选后优先使用动态区域（叠加手动参数）。'
            )
            q_dynamic_preserve_eyes = QCheckBoxCSWFlag(cs.dynamic_preserve_eyes, reflect_state_widgets=[q_dynamic_preserve_eyes_label])

        # [DISABLED-MOUTH-UI] q_preserve_mouth_label = QLabelPopupInfo(label='保留嘴巴')
        # [DISABLED-MOUTH-UI] q_preserve_mouth       = QCheckBoxCSWFlag(cs.preserve_mouth, reflect_state_widgets=[q_preserve_mouth_label])

        # 动态保留嘴巴（新增功能，需后端支持 dynamic_preserve_mouth 字段）
        q_dynamic_preserve_mouth_label = q_dynamic_preserve_mouth = None
        if hasattr(cs, 'dynamic_preserve_mouth'):
            q_dynamic_preserve_mouth_label = QLabelPopupInfo(label='动态保留嘴巴')
            q_dynamic_preserve_mouth = QCheckBoxCSWFlag(cs.dynamic_preserve_mouth, reflect_state_widgets=[q_dynamic_preserve_mouth_label])

        # 新增：保留牙齿（可选）
        q_preserve_teeth_label = q_preserve_teeth = None
        if hasattr(cs, 'preserve_teeth'):
            q_preserve_teeth_label = QLabelPopupInfo(label='动态保留牙齿')
            q_preserve_teeth       = QCheckBoxCSWFlag(cs.preserve_teeth, reflect_state_widgets=[q_preserve_teeth_label])

        # 调试叠加：显示嘴部凸包与关键点（需要后端 debug_preserve_mouth_overlay 字段）
        q_debug_preserve_mouth_overlay_label = q_debug_preserve_mouth_overlay = None
        if hasattr(cs, 'debug_preserve_mouth_overlay'):
            q_debug_preserve_mouth_overlay_label = QLabelPopupInfo(label='调试叠加')
            q_debug_preserve_mouth_overlay = QCheckBoxCSWFlag(cs.debug_preserve_mouth_overlay, reflect_state_widgets=[q_debug_preserve_mouth_overlay_label])


        # 眼参数（对称模式） - 手动参数已移除

        # 嘴参数
        # [DISABLED-MOUTH-UI] q_mouth_radius_label   = QLabelPopupInfo(label='嘴巴半径')
        # [DISABLED-MOUTH-UI] q_mouth_radius         = QSliderCSWNumber(cs.mouth_radius, reflect_state_widgets=[q_mouth_radius_label])

        # [DISABLED-MOUTH-UI] q_mouth_x_label        = QLabelPopupInfo(label='嘴巴X偏移')
        # [DISABLED-MOUTH-UI] q_mouth_x              = QSliderCSWNumber(cs.mouth_x, reflect_state_widgets=[q_mouth_x_label])

        # [DISABLED-MOUTH-UI] q_mouth_y_label        = QLabelPopupInfo(label='嘴巴Y偏移')
        # [DISABLED-MOUTH-UI] q_mouth_y              = QSliderCSWNumber(cs.mouth_y, reflect_state_widgets=[q_mouth_y_label])

        # 新增：嘴巴椭圆宽高系数
        q_mouth_ellipse_width_label = q_mouth_ellipse_width = None
        # [DISABLED-MOUTH-UI] if hasattr(cs, 'mouth_ellipse_width'):
        # [DISABLED-MOUTH-UI]     q_mouth_ellipse_width_label = QLabelPopupInfo(label='嘴巴椭圆宽度系数')
        # [DISABLED-MOUTH-UI]     q_mouth_ellipse_width       = QSliderCSWNumber(cs.mouth_ellipse_width, reflect_state_widgets=[q_mouth_ellipse_width_label])
        # 新增：眼睛X偏移（若后端提供字段） - 手动参数已移除

        q_mouth_ellipse_height_label = q_mouth_ellipse_height = None
        # [DISABLED-MOUTH-UI] if hasattr(cs, 'mouth_ellipse_height'):
        # [DISABLED-MOUTH-UI]     q_mouth_ellipse_height_label = QLabelPopupInfo(label='嘴巴椭圆高度系数')
        # [DISABLED-MOUTH-UI]     q_mouth_ellipse_height       = QSliderCSWNumber(cs.mouth_ellipse_height, reflect_state_widgets=[q_mouth_ellipse_height_label])

        # ====== 新增：羽化与形状、独立左右眼、抖动平滑、可视化等（若后端支持则显示）======
        # 羽化（柔和过渡 / 边缘虚化）
        q_eyes_feather_label = None
        q_eyes_feather = None
        if hasattr(cs, 'eyes_feather'):
            q_eyes_feather_label = QLabelPopupInfo(label='眼睛边缘羽化')
            q_eyes_feather       = QSliderCSWNumber(cs.eyes_feather, reflect_state_widgets=[q_eyes_feather_label])

        q_mouth_feather_label = None
        q_mouth_feather = None
        if hasattr(cs, 'mouth_feather'):
            q_mouth_feather_label = QLabelPopupInfo(label='嘴巴边缘羽化')
            q_mouth_feather       = QSliderCSWNumber(cs.mouth_feather, reflect_state_widgets=[q_mouth_feather_label])

        # 独立左右眼
        q_independent_eyes_label = None
        q_independent_eyes = None
        if hasattr(cs, 'independent_eyes'):
            q_independent_eyes_label = QLabelPopupInfo(label='独立左右眼')
            q_independent_eyes       = QCheckBoxCSWFlag(cs.independent_eyes, reflect_state_widgets=[q_independent_eyes_label])

        # 左右眼独立参数（半径/位置）
        q_left_eye_radius_label = q_left_eye_x_label = q_left_eye_y_label = None
        q_left_eye_radius = q_left_eye_x = q_left_eye_y = None
        if hasattr(cs, 'left_eye_radius') and hasattr(cs, 'left_eye_x') and hasattr(cs, 'left_eye_y'):
            q_left_eye_radius_label = QLabelPopupInfo(label='左眼半径')
            q_left_eye_radius       = QSliderCSWNumber(cs.left_eye_radius, reflect_state_widgets=[q_left_eye_radius_label])
            q_left_eye_x_label      = QLabelPopupInfo(label='左眼X偏移')
            q_left_eye_x            = QSliderCSWNumber(cs.left_eye_x, reflect_state_widgets=[q_left_eye_x_label])
            q_left_eye_y_label      = QLabelPopupInfo(label='左眼Y偏移')
            q_left_eye_y            = QSliderCSWNumber(cs.left_eye_y, reflect_state_widgets=[q_left_eye_y_label])

        q_right_eye_radius_label = q_right_eye_x_label = q_right_eye_y_label = None
        q_right_eye_radius = q_right_eye_x = q_right_eye_y = None
        if hasattr(cs, 'right_eye_radius') and hasattr(cs, 'right_eye_x') and hasattr(cs, 'right_eye_y'):
            q_right_eye_radius_label = QLabelPopupInfo(label='右眼半径')
            q_right_eye_radius       = QSliderCSWNumber(cs.right_eye_radius, reflect_state_widgets=[q_right_eye_radius_label])
            q_right_eye_x_label      = QLabelPopupInfo(label='右眼X偏移')
            q_right_eye_x            = QSliderCSWNumber(cs.right_eye_x, reflect_state_widgets=[q_right_eye_x_label])
            q_right_eye_y_label      = QLabelPopupInfo(label='右眼Y偏移')
            q_right_eye_y            = QSliderCSWNumber(cs.right_eye_y, reflect_state_widgets=[q_right_eye_y_label])

        # 形状（椭圆 / 凸包）
        q_preserve_shape_label = None
        q_preserve_shape = None
        if hasattr(cs, 'preserve_shape'):
            q_preserve_shape_label = QLabelPopupInfo(label='保留区域形状')
            # 假设后端提供动态单选开关（如：'ellipse'/'convex_hull'）
            q_preserve_shape       = QComboBoxCSWDynamicSingleSwitch(cs.preserve_shape, reflect_state_widgets=[q_preserve_shape_label])


        # 动态抖动平滑
        q_jitter_smooth_label = None
        q_jitter_smooth = None
        if hasattr(cs, 'jitter_smooth'):
            q_jitter_smooth_label = QLabelPopupInfo(label='抖动平滑强度')
            q_jitter_smooth       = QSliderCSWNumber(cs.jitter_smooth, reflect_state_widgets=[q_jitter_smooth_label])

        # 仅对色彩迁移区域做排除
        q_exclude_ct_label = None
        q_exclude_ct = None
        if hasattr(cs, 'exclude_only_color_transfer'):
            q_exclude_ct_label = QLabelPopupInfo(label='仅对色彩迁移区域排除')
            q_exclude_ct       = QCheckBoxCSWFlag(cs.exclude_only_color_transfer, reflect_state_widgets=[q_exclude_ct_label])

        # 可视化叠层（显示当前保留遮罩）
        q_visualize_mask_label = None
        q_visualize_mask = None
        if hasattr(cs, 'visualize_preserve_mask'):
            q_visualize_mask_label = QLabelPopupInfo(label='显示保留遮罩')
            q_visualize_mask       = QCheckBoxCSWFlag(cs.visualize_preserve_mask, reflect_state_widgets=[q_visualize_mask_label])

        q_visualize_mask_opacity_label = None
        q_visualize_mask_opacity = None
        if hasattr(cs, 'visualize_preserve_mask_opacity'):
            q_visualize_mask_opacity_label = QLabelPopupInfo(label='遮罩显示不透明度')
            q_visualize_mask_opacity       = QSliderCSWNumber(cs.visualize_preserve_mask_opacity, reflect_state_widgets=[q_visualize_mask_opacity_label])

        grid_l = qtx.QXGridLayout(spacing=5)
        row = 0
        grid_l.addWidget(q_device_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        grid_l.addWidget(q_device, row, 1, alignment=qtx.AlignLeft )
        row += 1
        grid_l.addLayout( qtx.QXVBoxLayout([q_face_x_offset_label, q_face_y_offset_label]), row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        grid_l.addLayout( qtx.QXHBoxLayout([q_face_x_offset, q_face_y_offset]), row, 1, alignment=qtx.AlignLeft )
        row += 1
        grid_l.addWidget(q_face_scale_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        grid_l.addWidget(q_face_scale, row, 1, alignment=qtx.AlignLeft )
        row += 1
        grid_l.addWidget( q_face_mask_type_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        grid_l.addLayout( qtx.QXHBoxLayout([q_face_mask_source, q_face_mask_source_label, 5,
                                            q_face_mask_celeb, q_face_mask_celeb_label, 5,
                                            q_face_mask_lmrks, q_face_mask_lmrks_label]), row, 1, alignment=qtx.AlignLeft )
        row += 1
        grid_l.addLayout(qtx.QXVBoxLayout([q_face_mask_erode_label,q_face_mask_blur_label]), row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        grid_l.addLayout(qtx.QXHBoxLayout([q_face_mask_erode,q_face_mask_blur], spacing=3), row, 1, alignment=qtx.AlignLeft )
        row += 1
        grid_l.addWidget(q_color_transfer_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        grid_l.addWidget(q_color_transfer, row, 1 )
        row += 1
        grid_l.addWidget(q_interpolation_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        grid_l.addWidget(q_interpolation, row, 1)
        row += 1
        # 删除美颜滑块布局
        if q_color_compression and q_color_compression_label:
            grid_l.addWidget(q_color_compression_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_color_compression,       row, 1)
            row += 1
        grid_l.addWidget(q_face_opacity_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        grid_l.addWidget(q_face_opacity, row, 1)
        row += 1

        # === Preserve eyes / mouth layout (reordered) ===
        # 保留眼睛
        if q_dynamic_preserve_eyes and q_dynamic_preserve_eyes_label:
            grid_l.addWidget(q_dynamic_preserve_eyes_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_dynamic_preserve_eyes,       row, 1)
            row += 1
        # 动态保留眼睛缩放系数（控制椭圆大小）
        q_eyes_scale_label = q_eyes_scale = None
        if hasattr(cs, 'eyes_scale'):
            q_eyes_scale_label = QLabelPopupInfo(label='眼睛区域缩放系数', popup_info_text='调整动态保留眼睛掩码椭圆的大小，值越大覆盖越多区域。')
            q_eyes_scale = QSliderCSWNumber(cs.eyes_scale, reflect_state_widgets=[q_eyes_scale_label])
            grid_l.addWidget(q_eyes_scale_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_eyes_scale, row, 1)
            row += 1
        if q_eyes_feather and q_eyes_feather_label:
            grid_l.addWidget(q_eyes_feather_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_eyes_feather,       row, 1)
            row += 1

        # 保留嘴巴
        # [DISABLED-MOUTH-UI] grid_l.addWidget(q_preserve_mouth_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        # [DISABLED-MOUTH-UI] grid_l.addWidget(q_preserve_mouth,       row, 1)
        # [DISABLED-MOUTH-UI] row += 1
        # 动态保留嘴巴（紧跟保留嘴巴之后）
        if q_dynamic_preserve_mouth and q_dynamic_preserve_mouth_label:
            grid_l.addWidget(q_dynamic_preserve_mouth_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_dynamic_preserve_mouth,       row, 1)
            row += 1
        # 新增：保留牙齿（紧跟动态保留嘴巴）
        if q_preserve_teeth and q_preserve_teeth_label:
            grid_l.addWidget(q_preserve_teeth_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_preserve_teeth,       row, 1)
            row += 1
        # [DISABLED-MOUTH-UI] grid_l.addWidget(q_mouth_radius_label,   row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        # [DISABLED-MOUTH-UI] grid_l.addWidget(q_mouth_radius,         row, 1)
        # [DISABLED-MOUTH-UI] row += 1
        # [DISABLED-MOUTH-UI] grid_l.addWidget(q_mouth_x_label,        row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        # [DISABLED-MOUTH-UI] grid_l.addWidget(q_mouth_x,              row, 1)
        # [DISABLED-MOUTH-UI] row += 1
        # [DISABLED-MOUTH-UI] grid_l.addWidget(q_mouth_y_label,        row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        # [DISABLED-MOUTH-UI] grid_l.addWidget(q_mouth_y,              row, 1)
        # [DISABLED-MOUTH-UI] row += 1
        # [DISABLED-MOUTH-UI] if q_mouth_ellipse_width and q_mouth_ellipse_width_label:
        # [DISABLED-MOUTH-UI]     grid_l.addWidget(q_mouth_ellipse_width_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        # [DISABLED-MOUTH-UI]     grid_l.addWidget(q_mouth_ellipse_width,       row, 1)
        # [DISABLED-MOUTH-UI]     row += 1
        # [DISABLED-MOUTH-UI] if q_mouth_ellipse_height and q_mouth_ellipse_height_label:
        # [DISABLED-MOUTH-UI]     grid_l.addWidget(q_mouth_ellipse_height_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
        # [DISABLED-MOUTH-UI]     grid_l.addWidget(q_mouth_ellipse_height,       row, 1)
        # [DISABLED-MOUTH-UI]     row += 1
        if q_mouth_feather and q_mouth_feather_label:
            grid_l.addWidget(q_mouth_feather_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_mouth_feather,       row, 1)
            row += 1

        # —— 调试叠加（嘴部/点位）：放在嘴巴边缘羽化下面 ——
        if q_debug_preserve_mouth_overlay and q_debug_preserve_mouth_overlay_label:
            grid_l.addWidget(q_debug_preserve_mouth_overlay_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_debug_preserve_mouth_overlay,       row, 1)
            row += 1

        # === 新增功能布局（若后端支持相应字段则显示）===
        # (已移除重复的 eyes_feather / mouth_feather 添加)

        if q_independent_eyes and q_independent_eyes_label:
            grid_l.addWidget(q_independent_eyes_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_independent_eyes,       row, 1)
            row += 1
        # 左眼
        if q_left_eye_radius and q_left_eye_radius_label:
            grid_l.addWidget(q_left_eye_radius_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_left_eye_radius,       row, 1)
            row += 1
        if q_left_eye_x and q_left_eye_x_label:
            grid_l.addWidget(q_left_eye_x_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_left_eye_x,       row, 1)
            row += 1
        if q_left_eye_y and q_left_eye_y_label:
            grid_l.addWidget(q_left_eye_y_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_left_eye_y,       row, 1)
            row += 1
        # 右眼
        if q_right_eye_radius and q_right_eye_radius_label:
            grid_l.addWidget(q_right_eye_radius_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_right_eye_radius,       row, 1)
            row += 1
        if q_right_eye_x and q_right_eye_x_label:
            grid_l.addWidget(q_right_eye_x_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_right_eye_x,       row, 1)
            row += 1
        if q_right_eye_y and q_right_eye_y_label:
            grid_l.addWidget(q_right_eye_y_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_right_eye_y,       row, 1)
            row += 1

        if q_preserve_shape and q_preserve_shape_label:
            grid_l.addWidget(q_preserve_shape_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_preserve_shape,       row, 1)
            row += 1

        if q_jitter_smooth and q_jitter_smooth_label:
            grid_l.addWidget(q_jitter_smooth_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_jitter_smooth,       row, 1)
            row += 1

        if q_exclude_ct and q_exclude_ct_label:
            grid_l.addWidget(q_exclude_ct_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_exclude_ct,       row, 1)
            row += 1

        if q_visualize_mask and q_visualize_mask_label:
            grid_l.addWidget(q_visualize_mask_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_visualize_mask,       row, 1)
            row += 1
        if q_visualize_mask_opacity and q_visualize_mask_opacity_label:
            grid_l.addWidget(q_visualize_mask_opacity_label, row, 0, alignment=qtx.AlignRight | qtx.AlignVCenter)
            grid_l.addWidget(q_visualize_mask_opacity,       row, 1)
            row += 1

        super().__init__(backend, L('@QFaceMerger.module_title'),
                         layout=qtx.QXVBoxLayout([grid_l]) )

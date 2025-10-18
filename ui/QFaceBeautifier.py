from localization import L
from xlib import qt as qtx
from typing import Optional
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QPushButton
from .widgets.QBackendPanel import QBackendPanel

class QFaceBeautifier(QBackendPanel):
    def __init__(self, backend):
        cs = backend.get_control_sheet()

        # helper: enable/disable all sliders at once
        def _set_sliders_enabled(enabled: bool):
            if hasattr(self, "sliders") and isinstance(self.sliders, dict):
                for _s in self.sliders.values():
                    _s.setEnabled(enabled)

        # 创建主布局
        main_l = qtx.QXVBoxLayout()

        # 创建按钮并设置属性
        self.toggle_btn = QPushButton("开启美颜")
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(False)

        # 设置按钮高度
        self.toggle_btn.setMinimumHeight(24)  # 调整为标准按钮高度

        # 设置按钮样式表 - 添加立体效果
        style = """
            QPushButton {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #515151, stop:0.5 #404040, stop:1 #383838);
                color: #BBBBBB;
                border: none;
                padding: 3px;
                width: 100%;
            }
            QPushButton:checked {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #3C8C40, stop:0.5 #2F7033, stop:1 #2D6A31);
                color: #FFFFFF;
            }
            QPushButton:hover {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #5D5D5D, stop:0.5 #4C4C4C, stop:1 #444444);
            }
            QPushButton:checked:hover {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #45A049, stop:0.5 #388B3C, stop:1 #357A39);
            }
            QPushButton:pressed {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #383838, stop:0.5 #404040, stop:1 #515151);
            }
            QPushButton:checked:pressed {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2D6A31, stop:0.5 #2F7033, stop:1 #3C8C40);
            }
        """
        self.toggle_btn.setStyleSheet(style)

        # 连接按钮状态变化信号
        self.toggle_btn.toggled.connect(lambda checked: self._on_button_toggled(checked, cs))

        # 监听后端 is_active 变化，保持 UI 同步（例如恢复/重置状态时）
        def _on_backend_active_changed(active: Optional[bool]):
            checked = bool(active) if active is not None else False
            if self.toggle_btn.isChecked() != checked:
                # 更新按钮勾选状态（可能触发 toggled 信号）
                self.toggle_btn.setChecked(checked)
            # 无论是否触发信号，都统一刷新滑块可用状态与按钮文案
            _set_sliders_enabled(checked)
            self.toggle_btn.setText("美颜已开启" if checked else "开启美颜")
        cs.is_active.call_on_flag(_on_backend_active_changed)

        # 将按钮添加到布局中，设置为填充整个宽度
        main_l.addWidget(self.toggle_btn, 0, Qt.AlignmentFlag.AlignTop)

        # 添加一些间距
        main_l.addSpacing(5)

        # 基础美颜控制
        controls_l = qtx.QXVBoxLayout()
        controls_l.addWidget(qtx.QXLabel("美颜控制"))

        # 创建并存储所有滑块的引用
        self.sliders = {}

        # 创建所有滑块控件
        slider_configs = [
            ('beauty', "美白", cs.beauty_level, 0),
            ('face_slim', "瘦脸", cs.face_slim_level, 50),
            ('chin_slim', "瘦下颌", cs.chin_slim_level, 50),
            ('forehead', "额头高度", cs.forehead_level, 50),
            ('chin_length', "下巴长度", cs.chin_length_level, 50),
            ('face_length', "脸部长度", cs.face_length_level, 50)
        ]

        # 创建所有滑块
        for name, label, control, default_value in slider_configs:
            self.sliders[name] = self._create_slider_control(
                controls_l,
                label,
                control,
                initial_value=default_value
            )

        # 初始状态关闭：禁用滑块，避免误触发参数更新
        _set_sliders_enabled(False)

        # 添加控制组到主布局
        main_l.addLayout(controls_l)

        # Initialize panel
        super().__init__(backend, "Face Beautifier", layout=main_l)

    def _on_button_toggled(self, checked, cs):
        """处理按钮状态改变"""
        cs.is_active.set_flag(checked)
        # 同步滑块可用性与按钮文本
        for _s in self.sliders.values():
            _s.setEnabled(checked)
        self.toggle_btn.setText("美颜已开启" if checked else "开启美颜")

    def _create_slider_control(self, layout, label_text, control, initial_value=50):
        """Helper method to create a slider control with consistent style"""
        control_l = qtx.QXHBoxLayout()
        control_l.addWidget(qtx.QXLabel(label_text))

        slider = qtx.QXSlider()
        slider.setOrientation(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(initial_value)
        # 初始禁用，等待“开启美颜”后启用
        slider.setEnabled(False)
        slider.valueChanged.connect(lambda value: control.set_number(value))

        control_l.addWidget(slider)
        layout.addLayout(control_l)

        # Connect backend updates
        control.call_on_number(lambda value: slider.setValue(value if value is not None else initial_value))

        return slider

    def _on_btn_reset_state_released(self):
        """Override the reset method from QBackendPanel"""
        super()._on_btn_reset_state_released()

        # Reset the toggle button
        self.toggle_btn.setChecked(False)
        self.toggle_btn.setText("开启美颜")

        # Reset all sliders to their default values
        default_values = {
            'beauty': 0,        # Skin whitening starts at 0
            'face_slim': 50,    # All other controls start at 50 (neutral)
            'chin_slim': 50,
            'forehead': 50,
            'chin_length': 50,
            'face_length': 50
        }

        # Update all sliders
        for name, value in default_values.items():
            if name in self.sliders:
                self.sliders[name].setValue(value)

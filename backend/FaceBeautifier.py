# author: laowan, v: wx_wanda, date: 2025-10-17

from localization import L
from xlib.mp import csw as lib_csw
from xlib.python import all_is_not_None
from .BackendBase import (BackendHost, BackendSignal, BackendWeakHeap,
                         BackendWorker, BackendDB, BackendConnection,
                         BackendWorkerState)
import numpy as np
 # Lazy CuPy loader to avoid GPU init when beautifier is disabled
_cp = None
def _get_cp():
    global _cp
    if _cp is None:
        import importlib
        try:
            _cp = importlib.import_module("cupy")
        except Exception as e:
            raise RuntimeError(f"CuPy not available: {e}")
    return _cp
import cv2
import time
import traceback  # 添加 traceback 导入
from dataclasses import dataclass

@dataclass
class BeautifierParams:
    """美颜参数数据类"""
    beauty_level: float = 0.0
    face_slim_level: float = 50.0
    chin_slim_level: float = 50.0
    forehead_level: float = 50.0
    chin_length_level: float = 50.0
    face_length_level: float = 50.0

    def update(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def clone(self):
        return BeautifierParams(
            beauty_level=self.beauty_level,
            face_slim_level=self.face_slim_level,
            chin_slim_level=self.chin_slim_level,
            forehead_level=self.forehead_level,
            chin_length_level=self.chin_length_level,
            face_length_level=self.face_length_level
        )

class BeautifierWorker:
    def __init__(self):
        self._params = BeautifierParams()
        self._is_processing = False
        self._stats = {
            'processed_frames': 0,
            'processing_time': 0.0,
            'last_fps': 0
        }
        self._last_stats_update = time.time()

        # 预先分配 CUDA 内存和缓存
        self._cuda_cache = {}
        self._map_cache = {}

    def _get_cuda_cache(self, shape):
        """获取或创建指定形状的 CUDA 缓存"""
        cp = _get_cp()
        key = f"{shape[0]}x{shape[1]}"
        if key not in self._cuda_cache:
            height, width = shape[:2]
            # 创建并缓存基础网格
            x = cp.arange(width, dtype=cp.float32)
            y = cp.arange(height, dtype=cp.float32)
            self._cuda_cache[key] = {
                'x_grid': cp.tile(x, (height, 1)),
                'y_grid': cp.tile(y.reshape(-1, 1), (1, width)),
                'center_x': width // 2,
                'center_y': height // 2,
                # 预分配变形映射内存
                'map_x': cp.zeros((height, width), dtype=cp.float32),
                'map_y': cp.zeros((height, width), dtype=cp.float32)
            }
        return self._cuda_cache[key]

    def release_cuda(self):
        """Release CuPy memory and caches when beautifier is disabled."""
        # Clear local caches
        self._cuda_cache.clear()
        # Try to free CuPy memory pool if CuPy is available
        try:
            cp = _get_cp()
        except Exception:
            cp = None
        if cp is not None:
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass

    def _apply_beautify_cuda(self, image, face_info):
        try:
            cp = _get_cp()
            height, width = image.shape[:2]

            # 获取面部信息并确保坐标计算正确
            rect = face_info.face_urect
            points = rect.as_4pts()
            face_left = max(0, int(points[:, 0].min() * width))
            face_right = min(width, int(points[:, 0].max() * width))
            face_top = max(0, int(points[:, 1].min() * height))
            face_bottom = min(height, int(points[:, 1].max() * height))
            face_center_x = (face_left + face_right) // 2
            face_center_y = (face_top + face_bottom) // 2
            face_width = face_right - face_left
            face_height = face_bottom - face_top

            # 保持原有的五官位置计算方式
            eyes_y = face_top + face_height * 0.35
            nose_y = face_top + face_height * 0.5
            mouth_y = face_top + face_height * 0.68

            # 使用相对于面部高度的保护范围
            eyes_protection_range = face_height * 0.12
            nose_protection_range = face_height * 0.15
            mouth_protection_range = face_height * 0.12

            cache = self._get_cuda_cache(image.shape)
            gpu_map_x = cache['map_x']
            gpu_map_y = cache['map_y']
            cp.copyto(gpu_map_x, cache['x_grid'])
            cp.copyto(gpu_map_y, cache['y_grid'])

            x_diff = gpu_map_x - face_center_x
            y_diff = gpu_map_y - face_center_y

            # 五官保护遮罩
            eyes_mask = cp.exp(-((gpu_map_y - eyes_y)**2) / (2*eyes_protection_range**2))
            nose_mask = cp.exp(-((gpu_map_y - nose_y)**2) / (2*nose_protection_range**2))
            mouth_mask = cp.exp(-((gpu_map_y - mouth_y)**2) / (2*mouth_protection_range**2))

            features_x_range = face_width * 0.25
            features_x_mask = cp.exp(-(x_diff**2) / (2*features_x_range**2))
            features_protection = (eyes_mask + nose_mask + mouth_mask) * features_x_mask
            features_protection = cp.clip(features_protection, 0, 1)
            deformation_mask = 1 - features_protection

            # 边缘过渡遮罩
            padding_x = int(face_width * 0.3)
            padding_y = int(face_height * 0.3)

            extended_left = max(0, face_left - padding_x)
            extended_right = min(width, face_right + padding_x)
            extended_top = max(0, face_top - padding_y)
            extended_bottom = min(height, face_bottom + padding_y)

            x_ratio = (gpu_map_x - extended_left) / max(extended_right - extended_left, 1)
            x_transition = cp.clip(x_ratio, 0, 1)
            x_falloff = 4 * x_transition * (1 - x_transition)

            y_ratio = (gpu_map_y - extended_top) / max(extended_bottom - extended_top, 1)
            y_transition = cp.clip(y_ratio, 0, 1)
            y_falloff = 4 * y_transition * (1 - y_transition)

            edge_mask = x_falloff * y_falloff
            final_mask = deformation_mask * edge_mask

            # 瘦脸效果
            if abs(self._params.face_slim_level - 50.0) > 1:
                slim_power = ((self._params.face_slim_level - 50) / 50.0) * 0.4
                # 以鼻子位置为中心的垂直范围
                vertical_range = face_height * 0.4
                y_weight = cp.exp(-((gpu_map_y - nose_y)**2) / (2*(vertical_range)**2))

                # 主要作用于脸颊两侧
                optimal_dist = face_width * 0.35
                x_weight = cp.exp(-((cp.abs(x_diff) - optimal_dist)**2) / (2*(face_width*0.15)**2))

                weight = y_weight * x_weight * final_mask
                gpu_map_x -= x_diff * slim_power * weight

            # 调整下巴和脸颊变形
            if abs(self._params.chin_slim_level - 50.0) > 1:
                # 增加强度
                chin_power = ((self._params.chin_slim_level - 50) / 50.0) * 0.6  # 从0.5增加到0.6

                # 调整作用区域位置，略微上移
                cheek_center_y = mouth_y - mouth_protection_range * 0.5  # 上移脸颊中心位置

                # 创建更集中的变形区域
                vertical_range = face_height * 0.3  # 减小范围使效果更集中
                y_weight = cp.exp(-((gpu_map_y - cheek_center_y)**2) / (2*(vertical_range)**2))

                # 调整水平方向的作用范围
                optimal_dist = face_width * 0.32  # 略微调整最佳变形距离
                x_weight = cp.exp(-((cp.abs(x_diff) - optimal_dist)**2) / (2*(face_width*0.12)**2))  # 收窄范围

                # 组合遮罩
                cheek_mask = y_weight * x_weight * final_mask

                # 应用变形
                gpu_map_x -= x_diff * chin_power * cheek_mask

            # 额头调整
            if abs(self._params.forehead_level - 50.0) > 1:
                forehead_power = ((self._params.forehead_level - 50) / 50.0) * 0.4  # 降低強度

                # 改進額頭區域定義
                forehead_end = eyes_y - eyes_protection_range
                y_ratio = (forehead_end - gpu_map_y) / (forehead_end - face_top)
                y_gradient = cp.clip(y_ratio, 0, 1)

                # 使用更平滑的過渡
                y_gradient = y_gradient * y_gradient * (3 - 2 * y_gradient)  # 使用埃爾米特插值

                # 水平方向的限制
                x_weight = cp.exp(-(x_diff**2) / (2*(face_width*0.5)**2))

                # 組合遮罩
                forehead_mask = (gpu_map_y < forehead_end) * y_gradient * x_weight * final_mask

                # 限制最大變形量
                max_deform = face_height * 0.2
                y_offset = cp.clip(y_diff * forehead_power * forehead_mask, -max_deform, max_deform)
                gpu_map_y -= y_offset

            # 降低下巴长度调整的强度
            if abs(self._params.chin_length_level - 50.0) > 1:
                # 降低强度
                chin_length_power = ((self._params.chin_length_level - 50) / 50.0) * 0.25  # 从0.4降低到0.25

                chin_start = mouth_y + mouth_protection_range
                chin_region = (gpu_map_y > chin_start)

                y_ratio = (gpu_map_y - chin_start) / max(face_bottom - chin_start, 1)
                y_gradient = cp.clip(y_ratio, 0, 1)
                y_gradient = y_gradient * y_gradient * (3 - 2 * y_gradient)

                x_weight = cp.exp(-(x_diff**2) / (2*(face_width*0.4)**2))

                chin_mask = chin_region * y_gradient * x_weight * final_mask * (1 - mouth_mask)

                max_deform = face_height * 0.15  # 稍微降低最大变形量
                y_offset = cp.clip(y_diff * chin_length_power * chin_mask, -max_deform, max_deform)
                gpu_map_y += y_offset

            # 脸部长度调整
            if abs(self._params.face_length_level - 50.0) > 1:
                length_power = ((self._params.face_length_level - 50) / 50.0) * 0.3

                # 分别处理上下部分
                top_area = (gpu_map_y < (eyes_y - eyes_protection_range))
                bottom_area = (gpu_map_y > (mouth_y + mouth_protection_range))

                # 上部变形
                top_ratio = (eyes_y - eyes_protection_range - gpu_map_y) / max(eyes_y - face_top, 1)
                top_gradient = cp.clip(top_ratio, 0, 1)
                top_mask = top_area * top_gradient * final_mask

                # 下部变形
                bottom_ratio = (gpu_map_y - (mouth_y + mouth_protection_range)) / max(face_bottom - mouth_y, 1)
                bottom_gradient = cp.clip(bottom_ratio, 0, 1)
                bottom_mask = bottom_area * bottom_gradient * final_mask

                # 应用变形
                x_weight = cp.exp(-(x_diff**2) / (2*(face_width*0.4)**2))
                y_offset = y_diff * length_power * x_weight * (top_mask - bottom_mask)
                gpu_map_y += cp.clip(y_offset, -face_height*0.15, face_height*0.15)

            # 確保所有映射都在有效範圍內，使用較小的邊界保護
            border_margin = 2
            gpu_map_x = cp.clip(gpu_map_x, border_margin, width - 1 - border_margin)
            gpu_map_y = cp.clip(gpu_map_y, border_margin, height - 1 - border_margin)

            # 应用变形
            map_x = cp.asnumpy(gpu_map_x)
            map_y = cp.asnumpy(gpu_map_y)
            result = cv2.remap(image,
                               map_x.astype(np.float32),
                               map_y.astype(np.float32),
                               cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)  # 使用反射邊界模式

            # 美白效果保持不变
            if self._params.beauty_level > 1:
                beauty_power = ((self._params.beauty_level) / 100.0) * 0.3
                lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)

                mask_cpu = cp.asnumpy(edge_mask)
                l = l.astype(np.float32)
                l += (beauty_power * 25 * mask_cpu).astype(np.float32)
                l = np.clip(l, 0, 255).astype(np.uint8)

                lab = cv2.merge([l, a, b])
                result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

            return result

        except Exception as e:
            print(f"Error in beautify application: {str(e)}")
            traceback.print_exc()
            return image

    def process_frame(self, bcd):
        """处理单帧图像"""
        if not self._is_processing:
            return bcd

        try:
            # 获取人脸信息
            faces = bcd.get_face_swap_info_list()
            if faces is not None and len(faces) > 0:
                for face_id, face in enumerate(faces):
                    # 获取图像
                    if hasattr(face, 'image_name') and face.image_name:
                        image = bcd.get_image(face.image_name)
                        if image is not None:
                            # 获取并打印面部信息
                            if hasattr(face, 'face_urect'):
                                rect = face.face_urect
                                points = rect.as_4pts()

                                # 应用美颜处理并检查结果
                                beautified_image = self._apply_beautify_cuda(image.copy(), face)

                                # 验证处理后的图像是否有变化
                                diff = np.abs(image - beautified_image).mean()
                                if diff > 0:
                                    # 保存处理后的图像
                                    bcd.set_image(face.image_name, beautified_image)
                                else:
                                    print("Warning: No visible change after beautification")
                        else:
                            print("Debug: Failed to get image")
                    else:
                        print("Debug: No image_name in face info")
            else:
                print("Debug: No faces detected")

            return bcd

        except Exception as e:
            print(f"Error in frame processing: {str(e)}")
            traceback.print_exc()
            return bcd

    def set_params(self, params: BeautifierParams):
        self._params = params.clone()

    def enable_processing(self, enabled: bool):
        self._is_processing = enabled

    def get_stats(self):
        return dict(self._stats)

class BeautifierState(BackendWorkerState):
    def __init__(self):
        super().__init__()
        self.beauty_params = BeautifierParams()
        self.device = None

class BeautifierSheet:
    class Host(lib_csw.Sheet.Host):
        def __init__(self):
            super().__init__()
            self.is_active = lib_csw.Flag.Host()
            self.beauty_level = lib_csw.Number.Host()
            self.face_slim_level = lib_csw.Number.Host()
            self.chin_slim_level = lib_csw.Number.Host()
            self.forehead_level = lib_csw.Number.Host()
            self.face_length_level = lib_csw.Number.Host()
            self.chin_length_level = lib_csw.Number.Host()  # 新增

    class Worker(lib_csw.Sheet.Worker):
        def __init__(self):
            super().__init__()
            self.is_active = lib_csw.Flag.Client()
            self.beauty_level = lib_csw.Number.Client()
            self.face_slim_level = lib_csw.Number.Client()
            self.chin_slim_level = lib_csw.Number.Client()
            self.forehead_level = lib_csw.Number.Client()
            self.face_length_level = lib_csw.Number.Client()
            self.chin_length_level = lib_csw.Number.Client()  # 新增

class FaceBeautifier(BackendHost):
    def __init__(self, weak_heap=None, reemit_frame_signal=None,
                 bc_in=None, bc_out=None, backend_db=None):
        super().__init__(backend_db=backend_db,
                        sheet_cls=BeautifierSheet,
                        worker_cls=FaceBeautifierWorker,
                        worker_state_cls=BeautifierState,
                        worker_start_args=[weak_heap, reemit_frame_signal, bc_in, bc_out])

    def reset_state(self):
        """Override to handle beautifier-specific reset"""
        super().reset_state()

        # Get the control sheet
        cs = self.get_control_sheet()

        # Reset all controls to default values
        cs.is_active.set_flag(False)
        cs.beauty_level.set_number(0)
        cs.face_slim_level.set_number(50)
        cs.chin_slim_level.set_number(50)
        cs.forehead_level.set_number(50)
        cs.chin_length_level.set_number(50)
        cs.face_length_level.set_number(50)

class FaceBeautifierWorker(BackendWorker):
    def get_state(self) -> BeautifierState: return super().get_state()
    def get_control_sheet(self) -> 'BeautifierSheet.Worker': return super().get_control_sheet()

    def on_start(self, weak_heap, reemit_frame_signal, bc_in, bc_out):
        self.weak_heap = weak_heap
        self.reemit_frame_signal = reemit_frame_signal
        self.bc_in = bc_in
        self.bc_out = bc_out
        self.pending_bcd = None

        state, cs = self.get_state(), self.get_control_sheet()

        # 初始化 BeautifierWorker，但預設不啟用處理
        self._beautifier = BeautifierWorker()
        self._beautifier.enable_processing(False)

        # 設置開關回調
        cs.is_active.call_on_flag(self.on_active_flag)

        # 設置其他參數回調
        cs.beauty_level.call_on_number(self.on_beauty_level)
        cs.face_slim_level.call_on_number(self.on_face_slim_level)
        cs.chin_slim_level.call_on_number(self.on_chin_slim_level)
        cs.forehead_level.call_on_number(self.on_forehead_level)
        cs.chin_length_level.call_on_number(self.on_chin_length_level)  # 新增
        cs.face_length_level.call_on_number(self.on_face_length_level)

        return True

    def on_active_flag(self, is_active):
        """處理開關狀態變化"""
        state = self.get_state()
        # 更新 BeautifierWorker 的處理狀態
        self._beautifier.enable_processing(is_active)
        if not is_active:
            # When turning off, release GPU resources to avoid idle overhead
            self._beautifier.release_cuda()

    def on_beauty_level(self, value):
        state = self.get_state()
        state.beauty_params.beauty_level = value
        self._beautifier.set_params(state.beauty_params)

    def on_face_slim_level(self, value):
        state = self.get_state()
        state.beauty_params.face_slim_level = value
        self._beautifier.set_params(state.beauty_params)

    def on_chin_slim_level(self, value):
        state = self.get_state()
        state.beauty_params.chin_slim_level = value
        self._beautifier.set_params(state.beauty_params)

    def on_forehead_level(self, value):
        state = self.get_state()
        state.beauty_params.forehead_level = value
        self._beautifier.set_params(state.beauty_params)

    # 添加新的回调函数
    def on_chin_length_level(self, value):
        state = self.get_state()
        state.beauty_params.chin_length_level = value
        self._beautifier.set_params(state.beauty_params)

    def on_face_length_level(self, value):
        state = self.get_state()
        state.beauty_params.face_length_level = value
        self._beautifier.set_params(state.beauty_params)

    def on_tick(self):
        state, cs = self.get_state(), self.get_control_sheet()

        if self.pending_bcd is None:
            self.start_profile_timing()

            bcd = self.bc_in.read(timeout=0.005)
            if bcd is not None:
                bcd.assign_weak_heap(self.weak_heap)

                # 只有在啟用時才進行處理
                if self._beautifier._is_processing:
                    processed_bcd = self._beautifier.process_frame(bcd)
                else:
                    # 如果未啟用，直接傳遞原始幀
                    processed_bcd = bcd

                self.stop_profile_timing()
                self.pending_bcd = processed_bcd

        if self.pending_bcd is not None:
            if self.bc_out.is_full_read(1):
                self.bc_out.write(self.pending_bcd)
                self.pending_bcd = None
            else:
                time.sleep(0.001)

        return True

    def on_reset_state(self):
        """Handle worker-side reset"""
        state = self.get_state()

        # Reset the beautifier parameters
        state.beauty_params = BeautifierParams(
            beauty_level=0,
            face_slim_level=50,
            chin_slim_level=50,
            forehead_level=50,
            chin_length_level=50,
            face_length_level=50
        )

        # Update the beautifier worker
        self._beautifier.set_params(state.beauty_params)
        # Ensure beautifier is disabled and GPU memory is released on reset
        self._beautifier.release_cuda()
        self._beautifier.enable_processing(False)

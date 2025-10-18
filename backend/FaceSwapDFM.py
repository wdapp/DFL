# author: laowan, v: wx_wanda, date: 2025-10-17

import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import cupy as cp
import onnxruntime
import traceback
from modelhub import DFLive
from xlib import os as lib_os
from xlib.image.ImageProcessor import ImageProcessor
from xlib.mp import csw as lib_csw
from xlib.python import all_is_not_None

from .BackendBase import (BackendConnection, BackendDB, BackendHost,
                          BackendSignal, BackendWeakHeap, BackendWorker,
                          BackendWorkerState)

class FaceSwapDFM(BackendHost):
    def __init__(self, weak_heap : BackendWeakHeap,
                 reemit_frame_signal : BackendSignal,
                 bc_in : BackendConnection,
                 bc_out : BackendConnection,
                 dfm_models_path : Path,
                 occlusion_models_path : Path,
                 backend_db : BackendDB = None,
                 id : int = 0):
        self._id = id
        self.dfm_models_path = dfm_models_path
        self.occlusion_models_path = occlusion_models_path  # 新增

        # 使用标准的 super().__init__ 初始化
        super().__init__(backend_db=backend_db,
                        sheet_cls=Sheet,
                        worker_cls=FaceSwapDFMWorker,
                        worker_state_cls=WorkerState,
                        worker_start_args=[weak_heap, reemit_frame_signal,
                                         bc_in, bc_out,
                                         dfm_models_path, occlusion_models_path])

    def get_control_sheet(self) -> 'Sheet.Host': return super().get_control_sheet()

    def _get_name(self):
        return super()._get_name()# + f'{self._id}'

class FaceSwapDFMWorker(BackendWorker):
    def get_state(self) -> 'WorkerState': return super().get_state()
    def get_control_sheet(self) -> 'Sheet.Worker': return super().get_control_sheet()

    def _initialize_cuda(self):
        """使用 CuPy 初始化 CUDA 環境"""
        try:
            print("\nStarting CUDA initialization with CuPy...")

            # 檢查 CUDA 設備
            num_gpus = cp.cuda.runtime.getDeviceCount()
            print(f"Number of CUDA devices detected: {num_gpus}")

            if num_gpus == 0:
                print("No CUDA devices available")
                return False

            # 顯示設備信息
            print("\nAvailable CUDA devices:")
            best_device = 0
            max_memory = 0

            for device in range(num_gpus):
                with cp.cuda.Device(device):
                    props = cp.cuda.runtime.getDeviceProperties(device)
                    mem_info = cp.cuda.runtime.memGetInfo()

                    free_memory = mem_info[0]
                    total_memory = mem_info[1]

                    # 轉換為 GB
                    free_gb = free_memory / (1024**3)
                    total_gb = total_memory / (1024**3)

                    print(f"\nDevice {device}: {props['name'].decode()}")
                    print(f"- Compute Capability: {props['major']}.{props['minor']}")
                    print(f"- Free memory: {free_gb:.2f} GB")
                    print(f"- Total memory: {total_gb:.2f} GB")

                    if free_memory > max_memory:
                        max_memory = free_memory
                        best_device = device

            # 設置最佳設備
            cp.cuda.Device(best_device).use()
            print(f"\nSelected device {best_device} as primary CUDA device")

            # 預熱設備
            print("Warming up CUDA device...")
            dummy = cp.zeros((100, 100), dtype=cp.float32)
            dummy = cp.multiply(dummy, dummy)
            cp.cuda.Stream.null.synchronize()

            return True

        except Exception as e:
            print(f"Error in CUDA initialization: {str(e)}")
            import traceback
            self._safe_print_exc()
            return False

    def _save_processed_result(self, fsi, result, mask, align_mask, bcd):
        """保存处理结果的辅助函数"""
        try:
            # 设置结果名称
            fsi.face_align_mask_name = f'{fsi.face_align_image_name}_mask'
            fsi.face_swap_image_name = f'{fsi.face_align_image_name}_swapped'
            fsi.face_swap_mask_name = f'{fsi.face_swap_image_name}_mask'
            fsi.face_merge_image_name = f'{fsi.face_align_image_name}_swapped_merged'
            fsi.face_merge_mask_name = f'{fsi.face_align_image_name}_swapped_mask_merged'

            # 确保所有结果都在正确的范围内
            result = np.clip(result, 0, 255).astype(np.uint8)
            mask = (mask * 255).clip(0, 255).astype(np.uint8)
            align_mask = (align_mask * 255).clip(0, 255).astype(np.uint8)

            # 保存所有图像
            bcd.set_image(fsi.face_align_mask_name, align_mask)
            bcd.set_image(fsi.face_swap_image_name, result)
            bcd.set_image(fsi.face_swap_mask_name, mask)
            bcd.set_image(fsi.face_merge_image_name, result)
            bcd.set_image(fsi.face_merge_mask_name, mask)

        except Exception as e:
            print(f"Error in _save_processed_result: {e}")
            self._safe_print_exc()

    def _process_face_subset(self, faces, face_info, model_state, dfm_model, bcd):
        """处理面部子集的新函数"""
        try:
            # 预处理所有面部
            processed_faces = []
            for face in faces:
                if face.dtype != np.float32:
                    face = face.astype(np.float32) / 255.0
                processed_faces.append(face)

            # 批量转换
            celeb_faces = []
            celeb_masks = []
            align_masks = []

            for face in processed_faces:
                result = dfm_model.convert(
                    face,
                    morph_factor=model_state.morph_factor
                )
                celeb_faces.append(result[0][0])
                celeb_masks.append(result[1][0])
                align_masks.append(result[2][0])

            # 使用GPU进行批量处理
            for idx, ((face_idx, fsi), celeb_face, celeb_mask, align_mask) in enumerate(
                zip(face_info, celeb_faces, celeb_masks, align_masks)
            ):
                try:
                    # 检查缓存
                    cache_key = (face_idx, hash(faces[idx].tobytes()))
                    cached_result = self._check_and_get_cache(cache_key)

                    if cached_result is None:
                        # 处理新面部
                        result, mask = self.process_face_swap(
                            faces[idx],
                            celeb_face,
                            celeb_mask
                        )
                        self._update_cache(cache_key, (result, mask))
                    else:
                        result, mask = cached_result
                        self._update_cache_stats(cache_key)

                    # 保存结果
                    self._save_processed_result(
                        fsi, result, mask, align_mask, bcd
                    )

                except Exception as e:
                    print(f"Error processing face {idx}: {e}")
                    self._safe_print_exc()
                    continue

        except Exception as e:
            print(f"Error in _process_face_subset: {e}")
            self._safe_print_exc()

    def process_face_batch(self, face_batch, face_info_batch, model_state, dfm_model, bcd):
        """改进的批量处理函数"""
        try:
            # 确定最佳批处理大小
            optimal_batch_size = self._determine_optimal_batch_size()

            # 分批处理
            for i in range(0, len(face_batch), optimal_batch_size):
                batch_slice = slice(i, min(i + optimal_batch_size, len(face_batch)))
                current_faces = face_batch[batch_slice]
                current_info = face_info_batch[batch_slice]

                # 处理当前批次
                self._process_face_subset(
                    current_faces,
                    current_info,
                    model_state,
                    dfm_model,
                    bcd
                )

                # 管理缓存和内存
                self._manage_cache()

                # 主动进行一些内存清理
                if hasattr(cp, 'get_default_memory_pool'):
                    cp.get_default_memory_pool().free_all_blocks()

        except Exception as e:
            print(f"Error in process_face_batch: {e}")
            self._safe_print_exc()
            self._process_cpu_fallback(bcd, model_state)

    def _process_face_batch(self, face_batch, face_info_batch, model_state, dfm_model, bcd):
        """修正後的批量處理人臉"""
        try:
            import cupy as cp

            # 處理每個人臉
            for idx, (face_idx, fsi) in enumerate(face_info_batch):
                face = face_batch[idx]

                # 由於模型輸入需要，確保值在[0,1]範圍內
                celeb_face, celeb_mask, align_mask = dfm_model.convert(
                    face,
                    morph_factor=model_state.morph_factor
                )

                # 獲取第一個結果（去除批次維度）
                celeb_face = celeb_face[0]  # [0,1] 範圍
                celeb_mask = celeb_mask[0]  # [0,1] 範圍
                align_mask = align_mask[0]   # [0,1] 範圍

                # 轉移到 GPU
                celeb_face_gpu = cp.asarray(celeb_face)
                face_gpu = cp.asarray(face)

                if model_state.mask_type != 'disabled':
                    # 使用緩存
                    cache_key = (face_idx, hash(face_batch[idx].tobytes()))

                    if cache_key in self.mask_cache:
                        enhanced_mask, occlusion_mask = self.mask_cache[cache_key]
                    else:
                        # 預處理遮罩
                        celeb_mask_gpu = cp.asarray(celeb_mask)
                        enhanced_mask = self._enhance_mask_gpu(celeb_mask_gpu, face_gpu)

                        # 獲取遮擋遮罩（在 CPU 上處理）
                        occlusion_mask = None
                        if model_state.mask_type == 'occluder':
                            # apply_occluder 需要 [0,255] 範圍的圖像
                            face_uint8 = (face * 255).astype(np.uint8)
                            occlusion_mask = self.apply_occluder(face_uint8)
                        elif model_state.mask_type == 'xseg':
                            face_uint8 = (face * 255).astype(np.uint8)
                            occlusion_mask = self.apply_xseg(face_uint8.copy())

                        self.mask_cache[cache_key] = (enhanced_mask, occlusion_mask)

                        if len(self.mask_cache) > 100:  # 限制緩存大小
                            oldest_key = next(iter(self.mask_cache))
                            del self.mask_cache[oldest_key]

                    # 組合遮罩
                    final_mask = enhanced_mask
                    if occlusion_mask is not None:
                        # 確保 occlusion_mask 在 [0,1] 範圍內
                        if occlusion_mask.dtype == np.uint8:
                            occlusion_mask = occlusion_mask.astype(np.float32) / 255.0

                        # 合併遮罩，保持在 GPU 上操作
                        occlusion_mask_gpu = cp.asarray(occlusion_mask)
                        final_mask = final_mask * occlusion_mask_gpu

                else:
                    # 簡單模式：只使用增強的遮罩
                    celeb_mask_gpu = cp.asarray(celeb_mask)
                    final_mask = self._enhance_mask_gpu(celeb_mask_gpu, face_gpu)

                # 確保遮罩有正確的形狀
                if len(final_mask.shape) == 2:
                    final_mask = cp.stack([final_mask] * 3, axis=2)

                # 混合結果，確保所有數組都在 [0,1] 範圍內
                result = celeb_face_gpu * final_mask + face_gpu * (1.0 - final_mask)

                # 如果需要第二次處理
                if model_state.two_pass:
                    result_cpu = cp.asnumpy(result)  # [0,1] 範圍
                    result_converted, _, _ = dfm_model.convert(
                        result_cpu,
                        morph_factor=model_state.morph_factor
                    )
                    result = cp.asarray(result_converted[0])

                # 轉回 CPU 並調整到 [0,255] 範圍
                final_result = (cp.asnumpy(result) * 255).clip(0, 255).astype(np.uint8)
                final_mask_cpu = (cp.asnumpy(final_mask) * 255).clip(0, 255).astype(np.uint8)
                align_mask_result = (align_mask * 255).clip(0, 255).astype(np.uint8)

                # 保存結果
                fsi.face_align_mask_name = f'{fsi.face_align_image_name}_mask'
                fsi.face_swap_image_name = f'{fsi.face_align_image_name}_swapped'
                fsi.face_swap_mask_name = f'{fsi.face_swap_image_name}_mask'
                fsi.face_merge_image_name = f'{fsi.face_align_image_name}_swapped_merged'
                fsi.face_merge_mask_name = f'{fsi.face_align_image_name}_swapped_mask_merged'

                # 保存所有圖像
                bcd.set_image(fsi.face_align_mask_name, align_mask_result)
                bcd.set_image(fsi.face_swap_image_name, final_result)
                bcd.set_image(fsi.face_swap_mask_name, final_mask_cpu)
                bcd.set_image(fsi.face_merge_image_name, final_result)
                bcd.set_image(fsi.face_merge_mask_name, final_mask_cpu)

        except Exception as e:
            print(f"Error in batch processing: {str(e)}")
            self._safe_print_exc()
            # 回退到 CPU 處理
            self._process_cpu_fallback(bcd, model_state)

    def _enhance_mask_gpu(self, mask, face_image):
        """改進的 GPU 遮罩增強，特別處理髮絲遮擋情況"""
        try:
            from cupyx.scipy import ndimage, signal

            # 確保處理單通道遮罩
            if len(mask.shape) == 3:
                mask = cp.mean(mask, axis=2)

            height, width = face_image.shape[:2]

            # 保存原始遮罩
            original_mask = mask.copy()

            # 定義眉毛區域（左眉毛區域略微擴大以處理髮絲遮擋）
            eyebrow_top = int(height * 0.15)
            eyebrow_bottom = int(height * 0.35)
            # 左眉毛區域向左和向上擴展
            left_eyebrow_start = int(width * 0.12)  # 更向左延伸
            left_eyebrow_end = int(width * 0.48)    # 略微向右延伸
            right_eyebrow_start = int(width * 0.55)
            right_eyebrow_end = int(width * 0.85)

            # 創建基礎眉毛遮罩
            eyebrow_mask = cp.zeros_like(mask)

            # 為左眉毛創建更大的覆蓋區域
            left_eyebrow_region = cp.zeros_like(mask)
            # 擴大左眉毛區域的覆蓋範圍
            extended_top = max(0, eyebrow_top - 5)    # 向上擴展
            extended_bottom = min(height, eyebrow_bottom + 5)  # 向下擴展
            left_eyebrow_region[extended_top:extended_bottom,
                              left_eyebrow_start:left_eyebrow_end] = 1.0

            # 右眉毛區域保持正常
            right_eyebrow_region = cp.zeros_like(mask)
            right_eyebrow_region[eyebrow_top:eyebrow_bottom,
                               right_eyebrow_start:right_eyebrow_end] = 1.0

            # 合併眉毛區域
            eyebrow_mask = cp.maximum(left_eyebrow_region, right_eyebrow_region)

            # 創建漸變過渡區域（特別是左側）
            kernel_size = 17  # 適中的核心大小
            sigma = 4.0      # 較大的 sigma 值以創建更柔和的過渡
            x = cp.arange(-(kernel_size//2), kernel_size//2 + 1, dtype=cp.float32)
            gaussian = cp.exp(-x**2/(2*sigma**2))
            gaussian_2d = cp.outer(gaussian, gaussian)
            gaussian_2d /= gaussian_2d.sum()

            # 分別處理左右眉毛的平滑過渡
            left_smooth = signal.convolve2d(
                left_eyebrow_region,
                gaussian_2d,
                mode='same',
                boundary='symm'
            )

            right_smooth = signal.convolve2d(
                right_eyebrow_region,
                gaussian_2d,
                mode='same',
                boundary='symm'
            )

            # 合併平滑結果，左眉毛使用較強的權重
            smooth_combined = cp.maximum(left_smooth * 1.2, right_smooth)

            # 基礎遮罩處理
            dilated = ndimage.grey_dilation(mask, size=(7, 7))
            blurred = signal.convolve2d(dilated, gaussian_2d, mode='same')

            # 溫和的對比度增強
            enhanced = cp.clip(blurred * 1.1, 0, 1)

            # 在左眉毛區域應用更強的混合
            left_area = (left_eyebrow_region > 0)
            enhanced = cp.where(
                left_area,
                cp.maximum(enhanced, original_mask * 1.15),  # 左眉毛區域略微增強
                enhanced
            )

            # 最終組合
            final_mask = cp.where(
                smooth_combined > 0.1,  # 使用較低的閾值以包含過渡區域
                cp.maximum(enhanced, original_mask * (1 + smooth_combined * 0.25)),
                enhanced
            )

            # 確保遮罩在眉毛核心區域的強度
            core_areas = (left_eyebrow_region > 0.9) | (right_eyebrow_region > 0.9)
            final_mask = cp.where(
                core_areas,
                cp.maximum(final_mask, 0.92),  # 確保核心區域有足夠的強度
                final_mask
            )

            # 最終的平滑處理
            final_mask = ndimage.gaussian_filter(final_mask, sigma=0.8)

            # 擴展到三通道
            if len(final_mask.shape) == 2:
                final_mask = cp.stack([final_mask] * 3, axis=2)

            return final_mask

        except Exception as e:
            print(f"Error in _enhance_mask_gpu: {str(e)}")
            self._safe_print_exc()
            return self._enhance_face_mask_cpu(cp.asnumpy(mask), cp.asnumpy(face_image))

    def _create_gaussian_kernel(self, sigma):
        """創建高斯核心"""
        try:
            size = int(2 * round(2 * sigma) + 1)
            x = cp.arange(-(size//2), size//2 + 1, dtype=cp.float32)
            gaussian = cp.exp(-x**2/(2*sigma**2))
            gaussian_2d = cp.outer(gaussian, gaussian)
            return gaussian_2d / gaussian_2d.sum()
        except Exception as e:
            print(f"Error in _create_gaussian_kernel: {str(e)}")
            return cp.ones((3,3), dtype=cp.float32) / 9

    def _enhance_transitions_gpu(self, mask):
        """增強遮罩過渡區域"""
        try:
            # 檢測邊緣區域
            edge_kernel = cp.array([[-1, -1, -1],
                                  [-1,  8, -1],
                                  [-1, -1, -1]], dtype=cp.float32)

            from cupyx.scipy import signal
            edges = signal.convolve2d(mask, edge_kernel, mode='same', boundary='symm')

            # 創建距離場
            binary_edges = (cp.abs(edges) > 0.1).astype(cp.float32)
            distance = cp.zeros_like(mask)

            # 簡單的距離計算
            max_dist = 10
            for d in range(1, max_dist + 1):
                kernel = cp.ones((2*d + 1, 2*d + 1), dtype=cp.float32)
                dilated = signal.convolve2d(binary_edges, kernel, mode='same', boundary='symm')
                distance = cp.where(dilated > 0,
                                 cp.minimum(distance + 1/d, 1.0),
                                 distance)

            # 創建平滑的過渡
            transition = cp.exp(-distance * 3)  # 調整過渡的銳利度

            # 應用過渡
            smoothed = signal.convolve2d(mask,
                                       cp.ones((5,5), dtype=cp.float32)/25,
                                       mode='same',
                                       boundary='symm')

            result = mask * (1 - transition) + smoothed * transition

            return result

        except Exception as e:
            print(f"Error in _enhance_transitions_gpu: {str(e)}")
            self._safe_print_exc()
            return mask

    def _basic_face_swap(self, celeb_face, celeb_mask, face_image, model_state):
        """基本的人脸替换处理"""
        try:
            # 转换为 GPU 数组
            celeb_face_gpu = cp.asarray(celeb_face.astype(np.float32))
            celeb_mask_gpu = cp.asarray(celeb_mask.astype(np.float32))
            face_image_gpu = cp.asarray(face_image.astype(np.float32))

            # 增强遮罩
            enhanced_mask = self._enhance_mask_gpu(celeb_mask_gpu, face_image_gpu)

            # 混合结果
            result = celeb_face_gpu * enhanced_mask + face_image_gpu * (1.0 - enhanced_mask)

            # 如果需要两次处理
            if model_state.two_pass:
                result = self._apply_second_pass(cp.asnumpy(result), self.dfm_model, model_state)
                result = cp.asarray(result)

            # 转回 CPU
            final_result = cp.asnumpy(result)

            return np.clip(final_result, 0, 255).astype(np.uint8)

        except Exception as e:
            print(f"Error in _basic_face_swap: {str(e)}")
            self._safe_print_exc()
            return face_image

    def _apply_second_pass(self, image, dfm_model, model_state):
        """应用第二次处理"""
        try:
            image_f32 = image.astype(np.float32) / 255.0
            result, _, _ = dfm_model.convert(
                image_f32,
                morph_factor=model_state.morph_factor
            )
            result = result[0]

            if any(x != 1.0 for x in [
                model_state.post_gamma_red,
                model_state.post_gamma_blue,
                model_state.post_gamma_green
            ]):
                result = ImageProcessor(result).gamma(
                    model_state.post_gamma_red,
                    model_state.post_gamma_blue,
                    model_state.post_gamma_green
                ).get_image('HWC')

            return (result * 255).clip(0, 255).astype(np.uint8)

        except Exception as e:
            print(f"Error in _apply_second_pass: {str(e)}")
            self._safe_print_exc()
            return image

    def _process_cpu_fallback(self, bcd, model_state):
        """CPU 处理回退方案"""
        print("Falling back to CPU processing...")
        for i, fsi in enumerate(bcd.get_face_swap_info_list()):
            if not model_state.swap_all_faces and model_state.face_id != i:
                continue

            face_align_image = bcd.get_image(fsi.face_align_image_name)
            if face_align_image is None:
                continue

            try:
                celeb_face, celeb_face_mask_img, face_align_mask_img = self.dfm_model.convert(
                    face_align_image,
                    morph_factor=model_state.morph_factor
                )
                celeb_face = celeb_face[0]
                celeb_face_mask_img = celeb_face_mask_img[0]
                face_align_mask_img = face_align_mask_img[0]

                # 处理遮罩
                if model_state.mask_type != 'disabled':
                    # 增强遮罩
                    enhanced_mask = self.enhance_face_mask(celeb_face_mask_img, face_align_image)

                    # 获取遮挡遮罩
                    occlusion_mask = None
                    if model_state.mask_type == 'occluder':
                        occlusion_mask = self.apply_occluder(face_align_image)
                    elif model_state.mask_type == 'xseg':
                        occlusion_mask = self.apply_xseg(face_align_image.copy())

                    if occlusion_mask is not None:
                        enhanced_mask = self.combine_masks(enhanced_mask, occlusion_mask)

                    # 混合图像
                    result = celeb_face * enhanced_mask + face_align_image * (1.0 - enhanced_mask)

                    # 保存 merge 结果
                    fsi.face_merge_image_name = f'{fsi.face_align_image_name}_swapped_merged'
                    fsi.face_merge_mask_name = f'{fsi.face_align_image_name}_swapped_mask_merged'
                    bcd.set_image(fsi.face_merge_image_name,
                                np.clip(result, 0, 255).astype(np.uint8))
                    bcd.set_image(fsi.face_merge_mask_name,
                                (enhanced_mask * 255).astype(np.uint8))
                else:
                    enhanced_mask = self.enhance_face_mask(celeb_face_mask_img, face_align_image)
                    result = celeb_face * enhanced_mask + face_align_image * (1.0 - enhanced_mask)

                # 如果需要两次处理
                if model_state.two_pass:
                    result = result.astype(np.float32) / 255.0
                    result, _, _ = self.dfm_model.convert(
                        result,
                        morph_factor=model_state.morph_factor
                    )
                    result = result[0]

                # 保存基本的交换结果
                fsi.face_align_mask_name = f'{fsi.face_align_image_name}_mask'
                fsi.face_swap_image_name = f'{fsi.face_align_image_name}_swapped'
                fsi.face_swap_mask_name = f'{fsi.face_swap_image_name}_mask'

                bcd.set_image(fsi.face_align_mask_name,
                             (face_align_mask_img * 255).astype(np.uint8))
                bcd.set_image(fsi.face_swap_image_name,
                             np.clip(result, 0, 255).astype(np.uint8))
                bcd.set_image(fsi.face_swap_mask_name,
                             (enhanced_mask * 255).astype(np.uint8))

            except Exception as e:
                print(f"Error in CPU fallback for face {i}: {str(e)}")
                self._safe_print_exc()

    def on_start(self, weak_heap, reemit_frame_signal, bc_in, bc_out,
                 dfm_models_path, occlusion_models_path):  # 添加 occlusion_models_path 參數
        self.weak_heap = weak_heap
        self.reemit_frame_signal = reemit_frame_signal
        self.bc_in = bc_in
        self.bc_out = bc_out
        self.dfm_models_path = dfm_models_path
        self.occlusion_models_path = occlusion_models_path # 保存路徑

        self.use_cuda = True  # 控制是否使用 CUDA

        self.pending_bcd = None

        self.dfm_model_initializer = None
        self.dfm_model = None

        # 增加遮擋相關模型
        self.occluder_model = None
        self.xseg_model = None

        lib_os.set_timer_resolution(1)

        state, cs = self.get_state(), self.get_control_sheet()

        cs.model.call_on_selected(self.on_cs_model)
        cs.device.call_on_selected(self.on_cs_device)
        cs.swap_all_faces.call_on_flag(self.on_cs_swap_all_faces)
        cs.face_id.call_on_number(self.on_cs_face_id)
        cs.morph_factor.call_on_number(self.on_cs_morph_factor)
        cs.presharpen_amount.call_on_number(self.on_cs_presharpen_amount)
        cs.pre_gamma_red.call_on_number(self.on_cs_pre_gamma_red)
        cs.pre_gamma_green.call_on_number(self.on_cs_pre_gamma_green)
        cs.pre_gamma_blue.call_on_number(self.on_cs_pre_gamma_blue)
        cs.post_gamma_red.call_on_number(self.on_cs_post_gamma_red)
        cs.post_gamma_blue.call_on_number(self.on_cs_post_gamma_blue)
        cs.post_gamma_green.call_on_number(self.on_cs_post_gamma_green)
        cs.two_pass.call_on_flag(self.on_cs_two_pass)

        # 初始化狀態
        if state.model_state is None:
            state.model_state = ModelState()  # 使用默認值創建
            self.save_state()

        print(f"\nCurrent occlusion state:")
        print(f"- Type: {state.model_state.mask_type}")

        # 設置可用的遮罩類型（按文件存在，啟動不加載模型）
        available_types = ['disabled']
        try:
            if (self.occlusion_models_path / 'occluder.onnx').exists():

                available_types.append('occluder')
            if (self.occlusion_models_path / 'XSeg_model.onnx').exists():
                available_types.append('xseg')
        except Exception:
            pass

        print(f"Available occlusion types: {available_types}")
        print(f"Current model state occlusion type: {state.model_state.mask_type}")

        # 啟用並配置遮罩類型控件
        cs.mask_type.enable()  # 改名
        cs.mask_type.set_choices(available_types)
        current_type = 'disabled'
        state.model_state.mask_type = current_type
        self.save_state()
        cs.mask_type.select(current_type)

        # 绑定遮罩控件回调 - 改在这里绑定
        print("Binding occlusion callbacks...")
        cs.mask_type.call_on_selected(self.on_cs_mask_type)

        cs.device.enable()
        cs.device.set_choices(DFLive.get_available_devices(), none_choice_name='@misc.menu_select')
        cs.device.select(state.device)

        self._initialize_cuda()

    def on_cs_device(self, idx, device):
        state, cs = self.get_state(), self.get_control_sheet()
        if device is not None and state.device == device:
            cs.model.enable()
            cs.model.set_choices( DFLive.get_available_models_info(self.dfm_models_path), none_choice_name='@misc.menu_select')
            cs.model.select(state.model)
        else:
            state.device = device
            self.save_state()
            self.restart()

    def on_cs_model(self, idx, model):
        state, cs = self.get_state(), self.get_control_sheet()

        if state.model == model:
            model_name = model.get_name()

            # 獲取或創建模型狀態
            if model_name in state.models_state:
                state.model_state = state.models_state[model_name]
            else:
                # 創建新狀態，使用默認值
                state.model_state = ModelState()  # 使用默認值
                state.models_state[model_name] = state.model_state

            self.dfm_model_initializer = DFLive.DFMModel_from_info(state.model, state.device)
            self.set_busy(True)
        else:
            state.model = model
            self.save_state()
            self.restart()

    def on_cs_swap_all_faces(self, swap_all_faces):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            model_state.swap_all_faces = swap_all_faces

            if not swap_all_faces:
                cs.face_id.enable()
                cs.face_id.set_config(lib_csw.Number.Config(min=0, max=999, step=1, decimals=0, allow_instant_update=True))
                cs.face_id.set_number(state.model_state.face_id if state.model_state.face_id is not None else 0)
            else:
                cs.face_id.disable()

            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_face_id(self, face_id):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.face_id.get_config()
            face_id = model_state.face_id = int(np.clip(face_id, cfg.min, cfg.max))
            cs.face_id.set_number(face_id)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_presharpen_amount(self, presharpen_amount):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.presharpen_amount.get_config()
            presharpen_amount = model_state.presharpen_amount = float(np.clip(presharpen_amount, cfg.min, cfg.max))
            cs.presharpen_amount.set_number(presharpen_amount)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_morph_factor(self, morph_factor):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.morph_factor.get_config()
            morph_factor = model_state.morph_factor = float(np.clip(morph_factor, cfg.min, cfg.max))
            cs.morph_factor.set_number(morph_factor)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_pre_gamma_red(self, pre_gamma_red):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.pre_gamma_red.get_config()
            pre_gamma_red = model_state.pre_gamma_red = float(np.clip(pre_gamma_red, cfg.min, cfg.max))
            cs.pre_gamma_red.set_number(pre_gamma_red)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_pre_gamma_green(self, pre_gamma_green):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.pre_gamma_green.get_config()
            pre_gamma_green = model_state.pre_gamma_green = float(np.clip(pre_gamma_green, cfg.min, cfg.max))
            cs.pre_gamma_green.set_number(pre_gamma_green)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_pre_gamma_blue(self, pre_gamma_blue):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.pre_gamma_blue.get_config()
            pre_gamma_blue = model_state.pre_gamma_blue = float(np.clip(pre_gamma_blue, cfg.min, cfg.max))
            cs.pre_gamma_blue.set_number(pre_gamma_blue)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_post_gamma_red(self, post_gamma_red):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.post_gamma_red.get_config()
            post_gamma_red = model_state.post_gamma_red = float(np.clip(post_gamma_red, cfg.min, cfg.max))
            cs.post_gamma_red.set_number(post_gamma_red)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_post_gamma_blue(self, post_gamma_blue):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.post_gamma_blue.get_config()
            post_gamma_blue = model_state.post_gamma_blue = float(np.clip(post_gamma_blue, cfg.min, cfg.max))
            cs.post_gamma_blue.set_number(post_gamma_blue)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_post_gamma_green(self, post_gamma_green):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            cfg = cs.post_gamma_green.get_config()
            post_gamma_green = model_state.post_gamma_green = float(np.clip(post_gamma_green, cfg.min, cfg.max))
            cs.post_gamma_green.set_number(post_gamma_green)
            self.save_state()
            self.reemit_frame_signal.send()

    def on_cs_two_pass(self, two_pass):
        state, cs = self.get_state(), self.get_control_sheet()
        model_state = state.model_state
        if model_state is not None:
            model_state.two_pass = two_pass
            self.save_state()
            self.reemit_frame_signal.send()

    # 添加回调函数
    def on_cs_mask_type(self, idx, mask_type):
        state, cs = self.get_state(), self.get_control_sheet()

        if state.model_state is not None and state.model is not None:
            model_name = state.model.get_name()

            # 更新當前模型狀態
            state.model_state.mask_type = mask_type
            # 確保模型狀態被正確保存
            state.models_state[model_name] = state.model_state

            # 懒加载 / 释放
            if mask_type == 'disabled':
                self._release_occlusion_models()
            elif mask_type == 'occluder':
                self._ensure_occlusion_model('occluder')
            elif mask_type == 'xseg':
                self._ensure_occlusion_model('xseg')

            self.save_state()
            self.reemit_frame_signal.send()
    # === Occlusion helpers (instance methods) ===
    def _ensure_occlusion_model(self, kind: str):
        """Lazily create ONNX sessions only when needed."""
        try:
            import onnxruntime
            if kind == 'occluder' and getattr(self, 'occluder_model', None) is None:
                occluder_path = self.occlusion_models_path / 'occluder.onnx'
                if occluder_path.exists():
                    self.occluder_model = onnxruntime.InferenceSession(
                        str(occluder_path),
                        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
                    )
                    print(f"[Occlusion] Loaded occluder model: {occluder_path}")
            elif kind == 'xseg' and getattr(self, 'xseg_model', None) is None:
                xseg_path = self.occlusion_models_path / 'XSeg_model.onnx'
                if xseg_path.exists():
                    self.xseg_model = onnxruntime.InferenceSession(
                        str(xseg_path),
                        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
                    )
                    print(f"[Occlusion] Loaded XSeg model: {xseg_path}")
        except Exception as e:
            print(f"[Occlusion] Failed to load {kind} model: {e}")

    def _release_occlusion_models(self):
        """Release ONNX sessions to free memory when masking is disabled."""
        try:
            released = False
            if getattr(self, 'occluder_model', None) is not None:
                self.occluder_model = None
                released = True
                print("[Occlusion] Released occluder model")
            if getattr(self, 'xseg_model', None) is not None:
                self.xseg_model = None
                released = True
                print("[Occlusion] Released XSeg model")
            if released:
                try:
                    import cupy as cp
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
        except Exception as e:
            print(f"[Occlusion] Release error: {e}")

    def _safe_print_exc(self):
        try:
            import traceback
            traceback.print_exc()
        except OSError:
            pass

    def preprocess_mask(self, mask, threshold=0.5):
        """改进的遮罩预处理函数"""
        try:
            # 确保输入类型正确
            mask = mask.astype(np.float32)

            # 使用自适应阈值
            mask_uint8 = (mask * 255).astype(np.uint8)
            binary_mask = cv2.adaptiveThreshold(
                mask_uint8,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11,
                2
            )
            mask = binary_mask.astype(np.float32) / 255.0

            # 应用形态学操作来改善质量
            kernel = np.ones((3,3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            # 平滑边缘
            mask = cv2.GaussianBlur(mask, (3,3), 0)

            return mask.clip(0, 1)

        except Exception:
            return mask

    def create_hard_occlusion_mask(self, mask, threshold=0.9):
        try:
            # 确保处理单通道mask
            working_mask = mask
            if len(mask.shape) == 3:
                working_mask = np.mean(mask, axis=2)

            # 反转遮罩，因为我们使用0表示遮挡区域
            working_mask = 1.0 - working_mask

            # 创建硬遮罩
            hard_mask = (working_mask > threshold).astype(np.float32)

            # 应用形态学操作来增强遮挡区域
            kernel = np.ones((5,5), np.uint8)
            hard_mask = cv2.dilate(hard_mask, kernel, iterations=2)
            hard_mask = cv2.erode(hard_mask, kernel, iterations=1)

            # 始终返回三通道遮罩
            hard_mask = np.stack([hard_mask] * 3, axis=2)

            return hard_mask

        except Exception as e:
            print(f"Error in create_hard_occlusion_mask: {e}")
            self._safe_print_exc()
            return mask

    def apply_occluder(self, face_align_image, amount=1.0):
        """改进的遮挡检测函数，增加硬遮挡保护"""
        if self.occluder_model is None:
            return None

        try:
            # 准备输入数据（统一为 256x256 再推理）
            resized = cv2.resize(face_align_image, (256, 256))
            img = resized.astype(np.float32) / 255.0

            if len(img.shape) == 3:
                img = np.transpose(img, (2, 0, 1))
            img = np.expand_dims(img, axis=0)

            input_name = self.occluder_model.get_inputs()[0].name
            output_name = self.occluder_model.get_outputs()[0].name

            # 运行推理
            mask = self.occluder_model.run(
                [output_name],
                {input_name: img}
            )[0]

            mask = np.squeeze(mask)

            # 创建硬遮挡遮罩（通常为三通道）
            hard_mask = self.create_hard_occlusion_mask(mask)

            # 预处理主遮罩（单通道）
            mask = self.preprocess_mask(mask)

            # 统一通道数后再合并
            if mask.ndim == 2:
                mask = np.stack([mask] * 3, axis=2)
            if hard_mask is not None and hard_mask.ndim == 2:
                hard_mask = np.stack([hard_mask] * 3, axis=2)

            # 合并硬遮挡遮罩
            mask = np.maximum(mask.astype(np.float32), hard_mask.astype(np.float32))

            # 调整大小（OpenCV 会按通道缩放）
            mask = cv2.resize(mask, (face_align_image.shape[1], face_align_image.shape[0]), interpolation=cv2.INTER_LINEAR)

            # 改进的强度处理
            if amount != 0:
                kernel_size = max(3, int(abs(amount) * 2))
                sigma = kernel_size / 6.0
                kernel = cv2.getGaussianKernel(kernel_size, sigma)
                kernel = kernel * kernel.T

                if amount > 0:
                    # 扩张时保持硬遮挡区域
                    expanded = cv2.filter2D(mask, -1, kernel)
                    expanded = np.clip(expanded * (1 + amount * 0.5), 0, 1)
                    mask = np.maximum(expanded, hard_mask)
                else:
                    # 收缩时也保持硬遮挡区域
                    inverse_mask = 1 - mask
                    eroded = cv2.erode(inverse_mask, kernel, iterations=int(abs(amount)))
                    mask = 1 - eroded
                    mask = np.maximum(mask, hard_mask)

            return mask

        except Exception as e:
            print(f"Error in apply_occluder: {e}")
            self._safe_print_exc()
            return None

    def apply_xseg(self, face_align_image, amount=1.0, face_index=None):
        """使用高效的 CUDA 操作的 XSeg 函數"""
        if self.xseg_model is None:
            return None

        try:
            from cupyx.scipy import signal

            # 使用 OpenCV 在 CPU 上進行初始 resize (因為 ONNX 模型需要 numpy array)
            resized_image = cv2.resize(face_align_image, (256, 256))

            # 準備輸入數據
            img = resized_image.astype(np.float32) / 255.0
            if len(img.shape) == 3:
                img = img.transpose(2, 0, 1)
            img = np.expand_dims(img, axis=0)

            # 運行推理
            input_name = self.xseg_model.get_inputs()[0].name
            output_name = self.xseg_model.get_outputs()[0].name
            mask = self.xseg_model.run(
                [output_name],
                {input_name: img}
            )[0]

            # 直接在 CPU 上處理初始遮罩
            mask = np.squeeze(mask)

            # 使用 OpenCV 在 CPU 上調整大小
            height, width = face_align_image.shape[:2]
            mask = cv2.resize(mask, (width, height))

            # 轉到 GPU
            mask_gpu = cp.asarray(mask)

            if amount != 0:
                # 在 GPU 上進行處理
                kernel_size = max(3, int(abs(amount) * 2))

                # 創建 2D 卷積核
                kernel = cp.ones((kernel_size, kernel_size), dtype=cp.float32)
                kernel /= kernel.sum()

                if amount > 0:
                    # 擴張操作使用 2D 卷積
                    mask_gpu = signal.convolve2d(mask_gpu, kernel, mode='same', boundary='symm')
                    mask_gpu = cp.where(mask_gpu > 0.5, cp.float32(1.0), cp.float32(0.0))
                else:
                    # 腐蝕操作
                    inv_mask = 1.0 - mask_gpu
                    inv_mask = signal.convolve2d(inv_mask, kernel, mode='same', boundary='symm')
                    mask_gpu = 1.0 - cp.where(inv_mask > 0.5, cp.float32(1.0), cp.float32(0.0))

                # 高斯模糊
                sigma = 1.0
                ksize = int(2 * round(2 * sigma) + 1)

                # 創建 2D 高斯核
                x = cp.arange(-(ksize//2), ksize//2 + 1, dtype=cp.float32)
                gaussian_1d = cp.exp(-x**2/(2*sigma**2))
                gaussian_1d = gaussian_1d / gaussian_1d.sum()
                gaussian_2d = cp.outer(gaussian_1d, gaussian_1d)

                # 應用高斯模糊
                mask_gpu = signal.convolve2d(mask_gpu, gaussian_2d, mode='same', boundary='symm')

            # 轉回 CPU 並轉換為三通道
            mask_final = cp.asnumpy(mask_gpu)
            mask_3ch = np.stack([mask_final] * 3, axis=2)

            # 確保遮罩在正確的範圍內
            mask_3ch = mask_3ch.clip(0, 1)

            return mask_3ch

        except Exception as e:
            print(f"Error in apply_xseg: {e}")
            self._safe_print_exc()
            return None

    def smooth_mask_temporal(self, current_mask, face_id):
        """CUDA 加速的時間平滑處理"""
        try:
            if not cv2.cuda.getCudaEnabledDeviceCount():
                return self._smooth_mask_temporal_cpu(current_mask, face_id)

            if not hasattr(self, 'mask_history'):
                self.mask_history = {}
                self.max_history = 3

            if face_id not in self.mask_history:
                self.mask_history[face_id] = []

            # 添加當前遮罩到歷史記錄
            self.mask_history[face_id].append(current_mask)

            if len(self.mask_history[face_id]) > self.max_history:
                self.mask_history[face_id].pop(0)

            if len(self.mask_history[face_id]) < 2:
                return current_mask

            # 使用 CUDA 進行加權平均
            weights = np.array([0.6, 0.3, 0.1])[:len(self.mask_history[face_id])]
            weights /= weights.sum()

            # 創建 GPU 遮罩
            gpu_masks = []
            for mask in reversed(self.mask_history[face_id]):
                gpu_mask = cv2.cuda_GpuMat()
                gpu_mask.upload(mask.astype(np.float32))
                gpu_masks.append(gpu_mask)

            # 在 GPU 上進行加權平均
            gpu_result = cv2.cuda_GpuMat(gpu_masks[0].size(), gpu_masks[0].type())
            gpu_result.setTo(0)

            for weight, gpu_mask in zip(weights, gpu_masks):
                gpu_result += weight * gpu_mask

            # 下載結果
            smoothed_mask = gpu_result.download()

            return smoothed_mask

        except Exception as e:
            print(f"Error in smooth_mask_temporal: {e}")
            self._safe_print_exc()
            return self._smooth_mask_temporal_cpu(current_mask, face_id)

    def enhance_face_mask(self, mask, face_align_image):
        """使用 CuPy 實現遮罩增強"""
        try:
            height, width = face_align_image.shape[:2]

            # 轉換遮罩格式
            if len(mask.shape) == 3:
                mask = np.mean(mask, axis=2)
            mask = mask.astype(np.float32)

            # 轉移到 GPU
            gpu_mask = cp.asarray(mask)

            # 創建邊緣擴張核心
            kernel_size = int(width * 0.15)
            if kernel_size % 2 == 0:
                kernel_size += 1

            # 修正圓形核心創建方式
            y, x = cp.ogrid[-kernel_size//2:kernel_size//2+1, -kernel_size//2:kernel_size//2+1]
            mask_condition = (x*x + y*y <= (kernel_size//2)**2)
            kernel = cp.where(mask_condition, cp.float32(1), cp.float32(0))

            # 導入 cupyx.scipy.signal
            from cupyx.scipy import signal

            # 擴張操作 (使用卷積代替)
            gpu_dilated = gpu_mask.copy()
            for _ in range(2):  # 多次迭代以獲得更平滑的結果
                gpu_dilated = signal.convolve2d(gpu_dilated, kernel, mode='same', boundary='fill', fillvalue=0)
                gpu_dilated = cp.where(gpu_dilated > 0, cp.float32(1), cp.float32(0))

            # 高斯模糊
            sigma = kernel_size / 6.0
            x = cp.arange(-(kernel_size//2), kernel_size//2 + 1, dtype=cp.float32)
            gaussian_kernel = cp.exp(-x**2/(2*sigma**2))
            gaussian_kernel = gaussian_kernel / gaussian_kernel.sum()

            # 2D 高斯核心
            gaussian_kernel_2d = cp.outer(gaussian_kernel, gaussian_kernel)

            # 使用 cupyx.scipy.signal 進行高斯模糊
            gpu_blurred = signal.convolve2d(gpu_dilated, gaussian_kernel_2d, mode='same', boundary='symm')

            # 創建漸變邊緣
            edge_kernel = cp.ones((5, 5), dtype=cp.float32) / 25
            edge_detect = signal.convolve2d(gpu_mask, edge_kernel, mode='same', boundary='symm')
            edge_mask = cp.abs(edge_detect - gpu_mask) > 0.1

            # 在邊緣區域應用額外的平滑
            edge_smooth = signal.convolve2d(
                gpu_mask,
                gaussian_kernel_2d,
                mode='same',
                boundary='symm'
            )

            # 合併結果，在邊緣使用更平滑的過渡
            gpu_final = cp.where(
                edge_mask,
                edge_smooth,
                cp.maximum(gpu_mask, gpu_blurred * cp.float32(0.8))
            )

            # 最終平滑
            small_kernel_size = 5
            small_gaussian = cp.ones((small_kernel_size, small_kernel_size), dtype=cp.float32)
            small_gaussian = small_gaussian / small_gaussian.sum()

            # 最終平滑使用 signal.convolve2d
            final_smooth = signal.convolve2d(gpu_final, small_gaussian, mode='same', boundary='symm')

            # 轉回 CPU
            final_mask = cp.asnumpy(final_smooth)

            # 進行額外的邊緣處理
            final_mask = self._process_mask_edges(final_mask)

            # 轉換為3通道
            final_mask = np.stack([final_mask] * 3, axis=2)

            return np.clip(final_mask, 0, 1)

        except Exception as e:
            print(f"Error in enhance_face_mask: {e}")
            self._safe_print_exc()
            return self._enhance_face_mask_cpu(mask, face_align_image)

    def _process_mask_edges(self, mask):
        """額外的邊緣處理函數"""
        try:
            # 轉換為 uint8 以使用 OpenCV 函數
            mask_uint8 = (mask * 255).astype(np.uint8)

            # 找到邊緣
            edges = cv2.Canny(mask_uint8, 50, 150)

            # 擴張邊緣區域
            dilated_edges = cv2.dilate(edges, None, iterations=2)

            # 創建漸變區域
            distance = cv2.distanceTransform(255 - dilated_edges, cv2.DIST_L2, 3)

            # 標準化距離圖
            distance = distance / distance.max()

            # 在邊緣區域創建平滑過渡
            transition_mask = np.exp(-distance * 5)  # 調整過渡的銳利度

            # 在邊緣區域應用平滑
            blurred = cv2.GaussianBlur(mask, (7, 7), 0)

            # 組合原始遮罩和平滑過渡
            result = mask * (1 - transition_mask) + blurred * transition_mask

            # 確保沒有突然的變化
            result = cv2.GaussianBlur(result, (3, 3), 0)

            return result

        except Exception as e:
            print(f"Error in _process_mask_edges: {e}")
            return mask

    def _process_face_swap(self, face_align_image, celeb_face, mask, occlusion_mask=None):
        """改進的人臉交換處理函數"""
        try:
            if not cv2.cuda.getCudaEnabledDeviceCount():
                return self._process_face_swap_cpu(face_align_image, celeb_face, mask, occlusion_mask)

            # 增強遮罩
            enhanced_mask = self.enhance_face_mask(mask, face_align_image)

            # 處理遮擋
            if occlusion_mask is not None:
                final_mask = self.combine_masks(enhanced_mask, occlusion_mask)
            else:
                final_mask = enhanced_mask

            # 上傳到 GPU
            gpu_celeb = cv2.cuda_GpuMat()
            gpu_celeb.upload(celeb_face.astype(np.float32))

            gpu_align = cv2.cuda_GpuMat()
            gpu_align.upload(face_align_image.astype(np.float32))

            gpu_mask = cv2.cuda_GpuMat()
            gpu_mask.upload(final_mask.astype(np.float32))

            # 在下巴區域進行額外的亮度調整
            height = face_align_image.shape[0]
            chin_start = int(height * 0.6)

            # 調整下巴區域的亮度以減少陰影
            result = gpu_celeb.mul(gpu_mask) + gpu_align.mul(1.0 - gpu_mask)
            result_np = result.download()

            # 在下巴區域提亮
            result_np[chin_start:, :, :] = cv2.convertScaleAbs(
                result_np[chin_start:, :, :],
                alpha=1.1,  # 提高亮度
                beta=10    # 提高對比度
            )

            return np.clip(result_np, 0, 255).astype(np.uint8), final_mask

        except Exception as e:
            print(f"Error in process_face_swap: {e}")
            self._safe_print_exc()
            return self._process_face_swap_cpu(face_align_image, celeb_face, mask, occlusion_mask)

    def process_face_swap(self, face_align_image, celeb_face, mask, occlusion_mask=None):
        """CUDA 加速的換臉處理"""
        try:
            if not cv2.cuda.getCudaEnabledDeviceCount():
                return self._process_face_swap_cpu(face_align_image, celeb_face, mask, occlusion_mask)

            # 增強遮罩
            enhanced_mask = self.enhance_face_mask(mask, face_align_image)

            # 處理遮擋
            if occlusion_mask is not None:
                final_mask = self.combine_masks(enhanced_mask, occlusion_mask)
            else:
                final_mask = enhanced_mask

            # 上傳到 GPU
            gpu_celeb = cv2.cuda_GpuMat()
            gpu_celeb.upload(celeb_face.astype(np.float32))

            gpu_align = cv2.cuda_GpuMat()
            gpu_align.upload(face_align_image.astype(np.float32))

            gpu_mask = cv2.cuda_GpuMat()
            gpu_mask.upload(final_mask.astype(np.float32))

            # GPU 混合運算
            gpu_result = gpu_celeb.mul(gpu_mask) + gpu_align.mul(1.0 - gpu_mask)

            # 下載結果
            result = gpu_result.download()

            return np.clip(result, 0, 255).astype(np.uint8), final_mask

        except Exception as e:
            print(f"Error in process_face_swap: {e}")
            self._safe_print_exc()
            return self._process_face_swap_cpu(face_align_image, celeb_face, mask, occlusion_mask)

    def _determine_optimal_batch_size(self):
        """根据 GPU 内存动态确定最佳批处理大小"""
        try:
            if not hasattr(self, 'optimal_batch_size'):
                # 获取 GPU 信息
                mem_info = cp.cuda.runtime.memGetInfo()
                total_mem = mem_info[1]
                free_mem = mem_info[0]

                # 估算单个面部处理需要的内存
                # 假设一个面部图像大约是 256x256x3 的 float32
                face_mem = 256 * 256 * 3 * 4  # 4 bytes per float32

                # 考虑到中间结果和缓存，预留一些内存
                working_mem = free_mem * 0.7  # 使用 70% 的可用内存

                # 计算最大批处理大小
                max_batch = int(working_mem / (face_mem * 4))  # 4 是安全系数

                # 限制在合理范围内
                self.optimal_batch_size = max(1, min(8, max_batch))

            return self.optimal_batch_size

        except Exception as e:
            print(f"Error in _determine_optimal_batch_size: {e}")
            return 2  # 默认安全值

    def _manage_cache(self):
        """管理缓存大小和清理策略"""
        try:
            if not hasattr(self, 'cache_stats'):
                self.cache_stats = {}

            # 获取当前内存使用情况
            mem_info = cp.cuda.runtime.memGetInfo()
            free_mem_ratio = mem_info[0] / mem_info[1]

            # 如果可用内存低于阈值，清理部分缓存
            if free_mem_ratio < 0.3:  # 如果可用内存低于30%
                if hasattr(self, 'mask_cache'):
                    # 根据使用频率排序缓存项
                    sorted_cache = sorted(
                        self.mask_cache.items(),
                        key=lambda x: self.cache_stats.get(x[0], 0)
                    )

                    # 移除最少使用的一半缓存项
                    num_to_remove = len(sorted_cache) // 2
                    for key, _ in sorted_cache[:num_to_remove]:
                        del self.mask_cache[key]
                        if key in self.cache_stats:
                            del self.cache_stats[key]

                    # 重置统计信息
                    self.cache_stats = {
                        k: 0 for k in self.mask_cache.keys()
                    }

        except Exception as e:
            print(f"Error in _manage_cache: {e}")

    def _update_cache_stats(self, cache_key):
        """更新缓存使用统计"""
        try:
            if not hasattr(self, 'cache_stats'):
                self.cache_stats = {}

            self.cache_stats[cache_key] = self.cache_stats.get(cache_key, 0) + 1

        except Exception as e:
            print(f"Error in _update_cache_stats: {e}")

    def _remove_beard_edges(self, mask, beard_region):
        """移除鬍渣邊緣"""
        try:
            # 在鬍渣區域加強遮罩強度
            enhanced = np.where(
                beard_region > 0.3,
                np.maximum(mask, beard_region * 0.95),  # 保持高覆蓋
                mask
            )

            # 平滑過渡區域
            enhanced = cv2.GaussianBlur(enhanced, (5, 5), 0)

            return enhanced

        except Exception as e:
            print(f"Error in _remove_beard_edges: {e}")
            return mask

    def _get_beard_region(self, face_image):
        """获取胡渣区域"""
        try:
            height, width = face_image.shape[:2]

            # 定義鬍渣區域
            mouth_y = int(height * 0.65)
            beard_mask = cp.zeros((height, width), dtype=cp.float32)

            # 創建漸變的鬍渣區域
            y, x = cp.ogrid[0:height, 0:width]

            # 下巴區域的鬍渣遮罩
            beard_region = (y >= mouth_y)
            center_x = width // 2

            # 計算到中心的距離
            dist_to_center = cp.sqrt(
                ((x - center_x) / (width * 0.4))**2 +
                ((y - mouth_y) / (height - mouth_y))**2
            )

            # 創建鬍渣遮罩
            beard_mask[beard_region] = cp.clip(1 - dist_to_center[beard_region], 0, 1)

            return beard_mask

        except Exception as e:
            print(f"Error in _get_beard_region: {e}")
            return cp.zeros((face_image.shape[0], face_image.shape[1]), dtype=cp.float32)

    def process_face_mask(self, mask, face_image):
        """改進的面部遮罩處理"""
        try:
            height, width = face_image.shape[:2]
            if mask.dtype != np.float32:
                mask = mask.astype(np.float32)
            if len(mask.shape) == 3:
                mask = np.mean(mask, axis=2)

            # 創建擴展遮罩
            expanded_mask = np.zeros((height, width), dtype=np.float32)

            # 定義臉部邊緣擴展
            edge_width = int(width * 0.1)  # 擴展寬度

            # 創建漸變擴展
            for x in range(width):
                for y in range(height):
                    if mask[y, x] > 0.5:  # 在原始遮罩的有效區域
                        # 向外擴展
                        for dx in range(-edge_width, edge_width+1):
                            for dy in range(-edge_width, edge_width+1):
                                new_x = x + dx
                                new_y = y + dy
                                if 0 <= new_x < width and 0 <= new_y < height:
                                    # 計算到原始邊緣的距離
                                    dist = np.sqrt(dx*dx + dy*dy)
                                    if dist <= edge_width:
                                        # 使用平滑的強度衰減
                                        intensity = (1 - (dist/edge_width)**1.5)
                                        expanded_mask[new_y, new_x] = max(
                                            expanded_mask[new_y, new_x],
                                            intensity
                                        )

            # 合併原始遮罩和擴展遮罩
            combined_mask = np.maximum(mask, expanded_mask)

            # 平滑處理
            combined_mask = cv2.GaussianBlur(combined_mask, (5, 5), 0)

            # 確保值在有效範圍內
            combined_mask = np.clip(combined_mask, 0, 1)

            # 轉換為3通道
            combined_mask = np.stack([combined_mask] * 3, axis=2)

            return combined_mask

        except Exception as e:
            print(f"Error in process_face_mask: {e}")
            self._safe_print_exc()
            if len(mask.shape) == 2:
                mask = np.stack([mask] * 3, axis=2)
            return mask

    def combine_masks(self, enhanced_mask, occlusion_mask):
        """進一步改進的遮罩合併函數，特別加強下巴區域處理"""
        try:
            if occlusion_mask is None:
                return enhanced_mask

            # 確保維度匹配
            if len(occlusion_mask.shape) == 2:
                occlusion_mask = np.stack([occlusion_mask] * 3, axis=2)
            if len(enhanced_mask.shape) == 2:
                enhanced_mask = np.stack([enhanced_mask] * 3, axis=2)

            # 轉換到 GPU
            gpu_enhanced = cp.asarray(enhanced_mask.astype(np.float32))
            gpu_occlusion = cp.asarray(occlusion_mask.astype(np.float32))

            height, width = gpu_enhanced.shape[:2]

            # 更精確地定義下巴和頸部區域
            chin_start = int(height * 0.55)  # 更高的起始位置
            neck_start = int(height * 0.75)  # 定義頸部起始位置

            # 創建改進的下巴遮罩
            chin_mask = cp.zeros((height, width), dtype=cp.float32)
            neck_mask = cp.zeros((height, width), dtype=cp.float32)

            # 為下巴區域創建自然的橢圓形狀
            y, x = cp.ogrid[:height, :width]
            center_x = width // 2
            center_y = chin_start + (height - chin_start) // 3

            # 創建橢圓形的下巴區域
            rx = width * 0.4  # 橢圓的水平半徑
            ry = (height - chin_start) * 0.6  # 橢圓的垂直半徑
            chin_ellipse = ((x - center_x) / rx) ** 2 + ((y - center_y) / ry) ** 2 <= 1

            # 為下巴區域設置漸變強度
            for y_pos in range(chin_start, height):
                progress = (y_pos - chin_start) / (height - chin_start)
                intensity = 1.0 - progress ** 0.5  # 使用平方根來創建更平滑的過渡

                # 在下巴區域應用橢圓形遮罩
                chin_mask[y_pos] = cp.where(
                    chin_ellipse[y_pos],
                    intensity,
                    chin_mask[y_pos]
                )

                # 在頸部區域創建額外的過渡
                if y_pos >= neck_start:
                    neck_progress = (y_pos - neck_start) / (height - neck_start)
                    neck_intensity = cp.exp(-neck_progress * 3)  # 使用指數衰減
                    neck_mask[y_pos] = neck_intensity

            # 使用高斯模糊平滑遮罩
            from cupyx.scipy import ndimage

            # 分別平滑下巴和頸部遮罩
            smooth_chin = ndimage.gaussian_filter(chin_mask, sigma=3.0)
            smooth_neck = ndimage.gaussian_filter(neck_mask, sigma=4.0)  # 頸部使用更大的 sigma

            # 組合下巴和頸部遮罩
            combined_mask = cp.maximum(smooth_chin, smooth_neck)

            # 擴展到三通道
            combined_mask_3d = cp.stack([combined_mask] * 3, axis=2)

            # 創建最終遮罩
            result_mask = cp.zeros_like(gpu_enhanced)

            # 分區域處理
            for i in range(3):
                # 下巴區域增強
                chin_enhanced = gpu_enhanced[:,:,i] * (1.2 - combined_mask_3d[:,:,i] * 0.1)

                # 應用遮罩
                result_mask[:,:,i] = cp.where(
                    combined_mask_3d[:,:,i] > 0.1,
                    chin_enhanced * (1 - gpu_occlusion[:,:,i]),
                    gpu_enhanced[:,:,i] * (1 - gpu_occlusion[:,:,i])
                )

            # 額外的亮度調整
            brightness_adjust = cp.zeros_like(result_mask)
            for i in range(3):
                # 在下巴區域進行亮度調整
                brightness_adjust[:,:,i] = cp.where(
                    combined_mask_3d[:,:,i] > 0.1,
                    result_mask[:,:,i] * (1.15 - combined_mask_3d[:,:,i] * 0.1),  # 漸進式的亮度調整
                    result_mask[:,:,i]
                )

            # 最終的平滑處理
            final_result = cp.zeros_like(brightness_adjust)
            for i in range(3):
                # 使用較大的 sigma 值進行最終平滑
                final_result[:,:,i] = ndimage.gaussian_filter(
                    brightness_adjust[:,:,i],
                    sigma=1.5
                )

            # 確保遮擋區域不受影響
            final_result = cp.where(gpu_occlusion > 0.9, 0, final_result)

            # 最後的邊緣平滑
            edge_smooth = cp.zeros_like(final_result)
            for i in range(3):
                edge_smooth[:,:,i] = ndimage.gaussian_filter(
                    final_result[:,:,i],
                    sigma=0.8
                )

            # 混合邊緣
            edge_mask = (combined_mask_3d > 0.05) & (combined_mask_3d < 0.2)
            final_result = cp.where(edge_mask, edge_smooth, final_result)

            # 確保結果在有效範圍內
            final_result = cp.clip(final_result, 0, 1)

            # 轉回 CPU
            return cp.asnumpy(final_result)

        except Exception as e:
            print(f"Error in combine_masks: {e}")
            self._safe_print_exc()
            return self._combine_masks_cpu(enhanced_mask, occlusion_mask)

    def _create_beard_mask(self, height, width):
        """創建改進的鬍渣區域遮罩"""
        try:
            beard_mask = cp.zeros((height, width), dtype=cp.float32)

            # 定義鬍渣區域
            mouth_y = int(height * 0.65)
            chin_y = height
            center_x = width // 2

            # 創建更自然的鬍渣形狀
            for y in range(mouth_y, chin_y):
                y_progress = (y - mouth_y) / (chin_y - mouth_y)

                # 動態調整寬度
                if y_progress < 0.3:  # 上部（嘴巴周圍）
                    current_width = width * 0.7
                else:  # 下部（下巴）
                    current_width = width * (0.7 - y_progress * 0.2)

                for x in range(center_x - int(current_width/2), center_x + int(current_width/2)):
                    if 0 <= x < width:
                        # 計算到中心的距離
                        dist_x = abs(x - center_x) / (current_width/2)

                        # 根據位置計算強度
                        if y_progress < 0.3:
                            # 嘴巴周圍區域，較弱的融合
                            intensity = (1 - dist_x**1.5) * 0.6
                        else:
                            # 下巴區域，逐漸減弱的融合
                            intensity = (1 - dist_x**1.5) * (0.7 - y_progress * 0.5)

                        # 加入隨機變化使鬍渣更自然
                        random_factor = cp.random.uniform(0.85, 1.15)
                        intensity *= random_factor

                        beard_mask[y, x] = max(beard_mask[y, x], intensity)

            # 平滑處理
            from cupyx.scipy import ndimage
            beard_mask = ndimage.gaussian_filter(beard_mask, sigma=2.0)

            return beard_mask

        except Exception as e:
            print(f"Error in _create_beard_mask: {e}")
            return cp.zeros((height, width), dtype=cp.float32)

    def _enhance_chin_edges(self, mask, face_image):
        """增強下巴邊緣處理"""
        try:
            height, width = face_image.shape[:2]

            # 創建下巴區域
            chin_start = int(height * 0.7)
            chin_mask = cp.zeros_like(mask)
            chin_mask[chin_start:, :] = 1.0

            # 使用更大的高斯核心來平滑下巴區域
            from cupyx.scipy import ndimage
            smooth_chin = ndimage.gaussian_filter(chin_mask, sigma=3.0)

            # 在下巴區域應用額外的平滑
            result = mask.copy()
            for i in range(3):
                result[:,:,i] = cp.where(
                    smooth_chin > 0.1,
                    ndimage.gaussian_filter(mask[:,:,i], sigma=2.0),
                    mask[:,:,i]
                )

            return result

        except Exception as e:
            print(f"Error in _enhance_chin_edges: {e}")
            return mask

    def _add_temporal_consistency(self, current_mask, face_id):
        """添加時間一致性處理"""
        try:
            if not hasattr(self, 'prev_masks'):
                self.prev_masks = {}

            if face_id not in self.prev_masks:
                self.prev_masks[face_id] = current_mask.copy()
                return current_mask

            # 計算當前幀和前一幀的差異
            diff = np.abs(current_mask - self.prev_masks[face_id])
            large_change = diff > 0.3  # 顯著變化的閾值

            # 如果變化太大，gradual地調整
            if np.any(large_change):
                blend_factor = 0.7  # 調整混合比例
                current_mask = blend_factor * current_mask + \
                             (1 - blend_factor) * self.prev_masks[face_id]

            # 更新前一幀的遮罩
            self.prev_masks[face_id] = current_mask.copy()

            return current_mask

        except Exception as e:
            print(f"Error in _add_temporal_consistency: {e}")
            return current_mask

    def _enhance_face_mask_cpu(self, mask, face_align_image):
        """CPU 版本的遮罩增強處理"""
        try:
            height, width = face_align_image.shape[:2]

            # 轉換遮罩格式
            if len(mask.shape) == 3:
                mask = np.mean(mask, axis=2)
            mask = mask.astype(np.float32)

            # 建立眉毛遮罩
            eyebrow_mask = np.zeros((height, width), dtype=np.float32)
            eyes_y = int(height * 0.35)

            # 擴大眉毛區域
            eyebrow_top = int(eyes_y - height * 0.18)
            eyebrow_bottom = int(eyes_y - height * 0.01)
            eyebrow_width = int(width * 0.4)

            # 創建網格
            y, x = np.mgrid[0:height, 0:width]

            # 左眉毛
            left_center_x = int(width * 0.3)
            left_center_y = (eyebrow_top + eyebrow_bottom) // 2
            left_dist = np.sqrt(
                ((x - left_center_x) / (eyebrow_width/2))**2 +
                ((y - left_center_y) / ((eyebrow_bottom - eyebrow_top)/2))**2
            )
            left_mask = np.clip(1 - left_dist, 0, 1) * 2.5

            # 右眉毛
            right_center_x = int(width * 0.7)
            right_center_y = left_center_y
            right_dist = np.sqrt(
                ((x - right_center_x) / (eyebrow_width/2))**2 +
                ((y - right_center_y) / ((eyebrow_bottom - eyebrow_top)/2))**2
            )
            right_mask = np.clip(1 - right_dist, 0, 1) * 2.5

            # 合併眉毛遮罩
            eyebrow_region = np.logical_and(y >= eyebrow_top, y <= eyebrow_bottom)
            eyebrow_mask = np.maximum(left_mask, right_mask) * eyebrow_region

            # 加強眉毛中心區域
            eyebrow_centers = np.logical_and(
                eyebrow_region,
                np.logical_and(
                    y >= (eyebrow_top + (eyebrow_bottom - eyebrow_top) * 0.3),
                    y <= (eyebrow_top + (eyebrow_bottom - eyebrow_top) * 0.7)
                )
            )
            eyebrow_mask[eyebrow_centers] *= 1.3

            # 擴張邊緣
            kernel_size = int(width * 0.15)
            if kernel_size % 2 == 0:
                kernel_size += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

            # 擴張原始遮罩
            dilated_mask = cv2.dilate(mask, kernel, iterations=2)

            # 創建平滑的過渡
            transition_mask = cv2.GaussianBlur(dilated_mask, (kernel_size, kernel_size), 0)

            # 合併所有遮罩
            final_mask = np.maximum.reduce([
                mask,
                transition_mask * 0.8,
                eyebrow_mask
            ])

            # 平滑處理
            final_mask = cv2.GaussianBlur(final_mask, (5, 5), 0)

            # 轉換為3通道
            final_mask = np.stack([final_mask] * 3, axis=2)

            return np.clip(final_mask, 0, 1)

        except Exception as e:
            print(f"Error in _enhance_face_mask_cpu: {e}")
            self._safe_print_exc()
            return np.ones_like(mask if len(mask.shape) == 3 else np.stack([mask]*3, axis=2))

    def _smooth_mask_temporal_cpu(self, current_mask, face_id):
        """CPU 版本的時間平滑處理"""
        try:
            if not hasattr(self, 'mask_history'):
                self.mask_history = {}
                self.max_history = 3

            if face_id not in self.mask_history:
                self.mask_history[face_id] = []

            self.mask_history[face_id].append(current_mask)

            if len(self.mask_history[face_id]) > self.max_history:
                self.mask_history[face_id].pop(0)

            if len(self.mask_history[face_id]) < 2:
                return current_mask

            weights = np.array([0.6, 0.3, 0.1])[:len(self.mask_history[face_id])]
            weights /= weights.sum()

            smoothed_mask = np.zeros_like(current_mask)
            for w, m in zip(weights, reversed(self.mask_history[face_id])):
                smoothed_mask += w * m

            return smoothed_mask

        except Exception as e:
            print(f"Error in _smooth_mask_temporal_cpu: {e}")
            self._safe_print_exc()
            return current_mask

    def _combine_masks_cpu(self, enhanced_mask, occlusion_mask):
        """CPU 版本的遮罩合併"""
        try:
            if occlusion_mask is None:
                return enhanced_mask

            # 確保維度匹配
            if len(occlusion_mask.shape) == 2:
                occlusion_mask = np.stack([occlusion_mask] * 3, axis=2)
            if len(enhanced_mask.shape) == 2:
                enhanced_mask = np.stack([enhanced_mask] * 3, axis=2)

            # 合併遮罩
            combined = enhanced_mask * occlusion_mask

            # 平滑處理
            for i in range(3):
                combined[..., i] = cv2.GaussianBlur(combined[..., i], (3, 3), 0)

            return np.clip(combined, 0, 1)

        except Exception as e:
            print(f"Error in _combine_masks_cpu: {e}")
            self._safe_print_exc()
            return enhanced_mask

    def _process_face_swap_cpu(self, face_align_image, celeb_face, mask, occlusion_mask=None):
        """改進的 CPU 備用處理函數，特別處理大面積遮擋情況"""
        try:
            # 確保圖像類型正確
            face_align_image = face_align_image.astype(np.float32) / 255.0
            celeb_face = celeb_face.astype(np.float32)
            mask = mask.astype(np.float32)

            # 如果有遮擋遮罩
            if occlusion_mask is not None:
                occlusion_mask = occlusion_mask.astype(np.float32)

                # 計算遮擋區域比例
                occlusion_ratio = np.mean(occlusion_mask)

                if occlusion_ratio > 0.4:  # 大面積遮擋
                    # 擴大遮擋區域
                    kernel_size = 31
                    kernel = cv2.getGaussianKernel(kernel_size, 7.0)
                    kernel_2d = kernel * kernel.T

                    # 分別處理每個通道
                    expanded_occlusion = np.zeros_like(occlusion_mask)
                    if len(occlusion_mask.shape) == 3:
                        for c in range(3):
                            expanded_occlusion[:,:,c] = cv2.filter2D(
                                occlusion_mask[:,:,c], -1, kernel_2d
                            )
                    else:
                        expanded_occlusion = cv2.filter2D(
                            occlusion_mask, -1, kernel_2d
                        )
                        expanded_occlusion = np.stack([expanded_occlusion] * 3, axis=2)

                    # 保護遮擋區域
                    mask = mask * (1 - expanded_occlusion)

                    # 在遮擋邊緣創建額外的過渡
                    mask = cv2.GaussianBlur(mask, (5, 5), 0)

            # 混合結果
            result = celeb_face * mask + face_align_image * (1 - mask)

            return (result * 255).clip(0, 255).astype(np.uint8), mask

        except Exception as e:
            print(f"Error in _process_face_swap_cpu: {e}")
            self._safe_print_exc()
            return face_align_image, mask

    def on_tick(self):
        state, cs = self.get_state(), self.get_control_sheet()

        if self.dfm_model_initializer is not None:
            events = self.dfm_model_initializer.process_events()

            if events.prev_status_downloading:
                self.set_busy(True)
                cs.model_dl_progress.disable()

            if events.new_status_downloading:
                self.set_busy(False)
                cs.model_dl_progress.enable()
                cs.model_dl_progress.set_config(lib_csw.Progress.Config(title='@FaceSwapDFM.downloading_model'))
                cs.model_dl_progress.set_progress(0)

            elif events.new_status_initialized:
                self.dfm_model = events.dfm_model
                self.dfm_model_initializer = None

                model_width, model_height = self.dfm_model.get_input_res()

                cs.model_info_label.enable()
                cs.model_info_label.set_config(lib_csw.InfoLabel.Config(info_icon=True,
                                                    info_lines=[f'@FaceSwapDFM.model_information',
                                                                '',
                                                                f'@FaceSwapDFM.filename',
                                                                f'{self.dfm_model.get_model_path().name}',
                                                                '',
                                                                f'@FaceSwapDFM.resolution',
                                                                f'{model_width}x{model_height}']))

                cs.swap_all_faces.enable()
                cs.swap_all_faces.set_flag(state.model_state.swap_all_faces if state.model_state.swap_all_faces is not None else False)

                if self.dfm_model.has_morph_value():
                    cs.morph_factor.enable()
                    cs.morph_factor.set_config(lib_csw.Number.Config(min=0, max=1, step=0.01, decimals=2, allow_instant_update=True))
                    cs.morph_factor.set_number(state.model_state.morph_factor if state.model_state.morph_factor is not None else 0.75)

                cs.presharpen_amount.enable()
                cs.presharpen_amount.set_config(lib_csw.Number.Config(min=0, max=10, step=0.1, decimals=1, allow_instant_update=True))
                cs.presharpen_amount.set_number(state.model_state.presharpen_amount if state.model_state.presharpen_amount is not None else 0)

                # 设置 gamma 相关控件
                self._setup_gamma_controls(cs, state.model_state)

                cs.two_pass.enable()
                cs.two_pass.set_flag(state.model_state.two_pass if state.model_state.two_pass is not None else False)

                self.set_busy(False)
                self.reemit_frame_signal.send()

            elif events.new_status_error:
                self.set_busy(False)
                cs.model_dl_error.enable()
                cs.model_dl_error.set_error(events.error)

            if events.download_progress is not None:
                cs.model_dl_progress.set_progress(events.download_progress)

        if self.pending_bcd is None:
            self.start_profile_timing()

            bcd = self.bc_in.read(timeout=0.005)
            if bcd is not None:
                bcd.assign_weak_heap(self.weak_heap)

                try:
                    model_state = state.model_state
                    dfm_model = self.dfm_model

                    if all_is_not_None(dfm_model, model_state):
                        try:
                            import cupy as cp
                            from cupyx.scipy import ndimage

                            # 增加緩存字典用於存儲遮罩
                            if not hasattr(self, 'mask_cache'):
                                self.mask_cache = {}
                            if not hasattr(self, 'batch_buffer'):
                                self.batch_buffer = []
                                self.max_batch_size = 4  # 可以根據 GPU 記憶體調整

                            # 收集需要處理的人臉
                            face_batch = []
                            face_info_batch = []

                            for i, fsi in enumerate(bcd.get_face_swap_info_list()):
                                if not model_state.swap_all_faces and model_state.face_id != i:
                                    continue

                                face_align_image = bcd.get_image(fsi.face_align_image_name)
                                if face_align_image is None:
                                    continue

                                # 確保輸入圖像是uint8類型
                                if face_align_image.dtype != np.uint8:
                                    face_align_image = (face_align_image * 255).clip(0, 255).astype(np.uint8)

                                # 轉換為float32並歸一化到[0,1]
                                face_align_float = face_align_image.astype(np.float32) / 255.0

                                face_batch.append(face_align_float)
                                face_info_batch.append((i, fsi))

                                # 當批次達到最大大小時處理
                                if len(face_batch) >= self.max_batch_size:
                                    self._process_face_batch(
                                        face_batch, face_info_batch,
                                        model_state, dfm_model, bcd
                                    )
                                    face_batch = []
                                    face_info_batch = []

                            # 處理剩餘的人臉
                            if face_batch:
                                self._process_face_batch(
                                    face_batch, face_info_batch,
                                    model_state, dfm_model, bcd
                                )

                        except Exception as e:
                            print(f"Error in GPU processing: {str(e)}")
                            self._safe_print_exc()
                            self._process_cpu_fallback(bcd, model_state)

                except Exception as e:
                    print(f"Error in on_tick: {str(e)}")
                    self._safe_print_exc()

                self.stop_profile_timing()
                self.pending_bcd = bcd

        if self.pending_bcd is not None:
            if self.bc_out.is_full_read(1):
                self.bc_out.write(self.pending_bcd)
                self.pending_bcd = None
            else:
                time.sleep(0.001)

    def _setup_gamma_controls(self, cs, model_state):
        """设置 gamma 相关控件的辅助函数"""
        gamma_config = lib_csw.Number.Config(min=0.01, max=4, step=0.01, decimals=2, allow_instant_update=True)

        for control, value in [
            (cs.pre_gamma_red, model_state.pre_gamma_red),
            (cs.pre_gamma_green, model_state.pre_gamma_green),
            (cs.pre_gamma_blue, model_state.pre_gamma_blue),
            (cs.post_gamma_red, model_state.post_gamma_red),
            (cs.post_gamma_blue, model_state.post_gamma_blue),
            (cs.post_gamma_green, model_state.post_gamma_green)
        ]:
            control.enable()
            control.set_config(gamma_config)
            control.set_number(value if value is not None else 1.0)

    def _preprocess_image(self, image, model_state):
        """图像预处理的辅助函数"""
        img_processor = ImageProcessor(image)

        # 应用锐化
        if model_state.presharpen_amount != 0:
            img_processor.gaussian_sharpen(sigma=1.0, power=model_state.presharpen_amount)

        # 应用预处理 gamma
        if any(x != 1.0 for x in [model_state.pre_gamma_red,
                                 model_state.pre_gamma_green,
                                 model_state.pre_gamma_blue]):
            img_processor.gamma(
                model_state.pre_gamma_red,
                model_state.pre_gamma_green,
                model_state.pre_gamma_blue
            )

        return img_processor.get_image('HWC')

class Sheet:
    class Host(lib_csw.Sheet.Host):
        def __init__(self):
            super().__init__()
            # 原有属性
            self.model = lib_csw.DynamicSingleSwitch.Client()
            self.model_info_label = lib_csw.InfoLabel.Client()
            self.model_dl_progress = lib_csw.Progress.Client()
            self.model_dl_error = lib_csw.Error.Client()
            self.device = lib_csw.DynamicSingleSwitch.Client()
            self.swap_all_faces = lib_csw.Flag.Client()
            self.face_id = lib_csw.Number.Client()
            self.morph_factor = lib_csw.Number.Client()
            self.presharpen_amount = lib_csw.Number.Client()
            self.pre_gamma_red = lib_csw.Number.Client()
            self.pre_gamma_green = lib_csw.Number.Client()
            self.pre_gamma_blue = lib_csw.Number.Client()
            self.post_gamma_red = lib_csw.Number.Client()
            self.post_gamma_blue = lib_csw.Number.Client()
            self.post_gamma_green = lib_csw.Number.Client()
            self.two_pass = lib_csw.Flag.Client()
            self.mask_type = lib_csw.DynamicSingleSwitch.Client()

    class Worker(lib_csw.Sheet.Worker):
        def __init__(self):
            super().__init__()
            # 原有属性
            self.model = lib_csw.DynamicSingleSwitch.Host()
            self.model_info_label = lib_csw.InfoLabel.Host()
            self.model_dl_progress = lib_csw.Progress.Host()
            self.model_dl_error = lib_csw.Error.Host()
            self.device = lib_csw.DynamicSingleSwitch.Host()
            self.swap_all_faces = lib_csw.Flag.Host()
            self.face_id = lib_csw.Number.Host()
            self.morph_factor = lib_csw.Number.Host()
            self.presharpen_amount = lib_csw.Number.Host()
            self.pre_gamma_red = lib_csw.Number.Host()
            self.pre_gamma_green = lib_csw.Number.Host()
            self.pre_gamma_blue = lib_csw.Number.Host()
            self.post_gamma_red = lib_csw.Number.Host()
            self.post_gamma_blue = lib_csw.Number.Host()
            self.post_gamma_green = lib_csw.Number.Host()
            self.two_pass = lib_csw.Flag.Host()
            self.mask_type = lib_csw.DynamicSingleSwitch.Host()

    def _ensure_occlusion_model(self, kind: str):
        """Lazily create ONNX sessions only when needed."""
        try:
            import onnxruntime
            if kind == 'occluder' and getattr(self, 'occluder_model', None) is None:
                occluder_path = self.occlusion_models_path / 'occluder.onnx'
                if occluder_path.exists():
                    self.occluder_model = onnxruntime.InferenceSession(
                        str(occluder_path),
                        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
                    )
                    print(f"[Occlusion] Loaded occluder model: {occluder_path}")
            elif kind == 'xseg' and getattr(self, 'xseg_model', None) is None:
                xseg_path = self.occlusion_models_path / 'XSeg_model.onnx'
                if xseg_path.exists():
                    self.xseg_model = onnxruntime.InferenceSession(
                        str(xseg_path),
                        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
                    )
                    print(f"[Occlusion] Loaded XSeg model: {xseg_path}")
        except Exception as e:
            print(f"[Occlusion] Failed to load {kind} model: {e}")

    def _release_occlusion_models(self):
        """Release ONNX sessions to free memory when masking is disabled."""
        try:
            released = False
            if getattr(self, 'occluder_model', None) is not None:
                self.occluder_model = None
                released = True
                print("[Occlusion] Released occluder model")
            if getattr(self, 'xseg_model', None) is not None:
                self.xseg_model = None
                released = True
                print("[Occlusion] Released XSeg model")
            if released:
                try:
                    import cupy as cp
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
        except Exception as e:
            print(f"[Occlusion] Release error: {e}")

    def apply_occluder(self, face_align_image, amount=1.0):
        """Safe occluder inference with channel/broadcasting fixes."""
        if getattr(self, 'occluder_model', None) is None:
            return None
        try:
            resized = cv2.resize(face_align_image, (256, 256))
            img = resized.astype(np.float32) / 255.0
            if img.ndim == 3:
                img = np.transpose(img, (2,0,1))
            img = np.expand_dims(img, 0)
            input_name = self.occluder_model.get_inputs()[0].name
            output_name = self.occluder_model.get_outputs()[0].name
            mask = self.occluder_model.run([output_name], {input_name: img})[0]
            mask = np.squeeze(mask).astype(np.float32)
            # preprocess + hard mask
            pmask = self.preprocess_mask(mask)
            if pmask.ndim == 2:
                pmask = np.stack([pmask]*3, axis=2)
            hard = self.create_hard_occlusion_mask(pmask)
            if hard.ndim == 2:
                hard = np.stack([hard]*3, axis=2)
            merged = np.maximum(pmask.astype(np.float32), hard.astype(np.float32))
            merged = cv2.resize(merged, (face_align_image.shape[1], face_align_image.shape[0]), interpolation=cv2.INTER_LINEAR)
            return np.clip(merged, 0, 1)
        except Exception as e:
            print(f"Error in apply_occluder: {e}")
            self._safe_print_exc()
            return None

    def apply_xseg(self, face_align_image, amount=1.0, face_index=None):
        if getattr(self, 'xseg_model', None) is None:
            return None
        try:
            img = cv2.resize(face_align_image, (256,256)).astype(np.float32)/255.0
            if img.ndim == 3:
                img = img.transpose(2,0,1)
            img = np.expand_dims(img, 0)
            input_name = self.xseg_model.get_inputs()[0].name
            output_name = self.xseg_model.get_outputs()[0].name
            mask = self.xseg_model.run([output_name], {input_name: img})[0]
            mask = np.squeeze(mask).astype(np.float32)
            mask = cv2.resize(mask, (face_align_image.shape[1], face_align_image.shape[0]))
            # to 3ch
            if mask.ndim == 2:
                mask = np.stack([mask]*3, axis=2)
            return np.clip(mask, 0, 1)
        except Exception as e:
            print(f"Error in apply_xseg: {e}")
            self._safe_print_exc()
            return None

    def on_cs_mask_type(self, idx, mask_type):
        state, cs = self.get_state(), self.get_control_sheet()
        if state.model_state is None:
            state.model_state = ModelState()
        state.model_state.mask_type = mask_type
        if mask_type == 'disabled':
            self._release_occlusion_models()
        elif mask_type == 'occluder':
            self._ensure_occlusion_model('occluder')
        elif mask_type == 'xseg':
            self._ensure_occlusion_model('xseg')
        self.save_state()
        self.reemit_frame_signal.send()

    def on_cs_custom_trt_mask(self, idx, choice):
        # Placeholder: wiring only; disabled => zero overhead
        self.custom_trt_choice = choice
        # future: lazy-load TensorRT engine here based on choice

class ModelState(BackendWorkerState):
    swap_all_faces : bool = None
    face_id : int = None
    morph_factor : float = None
    presharpen_amount : float = None
    pre_gamma_red : float = None
    pre_gamma_blue : float = None
    pre_gamma_green: float = None
    post_gamma_red : float = None
    post_gamma_blue : float = None
    post_gamma_green : float = None
    two_pass : bool = None
    # 修改默認值
    mask_type : str = 'disabled'

    def __init__(self, mask_type=None):  # 改名並移除其他參數
        super().__init__()
        if mask_type is not None:
            self.mask_type = mask_type

class WorkerState(BackendWorkerState):
    def __init__(self):
        super().__init__()
        self.device = None
        self.model : DFLive.DFMModelInfo = None
        self.models_state : Dict[str, ModelState] = {}
        self.model_state : ModelState = None

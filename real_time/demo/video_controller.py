import os
import sys
import time
import cv2 as cv
import numpy as np
import onnxruntime
from PIL import Image

from opencv_engine import opencv_engine


def get_model_path(relative_path):
    """根據執行環境獲取模型文件的路徑"""
    if hasattr(sys, '_MEIPASS'):
        # 如果是打包後的 exe 環境，從 _MEIPASS 獲取臨時文件目錄
        return os.path.join(sys._MEIPASS, relative_path)
    else:
        # 開發環境中直接使用相對路徑
        return os.path.join(os.path.abspath("."), relative_path)


class video_controller(object):
    def __init__(self, video_path, ui):
        self.video_path = video_path
        self.ui = ui
        self.list_collect_points = []
        self.qpixmap_fix_width = 1280
        self.qpixmap_fix_height = 720
        self.current_frame_no = 0
        self.videoplayer_state = "pause"

        # 加載 ONNX 模型
        self.model_path = get_model_path('saved_model_192x256/model_float32.onnx')
       
        if 'CUDAExecutionProvider' in onnxruntime.get_available_providers():
            self.providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            self.providers = ['CPUExecutionProvider']
        self.onnx_session = onnxruntime.InferenceSession(self.model_path, providers=self.providers)

        self.init_video_info()

        interval_ms = int(1000 // self.video_fps)
        self.schedule_update(interval_ms)

        # 綁定滑鼠事件 (Panel 左鍵按下)
        # 注意：Tkinter <Button-1> => 左鍵, <Button-2> => 中鍵, <Button-3> => 右鍵
        self.ui.panel.bind("<Button-1>", self.mouse_left_click)
        self.ui.panel.bind("<Button-3>", self.mouse_right_click)

        self.ui.update_log_display(f"[VideoController] Init done. video_path={video_path}")


    def init_video_info(self):
        videoinfo = opencv_engine.getvideoinfo(self.video_path)
        self.vc = videoinfo["vc"]
        self.video_fps = videoinfo["fps"]
        self.video_total_frame_count = videoinfo["frame_count"]
        self.video_width = videoinfo["width"]
        self.video_height = videoinfo["height"]

        # 在 Tkinter 版本，若您想顯示 frame 數，可以直接用 update_log_display
        self.ui.update_log_display(
            f"Video loaded: {self.video_total_frame_count} frames, "
            f"{self.video_width}x{self.video_height}, fps={self.video_fps}"
        )

    def schedule_update(self, interval_ms):
        """
        取代 PyQt QTimer: 每 interval_ms 毫秒呼叫一次 self.timer_timeout_job
        """
        self.timer_timeout_job()
        # 再次排程下次呼叫
        self.ui.root.after(interval_ms, lambda: self.schedule_update(interval_ms))

    def timer_timeout_job(self):
        """
        取代原本 QTimer 的 timeout 行為。
        這裡每次都去讀 self.current_frame_no 的 frame，執行推論，顯示結果。
        """
        frame = self.__get_frame_from_frame_no(self.current_frame_no)

        if frame is not None:
            # 執行模型推論
            results = self.run_inference(frame)
            # 可根據推論結果進行某些處理 (略)

            # 在 frame 上畫標記 (若有)
            frame = self.__update_points_onscreen(frame)

            # 更新顯示
            self.__update_panel(frame)

            # 依 videoplayer_state 來決定 current_frame_no
            if self.videoplayer_state == "play":
                if self.current_frame_no >= self.video_total_frame_count - 1:
                    self.videoplayer_state = "pause"
                else:
                    self.current_frame_no += 1
            elif self.videoplayer_state == "stop":
                self.current_frame_no = 0
            elif self.videoplayer_state == "pause":
                pass  # 不動
            elif self.videoplayer_state == "reset":
                self.current_frame_no = 0
                self.videoplayer_state = "pause"
        else:
            # 可能 frame_no 超出範圍 or 影片結束
            pass
    
    def __get_frame_from_frame_no(self, frame_no):
        """
        在 OpenCV 中移動到第 frame_no 幀，讀取該影像回傳。
        """
        if not self.vc:
            return None
        self.vc.set(cv.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = self.vc.read()
        if not ret:
            return None
        # 顯示當前幀資訊到 log
        self.ui.update_log_display(f"frame number: {frame_no}/{self.video_total_frame_count - 1}")
        return frame
    
    def __update_panel(self, frame):
        """
        用 PIL 轉換 frame (OpenCV BGR陣列) -> RGB -> Image -> self.ui.update_panel(...)
        """
        # frame.shape = (height, width, channels=BGR)
        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)
        self.ui.update_panel(pil_img)

    def run_inference(self, frame):
        """
        執行 ONNX 模型推論並回傳結果。
        您可依實際模型輸入 size 做 resize / preprocess。
        """
        input_image = cv.resize(frame, (256, 192))  # 模型輸入大小範例
        input_image = input_image.astype('float32')
        #input_image = input_image.transpose(2, 0, 1)  # HWC -> CHW
        input_image = np.expand_dims(input_image, axis=0)  # (1, C, H, W)
        

        input_name = self.onnx_session.get_inputs()[0].name
        output_name = self.onnx_session.get_outputs()[0].name
        outputs = self.onnx_session.run([output_name], {input_name: input_image})
        return outputs

    def __update_points_onscreen(self, frame):
        """
        以 opencv_engine.draw_point 為例，將 self.list_collect_points 描繪到影像上。
        您也可自行改畫框/畫線段。
        """
        if len(self.list_collect_points) == 0:
            return frame

        # 假設 point 是 (norm_x, norm_y) 的相對座標, 也可能是絕對像素座標, 請視需求調整
        for idx, pt in enumerate(self.list_collect_points):
            # 如果您原先儲存的是相對(0~1)座標, 需要換算回 pixel
            # x_px = int(pt[0] * self.video_width)
            # y_px = int(pt[1] * self.video_height)
            # 如果您已經存的是絕對座標，直接使用即可
            x_px = int(pt[0])
            y_px = int(pt[1])
            color = (0, 0, 255)  # BGR
            frame = opencv_engine.draw_point(frame, (x_px, y_px), color)
        return frame

    def mouse_left_click(self, event):
        """
        Tkinter 左鍵事件: <Button-1>
        event.x, event.y 為面板內相對座標(像素)
        """
        self.ui.update_log_display(f"Left Click: {event.x}, {event.y}")
        # 這裡可把點存到 self.list_collect_points
        self.list_collect_points.append((event.x, event.y))

    def mouse_right_click(self, event):
        """
        Tkinter 右鍵事件: <Button-3>
        """
        self.ui.update_log_display(f"Right Click: {event.x}, {event.y}")
        # 也可做其他邏輯

    def clear_points(self):
        """
        清除 self.list_collect_points
        """
        self.list_collect_points.clear()
        self.ui.update_log_display("[clear_points] done.")

    # 如果您要保留 play / pause / stop / reset 這些函式供其他地方呼叫
    def play(self):
        self.videoplayer_state = "play"
        self.ui.update_log_display("[VideoController] State -> play")

    def stop(self):
        self.videoplayer_state = "stop"
        self.ui.update_log_display("[VideoController] State -> stop")

    def pause(self):
        self.videoplayer_state = "pause"
        self.ui.update_log_display("[VideoController] State -> pause")

    def reset(self):
        self.videoplayer_state = "reset"
        self.ui.update_log_display("[VideoController] State -> reset")
    

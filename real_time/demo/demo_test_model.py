#=============================
# UI面板的左右是依據施測者的左右
# 骨架的左右是依據受測者的左右
#=============================
import threading
import tkinter as tk
import copy
import time
import argparse
import math
import random
import torch
import itertools
import cv2 as cv
import numpy as np
import onnxruntime
from opencv_engine import opencv_engine
#from UI import SecondWindow
from UI_new import UI
import math
import openpyxl
import os
import sys
from queue import Queue
import ffmpeg
import csv  # 新增匯入csv模組
from PIL import Image
import subprocess
from datetime import datetime

from video_controller import video_controller
from connect_polar_H10 import parse_heart_rate, PolarH10Connector
import asyncio

touch_list =[]
time_list = []
camera_index = 2  # 第一个摄像头的索引
fps = 10

class Timer:
    def __init__(self):
        self.start_time = None
        self.total_paused_time = 0
        self.last_pause_time = None
        self.is_paused = False

    def start(self):
        if not self.start_time:
            self.start_time = time.time()

    def pause(self):
        if not self.is_paused and self.start_time:
            self.last_pause_time = time.time()
            self.is_paused = True

    def resume(self):
        if self.is_paused and self.last_pause_time:
            self.total_paused_time += time.time() - self.last_pause_time
            self.is_paused = False
            self.last_pause_time = None

    def stop(self):
        self.__init__()  # Resets the timer to its initial state

    def get_elapsed_time(self):
        if self.is_paused:
            return self.last_pause_time - self.start_time - self.total_paused_time
        elif self.start_time:
            return time.time() - self.start_time - self.total_paused_time
        return 0

#影片紀錄線程
class VideoRecordingThread(threading.Thread):
    """
    使用 ffmpeg 的 subprocess 方式錄製影片並輸出為 mp4
    透過內部 Queue 接收 frame（bgr24格式），並傳送給 ffmpeg 進行編碼。
    """
    def __init__(self, folder='raw_data', fourcc='mp4v', fps=fps, frame_size=(1280, 720),
                 output_filename=None, frame_queue=None, id=0):
        super().__init__()
        self.fps = fps
        self.frame_size = frame_size
        self.frame_queue = frame_queue
        self.id = id


        # 如果folder不存在則建立
        if not os.path.exists(folder):
            os.makedirs(folder)
        self.folder = folder

        # 自動生成檔名（若未提供output_filename）
        if output_filename is None:
            existing_files = os.listdir(self.folder)
            existing_numbers = []
            for filename in existing_files:
                if filename.startswith(f'raw_data_{id}_') and filename.endswith('.mp4'):
                    try:
                        number = int(filename[len(f'raw_data_{id}_'):-len('.mp4')])
                        existing_numbers.append(number)
                    except ValueError:
                        pass
            next_number = 1 if not existing_numbers else (max(existing_numbers) + 1)
            self.filename = f'raw_data_{id}_{next_number}.mp4'
        else:
            self.filename = output_filename
        self.filepath = os.path.join(self.folder, self.filename)

        # 構造 ffmpeg 命令參數
        self.ffmpeg_cmd = [
            "ffmpeg",
            "-loglevel", "quiet",  # 新增這行以獲取詳細日誌
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.frame_size[0]}x{self.frame_size[1]}",
            "-r", str(10),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            self.filepath
        ]

        self.running = False
        self.process = None

    def run(self):
        self.running = True
        #print(f"[VideoRecordingThread] Starting recording to {self.filepath}", flush=True)
        self.process = subprocess.Popen(self.ffmpeg_cmd, stdin=subprocess.PIPE)
        
        frame_counter = 0
        while self.running or not self.frame_queue.empty():
            try:
                frame = self.frame_queue.get(timeout=0.1)
            except Exception:
                continue
            if frame is None:
                continue
            # 如果尺寸不正確，進行 resize
            if frame.shape[1] != self.frame_size[0] or frame.shape[0] != self.frame_size[1]:
                frame = cv.resize(frame, self.frame_size)
            # 如果資料型態不正確，做轉換
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8)
            
            # 檢查frame的總位元組數
            expected_bytes = self.frame_size[0] * self.frame_size[1] * 3
            actual_bytes = len(frame.tobytes())
            if actual_bytes != expected_bytes:
                print(f"[VideoRecordingThread] Warning: Frame {frame_counter} bytes mismatch. Expected {expected_bytes}, got {actual_bytes}.", flush=True)
            
            # 輸出 debug 資訊
            frame_counter += 1
            #print(f"[VideoRecordingThread] Writing frame {frame_counter} shape {frame.shape} dtype {frame.dtype} bytes {actual_bytes}.", flush=True)
            
            try:
                self.process.stdin.write(frame.tobytes())
            except Exception as e:
                print(f"[VideoRecordingThread] Error writing frame {frame_counter}: {e}", flush=True)
        # 當循環結束後關閉stdin並等待進程結束
        self.process.stdin.close()
        self.process.wait()
        #print(f"[VideoRecordingThread] Finished recording to {self.filepath}", flush=True)
    
    def stop(self):
        """停止錄製，並等待線程退出"""
        self.running = False
        self.join()
        print(f"[VideoRecordingThread] Stopped recording thread.", flush=True)

#input_file = "two_way_4_trip_overmove_time_.mp4"  # 替換成你的輸入影片檔案名稱
#output_file = "two_way_4_trip_overmove_time.mp4"  # 替換成你想要的輸出檔案名稱
 
# 使用 ffmpeg 進行縮放
#ffmpeg.input(input_file).filter('scale', 1280, 720).output(output_file).run(cmd="C:/ffmpeg/bin/ffmpeg.exe")
 
# 新增影像捕获线程
class FrameCaptureThread(threading.Thread):
 
    def __init__(self, camera_index, frame_queue, video_recording_queue=None):
        super().__init__()
        self.frame_queue = frame_queue                 # 給推理用
        self.video_recording_queue = video_recording_queue  # 給錄影用
        self.camera_index = camera_index
        #self.camera_index = camera_index
        #self.capture = cv.VideoCapture(self.camera_index)
        self.capture = cv.VideoCapture(self.camera_index, cv.CAP_DSHOW)
        #self.capture = cv.VideoCapture("./two_way_4_trip_moveback.mp4")
        #self.capture = cv.VideoCapture("./two_way_4_trip_overmove_time.mp4")
        self.capture.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        self.running = True
        self.capture.set(cv.CAP_PROP_FPS, fps)
        self.on_first_frame = None  # 新增這行，預設為 None

    def run(self):
        frame_count = 0
        if not self.capture.isOpened():
            print(f"[FrameCaptureThread] Failed to open camera {self.camera_index}", flush=True)
            return  # Exit the thread if camera cannot be opened
        print(f"[FrameCaptureThread] Camera {self.camera_index} opened successfully.", flush=True)

        while self.running:
            ret, frame = self.capture.read()
            if not ret:
                print("[FrameCaptureThread] no more frame or can't read.", flush=True)
                break
            frame_count += 1
            if frame_count == 1 and self.on_first_frame is not None:
                self.on_first_frame()  # 呼叫回呼

            self.frame_queue.put(frame)
            if self.video_recording_queue:
                self.video_recording_queue.put(frame)

            time.sleep(0.066)  # 根據需求調整間隔
        self.capture.release()

    def stop(self):
        self.running = False
        #self.capture.release()
        #self.join()   # 等待线程结束

# 新增推理线程
class InferenceThread(threading.Thread):
    def __init__(self, model_path, input_size, keypoint_score_th, bbox_score_th, frame_queue, result_queue):
        super().__init__()
        self.running = True
        self.frame_queue = frame_queue     # 收到原始 frame
        self.result_queue = result_queue   # 推理完後，把結果放這
        
        self.model_path = model_path
        self.input_size = input_size
        self.keypoint_score_th = keypoint_score_th
        self.bbox_score_th = bbox_score_th
        if 'CUDAExecutionProvider' in onnxruntime.get_available_providers():
            self.providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            print("Using CUDAExecutionProvider")
        else:
            self.providers = ['CPUExecutionProvider']
            print("Using CPUExecutionProvider")
        self.onnx_session = onnxruntime.InferenceSession(self.model_path, providers=self.providers)
        self.num_keypoints = 17
        self.kalman_filters = [cv.KalmanFilter(4, 2) for _ in range(self.num_keypoints)]
        # 初始化Kalman Filter参数（确保transitionMatrix和processNoiseCov合理）
        for kf in self.kalman_filters:
            kf.statePost = np.array([0, 0, 0, 0], dtype=np.float32)
            kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                             [0, 1, 0, 0]], np.float32)
            kf.transitionMatrix = np.array([[1,0,1,0],
                                            [0,1,0,1],
                                            [0,0,1,0],
                                            [0,0,0,1]], np.float32)
            kf.processNoiseCov = np.eye(4, dtype=np.float32)*3e-2
            kf.measurementNoiseCov = np.eye(2, dtype=np.float32)*1e-1

        # 新增：记录上次校正的关键点位置
        self.last_calibrated_positions = [None]*self.num_keypoints

    def run_inference(self, onnx_session, input_size, image):
        h, w = image.shape[:2]
        # 1. 预处理：NHWC -> (1, H, W, 3)
        input_image = cv.resize(image, (input_size[1], input_size[0]))
        input_image = cv.cvtColor(input_image, cv.COLOR_BGR2RGB)
        input_tensor = input_image[None, ...].astype(np.float32)

        # 2. 推理
        input_name  = onnx_session.get_inputs()[0].name
        output_name = onnx_session.get_outputs()[0].name
        outputs = onnx_session.run([output_name], {input_name: input_tensor})

        # 3. 拿到 shape (1, N) 或 (1, K, …)，squeeze 掉 batch 维度
        kp = outputs[0].squeeze(0).flatten()  # shape (N,)

        # 4. 读 keypoints 和 scores
        keypoints = []
        scores     = []
        for i in range(self.num_keypoints):
            y_norm = kp[i*3 + 0]
            x_norm = kp[i*3 + 1]
            c      = kp[i*3 + 2]
            px = int(x_norm * w)
            py = int(y_norm * h)
            keypoints.append([px, py])
            scores.append(c)

        # 5. 读 bbox：从 17*3=51 开始
        ymin     = int(kp[51] * h)
        xmin     = int(kp[52] * w)
        ymax     = int(kp[53] * h)
        xmax     = int(kp[54] * w)
        bbox_conf= kp[55]

        # 6. 最终打包
        keypoints_list = [keypoints]
        scores_list    = [scores]
        bbox_list      = [[xmin, ymin, xmax, ymax, float(bbox_conf)]]

        print("KPS:", keypoints_list)
        print("Scores:", scores_list)


        return keypoints_list, scores_list, bbox_list


    def run(self):
        alpha = 0.1  # 加权平均参数，可根据需要调节
        while self.running:
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                keypoints_list, scores_list, bbox_list = self.run_inference(
                    self.onnx_session, self.input_size, frame)
                
                corrected_keypoints = [False] * self.num_keypoints

                for idx, (keypoints, scores) in enumerate(zip(keypoints_list, scores_list)):
                    predicted_keypoints = []
                    for i, (keypoint, score) in enumerate(zip(keypoints, scores)):
                        kf = self.kalman_filters[i]

                        # 初始化KF状态
                        if score > 0.3 and np.all(kf.statePost == 0):
                            kf.statePost = np.array([keypoint[0], keypoint[1], 0, 0], dtype=np.float32)
                            kf.errorCovPost = np.eye(4, dtype=np.float32)*1

                        predicted = kf.predict()

                        if score > self.keypoint_score_th:
                            # 高信度测量，进行校正
                            measurement = np.array([[np.float32(keypoint[0])],
                                                    [np.float32(keypoint[1])]], dtype=np.float32)
                            kf.correct(measurement)
                            corrected_state = kf.statePost
                            px, py = corrected_state[0], corrected_state[1]
                            predicted_keypoints.append((int(px), int(py)))
                            corrected_keypoints[i] = True
                            # 更新last_calibrated_positions
                            self.last_calibrated_positions[i] = (px, py)
                        else:
                            # 无高置信度测量，不进行correct，仅使用预测+加权平均
                            px_pred, py_pred = predicted[0], predicted[1]

                            if self.last_calibrated_positions[i] is not None:
                                # 将predicted与上次校正值加权平均
                                px = px_pred*alpha + self.last_calibrated_positions[i][0]*(1-alpha)
                                py = py_pred*alpha + self.last_calibrated_positions[i][1]*(1-alpha)
                                predicted_keypoints.append((int(px), int(py)))
                            else:
                                # 没有last_calibrated值，只能用predicted
                                predicted_keypoints.append((int(px_pred), int(py_pred)))

                    keypoints_list[idx] = predicted_keypoints

                if len(keypoints_list) > 1:
                    keypoints_list = keypoints_list[:1]
                    scores_list = scores_list[:1]
                    bbox_list   = bbox_list[:1]

                self.result_queue.put((frame, keypoints_list, scores_list, bbox_list))
            else:
                time.sleep(0.066)


    def stop(self):
        self.running = False
        self.join()   # 等待线程结束

class video_controller(object):
    #def __init__(self, ui, ui_sec):
    def __init__(self, ui):
        self.ui = ui

        # (A) 建立 frame_queue 用於「擷取影像」→「推理線程」
        self.frame_queue = Queue()
        # (B) 建立 result_queue 用於「推理線程」→「video_controller」
        self.result_queue = Queue()
        # (C) 建立 result_queue 用於「推理線程」→「video_controller」
        self.record_queue = Queue()

        self.Trans = True  # 修正 draw_debug 裡面用 if self.Trans
        self.rest_touch_start_time = None
        self.rest_time = 0
        self.first_rest_time = 0
        self.rest_time_list = []
        self.add_rest_time = True    # 在start把rest_time加入rest_time_list
        self.record_first_rest_time = False # 在rest把first_rest_time記起
        self.correct_cone_num = 0

        # 平行四邊形上下界設定
        self.right_para_top = None
        self.right_para_bottom = None
        self.left_para_top = None
        self.left_para_bottom = None
        self.middle_para_top = None
        self.middle_para_bottom = None

        # 平行四邊形寬度設定
        self.width = 35

        # 當計算完四個頂點後，儲存於：
        self.right_parallelogram = []  # 內含 4 個 (x, y) 頂點
        self.left_parallelogram = []   # 內含 4 個 (x, y) 頂點
        self.middle_parallelogram = []   # 內含 4 個 (x, y) 頂點

        
        #self.cone_points = []       # 用來存放左錐、右錐、中心
        self.boundary_points = []   # 用來存放左邊界與右邊界
        self.list_trans_points = []
        self.qpixmap_fix_width = 1280  # 16x9 = 1920x1080 = 1280x720 = 800x450
        self.qpixmap_fix_height = 720
        self.current_frame_no = 0
        self.videoplayer_state = "pause"

        self.playcount = 0
        self.case = 0
        self.set = 0                    #第幾趟，一組八趟
        self.trip = 1                   #第幾組，一次四組
        self.maxtrip = 4                #最多幾趟 可選
        self.player_id = 0
        self.mode = 0                   #不干擾向左紀錄為11、不干擾向右紀錄為12、干擾向左紀錄為21、干擾向右紀錄為22 
        self.run_order = 0
        self.run_order_list_in = []
        self.run_order_list_no_in = []
        self.mode_list_in = []          # 紀錄 mode 有干擾 list
        self.mode_list_no_in = []       # 紀錄 mode 無干擾 list
        self.output_text = " "
        self.reaction_time = 0          #刺激物出現到兩肩膀離開邊界刺激物消失時間   
        self.action_goto_time = 0
        self.motor_time = 0
        self.mean_reaction_time_no_in = 0 
        self.mean_motor_time_no_in = 0 
        self.mean_response_time_no_in = 0     # (Reaction Time + Motor Time)
        self.mean_reaction_time_in = 0 
        self.mean_motor_time_in = 0 
        self.mean_response_time_in = 0
        self.stdev_reaction_time_no_in = 0
        self.stdev_motor_time_no_in = 0
        self.stdev_response_time_no_in = 0
        self.stdev_reaction_time_in = 0
        self.stdev_motor_time_in = 0
        self.stdev_response_time_in = 0
        self.orignal_timer = Timer()
        self.ready_timer = Timer()
        self.ready_time = 0
        self.time_start = True
        self.click_count = 0 
        self.cone_number = 0

        self.interfere_num = 0          # 有干擾的趟數
        self.no_interfere_num = 0       # 無干擾的趟數
        self.interfere_correct = 0      # 有干擾的正確度
        self.no_interfere_correct = 0   # 無干擾的正確度

        self.cone_matched = " "
        self.already_stopped = False
        self.show_trip = True           # control shows trip one time when trip begins
        self.trial_outcomes_in = []  # 每一趟的結果，內容可能是 觸摸T、觸摸F、超時、過動
        self.trial_outcomes_no_in = []  # 每一趟的結果，內容可能是 觸摸T、觸摸F、超時、過動
        self.boundary_crossed_flag = False  # 是否曾經越線
        
        # 只紀錄正確的結果 用於計算
        self.reaction_time_list_no_in = []
        self.motor_time_list_no_in = []
        self.response_time_list_no_in = []

        self.reaction_time_list_in = []
        self.motor_time_list_in = []
        self.response_time_list_in = []

        # 記錄所有結果
        self.all_reaction_time_list_no_in = []
        self.all_motor_time_list_no_in = []
        self.all_response_time_list_no_in = []
        self.show_plus_time_no_in = []

        self.all_reaction_time_list_in = []
        self.all_motor_time_list_in = []
        self.all_response_time_list_in = []
        self.show_plus_time_in = []

        self.pattern_list_5 = [">><>>", ">>>>>", "<<><<", "<<<<<"] * 2
        random.shuffle(self.pattern_list_5)

        self.pattern_list_1 = ["<", ">"] * 4
        random.shuffle(self.pattern_list_1)

        self.pattern_list_2 = ["<", ">"] * 4
        #self.pattern_list_2 = ["<", ">" , ">", "<" , ">", "<" , ">", "<"] 

        self.pattern_selected = 0

        self.touch_cone = False
        self.back_center = True
        self.leave_center = False

        self.reaction_time_2_ok = False

        # 實驗總時間
        self.all_exp_start = 0
        self.all_exp_time = 0

        self.parser = argparse.ArgumentParser()
        self.parser.add_argument(
            "--model",
            type=str,
            default='saved_model_192x256/vitpose_1_192_256_3_.onnx',
            #default='../saved_model_192x256/model_float32.onnx',      #for conda
        )
        self.parser.add_argument("--input_size", type=str, default='192,256')
        self.parser.add_argument("--keypoint_score", type=float, default=0.03)
        self.parser.add_argument("--bbox_score_th", type=float, default=0.03)
        self.args = self.parser.parse_args()
        self.model_path = self.args.model
        self.input_size = self.args.input_size.split(',')
        self.input_size = [int(i) for i in self.input_size]
        self.keypoint_score_th = self.args.keypoint_score
        self.bbox_score_th = self.args.bbox_score_th
        # 新增 #
        # 初始化线程
        self.inference_thread = InferenceThread(
            model_path=self.model_path,
            input_size=self.input_size,
            keypoint_score_th=self.keypoint_score_th,
            bbox_score_th=self.bbox_score_th,
            frame_queue=self.frame_queue,
            result_queue=self.result_queue
        )
        self.inference_thread.start()

        # 初始化 VideoRecordingThread
        self.video_recording_thread = None

        # 建立 FrameCaptureThread 時，設定回呼函數
        def first_frame_callback():
            self.ready_timer.stop()

        # 建立 FrameCaptureThread 的時候，傳入錄影隊列 (如果需要)
        self.frame_capture_thread = FrameCaptureThread(
            camera_index=camera_index,
            frame_queue=self.frame_queue,
            video_recording_queue=self.record_queue  # 如果你需要將幀同時放入錄影隊列
        )
        # 將回呼函數設定給 FrameCaptureThread（請確保你在 FrameCaptureThread 裡面也定義了 on_first_frame 屬性）
        self.frame_capture_thread.on_first_frame = first_frame_callback
        self.frame_capture_thread.start()

        self.slot_function()

        # 綁定 UI 上的按鈕事件
        self.ui.start_btn.config(command=self.start)
        self.ui.stop_btn.config(command=self.stop)
        self.ui.reset_btn.config(command=self.reset)
        self.ui.clear_btn.config(command=self.clear_boxes)
        self.ui.export_btn.config(command=self.record)

        self.ui.hide_stimuli()
        self.ui.hide_cross()
        self.ui.hide_countdown()

        self.recorded = False

        self.__update_hint()

        # 定義攝影機延遲時間（單位：秒）
        self.camera_delay = 0.203  # 相機delay時間

        self.last_screenshot_time = 0.0

        self.show_plus_time = 0

        self.ui.root.after(30, self.poll_inference_result)

        # panel bind
        self.ui.panel.bind("<Button-1>", self.on_panel_click)

        # 超時判定
        self.overtime_start = None       # 記錄刺激物消失後開始計時的時間
        self.overtime_triggered = False  # 是否已觸發超時狀態
        self.overtime = 10

        # 座標偵測計時
        self.next_coordinate_check_time = time.time()
        self.start_coordinate_check_timer()

        # 心率帶資料
        self.hr_list = []       # 暫存本次 run 的所有心率值
        self.current_hr = None  # 最新接收到的心率值（若無連線則保持 None）
        self.max_hr_list_no_in = [] 
        self.max_hr_list_in = []
        self.hr_record_segments = []
        
        # 初始化並啟動 BLE 連線模組
        self._hr_connector = PolarH10Connector()
        self._hr_connector.register_callback(self.update_heart_rate)

        # 啟動一條執行緒，裡面跑 asyncio loop
        t = threading.Thread(target=self._ble_thread, daemon=True)
        t.start()
    
    def poll_inference_result(self):
        """每 30ms 檢查一次 result_queue，有結果就抓出來 on_inference_result(...)"""
        while not self.result_queue.empty():
            (frame, keypoints_list, scores_list, bbox_list) = self.result_queue.get()
            self.on_inference_result((frame, keypoints_list, scores_list, bbox_list))

        # 之後再排下一次
        self.ui.root.after(30, self.poll_inference_result)
        
    def start_coordinate_check_timer(self):
        now = time.time()
        if self.videoplayer_state == "pause":
            #print(now, self.next_coordinate_check_time)
            if now >= self.next_coordinate_check_time:
                if not self.frame_queue.empty():
                    self.check_coordinate()
                    self.next_coordinate_check_time = now + 5.0
        self.ui.root.after(30, self.start_coordinate_check_timer)

    def slot_function(self):
        try:
            print("Button was clicked.")
        except Exception as e:
            print(f"An error occurred: {e}")


    def on_inference_result(self, result):
        frame, keypoints_list, scores_list, bbox_list = result
        self.keypoints_list = keypoints_list
        self.scores_list = scores_list
        self.bbox_list = bbox_list

        self.pattern_selected = self.ui.get_selected_pattern()

        # 更新遊戲邏輯
        self.update_game_logic()

        # 绘制结果并显示
        self.__update_points_onscreen(frame)

    def update_game_logic(self):
        if(self.videoplayer_state == "start"):
            
            current_time = self.orignal_timer.get_elapsed_time() - self.camera_delay  # 減去延遲時間
            self.ready_time = self.ready_timer.get_elapsed_time() - self.camera_delay  # 減去延遲時間

            if self.pattern_selected == 5 or self.pattern_selected == 2 or self.pattern_selected == 1:
                pass
            else:
                self.videoplayer_state = "reset"

            # 記rest time    
            self.record_first_rest_time = False
            if self.add_rest_time == False: 
                self.rest_time_list.append(self.rest_time)
                self.add_rest_time = True

            #count down
            if(self.ready_time <=1):
                self.ui.set_instruction_display("")
                self.ui.show_countdown(3)
            elif(self.ready_time < 3 and self.ready_time > 1):
                #self.ui_sec.text_num.setText(str(math.ceil(3 - self.ready_time)))
                cnt = math.ceil(3 - self.ready_time)
                self.ui.show_countdown(cnt)
            else:
                self.ui.hide_countdown()
                self.all_exp_start = time.time()
                # 當第一次進入此區段時，記錄超時起始時間
                if self.overtime_start is None:
                    self.overtime_start = self.orignal_timer.get_elapsed_time()
                
                # 檢查從刺激物消失到現在是否已超過N秒，且手離開中心（self.leave_center 為 True）
                if (self.orignal_timer.get_elapsed_time() - self.overtime_start) >= self.overtime and self.leave_center and not self.overtime_triggered:
                    self.cone_matched = "Overtime"
                    self.overtime_triggered = True
                    self.ui.show_overtime()  # 顯示超時的 X
                    self.ui.hide_stimuli()

                    if self.pattern_selected == 5:
                        # 如果沒碰到才要做額外計算 不然會多算一次
                        if not self.touch_cone:
                            # 干擾與非干擾的判斷
                            if self.mode in [21, 22]:  # 干擾
                                self.interfere_num += 1
                                print("太久")
                            else:  # 無干擾
                                self.no_interfere_num += 1
                                print("太久")
                            
                    elif self.pattern_selected == 1 or self.pattern_selected == 2:
                        # 如果沒碰到才要做額外計算 不然會多算一次
                        if not self.touch_cone:
                            if self.mode in [1, 2]:
                                self.no_interfere_num += 1
                                print("123")


                if self.time_start:
                    self.orignal_timer.stop()
                    self.orignal_timer.start()
                    self.show_plus_time = random.uniform(0.5, 1.5) #500ms to 1500ms
                    self.time_start = False           
            
                ###################顯示控制#######################
                #時間還小於隨機亂數時秀 "+"，隨機亂數來源未定
                if self.orignal_timer.get_elapsed_time() <= self.show_plus_time:
                    self.ui.show_cross()
                #時間大於隨機亂數
                else:
                    self.ui.hide_cross()
                    #受試者還沒離開中心前秀 "><"
                    if not self.leave_center : 
                        if self.pattern_selected == 5:
                            stim_str = self.pattern_list_5[self.set]  # 例如 ">><>>"
                            self.ui.show_stimuli(stim_str)
                            if self.pattern_list_5[self.set] == ">><>>":  #干擾向左
                                self.mode = 21
                                self.correct_cone_num = 0
                            elif self.pattern_list_5[self.set] == ">>>>>":#不干擾向右
                                self.mode = 12
                                self.correct_cone_num = 1
                            elif self.pattern_list_5[self.set] == "<<><<":#干擾向右
                                self.mode = 22
                                self.correct_cone_num = 1
                            elif self.pattern_list_5[self.set] == "<<<<<":#不干擾向左
                                self.mode = 11
                                self.correct_cone_num = 0
                        elif self.pattern_selected == 1:
                            stim_str = self.pattern_list_1[self.set]  # 例如 "<"
                            self.ui.show_stimuli(stim_str)
                            if self.pattern_list_1[self.set] == "<":  #向左
                                self.mode = 1
                                self.correct_cone_num = 0
                            elif self.pattern_list_1[self.set] == ">":#向右
                                self.mode = 2
                                self.correct_cone_num = 1
                        elif self.pattern_selected == 2:
                            stim_str = self.pattern_list_2[self.set]  # 例如 "<"
                            self.ui.show_stimuli(stim_str)
                            if self.pattern_list_2[self.set] == "<":  #向左
                                self.mode = 1
                                self.correct_cone_num = 0
                            elif self.pattern_list_2[self.set] == ">":#向右
                                self.mode = 2
                                self.correct_cone_num = 1
                        else:
                            self.videoplayer_state = "reset"
                    #受試者離開中心後
                    else:
                        self.ui.hide_stimuli()

                    # 這裡可插入「每個 frame 都檢查一次」的動作
                    self.check_boundary_cross()

                    # ========== 1) 左手偵測左邊的錐 (i=0) ==========
                    if len(self.keypoints_list[0]) > 9 and not self.overtime_triggered:
                        left_wrist_x, left_wrist_y = self.keypoints_list[0][9]
                        
                        # 確定有偵測到左手腕（非 0,0）
                        if not (left_wrist_x == 0 and left_wrist_y == 0):
                            # 檢查左手腕是否在 "右平行四邊形" 內
                            if len(self.right_parallelogram) == 4:
                                pts_left = np.array(self.right_parallelogram, dtype=np.int32)
                                dist_left = cv.pointPolygonTest(pts_left, (left_wrist_x, left_wrist_y), False)
                                if dist_left >= 0:
                                    # 代表摸到「左框框」
                                    # 只在尚未 touch_cone 時才觸發一次
                                    if not self.touch_cone:
                                        self.action_goto_time = (self.orignal_timer.get_elapsed_time() 
                                                                - self.reaction_time 
                                                                - self.show_plus_time)
                                        
                                        self.cone_number = 0  # 左邊角錐
                                        self.touch_cone = True
                                        self.leave_center = True

                                        # 檢查刺激物類型（pattern_selected）與正確性
                                        if self.pattern_selected == 5:
                                            # 干擾與非干擾的判斷
                                            if self.mode in [21, 22]:  # 干擾
                                                self.interfere_num += 1
                                                if self.cone_number == self.correct_cone_num:  # 干擾正確
                                                    if self.boundary_crossed_flag:
                                                        self.cone_matched = "Exceed"
                                                        print("超過")
                                                    else:
                                                        self.cone_matched = "Correct"
                                                        print("正確")
                                                    #self.interfere_correct += 1
                                                else:
                                                    self.cone_matched = "Misstep"  # 干擾錯誤
                                                    print("錯誤")
                                            else:  # 無干擾
                                                self.no_interfere_num += 1
                                                if self.cone_number == self.correct_cone_num:
                                                    if self.boundary_crossed_flag:
                                                        self.cone_matched = "Exceed"
                                                        print("超過")
                                                    else:
                                                        self.cone_matched = "Correct"
                                                        print("正確")
                                                    #self.no_interfere_correct += 1
                                                else:
                                                    self.cone_matched = "Misstep"
                                                    print("錯誤")
                                        elif self.pattern_selected == 1 or self.pattern_selected == 2:
                                            # 檢查摸到的角錐是否錯誤
                                            if self.mode in [1, 2]:
                                                if self.cone_number == self.correct_cone_num: 
                                                    if self.boundary_crossed_flag:
                                                        self.cone_matched = "Exceed"
                                                        self.no_interfere_num += 1
                                                        print("124")
                                                    else:
                                                        self.cone_matched = "Correct"
                                                        self.no_interfere_num += 1
                                                        print("125")
                                                    #self.no_interfere_correct += 1
                                                else:
                                                    self.cone_matched = "Misstep"
                                                    self.no_interfere_num += 1
                                                    print("126")

                    # ========== 2) 右手偵測右邊的錐 (i=1) ==========
                    if len(self.keypoints_list[0]) > 10 and not self.overtime_triggered:
                        right_wrist_x, right_wrist_y = self.keypoints_list[0][10]
                        
                        # 確定有偵測到右手腕（非 0,0）
                        if not (right_wrist_x == 0 and right_wrist_y == 0):
                            # 檢查右手腕是否在 "左平行四邊形" 內
                            if len(self.left_parallelogram) == 4:
                                pts_right = np.array(self.left_parallelogram, dtype=np.int32)
                                dist_right = cv.pointPolygonTest(pts_right, (right_wrist_x, right_wrist_y), False)
                                if dist_right >= 0:
                                    # 代表摸到「右框框」
                                    if not self.touch_cone:
                                        self.action_goto_time = (self.orignal_timer.get_elapsed_time() 
                                                                - self.reaction_time 
                                                                - self.show_plus_time)
                                        self.cone_number = 1  # 右邊角錐
                                        self.touch_cone = True
                                        self.leave_center = True

                                        # 檢查刺激物類型（pattern_selected）與正確性
                                        if self.pattern_selected == 5:
                                            # 干擾與非干擾的判斷
                                            if self.mode in [21, 22]:  # 干擾
                                                self.interfere_num += 1
                                                if self.cone_number == self.correct_cone_num:  # 干擾正確
                                                    if self.boundary_crossed_flag:
                                                        self.cone_matched = "Exceed"
                                                        print("超過")
                                                    else:
                                                        self.cone_matched = "Correct"
                                                        print("正確")
                                                    #self.interfere_correct += 1
                                                else:
                                                    self.cone_matched = "Misstep"  # 干擾錯誤
                                                    print("錯誤")
                                            else:  # 無干擾
                                                self.no_interfere_num += 1
                                                if self.cone_number == self.correct_cone_num:
                                                    if self.boundary_crossed_flag:
                                                        self.cone_matched = "Exceed"
                                                        print("超過")
                                                    else:
                                                        self.cone_matched = "Correct"
                                                        print("正確")
                                                    #self.no_interfere_correct += 1
                                                else:
                                                    self.cone_matched = "Misstep"
                                                    print("錯誤")
                                        elif self.pattern_selected == 1 or self.pattern_selected == 2:
                                            if self.mode in [1, 2]:
                                                if self.cone_number == self.correct_cone_num: 
                                                    if self.boundary_crossed_flag:
                                                        self.cone_matched = "Exceed"
                                                        self.no_interfere_num += 1
                                                        print("124")
                                                    else:
                                                        self.cone_matched = "Correct"
                                                        self.no_interfere_num += 1
                                                        print("125")
                                                    #self.no_interfere_correct += 1
                                                else:
                                                    self.cone_matched = "Misstep"
                                                    self.no_interfere_num += 1
                                                    print("126")


                    # ========== 3) 中心角錐判斷 (保持原狀) ==========
                    #   - 因為回到中心可能用左手或右手去碰，所以這邊一樣都要判斷。
                    #   - 只要有偵測到 touch_cone == True 並且 "任何一隻手" 回到中間，就當作完成一次。
                    for j in [10]:
                        if len(self.keypoints_list[0]) > j:
                            # 抓取左右手腕的座標
                            right_wrist = self.keypoints_list[0][10]
                            left_wrist = self.keypoints_list[0][9]

                            # 如果有任何一隻手沒被偵測到，就不判定
                            if right_wrist == (0, 0) or left_wrist == (0, 0):
                                pass  # 跳過此次判斷
                            else:
                                if (self.touch_cone or self.overtime_triggered) and self.middle_parallelogram is not None:
                                    pts_center = np.array(self.middle_parallelogram, dtype=np.int32)

                                    # 雙手都在中心框內
                                    in_center_right = cv.pointPolygonTest(pts_center, right_wrist, False) >= 0
                                    in_center_left = cv.pointPolygonTest(pts_center, left_wrist, False) >= 0

                                    if in_center_right and in_center_left:
                                        self.back_center = True
                                        if self.leave_center or self.overtime_triggered:
                                            self.output_text += (f"\nTrip.{self.trip}, No.{self.set} : "
                                                                f"Mode is {self.mode}, Reaction time  is  {self.reaction_time:.3f} s \n")
                                            action_back_time = (self.orignal_timer.get_elapsed_time()
                                                                - self.action_goto_time
                                                                - self.reaction_time
                                                                - self.show_plus_time)
                                            self.motor_time = self.action_goto_time + action_back_time
                                            response_time = self.motor_time + self.reaction_time

                                            self.time_start = True

                                            if self.hr_list:  # 有心率資料才印出
                                                max_hr = max(self.hr_list)
                                                if self.mode in [1, 2, 11, 12]: # 無干擾
                                                    self.max_hr_list_no_in.append(max_hr)
                                                elif self.mode in [21, 22]:   # 干擾
                                                    self.max_hr_list_in.append(max_hr)
                                                self.hr_record_segments.append(self.hr_list.copy())
                                                print(f"本次折返跑最高心率：{max_hr} bpm")
                                                # 清空 list，為下一趟 run 做準備
                                                self.hr_list.clear()


                                            # 如果是正確碰錐才計算時間到 in / no_in list
                                            if self.cone_matched == "Correct":
                                                if self.mode in [21, 22]:   # 干擾
                                                    self.reaction_time_list_in.append(self.reaction_time)
                                                    self.motor_time_list_in.append(self.motor_time)
                                                    self.response_time_list_in.append(response_time)
                                                    self.interfere_correct += 1
                                                    self.all_reaction_time_list_in.append(self.reaction_time)
                                                    self.all_motor_time_list_in.append(self.motor_time)
                                                    self.all_response_time_list_in.append(response_time)
                                                    self.show_plus_time_in.append(self.show_plus_time)
                                                    trial_result_in = "Correct"
                                                    self.trial_outcomes_in.append(trial_result_in)
                                                    self.mode_list_in.append(self.mode)
                                                    self.run_order_list_in.append(self.run_order)
                                                elif self.mode in [11, 12]: # 無干擾
                                                    self.reaction_time_list_no_in.append(self.reaction_time)
                                                    self.motor_time_list_no_in.append(self.motor_time)
                                                    self.response_time_list_no_in.append(response_time)
                                                    self.no_interfere_correct += 1
                                                    self.all_reaction_time_list_no_in.append(self.reaction_time)
                                                    self.all_motor_time_list_no_in.append(self.motor_time)
                                                    self.all_response_time_list_no_in.append(response_time)
                                                    self.show_plus_time_no_in.append(self.show_plus_time)
                                                    trial_result_no_in = "Correct"
                                                    self.trial_outcomes_no_in.append(trial_result_no_in)
                                                    self.mode_list_no_in.append(self.mode)
                                                    self.run_order_list_no_in.append(self.run_order)
                                                elif self.mode in [1, 2]:   # 單 < 或 >
                                                    self.reaction_time_list_no_in.append(self.reaction_time)
                                                    self.motor_time_list_no_in.append(self.motor_time)
                                                    self.response_time_list_no_in.append(response_time)
                                                    self.no_interfere_correct += 1
                                                    self.all_reaction_time_list_no_in.append(self.reaction_time)
                                                    self.all_motor_time_list_no_in.append(self.motor_time)
                                                    self.all_response_time_list_no_in.append(response_time)
                                                    self.show_plus_time_no_in.append(self.show_plus_time)
                                                    trial_result_no_in = "Correct"
                                                    self.trial_outcomes_no_in.append(trial_result_no_in)
                                                    self.mode_list_no_in.append(self.mode)
                                                    self.run_order_list_no_in.append(self.run_order)
                                            elif self.cone_matched == "Exceed":
                                                if self.mode in [21, 22]:   # 干擾
                                                    self.all_reaction_time_list_in.append(self.reaction_time)
                                                    self.all_motor_time_list_in.append(self.motor_time)
                                                    self.all_response_time_list_in.append(response_time)
                                                    self.show_plus_time_in.append(self.show_plus_time)
                                                    trial_result_in = "Exceed"
                                                    self.trial_outcomes_in.append(trial_result_in)
                                                    self.mode_list_in.append(self.mode)
                                                    self.run_order_list_in.append(self.run_order)
                                                elif self.mode in [11, 12]: # 無干擾
                                                    self.all_reaction_time_list_no_in.append(self.reaction_time)
                                                    self.all_motor_time_list_no_in.append(self.motor_time)
                                                    self.all_response_time_list_no_in.append(response_time)
                                                    self.show_plus_time_no_in.append(self.show_plus_time)
                                                    trial_result_no_in = "Exceed"
                                                    self.trial_outcomes_no_in.append(trial_result_no_in)
                                                    self.mode_list_no_in.append(self.mode)
                                                    self.run_order_list_no_in.append(self.run_order)
                                                elif self.mode in [1, 2]:   # 單 < 或 >
                                                    self.all_reaction_time_list_no_in.append(self.reaction_time)
                                                    self.all_motor_time_list_no_in.append(self.motor_time)
                                                    self.all_response_time_list_no_in.append(response_time)
                                                    self.show_plus_time_no_in.append(self.show_plus_time)
                                                    trial_result_no_in = "Exceed"
                                                    self.trial_outcomes_no_in.append(trial_result_no_in)
                                                    self.mode_list_no_in.append(self.mode)
                                                    self.run_order_list_no_in.append(self.run_order)
                                            elif self.cone_matched == "Misstep":
                                                if self.mode in [21, 22]:   # 干擾
                                                    self.all_reaction_time_list_in.append(self.reaction_time)
                                                    self.all_motor_time_list_in.append(self.motor_time)
                                                    self.all_response_time_list_in.append(response_time)
                                                    self.show_plus_time_in.append(self.show_plus_time)
                                                    trial_result_in = "Misstep"
                                                    self.trial_outcomes_in.append(trial_result_in)
                                                    self.mode_list_in.append(self.mode)
                                                    self.run_order_list_in.append(self.run_order)
                                                elif self.mode in [11, 12]: # 無干擾
                                                    self.all_reaction_time_list_no_in.append(self.reaction_time)
                                                    self.all_motor_time_list_no_in.append(self.motor_time)
                                                    self.all_response_time_list_no_in.append(response_time)
                                                    self.show_plus_time_no_in.append(self.show_plus_time)
                                                    trial_result_no_in = "Misstep"
                                                    self.trial_outcomes_no_in.append(trial_result_no_in)
                                                    self.mode_list_no_in.append(self.mode)
                                                    self.run_order_list_no_in.append(self.run_order)
                                                elif self.mode in [1, 2]:   # 單 < 或 >
                                                    self.all_reaction_time_list_no_in.append(self.reaction_time)
                                                    self.all_motor_time_list_no_in.append(self.motor_time)
                                                    self.all_response_time_list_no_in.append(response_time)
                                                    self.show_plus_time_no_in.append(self.show_plus_time)
                                                    trial_result_no_in = "Misstep"
                                                    self.trial_outcomes_no_in.append(trial_result_no_in)
                                                    self.mode_list_no_in.append(self.mode)
                                                    self.run_order_list_no_in.append(self.run_order)
                                            elif self.cone_matched == "Overtime":
                                                if self.mode in [21, 22]:   # 干擾
                                                    self.all_reaction_time_list_in.append(self.reaction_time)
                                                    self.all_motor_time_list_in.append(0)
                                                    self.all_response_time_list_in.append(self.reaction_time)
                                                    self.show_plus_time_in.append(self.show_plus_time)
                                                    trial_result_in = "Overtime"
                                                    self.trial_outcomes_in.append(trial_result_in)
                                                    self.mode_list_in.append(self.mode)
                                                    self.run_order_list_in.append(self.run_order)
                                                elif self.mode in [11, 12]: # 無干擾
                                                    self.all_reaction_time_list_no_in.append(self.reaction_time)
                                                    self.all_motor_time_list_no_in.append(0)
                                                    self.all_response_time_list_no_in.append(self.reaction_time)
                                                    self.show_plus_time_no_in.append(self.show_plus_time)
                                                    trial_result_no_in = "Overtime"
                                                    self.trial_outcomes_no_in.append(trial_result_no_in)
                                                    self.mode_list_no_in.append(self.mode)
                                                    self.run_order_list_no_in.append(self.run_order)
                                                elif self.mode in [1, 2]:   # 單 < 或 >
                                                    self.all_reaction_time_list_no_in.append(self.reaction_time)
                                                    self.all_motor_time_list_no_in.append(0)
                                                    self.all_response_time_list_no_in.append(self.reaction_time)
                                                    self.show_plus_time_no_in.append(self.show_plus_time)
                                                    trial_result_no_in = "Overtime"
                                                    self.trial_outcomes_no_in.append(trial_result_no_in)
                                                    self.mode_list_no_in.append(self.mode)
                                                    self.run_order_list_no_in.append(self.run_order)


                                            # 若是超時情況，當右手回到中心後隱藏超時UI
                                            if self.overtime_triggered:
                                                self.ui.hide_overtime()
                                                self.output_text += f"       Trial timeout: Overtime\n"
                                                self.ui.update_log_display(self.output_text)
                                
                                            else: 
                                                # 輸出文字
                                                cone_name = "left" if self.cone_number == 0 else "right"
                                                self.output_text += (f"       Touch Cone {cone_name} "
                                                                    f"(Reaction time {self.reaction_time:.3f} s, "
                                                                    f"AG time {self.action_goto_time:.3f} s, "
                                                                    f"AB time {action_back_time:.3f} s, "
                                                                    f"Motor time {self.motor_time:.3f} s)\n")
                                                self.output_text += (f"       Response time {response_time:.3f} s "
                                                                    f"{self.cone_matched}\n")

                                                self.ui.update_log_display(self.output_text)

                                            # 最後重置 boundary_crossed_flag 為 False，供下一趟使用
                                            self.boundary_crossed_flag = False
                                            
                                            # 判斷是否已經8趟 or 小於最大trip
                                            if self.set >= 8:
                                                if self.trip < self.maxtrip:
                                                    self.videoplayer_state = "rest"
                                                    self.ui.show_rest()
                                                    self.ui.hide_stimuli
                                                else:
                                                    self.all_exp_time = time.time()
                                                    self.videoplayer_state = "stop"

                                            # 重置回中心後的狀態
                                            self.leave_center = False

                                            # 重新計算是否超時
                                            self.overtime_start = None
                                            self.overtime_triggered = False
                                            
                                            # 每趟重新開始計時
                                            self.reaction_time = 0
                                            self.action_goto_time = 0

                                            self.reaction_time_2_ok = False

                            # 如果已經回到中心，再離開時就算下一趟 (保持原先邏輯)
                            if self.back_center and self.middle_parallelogram is not None:
                                pts_center = np.array(self.middle_parallelogram, dtype=np.int32)

                                if len(self.keypoints_list[0]) > 10:
                                    right_wrist = self.keypoints_list[0][10]
                                    left_wrist = self.keypoints_list[0][9]

                                    if right_wrist != (0, 0) and left_wrist != (0, 0):
                                        out_center_right = cv.pointPolygonTest(pts_center, right_wrist, False) < 0
                                        out_center_left = cv.pointPolygonTest(pts_center, left_wrist, False) < 0

                                        # 如果雙手都離開中心區域
                                        if out_center_right and out_center_left:
                                            self.touch_cone = False
                                            self.back_center = False
                                            self.leave_center = True
                                            self.overtime_start = None
                                            self.overtime_triggered = False
                                            self.run_order += 1
                                            self.set += 1
                                            self.ui.update_log_display(self.output_text)


        if self.videoplayer_state == "rest":
            """
            休息狀態：您在新程式碼中寫著：if 碰觸中央五秒: self.videoplayer_state = "start" (並 trip += 1)
            這裡的實作是：只要手壓住中心 5 秒就算休息完成
            """
            if self.record_first_rest_time == False:
                self.first_rest_time = time.time()
                self.record_first_rest_time = True

            self.rest_time = time.time() - self.first_rest_time
            self.add_rest_time = False

            # 首先檢查手是否在中心
            # (假設繼續用 right wrist for example)
            if len(self.keypoints_list) > 0 and len(self.keypoints_list[0]) > 10:
                right_wrist_x, right_wrist_y = self.keypoints_list[0][10]
                left_wrist_x, left_wrist_y = self.keypoints_list[0][9]
                # 檢查是否定義了中間平行四邊形，並利用 pointPolygonTest 判斷點是否在其中
                if self.middle_parallelogram is not None and len(self.middle_parallelogram) == 4:
                    pts_center = np.array(self.middle_parallelogram, dtype=np.int32)
                    if (cv.pointPolygonTest(pts_center, (right_wrist_x, right_wrist_y), False) >= 0):  # 開始或持續計時
                        # 手在中心內，開始或持續計時
                        if self.rest_touch_start_time is None:
                            self.rest_touch_start_time = time.time()
                        else:
                            # 若超過五秒
                            if time.time() - self.rest_touch_start_time >= 5:
                                # 休息結束
                                self.trip += 1
                                random.shuffle(self.pattern_list_5)
                                random.shuffle(self.pattern_list_1)
                                self.set = 0
                                self.reaction_time = 0
                                self.action_goto_time = 0
                                self.motor_time = 0
                                self.cone_number = 0
                                self.cone_matched = " "
                                self.show_trip = True
                                self.touch_cone = False
                                self.back_center = True
                                self.leave_center = False
                                self.time_start = True
                                self.videoplayer_state = "start"
                                self.rest_touch_start_time = None
                                self.ui.hide_rest()
                    else:
                        # 離開中心就重置
                        self.rest_touch_start_time = None

        if self.videoplayer_state == "stop":                
            if not self.already_stopped:
                #ui_sec顯示結束
                #num_list = "FINISH!!"
                #self.ui_sec.text_num.setText(num_list)
                self.ui.set_instruction_display("FINISH!!")
                self.total_reaction_time_no_in = sum(self.reaction_time_list_no_in)
                self.total_motor_time_no_in = sum(self.motor_time_list_no_in)
                self.total_reaction_time_in = sum(self.reaction_time_list_in)
                self.total_motor_time_in = sum(self.motor_time_list_in)
                self.player_id = self.ui.get_selected_player_id()
                self.selected_stage = self.ui.get_selected_test_stage()
                #計算各種資料
                if self.pattern_selected == 5:
                    if (len(self.reaction_time_list_in) > 0) and (len(self.reaction_time_list_no_in) > 0):
                        self.mean_reaction_time_no_in = sum(self.reaction_time_list_no_in) / len(self.reaction_time_list_no_in)
                        self.mean_motor_time_no_in = sum(self.motor_time_list_no_in) / len(self.motor_time_list_no_in)
                        self.mean_response_time_no_in = sum(self.response_time_list_no_in) / len(self.response_time_list_no_in)
                        self.stdev_reaction_time_no_in = np.std(self.reaction_time_list_no_in, ddof = 0) # ddof = 0 代表母體標準差
                        self.stdev_motor_time_no_in = np.std(self.motor_time_list_no_in, ddof = 0)
                        self.stdev_response_time_no_in = np.std(self.response_time_list_no_in, ddof = 0)

                        self.mean_reaction_time_in = sum(self.reaction_time_list_in) / len(self.reaction_time_list_in)
                        self.mean_motor_time_in = sum(self.motor_time_list_in) / len(self.motor_time_list_in)
                        self.mean_response_time_in = sum(self.response_time_list_in) / len(self.response_time_list_in)
                        self.stdev_reaction_time_in = np.std(self.reaction_time_list_in, ddof = 0) # ddof = 0 代表母體標準差
                        self.stdev_motor_time_in = np.std(self.motor_time_list_in, ddof = 0)
                        self.stdev_response_time_in = np.std(self.response_time_list_in, ddof = 0)

                        # step3: self.output_text += 
                        self.output_text+=f"\nResult:"
                        self.output_text+=f"\nPlayer ID：{self.player_id}     pretest or posttest：{self.selected_stage}"
                        self.output_text+=f"\nCongruent (No inference):"
                        self.output_text+=f"\n  Mean reaction time: {(self.mean_reaction_time_no_in):.3f} s"
                        self.output_text+=f"\n  Mean motor time: {(self.mean_motor_time_no_in):.3f} s"
                        self.output_text+=f"\n  Mean response time: {(self.mean_response_time_no_in):.3f} s"
                        self.output_text+=f"\n  Stdev reaction time: {(self.stdev_reaction_time_no_in):.3f} s"
                        self.output_text+=f"\n  Stdev motor time: {(self.stdev_motor_time_no_in):.3f} s"
                        self.output_text+=f"\n  Stdev response time: {(self.stdev_response_time_no_in):.3f} s"
                        self.output_text+=f"\nIncongruent (Inference):"
                        self.output_text+=f"\n  Mean reaction time: {(self.mean_reaction_time_in):.3f} s"
                        self.output_text+=f"\n  Mean motor time: {(self.mean_motor_time_in):.3f} s"
                        self.output_text+=f"\n  Mean response time: {(self.mean_response_time_in):.3f} s"
                        self.output_text+=f"\n  Stdev reaction time: {(self.stdev_reaction_time_in):.3f} s"
                        self.output_text+=f"\n  Stdev motor time: {(self.stdev_motor_time_in):.3f} s"
                        self.output_text+=f"\n  Stdev response time: {(self.stdev_response_time_in):.3f} s"

                        if self.interfere_num == 0: self.interfere_accuracy = 0
                        else: self.interfere_accuracy = self.interfere_correct / self.interfere_num * 100
                        if self.no_interfere_num == 0: self.no_interfere_accuracy = 0
                        else: self.no_interfere_accuracy = self.no_interfere_correct / self.no_interfere_num * 100
                        self.output_text+=f"\nInterfere Accuracy : {(self.interfere_accuracy):.3f} %"
                        self.output_text+=f"\nNo Interfere Accuracy : {(self.no_interfere_accuracy):.3f} %"
                    else:
                        self.output_text+=f"\nRun too less time"
                elif self.pattern_selected == 1 or self.pattern_selected == 2:
                    if len(self.reaction_time_list_no_in) > 0:
                        self.mean_reaction_time_no_in = sum(self.reaction_time_list_no_in) / len(self.reaction_time_list_no_in)
                        self.mean_motor_time_no_in = sum(self.motor_time_list_no_in) / len(self.motor_time_list_no_in)
                        self.mean_response_time_no_in = sum(self.response_time_list_no_in) / len(self.response_time_list_no_in)
                        self.stdev_reaction_time_no_in = np.std(self.reaction_time_list_no_in, ddof = 0) # ddof = 0 代表母體標準差
                        self.stdev_motor_time_no_in = np.std(self.motor_time_list_no_in, ddof = 0)
                        self.stdev_response_time_no_in = np.std(self.response_time_list_no_in, ddof = 0)

                        self.output_text+=f"\nResult:"
                        self.output_text+=f"\nPlayer ID：{self.player_id}     pretest or posttest：{self.selected_stage}"
                        self.output_text+=f"\n  Mean reaction time: {(self.mean_reaction_time_no_in):.3f} s"
                        self.output_text+=f"\n  Mean motor time: {(self.mean_motor_time_no_in):.3f} s"
                        self.output_text+=f"\n  Mean response time: {(self.mean_response_time_no_in):.3f} s"
                        self.output_text+=f"\n  Stdev reaction time: {(self.stdev_reaction_time_no_in):.3f} s"
                        self.output_text+=f"\n  Stdev motor time: {(self.stdev_motor_time_no_in):.3f} s"
                        self.output_text+=f"\n  Stdev response time: {(self.stdev_response_time_no_in):.3f} s"

                        self.no_interfere_accuracy = self.no_interfere_correct / self.no_interfere_num * 100
                        self.output_text+=f"\nAccuracy : {(self.no_interfere_accuracy):.3f} %"
                    else:
                        self.output_text+=f"\nRun too less time"
                else:
                    self.videoplayer_state = "reset"


                self.ui.update_log_display(self.output_text)
                self.already_stopped = True
                self.orignal_timer.stop()

        if(self.videoplayer_state == "reset"):
            self.ui.hide_stimuli()
            self.ui.hide_cross()
            self.ui.hide_countdown()
            self.reset_time()
            self.videoplayer_state = "pause"


    def __update_points_onscreen(self, frame):
        """直接把骨架和角錐都畫在 frame 上"""
        current_time = self.orignal_timer.get_elapsed_time()

        #=== [1] 在 frame 上畫骨架 ===
        self.draw_debug(
            frame,  # 改成直接把骨架畫在 frame
            self.keypoint_score_th,
            self.keypoints_list,
            self.scores_list,
            self.bbox_score_th,
            self.bbox_list,
        )

        #=== [2] 在 frame 上畫角錐平行四邊形框 + 文字 ===
        # 畫右平行四邊形
        if len(self.right_parallelogram) == 4:
            pts = np.array(self.right_parallelogram, dtype=np.int32)
            pts = pts.reshape((-1,1,2))
            cv.polylines(frame, [pts], isClosed=True, color=(0,255,255), thickness=2)

        # 畫左平行四邊形
        if len(self.left_parallelogram) == 4:
            pts = np.array(self.left_parallelogram, dtype=np.int32)
            pts = pts.reshape((-1,1,2))
            cv.polylines(frame, [pts], isClosed=True, color=(255,255,0), thickness=2)
        
        # 畫中平行四邊形
        if len(self.middle_parallelogram) == 4:
            pts = np.array(self.middle_parallelogram, dtype=np.int32)
            pts = pts.reshape((-1,1,2))
            cv.polylines(frame, [pts], isClosed=True, color=(255,255,0), thickness=2)

        #=== [3] 畫左右邊界線（根據 boundary_points 的 x 座標）===
        # 假設第一個點為左邊界，第二個為右邊界
        if len(self.boundary_points) >= 1:
            left_boundary_x = int(self.boundary_points[0][0])
            cv.line(frame, (left_boundary_x, 0), (left_boundary_x, frame.shape[0]), (0, 255, 255), 2)
            cv.putText(frame, "Left Boundary", (left_boundary_x+5, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        if len(self.boundary_points) >= 2:
            right_boundary_x = int(self.boundary_points[1][0])
            cv.line(frame, (right_boundary_x, 0), (right_boundary_x, frame.shape[0]), (0, 255, 255), 2)
            cv.putText(frame, "Right Boundary", (right_boundary_x+5, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    

        #=== [4] 在 frame 上畫一些字 (時間等) ===
        cv.putText(frame,
                f"Current Time: {current_time:.3f} s",
                (5, 50), 
                cv.FONT_HERSHEY_SIMPLEX, 
                1.5, 
                (0, 0, 255), 2, 
                cv.LINE_AA)

        #=== [5] frame(BGR) -> RGB -> PIL -> update_panel ===
        frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        self.ui.update_panel(pil_img)

    def draw_debug(
        self,
        debug_image,
        keypoint_score_th,
        keypoints_list,
        scores_list,
        bbox_score_th,
        bbox_list,
    ):
        connect_list = [
            [0, 1, (255, 0, 0)],   # nose → left eye
            [0, 2, (0, 0, 255)],   # nose → right eye
            [1, 3, (255, 0, 0)],   # left eye → left ear
            [2, 4, (0, 0, 255)],   # right eye → right ear
            [0, 5, (255, 0, 0)],   # nose → left shoulder
            [0, 6, (0, 0, 255)],   # nose → right shoulder
            [5, 6, (0, 255, 0)],   # left shoulder → right shoulder
            [5, 7, (255, 0, 0)],   # left shoulder → left elbow
            [7, 9, (255, 0, 0)],   # left elbow → left wrist
            [6, 8, (0, 0, 255)],   # right shoulder → right elbow
            [8, 10, (0, 0, 255)],  # right elbow → right wrist
            [11, 12, (0, 255, 0)], # left hip → right hip
            [5, 11, (255, 0, 0)],  # left shoulder → left hip
            [11, 13, (255, 0, 0)], # left hip → left knee
            [13, 15, (255, 0, 0)], # left knee → left ankle
            [6, 12, (0, 0, 255)],  # right shoulder → right hip
            [12, 14, (0, 0, 255)], # right hip → right knee
            [14, 16, (0, 0, 255)], # right knee → right ankle
        ]

        for kpts, scrs in zip(keypoints_list, scores_list):
            # Draw skeleton
            for (i1, i2, color) in connect_list:
                if i1 < len(kpts) and i2 < len(kpts):
                    pt1 = kpts[i1]
                    pt2 = kpts[i2]
                    # 兩個點坐標都不能是 (0,0)，也要檢查分數 scrs[i1]、scrs[i2] 大於門檻
                    if pt1 != (0,0) and pt2 != (0,0):
                        score1 = scrs[i1]
                        score2 = scrs[i2]
                        if score1 > keypoint_score_th or score2 > keypoint_score_th:
                            cv.line(debug_image, pt1, pt2, color, 2)

            # Draw keypoints
            for (xy, score) in zip(kpts, scrs):
                if xy != (0,0) and score > keypoint_score_th:
                    cv.circle(debug_image, xy, 3, (0, 255, 0), -1)

        # Draw bbox
        for bbox in bbox_list:
            if bbox[4] > bbox_score_th:
                cv.rectangle(debug_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                             (0, 255, 0), 2)
    
    def reset_time(self):
        # 停止並嘗試等待各線程（帶 timeout，避免死鎖）
        #try:
        #    if self.frame_capture_thread is not None:
        #        self.frame_capture_thread.stop()
        #        self.frame_capture_thread.join(timeout=2)
        #        print("[video_controller] Stopped frame_capture_thread.")
        #except Exception as e:
        #    print("Error stopping frame_capture_thread:", e)
        try:
            if self.inference_thread is not None:
                self.inference_thread.stop()
                self.inference_thread.join(timeout=2)
                print("[video_controller] Stopped inference_thread.")
        except Exception as e:
            print("Error stopping inference_thread:", e)
        try:
            if self.video_recording_thread is not None:
                self.video_recording_thread.stop()
                self.video_recording_thread.join(timeout=2)
                print("[video_controller] Stopped video_recording_thread.")
        except Exception as e:
            print("Error stopping video_recording_thread:", e)
        
        # --- 重新建立 queue ---
        #self.frame_queue = Queue()
        #self.result_queue = Queue()

        # --- 重置所有狀態變數 ---
        self.Trans = True
        self.rest_touch_start_time = None
        self.rest_time = 0
        self.first_rest_time = 0
        self.rest_time_list = []
        self.add_rest_time = True
        self.record_first_rest_time = False
        self.correct_cone_num = 0

        # 平行四邊形上下界設定
        self.right_para_top = None
        self.right_para_bottom = None
        self.left_para_top = None
        self.left_para_bottom = None
        self.middle_para_top = None
        self.middle_para_bottom = None

        # 平行四邊形寬度設定
        self.width = 35

        # 當計算完四個頂點後，儲存於：
        self.right_parallelogram = []  # 內含 4 個 (x, y) 頂點
        self.left_parallelogram = []   # 內含 4 個 (x, y) 頂點
        self.middle_parallelogram = [] # 內含 4 個 (x, y) 頂點
        
        #self.cone_points = []       # 用來存放左錐、右錐、中心
        self.boundary_points = []   # 用來存放左邊界與右邊界
        self.list_trans_points = []
        self.current_frame_no = 0
        self.videoplayer_state = "pause"

        self.playcount = 0
        self.case = 0
        self.set = 0                   # 第幾趟，一組八趟
        self.trip = 1                  # 第幾組，一次四組
        self.maxtrip = 4
        self.player_id = 0
        self.mode = 0                  # 模式： 11,12,21,22
        self.run_order = 0
        self.run_order_list_in = []
        self.run_order_list_no_in = []
        self.mode_list_in = []         # 紀錄 mode 有干擾 list
        self.mode_list_no_in = []      # 紀錄 mode 無干擾 list
        self.output_text = " "
        self.reaction_time = 0         # 刺激物出現到兩肩膀離開邊界的時間
        self.action_goto_time = 0
        self.motor_time = 0
        self.mean_reaction_time_no_in = 0 
        self.mean_motor_time_no_in = 0 
        self.mean_response_time_no_in = 0     # (Reaction Time + Motor Time)
        self.mean_reaction_time_in = 0 
        self.mean_motor_time_in = 0 
        self.mean_response_time_in = 0
        self.stdev_reaction_time_no_in = 0
        self.stdev_motor_time_no_in = 0
        self.stdev_response_time_no_in = 0
        self.stdev_reaction_time_in = 0
        self.stdev_motor_time_in = 0
        self.stdev_response_time_in = 0
        self.orignal_timer = Timer()
        self.ready_timer = Timer()
        self.ready_time = 0
        self.time_start = True
        self.click_count = 0 
        self.cone_number = 0


        self.interfere_num = 0         # 有干擾的趟數
        self.no_interfere_num = 0      # 無干擾的趟數
        self.interfere_correct = 0     # 有干擾的正確度
        self.no_interfere_correct = 0  # 無干擾的正確度

        self.cone_matched = " "
        self.already_stopped = False
        self.show_trip = True         # control shows trip one time when trip begins
        self.trial_outcomes_in = []  # 每一趟的結果，內容可能是 觸摸T、觸摸F、超時、過動
        self.trial_outcomes_no_in = []  # 每一趟的結果，內容可能是 觸摸T、觸摸F、超時、過動
        self.boundary_crossed_flag = False  # 是否曾經越線
        
        # 只紀錄正確的結果 用於計算
        self.reaction_time_list_no_in = []
        self.motor_time_list_no_in = []
        self.response_time_list_no_in = []

        self.reaction_time_list_in = []
        self.motor_time_list_in = []
        self.response_time_list_in = []

        # 記錄所有結果
        self.all_reaction_time_list_no_in = []
        self.all_motor_time_list_no_in = []
        self.all_response_time_list_no_in = []
        self.show_plus_time_no_in = []

        self.all_reaction_time_list_in = []
        self.all_motor_time_list_in = []
        self.all_response_time_list_in = []
        self.show_plus_time_in = []

        self.pattern_list_5 = [">><>>", ">>>>>", "<<><<", "<<<<<"] * 2
        random.shuffle(self.pattern_list_5)

        self.pattern_list_1 = ["<", ">"] * 4
        random.shuffle(self.pattern_list_1)

        self.pattern_list_2 = ["<", ">"] * 4
        #self.pattern_list_2 = ["<", ">" , ">", "<" , ">", "<" , ">", "<"]

        self.pattern_selected = 0

        self.touch_cone = False
        self.back_center = True
        self.leave_center = False

        self.reaction_time_2_ok = False

        # 實驗總時間
        self.all_exp_start = 0
        self.all_exp_time = 0

        print("[video_controller] Reset state variables.", flush=True)
        # --- 重新建立線程 ---
        # 添加小延遲以確保資源釋放完成
        time.sleep(0.1)
        #self.frame_capture_thread.stop()
        #self.frame_capture_thread = FrameCaptureThread(camera_index, frame_queue=self.frame_queue)
        #self.frame_capture_thread.start()
        #print("[video_controller] Started new frame_capture_thread.")

        # 初始化线程
        self.inference_thread = InferenceThread(
            model_path=self.model_path,
            input_size=self.input_size,
            keypoint_score_th=self.keypoint_score_th,
            bbox_score_th=self.bbox_score_th,
            frame_queue=self.frame_queue,
            result_queue=self.result_queue
        )
        self.inference_thread.start()

        # 初始化 VideoRecordingThread
        #self.video_recording_thread = VideoRecordingThread(
        #    folder='raw_data',  # 建議使用底線避免空格問題
        #    fourcc='mp4v',
        #    fps=30,
        #    frame_size=(1280, 720),
        #    output_filename=None  # 或指定檔名
        #)
        #self.video_recording_thread.start()
        self.video_recording_thread = None


        self.slot_function()

        # 綁定 UI 上的按鈕事件（如果需要重新綁定）
        self.ui.start_btn.config(command=self.start)
        self.ui.stop_btn.config(command=self.stop)
        self.ui.reset_btn.config(command=self.reset)
        self.ui.clear_btn.config(command=self.clear_boxes)
        self.ui.export_btn.config(command=self.record)

        # UI清空
        self.ui.hide_countdown()
        self.ui.hide_cross()
        self.ui.hide_stimuli()
        self.ui.update_log_display(" ")
        self.ui.set_instruction_display(" ")
        self.ui.hide_rest()
        self.ui.hide_overtime() 

        self.recorded = False

        self.__update_hint()

        # 定義攝影機延遲時間（單位：秒）
        self.camera_delay = 0.203  # 相機 delay 時間

        self.last_screenshot_time = 0.0
        self.show_plus_time = 0

        self.ui.root.after(30, self.poll_inference_result)

        # panel bind
        self.ui.panel.bind("<Button-1>", self.on_panel_click)

        # 超時判定
        self.overtime_start = None       # 記錄刺激物消失後開始計時的時間
        self.overtime_triggered = False  # 是否已觸發超時狀態
        self.overtime = 10

        # 重新建立 onnx_session 與 Kalman Filters（如果需要）
        if 'CUDAExecutionProvider' in onnxruntime.get_available_providers():
            self.providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            print("Using CUDAExecutionProvider")
        else:
            self.providers = ['CPUExecutionProvider']
            print("Using CPUExecutionProvider")
        self.onnx_session = onnxruntime.InferenceSession(self.model_path, providers=self.providers)
        self.num_keypoints = 17  
        self.kalman_filters = [cv.KalmanFilter(4, 2) for _ in range(self.num_keypoints)]
        for kf in self.kalman_filters:
            kf.statePost = np.array([0, 0, 0, 0], dtype=np.float32)
            kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
            kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1],
                                            [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
            kf.processNoiseCov = np.eye(4, dtype=np.float32) * 3e-2
            kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1

        # 座標偵測計時
        self.last_coordinate_check_time = time.time()
        self.next_coordinate_check_time = time.time()
        self.start_coordinate_check_timer()

        # 心率帶資料
        self.hr_list = []
        self.current_hr = None
        self.max_hr_list_no_in = [] 
        self.max_hr_list_in = []
        self.hr_record_segments = []

        # 初始化並註冊 callback
        self._hr_connector = PolarH10Connector()
        self._hr_connector.register_callback(self.update_heart_rate)

        # 啟動一條執行緒，裡面跑 asyncio loop
        t = threading.Thread(target=self._ble_thread, daemon=True)
        t.start()

    def start(self):
        self.videoplayer_state = "start"
        self.playcount += 1
        self.maxtrip = self.ui.get_selected_trip()
        if self.playcount == 1:
            self.orignal_timer.start()
        else:
            self.orignal_timer.resume()
        # 每次開始錄製時，都創建一個新的錄影線程
        if self.video_recording_thread is None:
            # 1. 建立錄影隊列
            self.recording_queue = Queue()

            # 2. 建立並啟動錄影線程，把 recording_queue 傳給它
            self.video_recording_thread = VideoRecordingThread(
                folder='raw_data',
                fourcc='mp4v',
                fps=fps,
                frame_size=(1280, 720),
                output_filename=None,
                frame_queue=self.recording_queue,
                id=self.ui.get_selected_player_id()
            )
            self.video_recording_thread.start()

            # 3. 重新啟動「影像擷取線程」，把同一個 recording_queue 傳入
            #    (若您原本就有在 __init__ 就啟動了，需先停掉再重建，
            #     也可以直接把 queue 塞進去不重建，但要能修改它內部屬性)

            # 停掉舊的
            if self.frame_capture_thread is not None:
                self.frame_capture_thread.stop()
                self.frame_capture_thread.join()

            # 重建新的 FrameCaptureThread（同時設定回呼）
            def first_frame_callback():
                self.ready_timer.stop()
                self.ready_timer.start()
                print("[video_controller] 第一幀已收到，ready_timer 重置並啟動。", flush=True)

            self.frame_capture_thread = FrameCaptureThread(
                camera_index=camera_index,
                frame_queue=self.frame_queue,
                video_recording_queue=self.recording_queue
            )
            self.frame_capture_thread.on_first_frame = first_frame_callback
            self.frame_capture_thread.start()
                

    def stop(self):
        self.videoplayer_state = "stop"
        self.orignal_timer.pause()
        self.ready_timer.pause()
        # 停止錄影線程
        if self.video_recording_thread is not None:
            self.video_recording_thread.stop()
            self.video_recording_thread = None

    def reset(self):
        self.videoplayer_state = "reset"
        #print("reset")
        self.orignal_timer.stop()
        self.ready_timer.stop()
        # 停止錄影線程
        if self.video_recording_thread is not None:
            self.video_recording_thread.stop()
            self.video_recording_thread = None

    def hide_button_trans(self):
        self.click_count = 0
    

    def record(self):
        self.recorded = True
        filename = 'output.xlsx'
        # 若檔案存在則讀取，否則新建工作簿
        if os.path.exists(filename):
            wb = openpyxl.load_workbook(filename)
        else:
            wb = openpyxl.Workbook()
        # 取得預設的活躍工作表，並改名
        sheet = wb.active
        sheet.title = "Record"
        # 準備要寫入的資料
        self.player_id = self.ui.get_selected_player_id()
        self.selected_stage = self.ui.get_selected_test_stage()
        
        if self.pattern_selected == 5:
            data = [
                ["--------------------------------------------------"],
                ["Player ID:", "", self.player_id, "", "Pretest or posttest:", "", self.selected_stage],
                ["max trip:", "", self.maxtrip],
                ["Pattern mode:", "", "five arrows"],
                ["Interfere Accuracy :", "", "", f"{self.interfere_accuracy:.3f}", "%"],
                ["No Interfere Accuracy :", "", "", f"{self.no_interfere_accuracy:.3f}", "%"],
                ["Incongruent (Inference) mean reaction time:", "", "", "", "", f"{self.mean_reaction_time_in:.3f}", "s"],
                ["Incongruent (Inference) mean motor time:", "", "", "", "", f"{self.mean_motor_time_in:.3f}", "s"],
                ["Incongruent (Inference) mean response time:", "", "", "", "", f"{self.mean_response_time_in:.3f}", "s"],
                ["Incongruent (Inference) stdev reaction time:", "", "", "", "", f"{self.stdev_reaction_time_in:.3f}", "s"],
                ["Incongruent (Inference) stdev motor time:", "", "", "", "", f"{self.stdev_motor_time_in:.3f}", "s"],
                ["Incongruent (Inference) stdev response time:", "", "", "", "", f"{self.stdev_response_time_in:.3f}", "s"],
                ["Congruent (No inference) mean reaction time:", "", "", "", "", f"{self.mean_reaction_time_no_in:.3f}", "s"],
                ["Congruent (No inference) mean motor time:", "", "", "", "", f"{self.mean_motor_time_no_in:.3f}", "s"],
                ["Congruent (No inference) mean response time:", "", "", "", "", f"{self.mean_response_time_no_in:.3f}", "s"],
                ["Congruent (No inference) stdev reaction time:", "", "", "", "", f"{self.stdev_reaction_time_no_in:.3f}", "s"],
                ["Congruent (No inference) stdev motor time:", "", "", "", "", f"{self.stdev_motor_time_no_in:.3f}", "s"],
                ["Congruent (No inference) stdev response time:", "", "", "", "", f"{self.stdev_response_time_no_in:.3f}", "s"],
            ]
            data.append(["The first number in the mode number, 1 means no interference, 2 means interference; the second number, 1 means left, 2 means right)"]) 
            data.append(["Incongruent (Inference) Array Data"])

            # 單趟方向
            row_direction_in = ["direction(1 for left, 2 for right)", "", ""]
            row_direction_in += self.mode_list_in  # 直接把每一趟的結果依序放進去
            data.append(row_direction_in)

            # 單趟對錯
            row_outcome_in = ["trial_outcomes_in", "", ""]
            row_outcome_in += self.trial_outcomes_in  # 直接把每一趟的結果依序放進去
            data.append(row_outcome_in)

            # reaction_time_list_in
            row_r_in = ["reaction_time_list_in", "", ""]
            row_r_in += [f"{val:.3f}" for val in self.all_reaction_time_list_in]
            data.append(row_r_in)

            # motor_time_list_in
            row_m_in = ["motor_time_list_in", "", ""]
            row_m_in += [f"{val:.3f}" for val in self.all_motor_time_list_in]
            data.append(row_m_in)

            # response_time_list_in
            row_resp_in = ["response_time_list_in", "", ""]
            row_resp_in += [f"{val:.3f}" for val in self.all_response_time_list_in]
            data.append(row_resp_in)

            # show_plus_time_in
            row_plus_in = ["show_plus_time_in", "", ""]
            row_plus_in += [f"{val:.3f}" for val in self.show_plus_time_in]
            data.append(row_plus_in)

            # 最大心率 max_hr_list_in
            max_hr_for_in = ["max_hr_per_block_in", "", ""]
            max_hr_for_in += [f"{val}" for val in self.max_hr_list_in]
            data.append(max_hr_for_in)

            # show order
            row_order_in = ["order_list_in", "", ""]
            row_order_in += [f"{val}" for val in self.run_order_list_in]
            data.append(row_order_in)

            data.append(["Congruent (No inference) Array Data"])

            # 單趟方向
            row_direction_no_in = ["direction(1 for left, 2 for right)", "", ""]
            row_direction_no_in += self.mode_list_no_in  # 直接把每一趟的結果依序放進去
            data.append(row_direction_no_in)
            
            # 單趟對錯
            row_outcome_no_in = ["trial_outcomes_no_in", "", ""]
            row_outcome_no_in += self.trial_outcomes_no_in  # 直接把每一趟的結果依序放進去
            data.append(row_outcome_no_in)
            
            # reaction_time_list_in
            row_r_no_in = ["reaction_time_list_no_in", "", ""]
            row_r_no_in += [f"{val:.3f}" for val in self.all_reaction_time_list_no_in]
            data.append(row_r_no_in)

            # motor_time_list_no_in
            row_m_no_in = ["motor_time_list_no_in", "", ""]
            row_m_no_in += [f"{val:.3f}" for val in self.all_motor_time_list_no_in]
            data.append(row_m_no_in)

            # response_time_list_no_in
            row_resp_no_in = ["response_time_list_no_in", "", ""]
            row_resp_no_in += [f"{val:.3f}" for val in self.all_response_time_list_no_in]
            data.append(row_resp_no_in)

            # show_plus_time_no_in
            row_plus_no_in = ["show_plus_time_no_in", "", ""]
            row_plus_no_in += [f"{val:.3f}" for val in self.show_plus_time_no_in]
            data.append(row_plus_no_in)

            # 最大心率 max_hr_list_in
            max_hr_for_no_in = ["max_hr_per_block_no_in", "", ""]
            max_hr_for_no_in += [f"{val}" for val in self.max_hr_list_no_in]
            data.append(max_hr_for_no_in)

            # show_order
            row_order_no_in = ["order_list_no_in", "", ""]
            row_order_no_in += [f"{val}" for val in self.run_order_list_no_in]
            data.append(row_order_no_in)

            #setting data
            data.append(["Setting Data"])
            data.append(["parallelogram", "", "right", str(self.right_parallelogram), "", "", "", "","left", str(self.left_parallelogram), "", "", "", "","middle", str(self.middle_parallelogram)])
            data.append(["Boundary", "", "left", str(self.boundary_points[0][0]), "right", str(self.boundary_points[1][0])])
            data.append(["Total_exp_time","", str(self.all_exp_time),str(self.all_exp_start)])
            #left_boundary_x = self.boundary_points[0][0]
            #right_boundary_x = self.boundary_points[1][0]

            #rest time
            row_rest = ["rest_time_list", ""]
            row_rest += [f"{val:.3f}" for val in self.rest_time_list]
            data.append(row_rest)

        elif self.pattern_selected == 1:
            data = [
                ["--------------------------------------------------"],
                ["Player ID:", "", self.player_id, "", "Pretest or posttest:", "", self.selected_stage],
                ["max trip:", "", self.maxtrip],
                ["Pattern mode:", "", "single arrow - random"],
                ["Accuracy :", "", "", f"{self.no_interfere_accuracy:.3f}", "%"],
                ["Mean reaction time:", "", "", f"{self.mean_reaction_time_no_in:.3f}", "s"],
                ["Mean motor time:", "", "", f"{self.mean_motor_time_no_in:.3f}", "s"],
                ["Mean response time:", "", "", f"{self.mean_response_time_no_in:.3f}", "s"],
                ["Stdev reaction time:", "", "", f"{self.stdev_reaction_time_no_in:.3f}", "s"],
                ["Stdev motor time:", "", "", f"{self.stdev_motor_time_no_in:.3f}", "s"],
                ["Stdev response time:", "", "", f"{self.stdev_response_time_no_in:.3f}", "s"]
            ] 
            data.append(["Congruent (No inference) Array Data"])
            # 單趟方向
            row_direction_no_in = ["direction(1 for left, 2 for right)", "", ""]
            row_direction_no_in += self.mode_list_no_in  # 直接把每一趟的結果依序放進去
            data.append(row_direction_no_in)

            # 單趟對錯
            row_outcome = ["trial_outcomes", "", ""]
            row_outcome += self.trial_outcomes_no_in  # 直接把每一趟的結果依序放進去
            data.append(row_outcome)


            # reaction_time_list_no_in
            row_r_no_in = ["reaction_time_list_no_in", "", ""]
            row_r_no_in += [f"{val:.3f}" for val in self.all_reaction_time_list_no_in]
            data.append(row_r_no_in)

            # motor_time_list_no_in
            row_m_no_in = ["motor_time_list_no_in", "", ""]
            row_m_no_in += [f"{val:.3f}" for val in self.all_motor_time_list_no_in]
            data.append(row_m_no_in)

            # response_time_list_no_in
            row_resp_no_in = ["response_time_list_no_in", "", ""]
            row_resp_no_in += [f"{val:.3f}" for val in self.all_response_time_list_no_in]
            data.append(row_resp_no_in)

            # show_plus_time_no_in
            row_plus_no_in = ["show_plus_time_no_in", "", ""]
            row_plus_no_in += [f"{val:.3f}" for val in self.show_plus_time_no_in]
            data.append(row_plus_no_in)

            # 最大心率 max_hr_list_in
            max_hr_for_no_in = ["max_hr_per_block_no_in", "", ""]
            max_hr_for_no_in += [f"{val}" for val in self.max_hr_list_no_in]
            data.append(max_hr_for_no_in)

            # show_order
            row_order_no_in = ["order_list_no_in", "", ""]
            row_order_no_in += [f"{val}" for val in self.run_order_list_no_in]
            data.append(row_order_no_in)

            #setting data
            data.append(["Setting Data"])
            data.append(["parallelogram", "", "right", str(self.right_parallelogram), "", "", "", "","left", str(self.left_parallelogram), "", "", "", "","middle", str(self.middle_parallelogram)])
            data.append(["Boundary", "", "left", str(self.boundary_points[0][0]), "right", str(self.boundary_points[1][0])])
            data.append(["Total_exp_time","", str(self.all_exp_time)])
            #left_boundary_x = self.boundary_points[0][0]
            #right_boundary_x = self.boundary_points[1][0]

            #rest time
            row_rest = ["rest_time_list", ""]
            row_rest += [f"{val:.3f}" for val in self.rest_time_list]
            data.append(row_rest)

        elif self.pattern_selected == 2:
            data = [
                ["--------------------------------------------------"],
                ["Player ID:", "", self.player_id, "", "Pretest or posttest:", "", self.selected_stage],
                ["max trip:", "", self.maxtrip],
                ["Pattern mode:", "", "single arrow - ordered"],
                ["Accuracy :", "", "", f"{self.no_interfere_accuracy:.3f}", "%"],
                ["Mean reaction time:", "", "", f"{self.mean_reaction_time_no_in:.3f}", "s"],
                ["Mean motor time:", "", "", f"{self.mean_motor_time_no_in:.3f}", "s"],
                ["Mean response time:", "", "", f"{self.mean_response_time_no_in:.3f}", "s"],
                ["Stdev reaction time:", "", "", f"{self.stdev_reaction_time_no_in:.3f}", "s"],
                ["Stdev motor time:", "", "", f"{self.stdev_motor_time_no_in:.3f}", "s"],
                ["Stdev response time:", "", "", f"{self.stdev_response_time_no_in:.3f}", "s"]
            ]
            data.append(["Congruent (No inference) Array Data"])

            # 單趟方向
            row_direction_no_in = ["direction(1 for left, 2 for right)", "", ""]
            row_direction_no_in += self.mode_list_no_in  # 直接把每一趟的結果依序放進去
            data.append(row_direction_no_in)

            # 單趟對錯
            row_outcome = ["trial_outcomes", "", ""]
            row_outcome += self.trial_outcomes_no_in  # 直接把每一趟的結果依序放進去
            data.append(row_outcome)


            # reaction_time_list_no_in
            row_r_no_in = ["reaction_time_list_no_in", "", ""]
            row_r_no_in += [f"{val:.3f}" for val in self.all_reaction_time_list_no_in]
            data.append(row_r_no_in)

            # motor_time_list_no_in
            row_m_no_in = ["motor_time_list_no_in", "", ""]
            row_m_no_in += [f"{val:.3f}" for val in self.all_motor_time_list_no_in]
            data.append(row_m_no_in)

            # response_time_list_no_in
            row_resp_no_in = ["response_time_list_no_in", "", ""]
            row_resp_no_in += [f"{val:.3f}" for val in self.all_response_time_list_no_in]
            data.append(row_resp_no_in)

            # show_plus_time_no_in
            row_plus_no_in = ["show_plus_time_no_in", "", ""]
            row_plus_no_in += [f"{val:.3f}" for val in self.show_plus_time_no_in]
            data.append(row_plus_no_in)

            # 最大心率 max_hr_list_in
            max_hr_for_no_in = ["max_hr_per_block_no_in", "", ""]
            max_hr_for_no_in += [f"{val}" for val in self.max_hr_list_no_in]
            data.append(max_hr_for_no_in)

            # show_order
            row_order_no_in = ["order_list_no_in", "", ""]
            row_order_no_in += [f"{val}" for val in self.run_order_list_no_in]
            data.append(row_order_no_in)

            #setting data
            data.append(["Setting Data"])
            data.append(["parallelogram", "", "right", str(self.right_parallelogram), "", "", "", "","left", str(self.left_parallelogram), "", "", "", "","middle", str(self.middle_parallelogram)])
            data.append(["Boundary", "", "left", str(self.boundary_points[0][0]), "right", str(self.boundary_points[1][0])])
            data.append(["Total_exp_time","", str(self.all_exp_time)])
            #left_boundary_x = self.boundary_points[0][0]
            #right_boundary_x = self.boundary_points[1][0]

            #rest time
            row_rest = ["rest_time_list", ""]
            row_rest += [f"{val:.3f}" for val in self.rest_time_list]
            data.append(row_rest)

        for row in data:
            sheet.append(row)
        wb.save(filename)
        print("Excel 匯出完成：", filename)


    def __update_hint(self):
        msg = ""
        if not self.videoplayer_state == "play":
            if (self.case != 0):
                msg = f"點擊開始"
            elif self.click_count < 2:
                msg = f"點擊角錐點"
            elif self.click_count == 2:
                msg = f"點擊中心點"
                self.case += 1
                self.__update_hint()
        self.ui.set_label_hint_text(msg)
        
    def check_cone(self):
        #print("check", self.cone_number, self.correct_order[self.current_index])
        if self.current_index >= len(self.correct_order):
            return 0
        else:
            if self.cone_number == int(self.correct_order[self.current_index]):
                return 1
            else:
                return 2
        

    def close(self):
        # 停止所有线程
        self.frame_capture_thread.stop()
        self.inference_thread.stop()
        if self.video_recording_thread is not None:
            self.video_recording_thread.stop()
        
        # 等待所有线程结束
        self.frame_capture_thread.join()
        self.inference_thread.join()
        if self.video_recording_thread is not None:
            self.video_recording_thread.join()

    def mouse_press_event(self, event):
        #print(f"[show_mouse_press] {event.x()=}, {event.y()=}, {event.button()=}")
        #norm_x = event.x()/self.qpixmap.width()
        #norm_y = event.y()/self.qpixmap.height()
        #print("W:",self.qpixmap.width())
        #print("H:",self.qpixmap.height())
        if event.button() == 2: # right clicked
            self.list_collect_points.append(self.list_collect_points[0])

        elif event.button() == 1 and self.Trans == True: # left clicked
            self.list_collect_points.append((event.x(), event.y()))
            self.click_count += 1
            self.__update_hint()
        
        print("click_count = ", self.click_count)
        print("CONE POINT:", event.x(),event.y())

        

    def clear_boxes(self):
        """清除畫面上所有標記，包括平行四邊形、邊界與中心框點。"""
        # 如果有使用 cone_points，可以先清除（目前此變數可能已被註解）
        if hasattr(self, 'cone_points'):
            self.cone_points.clear()
        
        # 清除計算平行四邊形所需的點（上、下界）
        self.right_para_top = None
        self.right_para_bottom = None
        self.left_para_top = None
        self.left_para_bottom = None
        self.middle_para_top = None
        self.middle_para_bottom = None

        # 清除已計算好的平行四邊形頂點
        self.right_parallelogram = []
        self.left_parallelogram = []
        self.middle_parallelogram = []

        # 清除中心框點
        self.center_box_point = None

        # 清除左右邊界點
        self.boundary_points.clear()

        # 如果 Trans 為 False 時，也清除 list_trans_points
        if not self.Trans:
            self.list_trans_points.clear()
        
        # 重置點擊計數
        self.click_count = 0
    
    def on_panel_click(self, event):
        real_x, real_y = self.ui.panel_coords_to_image_coords(event.x, event.y)
        
        if self.right_para_top is None:
            # 第一次點擊：右平行四邊形上界
            self.right_para_top = (real_x, real_y)
            print(f"Right parallelogram top set: {self.right_para_top}")
        elif self.right_para_bottom is None:
            # 第二次點擊：右平行四邊形下界
            self.right_para_bottom = (real_x, real_y)
            print(f"Right parallelogram bottom set: {self.right_para_bottom}")
            # 一旦 top/bottom 都有了，就可計算右平行四邊形四頂點
            self.right_parallelogram = self.compute_parallelogram_right(
                self.right_para_top,
                self.right_para_bottom,
                width = self.width,  # 寬度
                direction="right"  # 或其他參數，用來判斷要往哪側偏移
            )
            print(f"Right parallelogram corners: {self.right_parallelogram}")

        elif self.left_para_top is None:
            # 第三次點擊：左平行四邊形上界
            self.left_para_top = (real_x, real_y)
            print(f"Left parallelogram top set: {self.left_para_top}")
        elif self.left_para_bottom is None:
            # 第四次點擊：左平行四邊形下界
            self.left_para_bottom = (real_x, real_y)
            print(f"Left parallelogram bottom set: {self.left_para_bottom}")
            # 計算左平行四邊形
            self.left_parallelogram = self.compute_parallelogram_left(
                self.left_para_top,
                self.left_para_bottom,
                width = self.width,  # 一樣或可改成另一個固定值
                direction="left"
            )
            print(f"Left parallelogram corners: {self.left_parallelogram}")

        elif self.middle_para_top is None:
            # 第五次點擊：中平行四邊形上界
            self.middle_para_top = (real_x, real_y)
            print(f"Middle parallelogram top set: {self.middle_para_top}")
        elif self.middle_para_bottom is None:
            # 第六次點擊：中平行四邊形下界
            self.middle_para_bottom = (real_x, real_y)
            print(f"Middle parallelogram bottom set: {self.middle_para_bottom}")
            # 計算中平行四邊形
            self.middle_parallelogram = self.compute_parallelogram(
                self.middle_para_top,
                self.middle_para_bottom,
                width = self.width,  # 一樣或可改成另一個固定值
                direction="left"
            )
            print(f"Middle parallelogram corners: {self.middle_parallelogram}")

        
        elif len(self.boundary_points) < 2:
            # 第七、第八次點擊：邊界線
            self.boundary_points.append((real_x, real_y))
            print(f"Boundary point set: {real_x, real_y}")
        
        else:
            print("All points are set! You can start now")



    
    def get_available_cameras(max_cameras=10):
        available_cameras = []
        for index in range(max_cameras):
            cap = cv.VideoCapture(index)
            if cap.isOpened():
                available_cameras.append(index)
                cap.release()
        return available_cameras
    
    def filter_3sigma(self, data_list):
        if len(data_list) < 2:
            return data_list[:]
        arr = np.array(data_list)
        mean_ = np.mean(arr)
        std_ = np.std(arr)
        lower_bound = mean_ - 3*std_
        upper_bound = mean_ + 3*std_

        filtered = []
        for x in data_list:
            diff = abs(x - mean_)
            if diff <= 3*std_:
                filtered.append(x)
            else:
                print(f"[3σFilter] Removed: {x}  (mean={mean_:.3f}, std={std_:.3f}, diff={diff:.3f}, bound=({lower_bound:.3f}, {upper_bound:.3f}))")
        return filtered
    
    def check_boundary_cross(self):
        """
        原本只做「若肩膀越線就將 boundary_crossed_flag 設為 True」的動作，
        現在要在這裡順便記錄 reaction_time_1 或 reaction_time_2。
        """
        # 先用您原有的方式，判斷是否越左/越右邊界：
        if len(self.boundary_points) < 2:
            return
        if len(self.keypoints_list) == 0 or len(self.keypoints_list[0]) < 7:
            return

        left_shoulder_x = self.keypoints_list[0][5][0]   # 左肩 x
        right_shoulder_x = self.keypoints_list[0][6][0]  # 右肩 x

        left_boundary_x = self.boundary_points[0][0]
        right_boundary_x = self.boundary_points[1][0]

        # 檢查是否「同時越過左邊界」(crossed_left) 或「同時越過右邊界」(crossed_right)
        crossed_left = (left_shoulder_x < left_boundary_x) and (right_shoulder_x < left_boundary_x)
        crossed_right = (left_shoulder_x > right_boundary_x) and (right_shoulder_x > right_boundary_x)

        # 如果都沒有越界，就直接 return
        if not crossed_left and not crossed_right:
            return

        #=== [A] 第一次越界 ===
        if self.reaction_time == 0:
            # 還沒記錄任何 reaction_time，代表現在是「第一次越界」的時刻
            current_time = self.orignal_timer.get_elapsed_time() - self.show_plus_time
            self.reaction_time = current_time  # 先記錄 reaction_time_1
            #self.reaction_time = 88  # 先記錄 reaction_time_1
        
            if self.mode in [1, 11, 21]:
                # 要往右，則越右邊界是「正確」，越左邊界是「錯誤」
                if crossed_left:
                    self.boundary_crossed_flag = True
                else:
                    self.boundary_crossed_flag = False
            elif self.mode in [2, 12, 22]:
                # 要往左，則越左邊界是「正確」，越右邊界是「錯誤」
                if crossed_right:
                    self.boundary_crossed_flag = True
                else:
                    self.boundary_crossed_flag = False

        #=== [B] 如果已經有 reaction_time_1，但先前是錯誤邊界（boundary_crossed_flag = True），
        #        現在又發生越界 => 有可能是「越到正確邊界」=> 進入 Exceed 狀態 => 更新 reaction_time_2
        else:
            if self.boundary_crossed_flag and not self.reaction_time_2_ok:
                # 表示先前已經跑錯了(第一次越的邊界是錯誤)
                # 如果這次越界是「正確」邊界，就更新 reaction_time 為 reaction_time_2
                current_time = self.orignal_timer.get_elapsed_time() - self.show_plus_time
                #self.boundary_crossed_flag = False
                if self.mode in [1, 11, 21] and crossed_right:
                    # 表示這次越到了右邊界(正確邊界)
                    self.reaction_time = current_time
                    self.reaction_time_2_ok = True
                    #self.reaction_time = 88
                elif self.mode in [2, 12, 22] and crossed_left:
                    # 表示這次越到了左邊界(正確邊界)
                    self.reaction_time = current_time
                    self.reaction_time_2_ok = True
                    #self.reaction_time = 88
                # 一旦更新之後，就代表這趟最終可能是 Exceed
                # 之後若再越邊界也不再重複記錄

    def compute_parallelogram_left(self, top_point, bottom_point, width = 50, direction="right"):
        """
        僅示意：只在 X 方向做 +/- width 的偏移。
        回傳四個頂點: [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
        """
        (xt, yt) = top_point
        (xb, yb) = bottom_point
        
        # 假設 direction="right" 時，代表整個平行四邊形要在 top->bottom 的「右側」(+width)
        # direction="left" 時，在「左側」(-width)
        offset = width if direction == "right" else -width
        
        # 頂邊兩點: (xt + offset, yt)  和 (xt, yt)
        # 底邊兩點: (xb + offset, yb)  和 (xb, yb)
        # 順序可自行安排
        # 下例：上邊 (xt, yt) ~ (xt + offset, yt)，下邊 (xb, yb) ~ (xb + offset, yb)
        x1, y1 = xt - 1.5 * offset, yt
        x2, y2 = xt + 0.25 * offset , yt
        x3, y3 = xb + 0.25 * offset , yb
        x4, y4 = xb - 1.5 * offset, yb
        
        return [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]

    def compute_parallelogram_right(self, top_point, bottom_point, width = 50, direction="right"):
        """
        僅示意：只在 X 方向做 +/- width 的偏移。
        回傳四個頂點: [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
        """
        (xt, yt) = top_point
        (xb, yb) = bottom_point
        
        # 假設 direction="right" 時，代表整個平行四邊形要在 top->bottom 的「右側」(+width)
        # direction="left" 時，在「左側」(-width)
        offset = width if direction == "right" else -width
        
        # 頂邊兩點: (xt + offset, yt)  和 (xt, yt)
        # 底邊兩點: (xb + offset, yb)  和 (xb, yb)
        # 順序可自行安排
        # 下例：上邊 (xt, yt) ~ (xt + offset, yt)，下邊 (xb, yb) ~ (xb + offset, yb)
        x1, y1 = xt - 1.5 * offset, yt
        x2, y2 = xt + 0.25 * offset , yt
        x3, y3 = xb + 0.25 * offset , yb
        x4, y4 = xb - 1.5 * offset, yb
        
        return [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
    
    def compute_parallelogram(self, top_point, bottom_point, width = 50, direction="right"):
        """
        僅示意：只在 X 方向做 +/- width 的偏移。
        回傳四個頂點: [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
        """
        (xt, yt) = top_point
        (xb, yb) = bottom_point
        
        # 假設 direction="right" 時，代表整個平行四邊形要在 top->bottom 的「右側」(+width)
        # direction="left" 時，在「左側」(-width)
        offset = width if direction == "right" else -width
        
        # 頂邊兩點: (xt + offset, yt)  和 (xt, yt)
        # 底邊兩點: (xb + offset, yb)  和 (xb, yb)
        # 順序可自行安排
        # 下例：上邊 (xt, yt) ~ (xt + offset, yt)，下邊 (xb, yb) ~ (xb + offset, yb)
        x1, y1 = xt - offset, yt
        x2, y2 = xt + offset, yt
        x3, y3 = xb + offset, yb
        x4, y4 = xb - offset, yb
        
        return [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]

    def check_coordinate(self):
        """每 5 秒偵測多個棋盤格，並輸出各自的角點（全圖座標）"""
        frame = self.frame_queue.queue[-1]

        rows, cols = 1, 2  # 這裡可自行調整區域數量
        h, w = frame.shape[:2]
        sub_h = h // rows
        sub_w = w // cols

        for r in range(rows):
            for c in range(cols):
                x_offset = c * sub_w
                y_offset = r * sub_h

                sub_frame = frame[y_offset:y_offset + sub_h, x_offset:x_offset + sub_w]
                corners = self.detect_chessboard_corners(sub_frame, pattern_size=(3, 3))

                if corners is not None:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] 第 {r * cols + c + 1} 個區域偵測到 {len(corners)} 個內角點：")
                    for i, (x, y) in enumerate(corners):
                        global_x = x + x_offset
                        global_y = y + y_offset
                        print(f"  點 {i+1}: x={global_x:.1f}, y={global_y:.1f}")
                else:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] 第 {r * cols + c + 1} 個區域找不到棋盤格")




    def detect_chessboard_corners(self, image, pattern_size=(3, 3)):
        """
        使用 OpenCV 的 findChessboardCorners 偵測棋盤格內部角點
        :param image: BGR 影像
        :param pattern_size: (cols, rows) 棋盤格內點數，不是方塊數
        :return: List of (x, y) 座標或 None
        """
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        flags = cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv.findChessboardCorners(gray, pattern_size, flags)

        if found:
            # 亞像素角點優化（可省略）
            criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            return [(float(x), float(y)) for [[x, y]] in corners]
        else:
            return None
    
    def split_image(self, image, rows=1, cols=2):
        """
        將圖像等分成 rows x cols 區域，回傳每個區塊的子圖
        """
        h, w = image.shape[:2]
        sub_images = []
        row_h = h // rows
        col_w = w // cols

        for r in range(rows):
            for c in range(cols):
                x_start = c * col_w
                y_start = r * row_h
                sub_img = image[y_start:y_start + row_h, x_start:x_start + col_w]
                sub_images.append(sub_img)

        return sub_images
    
    def update_heart_rate(self, hr: int):
        """由外部 BLE callback 呼叫，將新心率值加入暫存"""
        self.current_hr = hr
        # 只要有心率值就加入 list
        self.hr_list.append(hr)

    def ble_callback(self, sender, data):
        hr = parse_heart_rate(data)
        self.update_heart_rate(hr)
        print(f"收到心率: {hr} bpm")

    def _ble_thread(self):
        print("[BLE] BLE thread start", flush=True)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        # 這裡把 BLE connector 排到這個 loop 裡
        self._hr_connector.start(loop)
        print("[BLE] connector.start() called", flush=True)

        # 跑起這個 loop
        loop.run_forever()




def get_model_path(relative_path):
    """根據執行環境獲取模型文件的路徑"""
    if hasattr(sys, '_MEIPASS'):
        # 如果是打包後的 exe 環境，從 _MEIPASS 獲取臨時文件目錄
        return os.path.join(sys._MEIPASS, relative_path)
    else:
        # 開發環境中直接使用相對路徑
        return os.path.join(os.path.abspath("."), relative_path)
    
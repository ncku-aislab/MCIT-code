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
from UI_new import UI
import math
import openpyxl
import os
import sys
from queue import Queue, Full, Empty
import ffmpeg
import csv  # 新增匯入csv模組
from PIL import Image
import subprocess
from datetime import datetime
from collections import deque
import matplotlib
import matplotlib.pyplot as plt

from video_controller import video_controller
from connect_polar_H10 import parse_heart_rate, PolarH10Connector
import asyncio

from clock import Clock

CAMERA_INDEX = 2  # 1 for 鏡頭、2 for OBS (隨電腦設定可能不一樣)
FPS = 30

class Timer:
    """
    同源計時器：以單調時鐘計時，支援 start/pause/resume/stop/elapsed
    """
    def __init__(self, now_func=None):
        # now_func: 回傳「單調秒數」的可呼叫（預設 time.perf_counter）
        self._now = now_func or time.perf_counter
        self.start_time = None
        self.total_paused_time = 0.0
        self.last_pause_time = None
        self.is_paused = False

    def start(self):
        if self.start_time is None:     # 避免重複 start
            self.start_time = self._now()

    def pause(self):
        if not self.is_paused and self.start_time is not None:
            self.last_pause_time = self._now()
            self.is_paused = True

    def resume(self):
        if self.is_paused and self.last_pause_time is not None:
            self.total_paused_time += self._now() - self.last_pause_time
            self.is_paused = False
            self.last_pause_time = None

    def stop(self):
        self.__init__(now_func=self._now)

    def get_elapsed_time(self) -> float:
        if self.start_time is None:
            return 0.0
        if self.is_paused:
            return (self.last_pause_time - self.start_time) - self.total_paused_time
        else:
            return (self._now() - self.start_time) - self.total_paused_time

#影片紀錄線程
class VideoRecordingThread(threading.Thread):
    """
    高效錄影線程（ffmpeg）
    - 若提供 frame_queue：從 queue 取幀（相容舊寫法）。
    - 否則從 frame_producer.frame_cache 取「最新原始幀」（不消耗 deque）。
    - 以固定 fps 輸出：逾時丟幀、沒新幀重覆上一幀。
    """
    def __init__(self,
                 folder='raw_data',
                 fps=FPS,
                 frame_size=(1280, 720),
                 output_filename=None,
                 frame_queue=None,
                 frame_producer=None,
                 id=0,
                 encoder='nvenc',   # 'auto'|'x264'|'nvenc'
                 crf=23,           # x264 品質參數，值越大越省 CPU
                 copy_frame=False,  # 需要嚴謹 thread-safety 可設 True（但會多一次 copy)
                 ):
        super().__init__()
        self.fps = int(fps)
        self.frame_interval = 1.0 / float(self.fps)
        self.frame_size = frame_size
        self.record_queue = frame_queue
        self.frame_producer = frame_producer
        self.copy_frame = copy_frame
        self.id = id
        self.encoder = encoder
        self.crf = crf

        if not os.path.exists(folder):
            os.makedirs(folder)
        self.folder = folder

        # 自動檔名
        if output_filename is None:
            nums = []
            for fn in os.listdir(self.folder):
                if fn.startswith(f'raw_data_{id}_') and fn.endswith('.mp4'):
                    try: nums.append(int(fn[len(f'raw_data_{id}_'):-4]))
                    except: pass
            next_number = 1 if not nums else max(nums)+1
            self.filename = f'raw_data_{id}_{next_number}.mp4'
        else:
            self.filename = output_filename
        self.filepath = os.path.join(self.folder, self.filename)

        if self.record_queue is None and self.frame_producer is None:
            raise ValueError("VideoRecordingThread 需要 frame_queue 或 frame_producer 至少其一。")

        self.running = False
        self.process = None

    # --- ffmpeg 參數組裝 ---
    def _build_ffmpeg_cmd(self):
        w, h = self.frame_size
        return [
            "ffmpeg", "-loglevel", "error", "-y",

            # 從 stdin 吃 BGR24（無 alpha）
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s:v", f"{w}x{h}",
            "-framerate", str(self.fps),
            "-i", "-",

            # 指定 CUDA 裝置給濾鏡
            "-init_hw_device", "cuda=cuda:0",
            "-filter_hw_device", "cuda",

            # 先在 CPU 端把 bgr24 轉成 nv12（無 alpha），再 hwupload 上 GPU，最後 scale_cuda
            "-vf", f"format=nv12,hwupload_cuda,scale_cuda=w={w}:h={h}",

            # NVENC
            "-c:v", "h264_nvenc",
            "-preset", "p3",
            "-tune", "ull",
            "-g", str(self.fps), "-bf", "0",
            "-rc:v", "vbr", "-cq", "22",

            # 固定輸出幀率（CFR）
            "-r", str(self.fps), "-vsync", "cfr",
            "-movflags", "+faststart",
            self.filepath
        ]




    # --- 幫手 ---
    def _read_latest_from_cache(self):
        try:
            frame = self.frame_producer.frame_cache[-1]  # 最新原始幀（無骨架）
            if frame is None:
                return None
            return frame.copy() if self.copy_frame else frame
        except IndexError:
            return None

    def _sanitize(self, frame):
        if frame is None: return None
        H, W = self.frame_size[1], self.frame_size[0]
        if (frame.shape[1], frame.shape[0]) != (W, H):
            frame = cv.resize(frame, (W, H))
        # 確保三通道 BGR（沒有 alpha）
        if frame.ndim == 2:
            frame = cv.cvtColor(frame, cv.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv.cvtColor(frame, cv.COLOR_BGRA2BGR)
        # dtype
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)
        return frame


    # --- 主循環 ---
    def run(self):

        self.running = True
        self.ffmpeg_cmd = self._build_ffmpeg_cmd()
        self.process = subprocess.Popen(self.ffmpeg_cmd, stdin=subprocess.PIPE, bufsize=10**7)

        last_ts = None
        #write_count = 0
        #last_print = time.perf_counter()

        while self.running:
            #t0 = time.perf_counter()
            try:
                # 最多等 5~10ms，避免忙等；抓到就寫
                ts, frame = self.record_queue.get(timeout=0.01)
            except Empty:
                continue

            if last_ts is not None and ts == last_ts:
                # 同一張（理論上不會），保護一下
                continue

            # 輕量 sanitize（你的 _sanitize 已經很薄）
            #s0 = time.perf_counter()
            frame = self._sanitize(frame)
            #s1 = time.perf_counter()

            if frame is None:
                last_ts = ts
                continue

            # 寫入 ffmpeg（阻塞時間）
            #w0 = time.perf_counter()
            buf = memoryview(frame)
            self.process.stdin.write(buf if buf.contiguous else frame.tobytes())
            #w1 = time.perf_counter()

            #write_count += 1
            #last_ts = ts

            # 簡單 log
            #now = time.perf_counter()
            #if now - last_print >= 1.0:
                #print(f"[REC] write_fps ~ {write_count/(now-last_print):.1f}, sanitize_avg {(s1-s0)*1000:.2f} ms, write {(w1-w0)*1000:.2f} ms")
                #write_count = 0
                #last_print = now

    def stop(self):
        self.running = False # 立刻釋放可加速解除 MSMF 占用（避免 read 還卡著）
        try:
            if self.capture is not None and self.capture.isOpened(): 
                self.capture.release()
        except: 
            pass


#input_file = "two_way_4_trip_overmove_time_.mp4"  # 替換成你的輸入影片檔案名稱
#output_file = "two_way_4_trip_overmove_time.mp4"  # 替換成你想要的輸出檔案名稱
 
# 使用 ffmpeg 進行縮放
#ffmpeg.input(input_file).filter('scale', 1280, 720).output(output_file).run(cmd="C:/ffmpeg/bin/ffmpeg.exe")
 
# 影像捕获线程
class FrameCaptureThread(threading.Thread):
    def __init__(self, camera_index, clock, cache_size=128, record_queue=None):
        super().__init__()
        self.clock = clock
        self.camera_index = camera_index
        self.capture = cv.VideoCapture(self.camera_index)                  # 畫面用：OBS
        #self.capture = cv.VideoCapture(self.camera_index, cv.CAP_DSHOW)
        #self.capture = cv.VideoCapture(self.camera_index, cv.CAP_MSMF)    # 畫面用：相機
        ##self.capture = cv.VideoCapture("./two_way_4_trip_moveback.mp4")
        #self.capture = cv.VideoCapture("./two_way_4_trip_overmove_time.mp4")
        self.capture.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        self.frame_cache = deque(maxlen=cache_size)
        self.ts_cache    = deque(maxlen=cache_size)
        self.id_cache    = deque(maxlen=cache_size)
        self.cap_frame_count = 0
        self.running = True
        self.capture.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*'MJPG'))
        self.capture.set(cv.CAP_PROP_FPS, FPS)
        #self.capture.set(cv.CAP_PROP_BUFFERSIZE, 1)
        self.paused = threading.Event()
        self.on_first_frame = None
        self.cap_frame_count = 0
        self._t0 = self.clock.now_perf()
        self.record_queue = record_queue

    def pause(self):
        self.paused.set()
        # 為避免舊幀殘留
        try:
            self.frame_cache.clear()
            self.ts_cache.clear()
            self.id_cache.clear()
        except: pass

    def resume(self):
        self.paused.clear()
        # 可選：暖機用，恢復後前幾幀直接丟棄
        self._warmup = 5

    def run(self):
        saw_first = False
        consecutive_miss = 0
        self._warmup = 0
        while self.running:
            if self.paused.is_set():
                # 保持管線活著：只 grab 不 decode，並丟棄
                self.capture.grab()
                time.sleep(0.005)
                continue

            ok, frame = self.capture.read()
            if not ok:
                consecutive_miss += 1
                time.sleep(0.005)
                # 可選：連續失敗自動嘗試重開，保命用（軟重置的後備）
                if consecutive_miss >= 50 and self.running:
                    try:
                        self.capture.release()
                    except: pass
                    time.sleep(0.3)
                    self.capture = cv.VideoCapture(self.camera_index, cv.CAP_MSMF)
                    self.capture.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
                    self.capture.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
                    self.capture.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*'MJPG'))
                    self.capture.set(cv.CAP_PROP_FPS, FPS)
                    consecutive_miss = 0
                continue

            consecutive_miss = 0

            if not saw_first and self.on_first_frame:
                try: self.on_first_frame()
                except: pass
                saw_first = True

            if self._warmup > 0:
                self._warmup -= 1
                continue  # 暖機幀丟棄

            self.cap_frame_count += 1
            fid = self.cap_frame_count

            now = self.clock.now_perf()   # 記錄時間
            self.frame_cache.append(frame)
            self.ts_cache.append(now)
            self.id_cache.append(fid)
            #self.cap_frame_count += 1

            # 每 1 秒印一次實際相機 FPS
            #if now - self._t0 >= 1.0:
                #fps_cam = self.cap_frame_count / (now - self._t0)
                #print(f"[CAP] real camera fps ~ {fps_cam:.1f}")
                #self.cap_frame_count = 0
                #self._t0 = now

            # 把「每一張新幀」(now, frame) 嘗試丟給錄影線程
            if self.record_queue is not None:
                try:
                    self.record_queue.put_nowait((now, frame))
                except Full:
                    # 滿了就丟掉最舊，保留最新（避免長延遲累積）
                    try: self.record_queue.get_nowait()
                    except Empty: pass
                    try: self.record_queue.put_nowait((now, frame))
                    except Full: pass

    def stop(self):
        self.running = False
        # 立刻釋放可加速解除 MSMF 占用（避免 read 還卡著）
        try:
            if self.capture is not None and self.capture.isOpened():
                self.capture.release()
        except:
            pass
    
# 推理线程
class InferenceThread(threading.Thread):
    def __init__(self, 
                 clock,
                 model_path: str,
                 input_size: list[int],
                 keypoint_score_th: float,
                 bbox_score_th: float,
                 frame_producer: FrameCaptureThread,
                 result_queue):
        super().__init__()
        self.clock = clock
        self.running = True
        self.frame_producer = frame_producer    # 改為 FrameCaptureThread
        self.result_queue = result_queue
        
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
            kf.processNoiseCov = np.eye(4, dtype=np.float32)*3e-1
            kf.measurementNoiseCov = np.eye(2, dtype=np.float32)*1e-1

        # 新增：记录上次校正的关键点位置
        self.last_calibrated_positions = [None]*self.num_keypoints

        # 每一幀都做 KF 的 correct，但讓量測雜訊 R 隨分數動態調整
        self.r_min = 1e-2     # 高信任時的最小量測雜訊
        self.r_max = 25.0     # 低信任時的最大量測雜訊
        self.s_low = 0.05     # 幾乎不信任的下界
        self.s_high = 0.8     # 高信任的上界


    def run_inference(self, onnx_session, input_size, image):
        image_width, image_height = image.shape[1], image.shape[0]
        input_image = cv.resize(image, dsize=(input_size[1], input_size[0]))
        input_image = cv.cvtColor(input_image, cv.COLOR_BGR2RGB)
        input_image = input_image.reshape(-1, input_size[0], input_size[1], 3)
        input_image = input_image.astype('float32')

        input_name = onnx_session.get_inputs()[0].name
        output_name = onnx_session.get_outputs()[0].name
        outputs = onnx_session.run([output_name], {input_name: input_image})

        keypoints_with_scores = outputs[0]
        keypoints_with_scores = np.squeeze(keypoints_with_scores)

        keypoints_with_scores = [keypoints_with_scores[0]]

        keypoints_list, scores_list = [], []
        bbox_list = []
        for keypoints_with_score in keypoints_with_scores:
            keypoints = []
            scores = []
            for index in range(17):
                keypoint_x = int(image_width * keypoints_with_score[(index * 3) + 1])
                keypoint_y = int(image_height * keypoints_with_score[(index * 3) + 0])
                score = keypoints_with_score[(index * 3) + 2]

                keypoints.append([keypoint_x, keypoint_y])
                scores.append(score)

            bbox_ymin = int(image_height * keypoints_with_score[51])
            bbox_xmin = int(image_width * keypoints_with_score[52])
            bbox_ymax = int(image_height * keypoints_with_score[53])
            bbox_xmax = int(image_width * keypoints_with_score[54])
            bbox_score = keypoints_with_score[55]

            keypoints_list.append(keypoints)
            scores_list.append(scores)
            bbox_list.append([bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax, bbox_score])

        return keypoints_list, scores_list, bbox_list

    def run(self):
        while self.running:
            try:
                frame = self.frame_producer.frame_cache.popleft()
                t_cap = self.frame_producer.ts_cache.popleft()
                fid  = self.frame_producer.id_cache.popleft()
            except IndexError:
                time.sleep(0.001); continue

            keypoints_list, scores_list, bbox_list = self.run_inference(
                self.onnx_session, self.input_size, frame)

            for idx, (keypoints, scores) in enumerate(zip(keypoints_list, scores_list)):
                fused_keypoints = []

                for i, (keypoint, score) in enumerate(zip(keypoints, scores)):
                    kf = self.kalman_filters[i]

                    # 1) 若尚未初始化，**不管分數**，先用目前量測初始化
                    if np.all(kf.statePost == 0):
                        kf.statePost = np.array([keypoint[0], keypoint[1], 0, 0], dtype=np.float32)
                        kf.errorCovPost = np.eye(4, dtype=np.float32) * 1.0

                    # 2) 預測
                    kf.predict()

                    # 3) 動態信任度 & 量測雜訊
                    w, Rval = self._trust_and_R(score)
                    kf.measurementNoiseCov[:] = np.eye(2, dtype=np.float32) * Rval

                    # 4) 一律校正（低分只是 R 很大而已）
                    meas = np.array([[np.float32(keypoint[0])],
                                    [np.float32(keypoint[1])]], dtype=np.float32)
                    kf.correct(meas)

                    # 5) 直接輸出 KF 融合後的狀態（已同時考慮預測與量測）
                    px, py = float(kf.statePost[0]), float(kf.statePost[1])
                    fused_keypoints.append((int(px), int(py)))

                keypoints_list[idx] = fused_keypoints

            # 單人
            if len(keypoints_list) > 1:
                keypoints_list = keypoints_list[:1]
                scores_list = scores_list[:1]
                bbox_list   = bbox_list[:1]

            # 推理結束時間
            t_infer_end = self.clock.now_perf()

            self.result_queue.put((frame, keypoints_list, scores_list, bbox_list, t_cap, fid, t_infer_end))


    def _trust_and_R(self, score: float):
        # 線性把 score 壓到 [0,1]
        if score is None:
            w = 0.0
        else:
            w = (score - self.s_low) / (self.s_high - self.s_low)
            w = 0.0 if w < 0 else (1.0 if w > 1.0 else w)
        # 依信任度決定 R：w 越大 R 越小
        Rval = self.r_max - w * (self.r_max - self.r_min)
        return w, Rval


    def stop(self):
        self.running = False

class video_controller(object):
    def __init__(self, ui):
        self.clock = Clock()
        self.ui = ui

        # 建立 result_queue 用於「推理線程」→「video_controller」
        self.result_queue = Queue()

        self.Trans = True  # 修正 draw_debug 裡面用 if self.Trans
        self.rest_touch_start_time = None
        self.rest_time = 0
        self.first_rest_time = 0
        self.rest_time_list = []
        self.add_rest_time = True    # 在start把rest_time加入rest_time_list
        self.record_first_rest_time = False # 在rest把first_rest_time記起
        self.correct_cone_num = 0

        # 平行四邊形上下界設定
        self.right_para_top = (123,124)
        self.right_para_bottom = (12,16)
        self.left_para_top = (153,163)
        self.left_para_bottom = (523,623)
        self.middle_para_top = (153,223)
        self.middle_para_bottom = (723,823)

        # 平行四邊形寬度設定
        self.width_corner = 35
        self.width_mid = 50

        # 當計算完四個頂點後，儲存於：
        self.right_parallelogram = []  # 內含 4 個 (x, y) 頂點
        self.left_parallelogram = []   # 內含 4 個 (x, y) 頂點
        self.middle_parallelogram = []   # 內含 4 個 (x, y) 頂點

        # ===== 直接在 __init__ 指定三個角錐碰撞箱（各四頂點）=====
        MIDDLE_BOX = [(618, 480), (690, 480), (675, 622), (617, 623)]
        LEFT_BOX   = [(81, 353), (174, 351), (320, 630), (258, 632)]
        RIGHT_BOX  = [(1118, 355), (1196, 359), (1016, 626), (960, 625)]

        self.set_collision_boxes(RIGHT_BOX, LEFT_BOX, MIDDLE_BOX)

        # ===== Boundary line endpoints (4 points) =====
        # 左邊界：兩點
        self.left_boundary_p1 = (497, 0)
        self.left_boundary_p2 = (569, 720)

        # 右邊界：兩點
        self.right_boundary_p1 = (829, 0)
        self.right_boundary_p2 = (703, 720)

        self.list_trans_points = []
        self.qpixmap_fix_width = 1280  # 16x9 = 1920x1080 = 1280x720 = 800x450
        self.qpixmap_fix_height = 720
        self.current_frame_no = 0
        self.videoplayer_state = "pause"  # default mode when program open or after reset 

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
        self.orignal_timer = Timer(now_func=self.clock.now_perf)
        self.ready_timer = Timer(now_func=self.clock.now_perf)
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

        # single arrow - random
        self.pattern_list_1 = ["<", ">"] * 4
        random.shuffle(self.pattern_list_1)

        # single arrow - order
        self.pattern_list_2 = ["<", ">"] * 4

        # simon task - LgRr
        self.pattern_list_3 = ["left_green", "right_green", "left_red", "right_red"] * 2
        random.shuffle(self.pattern_list_3)

        # simon task - LrRg
        self.pattern_list_4 = ["left_red", "right_red", "left_green", "right_green"] * 2
        random.shuffle(self.pattern_list_4)

        # five arrows - random
        self.pattern_list_5 = [">><>>", ">>>>>", "<<><<", "<<<<<"] * 2
        random.shuffle(self.pattern_list_5)

        # stroop task - LgRr
        self.pattern_list_6 = ["color_green_mean_red", "color_red_mean_red", "color_red_mean_green", "color_green_mean_green"] * 2
        random.shuffle(self.pattern_list_6)

        # stroop task - LrRg
        self.pattern_list_7 = ["color_red_mean_green", "color_green_mean_green", "color_green_mean_red", "color_red_mean_red"] * 2
        random.shuffle(self.pattern_list_7)

        # simon task - neutral - random
        self.pattern_list_8 = ["left_white", "right_white"] * 4
        random.shuffle(self.pattern_list_8)

        # simon task - neutral - ordered
        self.pattern_list_9 = ["left_white", "right_white"] * 4

        self.pattern_selected = 0

        self.touch_cone = False
        self.back_center = True
        self.leave_center = False
        self.touch_cooldown_until = 0.0

        self.reaction_time_2_ok = False

        self.parser = argparse.ArgumentParser()
        self.parser.add_argument(
            "--model",
            type=str,
            default='saved_model_192x256/model_float32.onnx',
            #default='../saved_model_192x256/model_float32.onnx',      #for conda
        )
        self.parser.add_argument("--input_size", type=str, default='192,256')
        self.parser.add_argument("--keypoint_score", type=float, default=0.3)
        self.parser.add_argument("--bbox_score_th", type=float, default=0.3)
        self.args = self.parser.parse_args()
        self.model_path = self.args.model
        self.input_size = self.args.input_size.split(',')
        self.input_size = [int(i) for i in self.input_size]
        self.keypoint_score_th = self.args.keypoint_score
        self.bbox_score_th = self.args.bbox_score_th

        self.record_queue = Queue(maxsize=3)

        # frame-base
        self.latest_t_cap = None      # 保存最近一次「與 self.keypoints_list 同步」的擷取時間戳
        self.trial_start_t_cap = None # 每次 trial 的 t_cap 起點

        self.t_stim_onset    = None  # 刺激真正開始那一幀的 t_cap
        self.t_boundary_cross = None # 越界（最終採用的那次）那一幀的 t_cap
        self.t_cone_touch    = None  # 碰到左右角錐那一幀的 t_cap
        self.t_back_center   = None  # 回到中心成立那一幀的 t_cap

        # frame-base debug
        self.latest_fid = None
        self.fid_stim_onset = None
        self.fid_boundary_cross = None
        self.fid_cone_touch = None
        self.fid_back_center = None

        # 建立 FrameCaptureThread 的時候，傳入錄影隊列
        self.frame_capture_thread = FrameCaptureThread(
            camera_index=CAMERA_INDEX,
            clock=self.clock,
            cache_size=128,  # 想要的緩衝長度
            record_queue=self.record_queue,
        )
        self.frame_capture_thread.start()

        # 初始化线程
        self.inference_thread = InferenceThread(
            clock=self.clock,
            model_path=self.model_path,
            input_size=self.input_size,
            keypoint_score_th=self.keypoint_score_th,
            bbox_score_th=self.bbox_score_th,
            frame_producer=self.frame_capture_thread,
            result_queue=self.result_queue
        )
        self.inference_thread.start()

        # 初始化 VideoRecordingThread
        self.video_recording_thread = None

        # 建立 FrameCaptureThread 時，設定回呼函數
        def first_frame_callback():
            self.ready_timer.stop()

        self.frame_capture_thread.on_first_frame = first_frame_callback

        # 綁定 UI 上的按鈕事件
        self.ui.start_btn.config(command=self.start)
        self.ui.stop_btn.config(command=self.stop)
        self.ui.reset_btn.config(command=self.reset)
        self.ui.clear_btn.config(command=self.clear_boxes)
        self.ui.export_btn.config(command=self.record)
        self.ui.correction_btn.config(command=self.toggle_coordinate_stream)

        self.ui.hide_stimuli()
        self.ui.hide_cross()
        self.ui.hide_countdown()

        self.recorded = False

        # 定義攝影機延遲時間（單位：秒）
        self.camera_delay = 0.203  # 相機delay時間

        self.last_screenshot_time = 0.0

        self.show_plus_time = 0

        self._poll_after_id = None
        self._schedule_poll()

        # panel bind
        self.ui.panel.bind("<Button-1>", self.on_panel_click)

        # 超時判定
        self.overtime_start = None       # 記錄刺激物消失後開始計時的時間
        self.overtime_triggered = False  # 是否已觸發超時狀態
        self.overtime = 10

        # 座標偵測計時
        self.next_coordinate_check_time = self.clock.now_perf()
        self.coord_streaming = False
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
        
        # 開關校正顯示
        self.init_coordinate_streaming()

        # frame-base verification
        self._tcap_prev = None
        self._tcap_log = []          # 存 (idx, t_cap, dt, nframes, err_ms)
        self._tcap_log_max = 3000
        self._tcap_idx = 0
            
    def poll_inference_result(self):
        processed = 0
        while True:
            try:
                item = self.result_queue.get_nowait()   # ← 非阻塞
            except Empty:
                break
            else:
                self.on_inference_result(item)
                processed += 1

        # 續排下一輪，並記錄 id
        self._poll_after_id = self.ui.root.after(8, self.poll_inference_result)  # 8~16ms 即可
        
    def start_coordinate_check_timer(self):
        now = self.clock.now_perf()

        # 只有在「按鈕已開啟」且「videoplayer_state == 'pause'」時才跑
        if self.coord_streaming and self.videoplayer_state == "pause":
            if now >= self.next_coordinate_check_time:
                cache = getattr(self, 'frame_capture_thread', None)
                if cache and cache.frame_cache:
                    self.check_coordinate()
                    self.next_coordinate_check_time = now + 5.0

        # 維持原本的 1ms 輪詢
        self.ui.root.after(1, self.start_coordinate_check_timer)


    def on_inference_result(self, result):
        raw_frame, keypoints_list, scores_list, bbox_list, t_cap, fid, t_infer_end = result

        # ===== DEBUG: log t_cap stream (processed frames) =====
        self._tcap_idx += 1
        dt = None
        n = None
        err_ms = None

        if self._tcap_prev is not None:
            dt = t_cap - self._tcap_prev
            # 推估這個 dt 等於幾個 frame interval（若大量掉幀會變成 2,3,4...）
            n = int(round(dt * FPS))
            err_ms = (dt - (n / FPS)) * 1000.0

        self._tcap_prev = t_cap

        self._tcap_log.append((self._tcap_idx, t_cap, dt, n, err_ms))
        if len(self._tcap_log) > self._tcap_log_max:
            self._tcap_log.pop(0)

        # 每 30 幀印一次，避免刷爆 console 影響 timing
        if (self._tcap_idx % 30 == 0) and (dt is not None):
            print(f"[t_cap] idx={self._tcap_idx:5d}  t={t_cap:.6f}  dt={dt:.6f}  n~{n}  err={err_ms:+.2f} ms")
        # ===== DEBUG: log t_cap stream (processed frames) =====

        self.keypoints_list = keypoints_list
        self.scores_list = scores_list
        self.bbox_list = bbox_list
        self.latest_t_cap = t_cap
        self.latest_fid = fid

        self.pattern_selected = self.ui.get_selected_pattern()

        # 只給 UI 用的拷貝，避免污染 raw
        display_frame = raw_frame.copy()

        # 更新遊戲邏輯
        self.update_game_logic()

        # 繪製結果並顯示
        self.__update_points_onscreen(display_frame)

    def update_game_logic(self):
        if(self.videoplayer_state == "start"):
            
            current_time = self.orignal_timer.get_elapsed_time() - self.camera_delay  # 減去延遲時間
            self.ready_time = self.ready_timer.get_elapsed_time() - self.camera_delay  # 減去延遲時間

            if self.pattern_selected in [1, 2, 3, 4, 5, 6, 7, 8, 9]:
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
                # 當第一次進入此區段時，記錄超時起始時間
                if self.overtime_start is None:
                    self.overtime_start_t = self.latest_t_cap
                
                # 檢查從刺激物消失到現在是否已超過N秒，且手離開中心（self.leave_center 為 True）
                if (self.latest_t_cap - self.overtime_start_t) >= self.overtime and self.leave_center and not self.overtime_triggered:
                    self.cone_matched = "Overtime"
                    self.overtime_triggered = True
                    self.ui.show_overtime()  # 顯示超時的 X
                    self.ui.hide_stimuli()

                    if self.pattern_selected in [3, 4, 5, 6, 7]:
                        # 如果沒碰到才要做額外計算 不然會多算一次
                        if not self.touch_cone:
                            # 干擾與非干擾的判斷
                            if self.mode in [21, 22]:  # 干擾
                                self.interfere_num += 1
                                print("太久")
                            else:  # 無干擾
                                self.no_interfere_num += 1
                                print("太久")
                            
                    elif self.pattern_selected in [1, 2, 8, 9]:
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
                    self.t_stim_onset = None
                    self.t_boundary_cross = None
                    self.t_cone_touch = None
                    self.t_back_center = None          
            
                # 先確保有最新 frame-base 時間戳，沒有就先不要跑計時邏輯
                if self.latest_t_cap is None:
                    return
                ###################顯示控制#######################
                #時間還小於隨機亂數時秀 "+"，隨機亂數來源未定
                if self.orignal_timer.get_elapsed_time() <= self.show_plus_time:
                    self.ui.show_cross()
                    # trial 開始（+ 出現）的時間戳，用當前這一幀的 t_cap（frame-base）只記一次
                    if self.trial_start_t_cap is None:
                        self.trial_start_t_cap = self.latest_t_cap
                        #print(self.trial_start_t_cap)
                #時間大於隨機亂數
                else:
                    self.ui.hide_cross()
                    # ===== 刺激 onset 用「第一個進入 stimulus 區段的那一幀」的 latest_t_cap =====
                    if self.latest_t_cap is not None and self.t_stim_onset is None:
                        self.t_stim_onset = self.latest_t_cap
                        self.fid_stim_onset = self.latest_fid

                    #受試者還沒離開中心前秀 "><"
                    if not self.leave_center : 
                        if self.pattern_selected == 1:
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

                        elif self.pattern_selected == 3:   # simon
                            stim_str = self.pattern_list_3[self.set]  # 例如 "<"
                            self.ui.show_stimuli(stim_str)
                            if self.pattern_list_3[self.set] == "right_green":  #干擾向左
                                self.mode = 21
                                self.correct_cone_num = 0
                            elif self.pattern_list_3[self.set] == "right_red":#不干擾向右
                                self.mode = 12
                                self.correct_cone_num = 1
                            elif self.pattern_list_3[self.set] == "left_red":#干擾向右
                                self.mode = 22
                                self.correct_cone_num = 1
                            elif self.pattern_list_3[self.set] == "left_green":#不干擾向左
                                self.mode = 11
                                self.correct_cone_num = 0

                        elif self.pattern_selected == 4:  # simon
                            stim_str = self.pattern_list_4[self.set]  # 例如 "<"
                            self.ui.show_stimuli(stim_str)
                            if self.pattern_list_4[self.set] == "right_red":  #干擾向左
                                self.mode = 21
                                self.correct_cone_num = 0
                            elif self.pattern_list_4[self.set] == "right_green":#不干擾向右
                                self.mode = 12
                                self.correct_cone_num = 1
                            elif self.pattern_list_4[self.set] == "left_green":#干擾向右
                                self.mode = 22
                                self.correct_cone_num = 1
                            elif self.pattern_list_4[self.set] == "left_red":#不干擾向左
                                self.mode = 11
                                self.correct_cone_num = 0

                        elif self.pattern_selected == 5:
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

                        elif self.pattern_selected == 6:  # stroop - LgRr
                            stim_str = self.pattern_list_6[self.set]  # 例如 ">><>>"
                            self.ui.show_stimuli(stim_str)
                            if self.pattern_list_6[self.set] == "color_green_mean_red":  #干擾向左
                                self.mode = 21
                                self.correct_cone_num = 0
                            elif self.pattern_list_6[self.set] == "color_red_mean_red":#不干擾向右
                                self.mode = 12
                                self.correct_cone_num = 1
                            elif self.pattern_list_6[self.set] == "color_red_mean_green":#干擾向右
                                self.mode = 22
                                self.correct_cone_num = 1
                            elif self.pattern_list_6[self.set] == "color_green_mean_green":#不干擾向左
                                self.mode = 11
                                self.correct_cone_num = 0

                        elif self.pattern_selected == 7:  # stroop - LrRg
                            stim_str = self.pattern_list_7[self.set]  # 例如 ">><>>"
                            self.ui.show_stimuli(stim_str)
                            if self.pattern_list_7[self.set] == "color_red_mean_green":  #干擾向左
                                self.mode = 21
                                self.correct_cone_num = 0
                            elif self.pattern_list_7[self.set] == "color_green_mean_green":#不干擾向右
                                self.mode = 12
                                self.correct_cone_num = 1
                            elif self.pattern_list_7[self.set] == "color_green_mean_red":#干擾向右
                                self.mode = 22
                                self.correct_cone_num = 1
                            elif self.pattern_list_7[self.set] == "color_red_mean_red":#不干擾向左
                                self.mode = 11
                                self.correct_cone_num = 0

                        elif self.pattern_selected == 8:  # simon - neuturl - random
                            stim_str = self.pattern_list_8[self.set]  # 例如 "<"
                            self.ui.show_stimuli(stim_str)
                            if self.pattern_list_8[self.set] == "left_white":  #向左
                                self.mode = 1
                                self.correct_cone_num = 0
                            elif self.pattern_list_8[self.set] == "right_white": #向右
                                self.mode = 2
                                self.correct_cone_num = 1
                        
                        elif self.pattern_selected == 9:  # simon - neuturl - ordered
                            stim_str = self.pattern_list_9[self.set]  # 例如 "<"
                            self.ui.show_stimuli(stim_str)
                            if self.pattern_list_9[self.set] == "left_white":  #向左
                                self.mode = 1
                                self.correct_cone_num = 0
                            elif self.pattern_list_9[self.set] == "right_white": #向右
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
                                    # 觸發後 0.5 毫秒內不再接受新觸發
                                    nowp = self.clock.now_perf()
                                    if nowp < self.touch_cooldown_until:
                                        pass  # 冷卻中，不觸發
                                    else:
                                        self.touch_cooldown_until = nowp + 0.5  # 500ms 約 15 幀的隔離
                                        # 代表摸到「左框框」
                                        # 只在尚未 touch_cone 時才觸發一次
                                        if not self.touch_cone:
                                            # ===== 記錄 cone touch 時刻（frame-based）=====
                                            self.t_cone_touch = self.latest_t_cap
                                            self.fid_cone_touch = self.latest_fid
                                            # boundary 還沒被記到就不算（防呆）
                                            if self.t_boundary_cross is None:
                                                return
                                            self.action_goto_time = self.t_cone_touch - self.t_boundary_cross
                                            # ===== 記錄 cone touch 時刻（frame-based）=====
                                            
                                            self.cone_number = 0  # 左邊角錐
                                            self.touch_cone = True
                                            self.leave_center = True

                                            # 檢查刺激物類型（pattern_selected）與正確性
                                            if self.pattern_selected in [3, 4, 5, 6, 7]:
                                                # 干擾與非干擾的判斷
                                                if self.mode in [21, 22]:  # 干擾
                                                    self.interfere_num += 1
                                                    if self.cone_number == self.correct_cone_num:  # 干擾正確
                                                        if self.boundary_crossed_flag:
                                                            self.cone_matched = "Exceed"
                                                            #print("超過")
                                                        else:
                                                            self.cone_matched = "Correct"
                                                            #print("正確")
                                                        #self.interfere_correct += 1
                                                    else:
                                                        self.cone_matched = "Misstep"  # 干擾錯誤
                                                        #print("錯誤")
                                                else:  # 無干擾
                                                    self.no_interfere_num += 1
                                                    if self.cone_number == self.correct_cone_num:
                                                        if self.boundary_crossed_flag:
                                                            self.cone_matched = "Exceed"
                                                            #print("超過")
                                                        else:
                                                            self.cone_matched = "Correct"
                                                            #print("正確")
                                                        #self.no_interfere_correct += 1
                                                    else:
                                                        self.cone_matched = "Misstep"
                                                        #print("錯誤")
                                            elif self.pattern_selected in [1, 2, 8, 9]:
                                                # 檢查摸到的角錐是否錯誤
                                                if self.mode in [1, 2]:
                                                    if self.cone_number == self.correct_cone_num: 
                                                        if self.boundary_crossed_flag:
                                                            self.cone_matched = "Exceed"
                                                            self.no_interfere_num += 1
                                                            #print("124")
                                                        else:
                                                            self.cone_matched = "Correct"
                                                            self.no_interfere_num += 1
                                                            #print("125")
                                                        #self.no_interfere_correct += 1
                                                    else:
                                                        self.cone_matched = "Misstep"
                                                        self.no_interfere_num += 1
                                                        #print("126")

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
                                    # 觸發後 0.5 毫秒內不再接受新觸發
                                    nowp = self.clock.now_perf()
                                    if nowp < self.touch_cooldown_until:
                                        pass  # 冷卻中，不觸發
                                    else:
                                        self.touch_cooldown_until = nowp + 0.5  # 500ms 約 15 幀的隔離
                                        # 代表摸到「右框框」
                                        if not self.touch_cone:
                                            # ===== 記錄 cone touch 時刻（frame-based）=====
                                            self.t_cone_touch = self.latest_t_cap
                                            self.fid_cone_touch = self.latest_fid
                                            # boundary 還沒被記到就不算（防呆）
                                            if self.t_boundary_cross is None:
                                                return
                                            self.action_goto_time = self.t_cone_touch - self.t_boundary_cross
                                            # ===== 記錄 cone touch 時刻（frame-based）=====

                                            self.cone_number = 1  # 右邊角錐
                                            self.touch_cone = True
                                            self.leave_center = True

                                            # 檢查刺激物類型（pattern_selected）與正確性
                                            if self.pattern_selected in [3, 4, 5, 6, 7]:
                                                # 干擾與非干擾的判斷
                                                if self.mode in [21, 22]:  # 干擾
                                                    self.interfere_num += 1
                                                    if self.cone_number == self.correct_cone_num:  # 干擾正確
                                                        if self.boundary_crossed_flag:
                                                            self.cone_matched = "Exceed"
                                                            #print("超過")
                                                        else:
                                                            self.cone_matched = "Correct"
                                                            #print("正確")
                                                        #self.interfere_correct += 1
                                                    else:
                                                        self.cone_matched = "Misstep"  # 干擾錯誤
                                                        #print("錯誤")
                                                else:  # 無干擾
                                                    self.no_interfere_num += 1
                                                    if self.cone_number == self.correct_cone_num:
                                                        if self.boundary_crossed_flag:
                                                            self.cone_matched = "Exceed"
                                                            #print("超過")
                                                        else:
                                                            self.cone_matched = "Correct"
                                                            #print("正確")
                                                        #self.no_interfere_correct += 1
                                                    else:
                                                        self.cone_matched = "Misstep"
                                                        #print("錯誤")
                                            elif self.pattern_selected in [1, 2, 8, 9]:
                                                if self.mode in [1, 2]:
                                                    if self.cone_number == self.correct_cone_num: 
                                                        if self.boundary_crossed_flag:
                                                            self.cone_matched = "Exceed"
                                                            self.no_interfere_num += 1
                                                            #print("124")
                                                        else:
                                                            self.cone_matched = "Correct"
                                                            self.no_interfere_num += 1
                                                            #print("125")
                                                        #self.no_interfere_correct += 1
                                                    else:
                                                        self.cone_matched = "Misstep"
                                                        self.no_interfere_num += 1
                                                        #print("126")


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
                                            # ===== 記錄回中心時刻（frame-based）=====
                                            self.t_back_center = self.latest_t_cap
                                            self.fid_back_center = self.latest_fid

                                            # 防呆：必要事件缺一不可（非 overtime 正常 trial）
                                            if self.t_stim_onset is None or self.t_boundary_cross is None or self.t_cone_touch is None:
                                                return

                                            self.reaction_time   = self.t_boundary_cross - self.t_stim_onset
                                            self.action_goto_time = self.t_cone_touch - self.t_boundary_cross           # AG
                                            action_back_time     = self.t_back_center - self.t_cone_touch               # AB
                                            self.motor_time      = self.t_back_center - self.t_boundary_cross           # Motor = AG+AB
                                            response_time        = self.t_back_center - self.t_stim_onset               # Response = reaction + motor
                                            # ===== 記錄回中心時刻（frame-based）=====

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
                                                self.hr_list = []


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
                                                
                                                # frame-base debug
                                                def show_check(name, t1, t2, f1, f2):
                                                    dt = t2 - t1
                                                    df = f2 - f1
                                                    dt_fc = df / FPS
                                                    resid_ms = (dt - dt_fc) * 1000.0
                                                    print(f"{name:5s} frames={df:4d}  frames/FPS={dt_fc:7.3f}  tcap={dt:7.3f}  resid={resid_ms:+6.1f} ms")

                                                print("==== frame-vs-time check ====")
                                                show_check("RT",   self.t_stim_onset,    self.t_boundary_cross, self.fid_stim_onset,    self.fid_boundary_cross)
                                                show_check("AG",   self.t_boundary_cross,self.t_cone_touch,     self.fid_boundary_cross,self.fid_cone_touch)
                                                show_check("AB",   self.t_cone_touch,    self.t_back_center,   self.fid_cone_touch,    self.fid_back_center)
                                                show_check("RESP", self.t_stim_onset,    self.t_back_center,   self.fid_stim_onset,    self.fid_back_center)
                                                print("=============================")

                                            # 最後重置 boundary_crossed_flag 為 False，供下一趟使用
                                            self.boundary_crossed_flag = False

                                            self.trial_start_t_cap = None
                                            
                                            # 判斷是否已經8趟 or 小於最大trip
                                            if self.set >= 8:
                                                if self.trip < self.maxtrip:
                                                    self.videoplayer_state = "rest"
                                                    self.ui.show_rest()
                                                    self.ui.hide_stimuli
                                                else:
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

                                            # ===== clear frame-based event timestamps =====
                                            self.t_stim_onset = None
                                            self.t_boundary_cross = None
                                            self.t_cone_touch = None
                                            self.t_back_center = None

                            # 如果已經回到中心，再離開時就算下一趟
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
                self.first_rest_time = self.clock.now_perf()
                self.record_first_rest_time = True

            self.rest_time = self.clock.now_perf() - self.first_rest_time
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
                            self.rest_touch_start_time = self.clock.now_perf()
                        else:
                            # 若超過五秒
                            if self.clock.now_perf() - self.rest_touch_start_time >= 5:
                                # 休息結束
                                self.trip += 1
                                random.shuffle(self.pattern_list_1)
                                random.shuffle(self.pattern_list_3)
                                random.shuffle(self.pattern_list_4)
                                random.shuffle(self.pattern_list_5)
                                random.shuffle(self.pattern_list_6)
                                random.shuffle(self.pattern_list_7)
                                random.shuffle(self.pattern_list_8)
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
                                self.trial_start_t_cap = None
                                self.ui.hide_rest()
                    else:
                        # 離開中心就重置
                        self.rest_touch_start_time = None

        if self.videoplayer_state == "stop":                
            if not self.already_stopped:
                # UI 顯示結束
                self.stop()
                self.plot_hr_segments()
                self.ui.set_instruction_display("FINISH!!")
                self.total_reaction_time_no_in = sum(self.reaction_time_list_no_in)
                self.total_motor_time_no_in = sum(self.motor_time_list_no_in)
                self.total_reaction_time_in = sum(self.reaction_time_list_in)
                self.total_motor_time_in = sum(self.motor_time_list_in)
                self.player_id = self.ui.get_selected_player_id()
                self.selected_stage = self.ui.get_selected_test_stage()
                # 計算各種資料
                if self.pattern_selected in [3, 4, 5, 6, 7]:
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
                elif self.pattern_selected in [1, 2, 8, 9]:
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
                    print("No select any pattern mode")


                self.ui.update_log_display(self.output_text)
                self.already_stopped = True
                self.orignal_timer.stop()

        if self.videoplayer_state == "reset":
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

        #=== [3] 畫左右邊界線（根據 2 points）===
        lb1 = tuple(map(int, self.left_boundary_p1))
        lb2 = tuple(map(int, self.left_boundary_p2))
        cv.line(frame, lb1, lb2, (0, 255, 255), 2)
        cv.putText(frame, "Left Boundary", (lb1[0] + 5, max(30, lb1[1] + 30)),
                cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        rb1 = tuple(map(int, self.right_boundary_p1))
        rb2 = tuple(map(int, self.right_boundary_p2))
        cv.line(frame, rb1, rb2, (0, 255, 255), 2)
        cv.putText(frame, "Right Boundary", (rb1[0] + 5, max(30, rb1[1] + 30)),
                cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    

        #=== [4] 在 frame 上畫一些字 (時間等) ===
        cv.putText(frame,
                f"Current Time: {current_time:.3f} s",
                (5, 50), 
                cv.FONT_HERSHEY_SIMPLEX, 
                1.5, 
                (0, 0, 255), 2, 
                cv.LINE_AA)

        #=== [5] frame -> update_panel ===
        self.ui.update_panel(frame)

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
                if xy != (0,0) and score >= keypoint_score_th:
                    cv.circle(debug_image, xy, 3, (0, 255, 0), -1)
                elif xy != (0,0) and score < keypoint_score_th:
                    cv.circle(debug_image, xy, 3, (0, 0, 255), -1)

        # Draw bbox
        for bbox in bbox_list:
            if bbox[4] > bbox_score_th:
                cv.rectangle(debug_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                             (0, 255, 0), 2)
    
    def reset_time(self):
        self._cancel_poll()

        # 1) 暫停擷取（不關閉相機）
        if getattr(self, "frame_capture_thread", None):
            self.frame_capture_thread.pause()

        # 2) 停推論（可重建）
        if getattr(self, "inference_thread", None):
            self.inference_thread.stop()
            self.inference_thread.join(timeout=2)

        # 3) 清空結果佇列與本地狀態
        try:
            while not self.result_queue.empty():
                self.result_queue.get_nowait()
        except: pass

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
        self.width_corner = 35
        self.width_mid = 50

        # 當計算完四個頂點後，儲存於：
        self.right_parallelogram = []  # 內含 4 個 (x, y) 頂點
        self.left_parallelogram = []   # 內含 4 個 (x, y) 頂點
        self.middle_parallelogram = [] # 內含 4 個 (x, y) 頂點

        # ===== 直接在 __init__ 指定三個角錐碰撞箱（各四頂點）=====
        MIDDLE_BOX = [(618, 480), (690, 480), (675, 622), (617, 623)]
        LEFT_BOX   = [(81, 353), (174, 351), (320, 630), (258, 632)]
        RIGHT_BOX  = [(1118, 355), (1196, 359), (1016, 626), (960, 625)]

        self.set_collision_boxes(RIGHT_BOX, LEFT_BOX, MIDDLE_BOX)

        # ===== Boundary line endpoints (4 points) =====
        # 左邊界：兩點
        self.left_boundary_p1 = (497, 0)
        self.left_boundary_p2 = (569, 720)

        # 右邊界：兩點
        self.right_boundary_p1 = (829, 0)
        self.right_boundary_p2 = (703, 720)
        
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
        self.orignal_timer = Timer(now_func=self.clock.now_perf)
        self.ready_timer = Timer(now_func=self.clock.now_perf)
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

        # single arrow - random
        self.pattern_list_1 = ["<", ">"] * 4
        random.shuffle(self.pattern_list_1)

        # single arrow - order
        self.pattern_list_2 = ["<", ">"] * 4
        #self.pattern_list_2 = ["<", ">" , ">", "<" , ">", "<" , ">", "<"]

        # simon task - LgRr
        self.pattern_list_3 = ["left_green", "right_green", "left_red", "right_red"] * 2
        random.shuffle(self.pattern_list_3)

        # simon task - LrRg
        self.pattern_list_4 = ["left_red", "right_red", "left_green", "right_green"] * 2
        random.shuffle(self.pattern_list_4)

        # five arrows - random
        self.pattern_list_5 = [">><>>", ">>>>>", "<<><<", "<<<<<"] * 2
        random.shuffle(self.pattern_list_5)

        # stroop task - LgRr
        self.pattern_list_6 = ["color_green_mean_red", "color_red_mean_red", "color_red_mean_green", "color_green_mean_green"] * 2
        random.shuffle(self.pattern_list_6)

        # stroop task - LrRg
        self.pattern_list_7 = ["color_red_mean_green", "color_green_mean_green", "color_green_mean_red", "color_red_mean_red"] * 2
        random.shuffle(self.pattern_list_7)

        # simon task - neutral - random
        self.pattern_list_8 = ["left_white", "right_white"] * 4
        random.shuffle(self.pattern_list_8)

        # simon task - neutral - ordered
        self.pattern_list_9 = ["left_white", "right_white"] * 4

        self.pattern_selected = 0

        self.touch_cone = False
        self.back_center = True
        self.leave_center = False
        self.touch_cooldown_until = 0.0

        self.reaction_time_2_ok = False

        print("[video_controller] Reset state variables.", flush=True)
        # --- 重新建立線程 ---
        # 添加小延遲以確保資源釋放完成
        time.sleep(0.1)

        # frame-base
        self.latest_t_cap = None      # 保存最近一次「與 self.keypoints_list 同步」的擷取時間戳
        self.trial_start_t_cap = None # 每次 trial 的 t_cap 起點

        self.t_stim_onset    = None  # 刺激真正開始那一幀的 t_cap
        self.t_boundary_cross = None # 越界（最終採用的那次）那一幀的 t_cap
        self.t_cone_touch    = None  # 碰到左右角錐那一幀的 t_cap
        self.t_back_center   = None  # 回到中心成立那一幀的 t_cap

        # frame-base debug
        self.latest_fid = None
        self.fid_stim_onset = None
        self.fid_boundary_cross = None
        self.fid_cone_touch = None
        self.fid_back_center = None

        # 初始化线程
        self.inference_thread = InferenceThread(
            clock=self.clock,
            model_path=self.model_path,
            input_size=self.input_size,
            keypoint_score_th=self.keypoint_score_th,
            bbox_score_th=self.bbox_score_th,
            frame_producer=self.frame_capture_thread,
            result_queue=self.result_queue
        )
        self.inference_thread.start()

        # 恢復擷取（會自動暖機丟掉前幾幀）
        self.frame_capture_thread.resume()

        # 重新排一次 UI 輪詢
        self._schedule_poll()

        # 初始化 VideoRecordingThread
        #self.video_recording_thread = VideoRecordingThread(
        #    folder='raw_data',  # 建議使用底線避免空格問題
        #    fourcc='mp4v',
        #    fps=FPS,
        #    frame_size=(1280, 720),
        #    output_filename=None  # 或指定檔名
        #)
        #self.video_recording_thread.start()
        self.video_recording_thread = None


        # 綁定 UI 上的按鈕事件（如果需要重新綁定）
        self.ui.start_btn.config(command=self.start)
        self.ui.stop_btn.config(command=self.stop)
        self.ui.reset_btn.config(command=self.reset)
        self.ui.clear_btn.config(command=self.clear_boxes)
        self.ui.export_btn.config(command=self.record)
        self.ui.correction_btn.config(command=self.toggle_coordinate_stream)

        # UI清空
        self.ui.hide_countdown()
        self.ui.hide_cross()
        self.ui.hide_stimuli()
        self.ui.update_log_display(" ")
        self.ui.set_instruction_display(" ")
        self.ui.hide_rest()
        self.ui.hide_overtime() 

        self.recorded = False

        # 定義攝影機延遲時間（單位：秒）
        self.camera_delay = 0.203  # 相機 delay 時間

        self.last_screenshot_time = 0.0
        self.show_plus_time = 0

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

        # 座標偵測計時
        self.last_coordinate_check_time = self.clock.now_perf()
        self.next_coordinate_check_time = self.clock.now_perf()
        self.coord_streaming = False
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

        # 開關校正顯示
        self.init_coordinate_streaming()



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
            self.video_recording_thread = VideoRecordingThread(
                folder='raw_data',
                fps=FPS,                       # 全域 fps
                frame_size=(1280, 720),
                frame_queue=self.record_queue,
                frame_producer=self.frame_capture_thread,
                id=self.ui.get_selected_player_id(),
                copy_frame=False               # 若擔心併發可設 True（但更吃效能）
            )
            self.video_recording_thread.start()

        # 3) 重新啟 ready_timer —— 不用重建 capture thread
        self.ready_timer.stop()
        self.ready_timer.start()
                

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
        
        if self.pattern_selected in [1, 2, 8, 9]:
            if self.pattern_selected == 1:   pattern_label = "single arrow - random"  
            elif self.pattern_selected == 2: pattern_label = "single arrow - ordered"
            elif self.pattern_selected == 8: pattern_label = "simon - neuturl - random"
            elif self.pattern_selected == 9: pattern_label = "simon - neuturl - ordered"

            # 前置資訊（每行都是一列）
            data = [
                ["--------------------------------------------------"],
                ["Player ID:", "", self.player_id, "", "Pretest or posttest:", "", self.selected_stage],
                ["max trip:", "", self.maxtrip],
                ["Pattern mode:", "", pattern_label],
                ["Accuracy :", "", "", f"{self.no_interfere_accuracy:.3f}", "%"],
                ["Mean reaction time:", "", "", f"{self.mean_reaction_time_no_in:.3f}", "s"],
                ["Mean motor time:", "", "", f"{self.mean_motor_time_no_in:.3f}", "s"],
                ["Mean response time:", "", "", f"{self.mean_response_time_no_in:.3f}", "s"],
                ["Stdev reaction time:", "", "", f"{self.stdev_reaction_time_no_in:.3f}", "s"],
                ["Stdev motor time:", "", "", f"{self.stdev_motor_time_no_in:.3f}", "s"],
                ["Stdev response time:", "", "", f"{self.stdev_response_time_no_in:.3f}", "s"],
            ]

            # Array 資料（No inference）
            data.append(["Congruent (No inference) Array Data"])

            row_direction_no_in = ["direction(1 for left, 2 for right)", "", ""] + self.mode_list_no_in
            row_outcome         = ["trial_outcomes", "", ""] + self.trial_outcomes_no_in
            row_r_no_in         = ["reaction_time_list_no_in", "", ""] + [f"{v:.3f}" for v in self.all_reaction_time_list_no_in]
            row_m_no_in         = ["motor_time_list_no_in", "", ""] + [f"{v:.3f}" for v in self.all_motor_time_list_no_in]
            row_resp_no_in      = ["response_time_list_no_in", "", ""] + [f"{v:.3f}" for v in self.all_response_time_list_no_in]
            max_hr_for_no_in    = ["max_hr_per_block_no_in", "", ""] + [f"{v}" for v in self.max_hr_list_no_in]
            row_plus_no_in      = ["show_plus_time_no_in", "", ""] + [f"{v:.3f}" for v in self.show_plus_time_no_in]
            row_order_no_in     = ["order_list_no_in", "", ""] + [f"{v}" for v in self.run_order_list_no_in]

            data.extend([row_direction_no_in, row_outcome, row_r_no_in, row_m_no_in, row_resp_no_in, max_hr_for_no_in, row_plus_no_in, row_order_no_in])

            # Setting 與 rest
            data.append(["Setting Data"])
            data.append([
                "parallelogram", "", "right", str(self.right_parallelogram), "", "", "", "",
                "left", str(self.left_parallelogram), "", "", "", "",
                "middle", str(self.middle_parallelogram)
            ])
            row_rest = ["rest_time_list", ""] + [f"{v:.3f}" for v in self.rest_time_list]
            data.append(row_rest)


        elif self.pattern_selected in [3, 4, 5, 6, 7]:
            # 依 pattern 選標籤和說明
            if self.pattern_selected == 3:
                pattern_label = "simon task - LgRr"
                explanation   = ["The first number in the mode number, 1 means no interference, 2 means interference; the second number, 1 means left(green), 2 means right(red))"]
            elif self.pattern_selected == 4:
                pattern_label = "simon task - LrRg"
                explanation   = ["The first number in the mode number, 1 means no interference, 2 means interference; the second number, 1 means left(red), 2 means right(green))"]
            elif self.pattern_selected == 5:
                pattern_label = "five arrows"
                explanation   = ["The first number in the mode number, 1 means no interference, 2 means interference; the second number, 1 means left, 2 means right)"]
            elif self.pattern_selected == 6:
                pattern_label = "stroop task - LgRr"
                explanation   = ["The first number in the mode number, 1 means no interference, 2 means interference; the second number, 1 means left(green), 2 means right(red))"]
            elif self.pattern_selected == 7:
                pattern_label = "stroop task - LrRg"
                explanation   = ["The first number in the mode number, 1 means no interference, 2 means interference; the second number, 1 means left(red), 2 means right(green))"]

            # 先建前置列（全部是「一列一列」）
            data = [
                ["--------------------------------------------------"],
                ["Player ID:", "", self.player_id, "", "Pretest or posttest:", "", self.selected_stage],
                ["max trip:", "", self.maxtrip],
                ["Pattern mode:", "", pattern_label],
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

            # 說明行
            data.append(explanation)

            # Incongruent 區塊
            data.append(["Incongruent (Inference) Array Data"])
            row_direction_in = ["direction(1 for left, 2 for right)", "", ""] + self.mode_list_in
            row_outcome_in   = ["trial_outcomes_in", "", ""] + self.trial_outcomes_in
            row_r_in         = ["reaction_time_list_in", "", ""] + [f"{v:.3f}" for v in self.all_reaction_time_list_in]
            row_m_in         = ["motor_time_list_in", "", ""] + [f"{v:.3f}" for v in self.all_motor_time_list_in]
            row_resp_in      = ["response_time_list_in", "", ""] + [f"{v:.3f}" for v in self.all_response_time_list_in]
            max_hr_for_in    = ["max_hr_per_block_in", "", ""] + [f"{v}" for v in self.max_hr_list_in]
            row_plus_in      = ["show_plus_time_in", "", ""] + [f"{v:.3f}" for v in self.show_plus_time_in]
            row_order_in     = ["order_list_in", "", ""] + [f"{v}" for v in self.run_order_list_in]
            data.extend([row_direction_in, row_outcome_in, row_r_in, row_m_in, row_resp_in, max_hr_for_in, row_plus_in, row_order_in])

            # Congruent 區塊
            data.append(["Congruent (No inference) Array Data"])
            row_direction_no_in = ["direction(1 for left, 2 for right)", "", ""] + self.mode_list_no_in
            row_outcome_no_in   = ["trial_outcomes_no_in", "", ""] + self.trial_outcomes_no_in
            row_r_no_in         = ["reaction_time_list_no_in", "", ""] + [f"{v:.3f}" for v in self.all_reaction_time_list_no_in]
            row_m_no_in         = ["motor_time_list_no_in", "", ""] + [f"{v:.3f}" for v in self.all_motor_time_list_no_in]
            row_resp_no_in      = ["response_time_list_no_in", "", ""] + [f"{v:.3f}" for v in self.all_response_time_list_no_in]
            max_hr_for_no_in    = ["max_hr_per_block_no_in", "", ""] + [f"{v}" for v in self.max_hr_list_no_in]
            row_plus_no_in      = ["show_plus_time_no_in", "", ""] + [f"{v:.3f}" for v in self.show_plus_time_no_in]
            row_order_no_in     = ["order_list_no_in", "", ""] + [f"{v}" for v in self.run_order_list_no_in]
            data.extend([row_direction_no_in, row_outcome_no_in, row_r_no_in, row_m_no_in, row_resp_no_in, max_hr_for_no_in, row_plus_no_in, row_order_no_in])

            # Setting 與 rest
            data.append(["Setting Data"])
            data.append(["parallelogram", "", "right", str(self.right_parallelogram), "", "", "", "", "left", str(self.left_parallelogram), "", "", "", "", "middle", str(self.middle_parallelogram)])
            row_rest = ["rest_time_list", ""] + [f"{v:.3f}" for v in self.rest_time_list]
            data.append(row_rest)

        for row in data:
            sheet.append(row)
        wb.save(filename)
        print("Excel 匯出完成：", filename)
        

    def close(self):
        """ 給 start.py 呼叫，安全關閉所有線程 """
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

        

    def clear_boxes(self):
        """ 清除畫面上所有標記，包括平行四邊形、邊界與中心框點。 """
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

        # 如果 Trans 為 False 時，也清除 list_trans_points
        if not self.Trans:
            self.list_trans_points.clear()
        
        # 重置點擊計數
        self.click_count = 0
    
    def set_collision_boxes(self, right_box, left_box, middle_box):
        # 轉成 int (cv.polylines / pointPolygonTest 都最穩)
        self.right_parallelogram  = [(int(round(x)), int(round(y))) for x, y in right_box]
        self.left_parallelogram   = [(int(round(x)), int(round(y))) for x, y in left_box]
        self.middle_parallelogram = [(int(round(x)), int(round(y))) for x, y in middle_box]

        # 設成非 None，避免 on_panel_click() 走點選設定流程
        self.right_para_top = self.right_para_bottom = (-1, -1)
        self.left_para_top  = self.left_para_bottom  = (-1, -1)
        self.middle_para_top = self.middle_para_bottom = (-1, -1)

        print("[collision] preset boxes loaded")
        print("  right :", self.right_parallelogram)
        print("  left  :", self.left_parallelogram)
        print("  middle:", self.middle_parallelogram)

    def on_panel_click(self, event):
        """
        滑鼠點擊畫面 (panel) 的處理函式。
        依序引導使用者在畫面上點出：
        1~2 次：右側平行四邊形的「上界點」與「下界點」
        3~4 次：左側平行四邊形的「上界點」與「下界點」
        5 次  ：中間平行四邊形的「上界點」
        其餘點擊：提示「已設定完成」。
        """
        # 若已經有 preset 的框，就不要再走點選流程
        if len(self.right_parallelogram) == 4 and len(self.left_parallelogram) == 4 and len(self.middle_parallelogram) == 4:
            print("Collision boxes already set (preset). Press Clear if you want to re-click.")
            return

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
            #self.right_parallelogram = [(1119.5, 377), (1180.75, 377), (1012.75, 611), (951.5, 611)]
            self.right_parallelogram = self.compute_parallelogram_corner(
                self.right_para_top,
                self.right_para_bottom,
                width = self.width_corner,  # 寬度
                direction="right"    # 用來判斷要往哪側偏移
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
            #self.left_parallelogram = [(148.5, 370), (87.25, 370), (244.25, 607), (305.5, 607)]
            self.left_parallelogram = self.compute_parallelogram_corner(
                self.left_para_top,
                self.left_para_bottom,
                width = self.width_corner,  # 寬度
                direction="left"     # 用來判斷要往哪側偏移
            )
            print(f"Left parallelogram corners: {self.left_parallelogram}")

        elif self.middle_para_top is None:
            # 中平行四邊形下界
            self.middle_para_bottom = (635, 635)
            # 第五次點擊：中平行四邊形上界
            self.middle_para_top = (635, real_y)
            # 計算中平行四邊形
            #self.middle_parallelogram = [(585, 362), (685, 362), (685, 635), (585, 635)]
            self.middle_parallelogram = self.compute_parallelogram_mid(
                self.middle_para_top,
                self.middle_para_bottom,
                width = self.width_mid,  # 寬度
            )
            print(f"Middle parallelogram corners: {self.middle_parallelogram}")
        
        else:
            print("All points are set! You can start now")
    
    def get_available_cameras(max_cameras=10):
        """
        掃描可用攝影機索引（0 ~ max_cameras-1），回傳能開啟的 index 清單。
        注意：這是「嘗試開啟」的粗略偵測，實務上不同後端（MSMF/DSHOW）行為可能略有不同。
        """
        available_cameras = []
        for index in range(max_cameras):
            cap = cv.VideoCapture(index)
            if cap.isOpened():
                available_cameras.append(index)
                cap.release()
        return available_cameras
    
    def check_boundary_cross(self):
        """
        原本只做「若肩膀越線就將 boundary_crossed_flag 設為 True」的動作，
        現在要在這裡順便記錄 reaction_time_1 或 reaction_time_2。
        """
        if len(self.keypoints_list) == 0 or len(self.keypoints_list[0]) < 7:
            return
        
        # 防呆：沒有與 keypoints 同步的 t_cap，就不進行終點判斷
        if self.latest_t_cap is None:
            return

        left_shoulder_x = self.keypoints_list[0][5][0]   # 左肩 x
        right_shoulder_x = self.keypoints_list[0][6][0]  # 右肩 x

        left_boundary_x = self.boundary_points_left
        right_boundary_x = self.boundary_points_right

        # 檢查是否「同時越過左邊界」(crossed_left) 或「同時越過右邊界」(crossed_right)
        crossed_left = (left_shoulder_x < left_boundary_x) and (right_shoulder_x < left_boundary_x)
        crossed_right = (left_shoulder_x > right_boundary_x) and (right_shoulder_x > right_boundary_x)

        # 如果都沒有越界，就直接 return
        if not crossed_left and not crossed_right:
            return

        # ===== [A] 第一次越界：記錄 t_boundary_cross =====
        if self.t_boundary_cross is None:
            # 還沒記錄任何 reaction_time，代表現在是「第一次越界」的時刻
            if self.trial_start_t_cap is None:
                return
            
            if self.trial_start_t_cap is None:
                return

            self.t_boundary_cross = self.latest_t_cap  # frame-based
            self.fid_boundary_cross = self.latest_fid
            # 同步更新 reaction_time（供後續 UI 或邏輯用；本質仍是事件差值）
            self.reaction_time = self.t_boundary_cross - self.t_stim_onset
        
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

        # ===== [B] 先錯後對：覆寫 t_boundary_cross 為「正確那次」 =====
        else:
            if self.boundary_crossed_flag and not self.reaction_time_2_ok:
                # 如果這次越界是「正確」邊界，就更新 reaction_time
                if self.mode in [1, 11, 21] and crossed_right:
                    # 表示這次越到了右邊界(正確邊界)
                    self.t_boundary_cross = self.latest_t_cap
                    self.fid_boundary_cross = self.latest_fid
                    self.reaction_time = self.t_boundary_cross - self.t_stim_onset
                    self.reaction_time_2_ok = True
                elif self.mode in [2, 12, 22] and crossed_left:
                    # 表示這次越到了左邊界(正確邊界)
                    self.t_boundary_cross = self.latest_t_cap
                    self.fid_boundary_cross = self.latest_fid
                    self.reaction_time = self.t_boundary_cross - self.t_stim_onset
                    self.reaction_time_2_ok = True
                # 一旦更新之後，就代表這趟最終可能是 Exceed

    def compute_parallelogram_corner(self, top_point, bottom_point, width = 50, direction="right"):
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
    
    def compute_parallelogram_mid(self, top_point, bottom_point, width = 50, direction="right"):
        """""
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
        """每 5 秒偵測多個棋盤格，並輸出各自的角點（去除重複、排序後的全圖座標）"""
        cache = getattr(self, 'frame_capture_thread', None)
        if not cache or not cache.frame_cache:
            print("[check_coordinate] 無 frame 可用")
            return

        # 取最新一幀
        frame = cache.frame_cache[-1]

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
                    print(f"[{self.clock.format_wall_ms(self.clock.wall_now('%H:%M:%S'))}] 第 {r * cols + c + 1} 個區域偵測到 {len(corners)} 個內角點：")
                    for i, (x, y) in enumerate(corners):
                        global_x = x + x_offset
                        global_y = y + y_offset
                        print(f"  點 {i+1}: x={global_x:.1f}, y={global_y:.1f}")
                else:
                    print(f"[{self.clock.format_wall_ms(self.clock.wall_now('%H:%M:%S'))}] 第 {r * cols + c + 1} 個區域找不到棋盤格")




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
    
    def init_coordinate_streaming(self):
        # 是否啟用連續偵測（由 UI 按鈕切換）
        self.coord_streaming = False
        # 若你在 __init__ 已經設過 next_coordinate_check_time，可以略過下面這行；
        # 否則先初始化為 "立刻可觸發"
        if not hasattr(self, "next_coordinate_check_time"):
            self.next_coordinate_check_time = 0.0


    def toggle_coordinate_stream(self):
        self.coord_streaming = not self.coord_streaming
        if self.coord_streaming:
            print("[coordinate] 連續輸出：ON")
            # 讓下一輪迴圈“立刻”觸發一次偵測（維持你的 5 秒節奏）
            self.next_coordinate_check_time = 0.0
            if hasattr(self, "ui"):
                self.ui.correction_btn.config(text="Correction: ON")
        else:
            print("[coordinate] 連續輸出：OFF")
            if hasattr(self, "ui"):
                self.ui.correction_btn.config(text="Correction: OFF")
    
    def _schedule_check_coordinate(self):
        if not self.coord_streaming:
            return
        self.check_coordinate()
        # 5 秒後再排一次
        self.ui.root.after(5000, self._schedule_check_coordinate)  # self.ui.root 是你的 Tk root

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

    def _schedule_poll(self):
        if self._poll_after_id is None:
            self._poll_after_id = self.ui.root.after(8, self.poll_inference_result)

    def _cancel_poll(self):
        if self._poll_after_id is not None:
            try: self.ui.root.after_cancel(self._poll_after_id)
            except: pass
            self._poll_after_id = None

    def plot_hr_segments(self, out_dir="outputs", filename=None, show=False, dpi=150):
        """
        將每一趟的心率曲線存成一張圖片（可選擇是否同時顯示）。
        參數：
        - out_dir : 圖片輸出資料夾（預設 'outputs'）
        - filename: 檔名（不含路徑、含副檔名）。若為 None 則自動以時間戳命名。
        - show    : 是否在儲存後同時顯示圖（預設 False）
        - dpi     : 輸出解析度
        回傳：
        - 存檔完整路徑（str）
        """
        if not self.hr_record_segments:
            print("目前沒有心率紀錄")
            return None

        # 若在無螢幕環境（server/背景執行），可切換後端避免報錯
        try:
            if not show:
                matplotlib.use("Agg", force=True)  # 無頭模式
        except Exception:
            pass  # 已設定過 backend 則略過

        os.makedirs(out_dir, exist_ok=True)
        if filename is None:
            ts = self.clock.format_wall_ms(self.clock.wall_now("%Y%m%d_%H%M%S"))
            filename = f"hr_segments_{ts}.png"
        save_path = os.path.join(out_dir, filename)

        plt.figure(figsize=(10, 6))
        for idx, hr_seg in enumerate(self.hr_record_segments, start=1):
            plt.plot(hr_seg, label=f"Run {idx}")

        plt.title("每一趟的心率曲線")
        plt.xlabel("樣本點 (時間順序)")
        plt.ylabel("心率 (bpm)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()

        print(f"已輸出心率圖：{save_path}")
        return save_path



def get_model_path(relative_path):
    """根據執行環境獲取模型文件的路徑"""
    if hasattr(sys, '_MEIPASS'):
        # 如果是打包後的 exe 環境，從 _MEIPASS 獲取臨時文件目錄
        return os.path.join(sys._MEIPASS, relative_path)
    else:
        # 開發環境中直接使用相對路徑
        return os.path.join(os.path.abspath("."), relative_path)
    
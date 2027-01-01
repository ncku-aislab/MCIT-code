# utils/ui.py
import tkinter as tk
from tkinter import font
from tkinter import ttk
from tkinter import filedialog
from PIL import Image, ImageTk, ImageDraw
import cv2 as cv

class UI:
    def __init__(self, root):
        self.root = root
        self.root.title("Con Touch Detector (Single Camera)")
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        self.root.configure(bg='#24292e')
        self.default_font = font.Font(family="Noto Sans TC", size=12)
        self.root.option_add("*Font", self.default_font)
        self.logic = None  # 預設先無邏輯控制器
        # 取得螢幕大小
        self.screen_width = root.winfo_screenwidth()
        self.screen_height = root.winfo_screenheight()
        
        # 主視窗寬改為螢幕的 85%，高維持 100%
        self.root.geometry(f'{int(self.screen_width * 0.8)}x{int(self.screen_height)}+0+0')

        # 攝影機畫面主顯示 Label
        self.panel = None


        # Instruction window (教學視窗) & 其內部元件
        self.instruction_window = None
        self.instruction_display = None
        self.countdown_label = None
        self.cross_label = None
        self.stimuli_label = None
        self.rest_frame = None
        self.rest_label_title = None
        self.rest_label_sub1 = None
        self.rest_label_sub2 = None

        # Log window
        self.log_window = None
        self.log_display = None

        # 其餘 UI 配置
        #self.setup_display()
        #self.setup_camera_combobox()
        #self.setup_player_UI()
        #self.setup_control_UI()
        #self.setup_open_page_and_export_data_UI()

        # 其餘 UI 配置
        self.setup_display()              # 攝影機畫面
        self.setup_first_row_controls()   # 第一行：下拉選單 & Open Instruction / Log
        self.setup_second_row_controls()  # 第二行：Start / reset / Stop / Clear / Export

        # 預設先開啟教學視窗 & 日誌視窗
        self.open_instruction_window()
        self.open_log_window()

        # Instruction Window 預設訊息
        self.set_instruction_display("Instructions will be displayed here, click the 'Start' button to start.")
        self.update_log_display("Please click on the screen to test the hollow box + red dot + border line.")

        # 延遲 100ms 取得初始尺寸
        #self.root.after(100, self.show_panel_dimensions)
        # 對應 PyQt self.ui.label_hint
        #self.label_hint = tk.Label(self.root, text="", fg="black", bg="white")
        #self.label_hint.place(relx=0.185, rely=0.935, relwidth=0.63, relheight=0.05)


    # ----------------------------------------------------------------
    # [1] 主畫面 - 攝影機區域
    # ----------------------------------------------------------------
    def setup_display(self):
        """建立顯示攝影機畫面的主 Label (self.panel)。"""
        self.panel = tk.Label(self.root)
        self.panel.place(relx=0.02, rely=0.02, relwidth=0.96, relheight=0.6)

        self.panel_width_ratio = 0.96
        self.panel_height_ratio = 0.75
        self.panel_width = 0.96 * self.screen_width * 0.8
        self.panel_height = 0.75 * self.screen_height

        self.root.bind("<Configure>", self.adjust_panel_size)

    def adjust_panel_size(self, event=None):
        window_width = self.root.winfo_width()
        window_height = self.root.winfo_height()
        # 較固定比例計算 panel 尺寸
        max_panel_width = window_width * self.panel_width_ratio
        max_panel_height = window_height * self.panel_height_ratio

        panel_width = max_panel_width
        panel_height = panel_width * 9 / 16
        if panel_height > max_panel_height:
            panel_height = max_panel_height
            panel_width = panel_height * 16 / 9

        self.panel_width = panel_width
        self.panel_height = panel_height
        rel_width = panel_width / window_width
        rel_height = panel_height / window_height
        self.panel.place(relx=0.02, rely=0.02, relwidth=rel_width, relheight=rel_height)
        #print(f"[UI] panel size: {int(panel_width)}x{int(panel_height)} px.", flush=True)


    # ----------------------------------------------------------------
    # [2] 第一行：攝影機下拉選單 / 測試者下拉選單 / Open Instruction / Open Log
    # ----------------------------------------------------------------
    def setup_first_row_controls(self):
        # 攝影機下拉選單
        self.switch_camera_combobox = ttk.Combobox(self.root)
        # 放在第一行左方
        self.switch_camera_combobox.place(relx=0.02, rely=0.80, relwidth=0.14, relheight=0.05) #self.switch_camera_combobox.place(relx=0.02, rely=0.80, relwidth=0.20, relheight=0.05)
        self.switch_camera_combobox.set("Select camera")

        # 攝影機下拉選單
        self.select_trip_combobox = ttk.Combobox(self.root, values=[i for i in range(1, 21)])
        # 放在第一行左方
        self.select_trip_combobox.place(relx=0.17, rely=0.80, relwidth=0.14, relheight=0.05) 
        self.select_trip_combobox.set("Select trip")

        # 測試者下拉選單
        self.select_player_combobox = ttk.Combobox(self.root, values=[i for i in range(1, 100)])
        # 放在攝影機下拉選單右邊
        self.select_player_combobox.place(relx=0.32, rely=0.80, relwidth=0.14, relheight=0.05) #(relx=0.24, rely=0.80, relwidth=0.20, relheight=0.05)
        self.select_player_combobox.set("Select or enter tester number")

        # 測試階段下拉選單（前測／後測）
        self.select_test_stage_combobox = ttk.Combobox(self.root, values=["Pretest", "Posttest"])
        # 放在測試者下拉選單右邊
        self.select_test_stage_combobox.place(relx=0.47, rely=0.80, relwidth=0.14, relheight=0.05)
        self.select_test_stage_combobox.set("Select pre- or post- test")

        # 選擇pattern模式下拉選單
        self.select_pattern_stage_combobox = ttk.Combobox(self.root, values=["single arrow - random", "single arrow - ordered" , "simon task - LgRr" , "simon task - LrRg" , "five arrows" , "stroop task - LgRr" , "stroop task - LrRg" , "simon task - white - random" , "simon task - white - ordered", "simon task - neutral - LgRr", "simon task - neutral - LrRg"])
        # 放在測試階段下拉選單右邊
        self.select_pattern_stage_combobox.place(relx=0.62, rely=0.80, relwidth=0.14, relheight=0.05)
        self.select_pattern_stage_combobox.set("Select pattern mode")

        # Export Data
        self.export_btn = tk.Button(self.root, text="Export Data as XLSX",
                                    command=self.export_data)
        self.export_btn.place(relx=0.77, rely=0.80, relwidth=0.14, relheight=0.05)


    # ----------------------------------------------------------------
    # [3] 第二行：Start / reset / Stop / Clear / Export Data
    # ----------------------------------------------------------------
    def setup_second_row_controls(self):
        # Info
        self.info_btn = tk.Button(self.root, text="Info", state=tk.NORMAL, command=self.on_info)
        self.info_btn.place(relx=0.02, rely=0.86, relwidth=0.14, relheight=0.05)

        # Start
        self.start_btn = tk.Button(self.root, text="Start", state=tk.NORMAL)
        self.start_btn.place(relx=0.17, rely=0.86, relwidth=0.14, relheight=0.05)

        # reset
        self.reset_btn = tk.Button(self.root, text="Reset", state=tk.NORMAL)
        self.reset_btn.place(relx=0.32, rely=0.86, relwidth=0.14, relheight=0.05)

        # Stop
        self.stop_btn = tk.Button(self.root, text="Stop", state=tk.NORMAL)
        self.stop_btn.place(relx=0.47, rely=0.86, relwidth=0.14, relheight=0.05)

        # Clear Boxes
        self.clear_btn = tk.Button(self.root, text="Clear Boxes")
        self.clear_btn.place(relx=0.62, rely=0.86, relwidth=0.14, relheight=0.05)

        # Correction mode
        self.correction_btn = tk.Button(self.root, text="Correction: OFF")
        self.correction_btn.place(relx=0.77, rely=0.86, relwidth=0.14, relheight=0.05)


    # ----------------------------------------------------------------
    # [4] 教學視窗 (instruction_window)
    # ----------------------------------------------------------------
    def open_instruction_window(self):
        """建立並顯示教學視窗 (全白)，以及在裡面放 大字/REST 相關的元件。"""
        if self.instruction_window is None or not self.instruction_window.winfo_exists():
            self.instruction_window = tk.Toplevel(self.root)
            self.instruction_window.title("Instruction")
            self.instruction_window.geometry("1440x1080")
            self.instruction_window.configure(bg="white")  # 整個視窗背景改成白色

            # 建立一個 Text widget (用來顯示大字訊息)；底色白、字色黑
            self.instruction_display = tk.Text(
                self.instruction_window,
                font=("Noto Sans TC", 60),
                wrap="word",
                fg="black",     # 字體黑色
                bg="white",
                borderwidth=0
            )
            self.instruction_display.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=0.3)
            self.instruction_display.tag_configure("center", justify="center")

            # 倒數字
            self.countdown_label = tk.Label(
                self.instruction_window, text="", font=("Noto Sans TC", 100),
                fg="black", bg="white"
            )
            # 預設隱藏
            self.countdown_label.place_forget()

            # 十字 "+" (與刺激物在同一垂直高度)
            self.cross_label = tk.Label(
                self.instruction_window, text="+", font=("Noto Sans TC", 42),
                fg="black", bg="white"
            )
            self.cross_label.place_forget()

            # 刺激物 (與十字在同一垂直高度)
            self.stimuli_label = tk.Label(
                self.instruction_window, text="", font=("Noto Sans TC", 120),
                fg="black", bg="white"
            )
            self.stimuli_label.place_forget()

            # 新增：超時顯示 Label (X)
            self.overtime_label = tk.Label(
                self.instruction_window,
                text="X",
                font=("Noto Sans TC", 120),
                fg="red",  # 可根據需求調整顏色
                bg="white"
            )
            self.overtime_label.place_forget()  # 預設隱藏

            # REST 區塊 (方塊 + 文字)
            self.rest_frame = tk.Frame(self.instruction_window, bg="white")
            self.rest_label_title = tk.Label(self.rest_frame, text="REST", font=("Noto Sans TC", 80), 
                                             fg="black", bg="white")
            self.rest_label_sub1 = tk.Label(self.rest_frame, text="請退開中間角椎", font=("Noto Sans TC", 30), 
                                            fg="black", bg="white")
            self.rest_label_sub2 = tk.Label(self.rest_frame, text="休息足夠後請把手放回角錐，程式會自動偵測並開始測驗", font=("Noto Sans TC", 20), 
                                            fg="black", bg="white")
            self.rest_label_sub3 = tk.Label(self.rest_frame, text="請耐心等候", font=("Noto Sans TC", 20), 
                                            fg="black", bg="white")
            self.rest_label_title.pack(pady=20)
            self.rest_label_sub1.pack(pady=10)
            self.rest_label_sub2.pack(pady=10)
            self.rest_label_sub3.pack(pady=10)
            self.rest_frame.place_forget()

    def set_instruction_display(self, text, font_size=None):
        """在教學視窗顯示文字，可選擇字體大小。"""
        if self.instruction_display:
            self.instruction_display.delete(1.0, tk.END)
            if font_size:
                small_font = font.Font(family="Noto Sans TC", size=font_size)
                self.instruction_display.tag_configure("custom_size", font=small_font, justify="center")
                self.instruction_display.insert(tk.END, text, "custom_size")
            else:
                self.instruction_display.insert(tk.END, text)
                self.instruction_display.tag_add("center", 1.0, "end")
            self.instruction_display.see(tk.END)

    def show_countdown(self, number: int):
        """在教學視窗顯示倒數數字（黑字、置中）。"""
        if self.countdown_label:
            self.countdown_label.config(text=str(number))
            self.countdown_label.place(relx=0.5, rely=0.5, anchor='center')

    def hide_countdown(self):
        """清除(隱藏)倒數文字。"""
        if self.countdown_label and self.countdown_label.winfo_exists():
            self.countdown_label.place_forget()
            self.countdown_label.config(text="")

    def show_cross(self):
        """在教學視窗顯示 '+', 與刺激物同高度"""
        if self.cross_label:
            self.cross_label.place(relx=0.5, rely=0.5, anchor='center')

    def hide_cross(self):
        if self.cross_label and self.cross_label.winfo_exists():
            self.cross_label.place_forget()

    def show_stimuli(self, stimuli_str: str):
        """在教學視窗顯示刺激物（與十字同高）。
        - 箭頭：以文字顯示（'<', '>', '<<><<' 等）
        - 文字：'left/right' + 'red/green'（支援底線或空白分隔），以彩色圓圈顯示在左/右側
        所有內容皆以 stimuli_label 呈現，確保畫在 instruction_window（第二視窗）上。
        """
        if not self.stimuli_label:
            return

        # 若之前有 Canvas，保守移除
        if hasattr(self, "stimuli_canvas") and self.stimuli_canvas:
            try:
                self.stimuli_canvas.destroy()
            except Exception:
                pass
            self.stimuli_canvas = None

        s = (stimuli_str or "").strip()

        # 情況一：箭頭（只要全部由 '<' '>' 組成就視為箭頭）
        if s and all(ch in "<>" for ch in s):
            self._stimuli_img = None  # 清除舊影像參照
            self.stimuli_label.config(text=stimuli_str, font=("Arial", 42))
            self.stimuli_label.place(relx=0.50, rely=0.5, anchor='center')
            return

        # 情況二：文字 -> 圓圈
        tokens = s.replace("_", " ").lower().split()
        s2 = (s or "").lower().strip().replace(" ", "_")
        if len(tokens) == 2:
            pos, color = tokens
            if pos in ("left", "right", "mid") and color in ("red", "green", "white"):
                # 動態產生圓圈影像，掛到 stimuli_label

                D = 120          # 每個方框邊長
                GAP = 300        # 左右兩框的間距（框外緣到外緣）
                inset = 2        # 畫面外邊距（讓框不貼邊）
                edge_w = 2       # 方框線寬
                circle_inset = 18
                circle_edge_w = 3  # 空心圓外框線寬

                # 將外邊距也算進整張影像大小，避免 off-by-one
                W = 2 * D + GAP + 2 * inset
                H = D + 2 * inset

                im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                draw = ImageDraw.Draw(im)

                # 左/右方框座標（注意右下角 -1，避免包含式邊界造成的 1px 偏差）
                Lx0, Ly0 = inset, inset
                Lx1, Ly1 = inset + D - 1, inset + D - 1

                Rx0, Ry0 = inset + D + GAP, inset
                Rx1, Ry1 = inset + 2 * D + GAP - 1, inset + D - 1

                # 指定側的圓形座標
                if pos in ("left", "right"):
                    # 畫左右兩個方框（黑邊）——維持既有行為
                    draw.rectangle((Lx0, Ly0, Lx1, Ly1), outline="black", width=edge_w)
                    draw.rectangle((Rx0, Ry0, Rx1, Ry1), outline="black", width=edge_w)

                    # 指定側的圓形座標
                    if pos == "left":
                        cx0, cy0, cx1, cy1 = Lx0 + circle_inset, Ly0 + circle_inset, Lx1 - circle_inset, Ly1 - circle_inset
                    else:
                        cx0, cy0, cx1, cy1 = Rx0 + circle_inset, Ry0 + circle_inset, Rx1 - circle_inset, Ry1 - circle_inset

                elif pos == "mid":
                    # 只畫「置中的一個方框 + 圓」，大小與左右相同
                    # 置中方框的左上角 = 影像中心 - D/2（x、y）
                    cx_center = W // 2
                    cy_center = H // 2
                    Mx0 = cx_center - (D // 2)
                    My0 = cy_center - (D // 2)
                    Mx1 = Mx0 + D - 1
                    My1 = My0 + D - 1

                    # 中央方框
                    draw.rectangle((Mx0, My0, Mx1, My1), outline="black", width=edge_w)

                    # 中央圓座標（與左右相同的邊距）
                    cx0, cy0, cx1, cy1 = Mx0 + circle_inset, My0 + circle_inset, Mx1 - circle_inset, My1 - circle_inset

                # 顏色：white → 空心圓；red/green → 實心圓
                if color == "white":
                    draw.ellipse((cx0, cy0, cx1, cy1), outline="black", width=circle_edge_w)
                else:
                    fill = "#FF3B30" if color == "red" else "#34C759"
                    draw.ellipse((cx0, cy0, cx1, cy1), fill=fill)

                img_tk = ImageTk.PhotoImage(im)
                self._stimuli_img = img_tk
                self.stimuli_label.config(text="", image=self._stimuli_img, bg="white")

                # 置中顯示
                self.stimuli_label.place(relx=0.50, rely=0.5, anchor='center')
                return

        
        if s2.startswith("color_") and "_mean_" in s2:
            parts = s2.split("_")
            if len(parts) == 4:
                _, ink, _, meaning = parts  # 例如 color_green_mean_red
                if ink in ("red", "green") and meaning in ("red", "green"):
                    ch = "紅" if meaning == "red" else "綠"
                    color_map = {"red": "#FF3B30", "green": "#34C759"}
                    # 直接用 Label 顯示中文字與顏色（避免 PIL 字型路徑問題）
                    self._stimuli_img = None
                    self.stimuli_label.config(
                        image="", text=ch, fg=color_map[ink],
                        font=("Noto Sans TC", 56), bg="white"
                    )
                    self.stimuli_label.place(relx=0.50, rely=0.5, anchor='center')
                    return


    def hide_stimuli(self):
        if self.stimuli_label:
            self.stimuli_label.config(image="", text="")
            self.stimuli_label.place_forget()

    def show_rest(self):
        """在教學視窗顯示 REST 休息資訊。"""
        if self.rest_frame:
            self.rest_frame.place(relx=0.2, rely=0.2, relwidth=0.6, relheight=0.3)

    def hide_rest(self):
        if self.rest_frame:
            self.rest_frame.place_forget()
            
    def show_overtime(self):
        """在教學視窗中顯示超時狀態的 X"""
        if hasattr(self, 'overtime_label'):
            self.overtime_label.place(relx=0.5, rely=0.5, anchor='center')

    def hide_overtime(self):
        """隱藏超時狀態的 X"""
        if hasattr(self, 'overtime_label'):
            self.overtime_label.place_forget()

    def on_info(self):
        """
        讀取 pattern 下拉選單；若為 'single arrow - random'，
        就在 Instruction 視窗顯示 'ABC'。
        """
        try:
            selected = self.select_pattern_stage_combobox.get().strip()
        except Exception:
            selected = ""

        # 確保 Instruction 視窗存在（若尚未建立，會自動建立）
        self.open_instruction_window()

        if selected == "single arrow - random":
            self.set_instruction_display("The patterns are < and > \nMove left for < and right for >")
        elif selected == "single arrow - ordered":
            self.set_instruction_display("The patterns are < and > \nMove left for < and right for >")
        elif selected == "simon task - LgRr":
            self.set_instruction_display("Move left when the color is green \nMove right when the color is red")
        elif selected == "simon task - LrRg":
            self.set_instruction_display("Move left when the color is red \nMove right when the color is green")
        elif selected == "five arrows":
            self.set_instruction_display(
                "The patterns are <<<<<, >>>>>, <<><<, and >><>> \nFocus on the direction of the center arrow to move left or right",
                font_size=30
            )
        elif selected == "stroop task - LgRr":
            self.set_instruction_display("Move left when the color is green \nMove right when the color is red")
        elif selected == "stroop task - LrRg":
            self.set_instruction_display("Move left when the color is red \nMove right when the color is green")
        elif selected in ["simon task - white - random", "simon task - white - ordered"]:
            self.set_instruction_display("When circle is left, move left \nWhen circle is right, move right")
        elif selected == "simon task - neutral - LgRr":
            self.set_instruction_display("Move left when the color is green \nMove right when the color is red")
        elif selected == "simon task - neutral - LrRg":
            self.set_instruction_display("Move left when the color is red \nMove right when the color is green")
        else: self.set_instruction_display("Choose one pattern mode")

        self.hide_countdown()
        self.hide_cross()
        self.hide_stimuli()
        self.hide_rest()
        self.hide_overtime()


    # ----------------------------------------------------------------
    # [5] Log Window (縮小寬度改為 15%)
    # ----------------------------------------------------------------
    def open_log_window(self):
        if self.log_window is None or not self.log_window.winfo_exists():
            self.log_window = tk.Toplevel(self.root)
            self.log_window.title("Log")
            self.log_window.geometry(f"{int(self.screen_width * 0.2)}x{int(int(self.screen_height))}+{int(self.screen_width * 0.8)}+0")
            self.log_window.configure(bg='#24292e')
            self.log_display = tk.Text(self.log_window, bg='#3c3c3c', fg='white', font=("Noto Sans TC", 10))
            self.log_display.place(relx=0.02, rely=0.02, relwidth=0.96, relheight=0.96)

    def update_log_display(self, text):
        try:
            if self.log_display and self.log_display.winfo_exists():
                self.log_display.delete("1.0", tk.END)
                self.log_display.insert(tk.END, text + "\n")
                self.log_display.see(tk.END)
        except Exception as e:
            print(f"update_log_display error: {e}", flush=True)
    
    # ----------------------------------------------------------------
    # [6] Export Data
    # ----------------------------------------------------------------
    def export_data(self):
        """
        呼叫邏輯層 record() 方法進行 Excel 匯出。
        """
        if self.logic is None:
            self.update_log_display("尚未綁定邏輯控制器，無法匯出資料。")
            return
        try:
            self.logic.record()
            self.update_log_display("Excel 匯出完成。")
        except Exception as e:
            self.update_log_display(f"Excel 匯出失敗: {e}")

    # ----------------------------------------------------------------
    # [7] 取得 / 設定 相關介面資訊
    # ----------------------------------------------------------------
    def get_player_number(self):
        return self.select_player_combobox.get()

    def set_control_btn_state(self, state: list):
        self.start_btn.config(state=state[0])
        self.stop_btn.config(state=state[2])

    def set_clear_btn_state(self, state):
        self.clear_btn.config(state=state)

    def get_display_camera(self):
        return self.switch_camera_combobox.get()

    def update_panel(self, bgr_frame):
        # ➊ 先在 C++ 層面做 resize
        panel_w, panel_h = self.panel_width, self.panel_height
        h0, w0 = bgr_frame.shape[:2]
        scale  = min(panel_w/w0, panel_h/h0)
        new_w, new_h = int(w0*scale), int(h0*scale)

        resized = cv.resize(bgr_frame, (new_w, new_h), interpolation=cv.INTER_LINEAR)
        rgb = cv.cvtColor(resized, cv.COLOR_BGR2RGB)

        # ➋ 第一次建立 PhotoImage；之後重複使用
        if not hasattr(self, "_tk_img"):
            self._tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.panel.config(image=self._tk_img)
        else:
            pil_img = Image.fromarray(rgb)
            self._tk_img.paste(pil_img)

        # ➌ 若要座標轉換，記錄尺寸
        self.last_original_size = (w0, h0)
        self.last_scaled_size   = (new_w, new_h)

    # ----------------------------------------------------------------
    # [8] Bind Logic
    # ----------------------------------------------------------------
    def get_ui_func(self):
        return {
            "update_panel": self.update_panel,
            "set_instruction_display": self.set_instruction_display,
            "update_log_display": self.update_log_display,
            "set_control_btn_state": self.set_control_btn_state,
            "set_clear_btn_state": self.set_clear_btn_state,
            "get_player_number": self.get_player_number,
            "get_display_camera": self.get_display_camera,
            "show_countdown": self.show_countdown,
            "hide_countdown": self.hide_countdown,
            "show_cross": self.show_cross,
            "hide_cross": self.hide_cross,
            "show_stimuli": self.show_stimuli,
            "hide_stimuli": self.hide_stimuli,
            "show_rest": self.show_rest,
            "hide_rest": self.hide_rest,
            "repeat": self.root.after,
        }

    def bind_logic(self, logic):
        # 建立 logic 實例
        self.logic = logic

        # 綁定 Info/Start/reset/Stop/清除
        if hasattr(self.logic, "info"):
            self.info_btn.config(command=self.logic.info)
        else:
            # 保持 UI 預設 on_info，不做覆蓋
            self.info_btn.config(command=self.on_info)
        self.start_btn.config(command=self.logic.start)
        self.reset_btn.config(command=self.logic.reset)
        self.stop_btn.config(command=self.logic.stop)
        self.clear_btn.config(command=self.logic.clear_boxes)
        self.export_btn.config(command=self.logic.record)
        
        if hasattr(self.logic, "toggle_coordinate_stream"):
            self.correction_btn.config(command=self.logic.toggle_coordinate_stream)

        # 滑鼠事件繪框：左鍵按下、拖曳、放開 (在 logic 中處理)
        self.panel.bind("<ButtonPress-1>", self.logic.start_draw_cam)
        # self.panel.bind("<B1-Motion>", self.logic.draw_box_cam)
        # self.panel.bind("<ButtonRelease-1>", self.logic.end_draw_cam)

        # 切換攝影機
        self.switch_camera_combobox.bind("<<ComboboxSelected>>", self.logic.on_cameras_menu_change)

        # 取得可用攝影機，更新到下拉選單
        available_cameras = self.logic.get_available_cameras()
        self.switch_camera_combobox["values"] = available_cameras
        if available_cameras:
            self.switch_camera_combobox.current(0)  # 預設選第一個

    def show_panel_dimensions(self):
        """(Debug) 印出 panel 寬高"""
        self.root.update_idletasks()
        w = self.panel.winfo_width()
        h = self.panel.winfo_height()
        print(f"[UI] panel size: {w}x{h} px.")
    
    # 之後要對 label_hint 顯示文字:
    def set_label_hint_text(self, msg):
        if hasattr(self, 'label_hint'):
            self.label_hint.config(text=msg)

    # 把「滑鼠點擊座標」轉回「原圖座標」
    def panel_coords_to_image_coords(self, click_x, click_y):
        if not (hasattr(self, 'last_original_size') and hasattr(self, 'last_scaled_size')):
            return click_x, click_y

        orig_w, orig_h = self.last_original_size
        disp_w, disp_h = self.last_scaled_size

        # 假設圖像居中顯示，Label 寬高如下：
        label_w = self.panel.winfo_width()
        label_h = self.panel.winfo_height()

        # 計算 image 與 label 的偏移量（水平、垂直）：
        offset_x = (label_w - disp_w) / 2
        offset_y = (label_h - disp_h) / 2

        # 若點擊點不在 image 區域內，則不轉換
        if click_x < offset_x or click_y < offset_y or click_x > offset_x + disp_w or click_y > offset_y + disp_h:
            return click_x, click_y

        # 將點擊座標扣除偏移量後再計算比例
        rel_x = (click_x - offset_x) / disp_w
        rel_y = (click_y - offset_y) / disp_h

        real_x = int(rel_x * orig_w)
        real_y = int(rel_y * orig_h)
        return real_x, real_y
    def get_selected_trip(self):
        """
        取得目前使用者在下拉選單所選的trip數。
        注意：若使用者沒有選正確數字或尚未選擇，則預設為4。
        """
        try:
            return int(self.select_trip_combobox.get())
        except (ValueError, TypeError):
            return 4

    def get_selected_player_id(self):
        """
        取得目前使用者在下拉選單所選的受測者編號。
        注意：若使用者沒有選正確數字或尚未選擇，可能需要做錯誤處理。
        """
        try:
            return self.select_player_combobox.get()
        except ValueError:
            return 0

    def get_selected_test_stage(self) -> str:
        """
        取得目前使用者在下拉選單所選的測試階段 (前測 / 後測)。
        若尚未選擇或輸入不明字串，就回傳 None 或做其他防呆處理。
        """
        val = self.select_test_stage_combobox.get()
        if val in ["Pretest", "Posttest"]:
            return val
        return 0
    
    def get_selected_pattern(self):
        """
        從 self.select_pattern_combobox 取得目前文字，轉為數字 1,2,3,4,5。
        """
        selected_str = self.select_pattern_stage_combobox.get()
        if "single arrow - random" in selected_str:
            return 1
        elif "single arrow - ordered" in selected_str:
            return 2
        elif "simon task - LgRr" in selected_str:
            return 3
        elif "simon task - LrRg" in selected_str:
            return 4
        elif "five arrows" in selected_str:
            return 5
        elif "stroop task - LgRr" in selected_str:
            return 6
        elif "stroop task - LrRg" in selected_str:
            return 7
        elif "simon task - white - random" in selected_str:
            return 8
        elif "simon task - white - ordered" in selected_str:
            return 9
        elif "simon task - neutral - LgRr" in selected_str:
            return 10
        elif "simon task - neutral - LrRg" in selected_str:
            return 11
        return 0


if __name__ == "__main__":
    root = tk.Tk()
    app = UI(root)
    app.update_panel(Image.new("RGB", (960, 480), (255, 0, 255))) # for testing
    root.mainloop()

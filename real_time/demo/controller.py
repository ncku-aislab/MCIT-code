# controller.py
import tkinter as tk
from UI_new import UI
#from video_controller import video_controller
from demo import video_controller

class MainWindow_controller:
    def __init__(self, video_path=None):
        self.root = tk.Tk()
        self.ui = UI(self.root)

        # 這裡傳入您影片檔案路徑
        #self.video_controller = video_controller(video_path, ui=self.ui)

        self.video_controller = video_controller(ui=self.ui)

    def run(self):
        # 進入 Tkinter 事件迴圈
        try:
            self.root.mainloop()  # 等待視窗關閉
        finally:
            if hasattr(self, 'video_controller'):
                self.video_controller.close()
    
    def close(self):
        # 例如當視窗關閉時，要釋放資源
        self.video_controller.close()

if __name__ == "__main__":
    #app = MainWindow_controller(video_path="two_way_4_trip.mp4")
    app = MainWindow_controller()
    app.run()

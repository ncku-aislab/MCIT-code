import sys
import tkinter as tk
from UI_new import UI
#from demo import video_controller
#from demo_error_evaluation import video_controller
from demo_framed_based import video_controller

def main():
    # 1) 建立 Tkinter root
    root = tk.Tk()

    # 2) 建立新 UI 物件
    ui = UI(root)

    # 3) 建立 video_controller，傳入 ui
    vc = video_controller(ui)

    # 4) 進入 Tkinter 迴圈
    root.mainloop()

    # 5) 可在結束後釋放資源
    vc.close()

if __name__ == "__main__":
    main()
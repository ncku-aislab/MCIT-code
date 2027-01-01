import os
import subprocess

def create_exe(project_dir, output_dir, main_script):
    """
    使用 PyInstaller 打包指定的文件夾和 Python 腳本成 .exe 檔案
    :param project_dir: 你的專案目錄，包含需要的資料夾
    :param output_dir: 打包後 .exe 檔案的輸出目錄
    :param main_script: 主 Python 腳本（你的進入點腳本）
    """
    # 切換到專案目錄
    os.chdir(project_dir)

    # 使用 PyInstaller 打包成單個 exe 檔案，只包括指定的資料夾和檔案
    pyinstaller_command = [
        "pyinstaller",
        "--onefile",  # 打包成單一 .exe 文件
        "--add-data", "saved_model_192x256;saved_model_192x256",  # 明確添加需要的資料夾
        "--add-data", "demo;demo",  # 包含 demo 資料夾（含主 Python 腳本）
        "--distpath", output_dir,  # 指定輸出目錄
        main_script  # 主 Python 腳本
    ]

    try:
        # 執行打包命令
        subprocess.run(pyinstaller_command, check=True)
        print(f".exe 檔案成功打包，輸出路徑：{output_dir}")
    except subprocess.CalledProcessError as e:
        print(f"打包過程中發生錯誤: {e}")

if __name__ == "__main__":
    # 當前腳本所在的目錄
    current_directory = os.path.dirname(os.path.abspath(__file__))
    
    # 使用當前目錄作為專案目錄
    project_directory = current_directory
    output_directory = os.path.join(current_directory, 'exe_output_folder')

    # 你的主腳本 (位於 demo 資料夾內)
    main_python_script = os.path.join(current_directory, "demo", "start.py")

    # 調用打包函數
    create_exe(current_directory, output_directory, main_python_script)

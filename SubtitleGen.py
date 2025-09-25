import sys
import os
import subprocess
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton, QFileDialog,
    QLabel, QMessageBox, QProgressBar
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from faster_whisper import WhisperModel
from opencc import OpenCC
import torch


def resource_path(relative_path):
    """获取资源的绝对路径，兼容开发环境和 PyInstaller 打包环境"""
    if getattr(sys, 'frozen', False):  # 打包后的 exe
        base_path = sys._MEIPASS if hasattr(sys, "_MEIPASS") else os.path.dirname(sys.executable)
    else:  # 源码环境
        base_path = os.path.dirname(__file__)
    return os.path.join(base_path, relative_path)

def get_ffmpeg_path():
    """获取 ffmpeg 的路径"""
    # 在打包环境下用 resource_path
    ffmpeg_rel_path = os.path.join("ffmpeg", "bin", "ffmpeg.exe")
    ffmpeg_abs_path = resource_path(ffmpeg_rel_path)
    if os.path.exists(ffmpeg_abs_path):
        return ffmpeg_abs_path
    # 如果没找到，退回到全局 ffmpeg
    return "ffmpeg"


class Worker(QThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(str)

    def __init__(self, video_path, model):
        super().__init__()
        self.video_path = video_path
        self.model = model

    def run(self):
        try:
            base, ext = os.path.splitext(self.video_path)
            audio_path = base + ".aac"
            srt_path = base + ".srt"

            # 1. 提取音频
            self.progress.emit(10, "提取音频中...")
            ffmpeg_path = get_ffmpeg_path()
            subprocess.run(
                [ffmpeg_path, "-i", self.video_path, "-vn", "-acodec", "copy", audio_path, "-y"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, 
                check=True,
                creationflags=subprocess.CREATE_NO_WINDOW
            )

            # 2. 转写字幕
            self.progress.emit(40, "生成字幕中...")
            segments, _ = self.model.transcribe(audio_path, beam_size=5)

            cc = OpenCC('t2s')
            with open(srt_path, "w", encoding="utf-8") as f:
                for i, segment in enumerate(segments, start=1):
                    start = segment.start
                    end = segment.end
                    text_simplified = cc.convert(segment.text.strip())
                    f.write(f"{i}\n")
                    f.write(f"{self.format_time(start)} --> {self.format_time(end)}\n")
                    f.write(f"{text_simplified}\n\n")

            # 删除中间音频文件
            if os.path.exists(audio_path):
                os.remove(audio_path)

            self.progress.emit(100, "完成")
            self.finished.emit(srt_path)

        except Exception as e:
            self.finished.emit(f"错误: {e}")

    def format_time(self, seconds):
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"


class SubtitleApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("视频字幕识别")
        self.setGeometry(300, 200, 420, 200)

        layout = QVBoxLayout()

        self.label = QLabel("请选择一个视频文件")
        layout.addWidget(self.label)

        self.btn_select = QPushButton("选择视频")
        self.btn_select.clicked.connect(self.select_video)
        layout.addWidget(self.btn_select)

        self.btn_process = QPushButton("生成 SRT 字幕文件")
        self.btn_process.clicked.connect(self.process_video)
        self.btn_process.setEnabled(False)
        layout.addWidget(self.btn_process)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.progress_bar)

        self.setLayout(layout)

        self.video_path = None
        self.worker = None
        self.model = None

    def select_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "视频文件 (*.mp4 *.mkv *.avi)")
        if file_path:
            self.video_path = file_path
            self.label.setText(f"已选择: {os.path.basename(file_path)}")
            self.btn_process.setEnabled(True)

    def process_video(self):
        if not self.video_path:
            QMessageBox.warning(self, "错误", "请先选择视频文件")
            return

        self.btn_process.setEnabled(False)
        self.progress_bar.setValue(0)

        # 初始化 WhisperModel（主线程）
        if self.model is None:
            try:
                model_path = resource_path(os.path.join("model", "faster-whisper-medium"))
                device = "cuda" if torch.cuda.is_available() else "cpu"
                compute_type = "float16" if device == "cuda" else "int8"
                self.model = WhisperModel(model_path, device=device, compute_type=compute_type)
            except Exception as e:
                QMessageBox.critical(self, "错误", f"模型初始化失败: {e}")
                self.btn_process.setEnabled(True)
                return

        # 启动 Worker 线程
        self.worker = Worker(self.video_path, self.model)
        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.start()

    def update_progress(self, value, text):
        self.progress_bar.setValue(value)
        self.label.setText(text)

    def on_finished(self, output_path):
        if output_path.startswith("错误:"):
            QMessageBox.critical(self, "错误", output_path)
        else:
            QMessageBox.information(self, "完成", f"生成 SRT 文件完成！文件路径:\n{output_path}")
        self.label.setText("请选择一个视频文件")
        self.progress_bar.setValue(0)
        self.btn_process.setEnabled(True)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SubtitleApp()
    window.show()
    sys.exit(app.exec_())

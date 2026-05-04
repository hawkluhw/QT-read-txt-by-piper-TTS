#!/usr/bin/env python3
"""
Voice Assistant App - PyQt6 Version
基于 Gradio 5 版本改写，使用原生 Qt 界面
"""

import os
import sys
import threading
import subprocess
import logging
import time
import re
from typing import List, Tuple, Optional

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTextEdit, QLineEdit, QSpinBox,
    QRadioButton, QButtonGroup, QScrollArea, QFrame,
    QFileDialog, QMessageBox, QProgressBar
)
from PyQt6.QtCore import (
    Qt, QTimer, pyqtSignal, QObject, QThread
)
from PyQt6.QtGui import QFont

# ==================== Configuration ====================
PIPER_BIN = '/home/test/my-venv/venv-3.12/bin/piper'
PIPER_MODEL = '/home/test/.local/share/piper/models/en_US-lessac-high.onnx'
PIPER_MAX_CHARS = 4000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)


# ==================== State Management ====================
class AppState:
    def __init__(self):
        self.lines_cache = {}
        self.cache_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.current_thread: Optional[threading.Thread] = None
        self.thread_lock = threading.Lock()
        self.current_procs = {"piper": None, "paplay": None}
        self.procs_lock = threading.Lock()
        self.now_playing = ""
        self.now_playing_lock = threading.Lock()
        self.now_playing_nonce = 0
        self.nonce_lock = threading.Lock()

        self.saved_text = ""
        self.saved_sentences = []
        self.saved_idx = 0
        self.saved_chunk_select = ""
        self.resume_lock = threading.Lock()

    def reset_stop(self):
        self.stop_event.clear()

    def request_stop(self):
        self.stop_event.set()

    def is_stopped(self) -> bool:
        return self.stop_event.is_set()

    def set_now_playing(self, text: str):
        with self.now_playing_lock:
            self.now_playing = text
        with self.nonce_lock:
            self.now_playing_nonce += 1

    def get_now_playing(self) -> str:
        with self.now_playing_lock:
            text = self.now_playing
        with self.nonce_lock:
            nonce = self.now_playing_nonce
        return f"{text} [{nonce}]"

    def clear_now_playing(self):
        with self.now_playing_lock:
            self.now_playing = ""
        with self.nonce_lock:
            self.now_playing_nonce += 1

    def save_progress(self, text: str, sentences: List[Tuple[str, bool]], idx: int, chunk_select: str):
        with self.resume_lock:
            self.saved_text = text
            self.saved_sentences = sentences
            self.saved_idx = idx
            self.saved_chunk_select = chunk_select

    def get_resume_info(self, chunk_select: str) -> Tuple[bool, List[Tuple[str, bool]], int]:
        with self.resume_lock:
            if self.saved_chunk_select == chunk_select and self.saved_idx > 0:
                if self.saved_idx < len(self.saved_sentences):
                    return True, self.saved_sentences, self.saved_idx
            return False, [], 0

    def clear_progress(self):
        with self.resume_lock:
            self.saved_text = ""
            self.saved_sentences = []
            self.saved_idx = 0
            self.saved_chunk_select = ""

    def register_thread(self, thread: threading.Thread) -> bool:
        with self.thread_lock:
            if self.current_thread and self.current_thread.is_alive():
                return False
            self.current_thread = thread
            return True

    def join_thread(self, timeout: float = 2.0):
        with self.thread_lock:
            thread = self.current_thread
        if thread and thread.is_alive():
            thread.join(timeout=timeout)

    def set_proc(self, name: str, proc: Optional[subprocess.Popen]):
        with self.procs_lock:
            self.current_procs[name] = proc

    def get_proc(self, name: str) -> Optional[subprocess.Popen]:
        with self.procs_lock:
            return self.current_procs.get(name)

    def terminate_processes(self):
        with self.procs_lock:
            procs = dict(self.current_procs)

        for name, proc in procs.items():
            if proc is None:
                continue
            try:
                proc.terminate()
                logging.info("Sent terminate to %s (pid=%d)", name, proc.pid)
            except Exception as e:
                logging.warning("Failed to terminate %s: %s", name, e)

        time.sleep(0.3)

        for name, proc in procs.items():
            if proc is None:
                continue
            try:
                if proc.poll() is None:
                    proc.kill()
                    logging.info("Sent kill to %s (pid=%d)", name, proc.pid)
            except Exception as e:
                logging.warning("Failed to kill %s: %s", name, e)

        with self.procs_lock:
            for key in self.current_procs:
                self.current_procs[key] = None

    def cache_lines(self, path: str, mtime: float, size: int, lines: List[str]):
        with self.cache_lock:
            self.lines_cache[path] = (mtime, size, lines)

    def get_cached_lines(self, path: str, mtime: float, size: int) -> Optional[List[str]]:
        with self.cache_lock:
            cached = self.lines_cache.get(path)
            if cached and cached[0] == mtime and cached[1] == size:
                return cached[2]
            return None


_state = AppState()


# ==================== File Operations ====================
def _cache_key_for_file(file_path: str) -> Optional[Tuple[str, float, int]]:
    if not file_path or not os.path.exists(file_path):
        return None
    try:
        st = os.stat(file_path)
        return (file_path, st.st_mtime, st.st_size)
    except OSError:
        return None


def _get_lines_cached(file_path: str) -> List[str]:
    key = _cache_key_for_file(file_path)
    if key is None:
        return []

    path, mtime, size = key
    cached = _state.get_cached_lines(path, mtime, size)
    if cached is not None:
        return cached

    try:
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        _state.cache_lines(path, mtime, size, lines)
        return lines
    except UnicodeDecodeError:
        logging.error("File %s is not valid UTF-8", path)
        return []
    except OSError as e:
        logging.error("Failed to read file %s: %s", path, e)
        return []


# ==================== Chunk Management ====================
def get_chunks(file_path: str, chunk_size: int) -> Tuple[str, List[str]]:
    if not file_path or chunk_size is None:
        return "Total lines: 0", []

    try:
        chunk_size = max(1, int(chunk_size))
    except (ValueError, TypeError):
        chunk_size = 1

    lines = _get_lines_cached(file_path)
    total = len(lines)
    if total == 0:
        return "Total lines: 0", []

    n_chunks = (total + chunk_size - 1) // chunk_size
    choices = []
    for i in range(n_chunks):
        start = i * chunk_size + 1
        end = min((i + 1) * chunk_size, total)
        choices.append(f"Chunk {i+1}: Line {start} to {end}")

    return f"Total lines: {total}", choices


def show_chunk(file_path: str, chunk_choice: str) -> str:
    if not file_path or not chunk_choice:
        return ""

    lines = _get_lines_cached(file_path)
    parts = chunk_choice.split(": Line ")
    if len(parts) < 2:
        return ""

    try:
        line_range = parts[1].strip()
        start_s, end_s = line_range.split(" to ")
        start, end = int(start_s), int(end_s)
    except (ValueError, IndexError):
        return ""

    start = max(1, start)
    end = min(len(lines), end)
    if start > end:
        return ""

    return "".join(lines[start - 1:end])


# ==================== Text Processing ====================
def _preprocess_text(text: str) -> str:
    lines = text.split('\n')
    filtered_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('**'):
            continue
        line = re.sub(r'(?<!\*)\*\*([^\s*].*?[^\s*])\*\*(?!\*)', r'\1', line)
        idx = line.find('** ')
        if idx != -1:
            line = line[:idx]
        filtered_lines.append(line)
    return '\n'.join(filtered_lines)


def _split_into_sentences(text: str) -> List[Tuple[str, bool]]:
    text = text.strip()
    if not text:
        return []

    result = []
    i = 0
    current = ""

    while i < len(text):
        if text[i] == '"':
            if current.strip():
                parts = re.split(r'(?<=[\.\?\!]\s)', current)
                for p in parts:
                    p = p.strip()
                    if p:
                        result.append((p, False))
                current = ""

            end_quote = text.find('"', i + 1)
            if end_quote == -1:
                end_quote = len(text)

            quote_content = text[i+1:end_quote]
            if quote_content.strip():
                result.append((quote_content.strip(), True))

            i = end_quote + 1
        else:
            current += text[i]
            i += 1

    if current.strip():
        parts = re.split(r'(?<=[\.\?\!]\s)', current)
        for p in parts:
            p = p.strip()
            if p:
                result.append((p, False))

    return [(s, q) for s, q in result if s]


# ==================== TTS Engine ====================
def _run_piper_to_paplay(text: str, rate: str = '22050'):
    if not text or _state.is_stopped():
        return

    piper_cmd = [PIPER_BIN, '--model', PIPER_MODEL, '--output-raw']
    paplay_cmd = ['paplay', '--rate', rate, '--format', 's16le', '--channels', '1', '--raw']

    piper_proc = None
    paplay_proc = None

    try:
        piper_proc = subprocess.Popen(
            piper_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        _state.set_proc('piper', piper_proc)
        logging.info("Started piper (pid=%d)", piper_proc.pid)
    except FileNotFoundError:
        logging.error("Piper binary not found at %s", PIPER_BIN)
        return
    except OSError as e:
        logging.error("Failed to start piper: %s", e)
        return

    try:
        paplay_proc = subprocess.Popen(
            paplay_cmd,
            stdin=piper_proc.stdout
        )
        _state.set_proc('paplay', paplay_proc)
        logging.info("Started paplay (pid=%d)", paplay_proc.pid)
    except FileNotFoundError:
        logging.error("paplay not found, please install pulseaudio-utils")
        _state.terminate_processes()
        return
    except OSError as e:
        logging.error("Failed to start paplay: %s", e)
        _state.terminate_processes()
        return

    try:
        with _state.procs_lock:
            if _state.is_stopped():
                _state.terminate_processes()
                return
            piper_proc.stdin.write(text.encode('utf-8'))
            piper_proc.stdin.close()
    except (BrokenPipeError, OSError) as e:
        logging.warning("Failed to write to piper stdin: %s", e)
        _state.terminate_processes()
        return

    try:
        while not _state.is_stopped():
            pap = _state.get_proc('paplay')
            if pap is None:
                break
            ret = pap.poll()
            if ret is not None:
                break
            time.sleep(0.1)
    finally:
        _state.terminate_processes()


def _tts_worker(text: str, sentences: List[Tuple[str, bool]], start_idx: int, chunk_select: str):
    try:
        logging.info("Starting playback from sentence %d/%d", start_idx + 1, len(sentences))

        for i in range(start_idx, len(sentences)):
            if _state.is_stopped():
                logging.info("Stopped at sentence %d", i)
                _state.save_progress(text, sentences, i, chunk_select)
                return

            sentence, is_quote = sentences[i]
            sentence = sentence.strip()
            if not sentence:
                continue

            _state.save_progress(text, sentences, i, chunk_select)

            if len(sentence) > PIPER_MAX_CHARS:
                if is_quote:
                    logging.info("Quote content too long (%d chars), splitting by char", len(sentence))
                    for j in range(0, len(sentence), PIPER_MAX_CHARS):
                        if _state.is_stopped():
                            _state.save_progress(text, sentences, i, chunk_select)
                            return

                        sub = sentence[j:j + PIPER_MAX_CHARS].strip()
                        if sub:
                            _state.set_now_playing(sub)
                            logging.info(
                                "Quote chunk %d/%d (%d chars): %s",
                                j // PIPER_MAX_CHARS + 1,
                                (len(sentence) + PIPER_MAX_CHARS - 1) // PIPER_MAX_CHARS,
                                len(sub),
                                sub[:50] + "..." if len(sub) > 50 else sub
                            )
                            time.sleep(0.1)
                            _run_piper_to_paplay(sub)
                            time.sleep(0.05)
                else:
                    sub_chunks = []
                    cur = ""
                    sub_sentences = re.split(r'(?<=[\.\?\!]\s)', sentence)
                    for s in sub_sentences:
                        s = s.strip()
                        if not s:
                            continue
                        if len(cur) + len(s) + 1 <= PIPER_MAX_CHARS:
                            cur = (cur + " " + s).strip() if cur else s
                        else:
                            if cur:
                                sub_chunks.append(cur)
                            cur = s
                    if cur:
                        sub_chunks.append(cur)

                    for j, sub in enumerate(sub_chunks):
                        if _state.is_stopped():
                            _state.save_progress(text, sentences, i, chunk_select)
                            return
                        _state.set_now_playing(sub)
                        logging.info(
                            "Sentence %d/%d sub-chunk %d/%d (%d chars): %s",
                            i + 1, len(sentences), j + 1, len(sub_chunks), len(sub),
                            sub[:50] + "..." if len(sub) > 50 else sub
                        )
                        time.sleep(0.1)
                        _run_piper_to_paplay(sub)
                        time.sleep(0.05)
            else:
                _state.set_now_playing(sentence)
                logging.info(
                    "Sentence %d/%d (%d chars, quote=%s): %s",
                    i + 1, len(sentences), len(sentence), is_quote,
                    sentence[:50] + "..." if len(sentence) > 50 else sentence
                )
                time.sleep(0.1)
                _run_piper_to_paplay(sentence)
                time.sleep(0.05)

        logging.info("Playback completed, clearing progress")
        _state.clear_progress()

    except Exception:
        logging.exception("Error in TTS worker")
        _state.save_progress(text, sentences, _state.saved_idx, chunk_select)
    finally:
        _state.terminate_processes()
        _state.clear_now_playing()
        logging.info("TTS worker finished")


# ==================== Qt UI ====================
class VoiceAssistantWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Voice Assistant (PyQt6)")
        self.setMinimumSize(900, 700)

        self.current_file_path = ""
        self.current_chunk_choice = ""
        self.chunk_buttons = []

        self._setup_ui()
        self._setup_timer()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # ===== 左侧面板 =====
        left_panel = QVBoxLayout()
        left_panel.setSpacing(10)

        # 文件选择
        file_layout = QHBoxLayout()
        self.file_label = QLabel("No file selected")
        self.file_label.setStyleSheet("color: #666; font-style: italic;")
        file_btn = QPushButton("Browse...")
        file_btn.clicked.connect(self._browse_file)
        file_layout.addWidget(self.file_label, stretch=1)
        file_layout.addWidget(file_btn)
        left_panel.addLayout(file_layout)

        # 总行数显示
        self.total_lines_label = QLabel("")
        self.total_lines_label.setStyleSheet("color: #1976D2; font-weight: bold;")
        left_panel.addWidget(self.total_lines_label)

        # Chunk Size
        chunk_layout = QHBoxLayout()
        chunk_layout.addWidget(QLabel("Chunk Size (lines):"))
        self.chunk_size_spin = QSpinBox()
        self.chunk_size_spin.setRange(1, 1000)
        self.chunk_size_spin.setValue(50)
        self.chunk_size_spin.valueChanged.connect(self._update_chunks)
        chunk_layout.addWidget(self.chunk_size_spin)
        chunk_layout.addStretch()
        left_panel.addLayout(chunk_layout)

        # Chunk 选择区域（滚动）
        left_panel.addWidget(QLabel("Select Chunk:"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(200)
        scroll.setStyleSheet("QScrollArea { border: 1px solid #ddd; border-radius: 4px; }")

        self.chunk_container = QWidget()
        self.chunk_layout = QVBoxLayout(self.chunk_container)
        self.chunk_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.chunk_layout.setSpacing(5)
        self.chunk_button_group = QButtonGroup(self)
        self.chunk_button_group.setExclusive(True)
        self.chunk_button_group.buttonClicked.connect(self._on_chunk_selected)

        scroll.setWidget(self.chunk_container)
        left_panel.addWidget(scroll)

        # 控制按钮
        btn_layout = QHBoxLayout()
        self.read_btn = QPushButton("▶ Read English")
        self.read_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50; color: white; font-weight: bold;
                padding: 10px 20px; border-radius: 5px;
            }
            QPushButton:hover { background-color: #45a049; }
            QPushButton:pressed { background-color: #3d8b40; }
        """)
        self.read_btn.clicked.connect(self._read_english)

        self.stop_btn = QPushButton("⏹ Stop")
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336; color: white; font-weight: bold;
                padding: 10px 20px; border-radius: 5px;
            }
            QPushButton:hover { background-color: #da190b; }
        """)
        self.stop_btn.clicked.connect(self._stop_tts)

        btn_layout.addWidget(self.read_btn)
        btn_layout.addWidget(self.stop_btn)
        left_panel.addLayout(btn_layout)

        left_panel.addStretch()
        main_layout.addLayout(left_panel, stretch=1)

        # ===== 右侧面板 =====
        right_panel = QVBoxLayout()
        right_panel.setSpacing(10)

        # File Content
        right_panel.addWidget(QLabel("File Content:"))
        self.text_output = QTextEdit()
        self.text_output.setReadOnly(True)
        self.text_output.setMinimumHeight(100)
        self.text_output.setStyleSheet("""
            QTextEdit {
                border: 1px solid #ddd; border-radius: 4px;
                padding: 8px; background-color: #fafafa;
                font-family: 'Consolas', 'Monaco', monospace;
            }
        """)
        right_panel.addWidget(self.text_output)

        # Now Playing
        right_panel.addWidget(QLabel("Now Playing:"))
        self.now_playing = QTextEdit()
        self.now_playing.setReadOnly(True)
        self.now_playing.setMaximumHeight(80)
        self.now_playing.setStyleSheet("""
            QTextEdit {
                border: 2px solid #FF9800; border-radius: 4px;
                padding: 8px; background-color: #FFF8E1;
                font-weight: bold; color: #E65100;
            }
        """)
        right_panel.addWidget(self.now_playing)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setStyleSheet("""
            QProgressBar { border: 1px solid #ddd; border-radius: 3px; height: 6px; }
            QProgressBar::chunk { background-color: #4CAF50; }
        """)
        right_panel.addWidget(self.progress_bar)

        main_layout.addLayout(right_panel, stretch=2)

    def _setup_timer(self):
        """QTimer 替代 gr.Timer，更精确"""
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_now_playing)
        self.timer.start(100)  # 100ms，比 Gradio 更精确

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Text File", "",
            "Text Files (*.txt);;All Files (*.*)"
        )
        if path:
            self.current_file_path = path
            self.file_label.setText(os.path.basename(path))
            self.file_label.setStyleSheet("color: #333; font-weight: bold;")
            self._update_chunks()

    def _update_chunks(self):
        if not self.current_file_path:
            return

        chunk_size = self.chunk_size_spin.value()
        total, choices = get_chunks(self.current_file_path, chunk_size)

        self.total_lines_label.setText(total)

        # 清除旧按钮
        for btn in self.chunk_buttons:
            self.chunk_button_group.removeButton(btn)
            btn.deleteLater()
        self.chunk_buttons.clear()

        # 添加新按钮
        for choice in choices:
            btn = QRadioButton(choice)
            btn.setStyleSheet("padding: 4px;")
            self.chunk_button_group.addButton(btn)
            self.chunk_layout.addWidget(btn)
            self.chunk_buttons.append(btn)

        # 默认选中第一个
        if self.chunk_buttons:
            self.chunk_buttons[0].setChecked(True)
            self._on_chunk_selected()

    def _on_chunk_selected(self):
        checked = self.chunk_button_group.checkedButton()
        if checked:
            self.current_chunk_choice = checked.text()
            content = show_chunk(self.current_file_path, self.current_chunk_choice)
            self.text_output.setPlainText(content)
            # 自动滚动到顶部
            scrollbar = self.text_output.verticalScrollBar()
            scrollbar.setValue(0)

    def _update_now_playing(self):
        """QTimer 触发，直接更新 UI，无网络延迟"""
        text = _state.get_now_playing()
        # 移除 nonce 显示
        display_text = text.split(' [nonce:')[0] if ' [nonce:' in text else text

        current = self.now_playing.toPlainText()
        if current != display_text:
            self.now_playing.setPlainText(display_text)

    def _read_english(self):
        if not self.current_file_path or not self.current_chunk_choice:
            QMessageBox.warning(self, "Warning", "Please select a file and chunk first!")
            return

        # 停止当前播放
        _state.request_stop()
        _state.terminate_processes()
        _state.join_thread(timeout=2.0)
        _state.reset_stop()

        lines = _get_lines_cached(self.current_file_path)
        parts = self.current_chunk_choice.split(": Line ")
        if len(parts) < 2:
            return

        try:
            line_range = parts[1].strip()
            start_s, end_s = line_range.split(" to ")
            start, end = int(start_s), int(end_s)
        except (ValueError, IndexError):
            return

        start = max(1, start)
        end = min(len(lines), end)
        if start > end:
            return

        current_text = "".join(lines[start - 1:end])

        # 检查恢复
        can_resume, saved_sentences, saved_idx = _state.get_resume_info(self.current_chunk_choice)

        if can_resume:
            sentences = saved_sentences
            start_idx = saved_idx
            self.read_btn.setText("▶ Resume")
            logging.info("Resuming playback from sentence %d/%d", start_idx + 1, len(sentences))
        else:
            processed_text = _preprocess_text(current_text)
            sentences = _split_into_sentences(processed_text)
            start_idx = 0
            self.read_btn.setText("▶ Read English")
            logging.info("Starting new playback with %d sentences", len(sentences))

        if not sentences:
            return

        # 更新进度条最大值
        self.progress_bar.setMaximum(len(sentences))
        self.progress_bar.setValue(start_idx)

        worker = threading.Thread(
            target=_tts_worker,
            args=(current_text, sentences, start_idx, self.current_chunk_choice),
            daemon=False
        )
        if not _state.register_thread(worker):
            QMessageBox.information(self, "Info", "Previous playback still running!")
            return

        worker.start()

    def _stop_tts(self):
        logging.info("Stop requested")
        _state.request_stop()
        _state.terminate_processes()
        _state.join_thread(timeout=2.0)
        _state.clear_now_playing()
        self.now_playing.setPlainText("")
        self.read_btn.setText("▶ Resume")

    def closeEvent(self, event):
        """关闭窗口时清理"""
        _state.request_stop()
        _state.terminate_processes()
        event.accept()


# ==================== Main ====================
if __name__ == "__main__":
    app = QApplication(sys.argv)

    # 设置应用样式
    app.setStyle("Fusion")

    window = VoiceAssistantWindow()
    window.show()

    sys.exit(app.exec())

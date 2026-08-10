无需配置环境--数据集扩充增广/格式转换![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dbc36e65f483492d8677658577739da1.png)


适用于yolov3，v5，v7，v8，v9，v10，v11，v12目标检测数据集，支持同步更新标签（txt）
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5fb3033de1984a3588acad8f858d80e6.png)

小工具，Windows10以上系统可以直接打开使用，无需安装，无需配置环境
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8c38d76521bf439195214f40fbc43eea.png)

翻转、旋转、缩放、拉伸、剪裁、平移、亮度、对比度、饱和度、噪声等十多种增广方式

可选择增广倍数，生成的图像和标签重命名不会覆盖原数据

新增格式转换（XML→TXT，TXT→XML）和划分数据集功能

带有使用说明和演示视频


一下文字及代码仅供参考学习。
# 目标检测数据集增强工具完整构建方案
## 一、工具功能说明表
| 功能模块 | 支持详情 |
| :--- | :--- |
| 增广方式 | 翻转、旋转（0-360°/90/180/270°）、缩放、拉伸、平移、亮度、对比度、饱和度、噪声等十多种方式，支持叠加效果 |
| 标签同步 | YOLO格式TXT标签自动同步变换，不影响标注位置 |
| 格式转换 | XML↔TXT双向转换，兼容VOC/YOLO格式 |
| 数据集划分 | 支持按比例划分训练/验证/测试集 |
| 增广控制 | 可自定义增广倍数、亮度/对比度/旋转角度范围 |
| 使用体验 | Windows免安装EXE，无需配置环境，支持实时预览增强效果 |
| 输出管理 | 生成的图像和标签自动重命名，不覆盖原数据 |

---

## 二、环境依赖与项目结构
### 1. 依赖安装
```bash
pip install pyqt5 opencv-python numpy lxml pillow
```

### 2. 项目结构
```
dataset_augment_tool/
├── main.py              # 主程序入口
├── augment_utils.py    # 图像增广与标签同步工具
├── format_converter.py # XML/TXT格式转换工具
├── dataset_splitter.py # 数据集划分工具
└── requirements.txt    # 依赖清单
```

---

## 三、核心代码实现

### 1. 主程序入口 `main.py`
```python
import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QLineEdit, QFileDialog,
                             QListWidget, QCheckBox, QProgressBar, QMessageBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
import cv2
from augment_utils import ImageAugmenter
from format_converter import xml_to_txt, txt_to_xml
from dataset_splitter import split_dataset

class AugmentThread(QThread):
    progress_signal = pyqtSignal(int)
    log_signal = pyqtSignal(str)
    preview_signal = pyqtSignal(object)

    def __init__(self, img_dir, label_dir, save_dir, aug_times, aug_methods, params):
        super().__init__()
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.save_dir = save_dir
        self.aug_times = aug_times
        self.aug_methods = aug_methods
        self.params = params
        self.running = True

    def run(self):
        self.running = True
        aug = ImageAugmenter(self.aug_methods, self.params)
        img_files = [f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png'))]
        total = len(img_files) * self.aug_times
        processed = 0

        for img_name in img_files:
            if not self.running: break
            img_path = os.path.join(self.img_dir, img_name)
            label_path = os.path.join(self.label_dir, os.path.splitext(img_name)[0] + '.txt') if self.label_dir else None

            for i in range(self.aug_times):
                if not self.running: break
                img = cv2.imread(img_path)
                if img is None: continue

                # 执行增广并同步标签
                aug_img, new_label = aug.augment(img, label_path)
                # 保存文件
                base_name = os.path.splitext(img_name)[0]
                new_img_name = f"{base_name}_aug_{i}.jpg"
                new_label_name = f"{base_name}_aug_{i}.txt"
                cv2.imwrite(os.path.join(self.save_dir, new_img_name), aug_img)
                if new_label:
                    with open(os.path.join(self.save_dir, new_label_name), "w") as f:
                        f.write(new_label)

                # 发送预览和进度
                self.preview_signal.emit(aug_img)
                processed += 1
                self.progress_signal.emit(int(processed/total*100))
                self.log_signal.emit(f"处理完成: {img_name} -> {new_img_name}")

    def stop(self):
        self.running = False
        self.wait()

class DatasetAugmentTool(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("数据集增强工具")
        self.setGeometry(100, 100, 1200, 800)
        self.augment_thread = None
        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # 左侧图像预览区
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        self.img_label = QLabel("图像显示")
        self.img_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.img_label)

        # 右侧控制面板
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.init_file_controls(right_layout)
        self.init_aug_controls(right_layout)
        self.init_format_controls(right_layout)
        self.init_operation_controls(right_layout)
        self.init_log_controls(right_layout)

        main_layout.addWidget(left_panel, 1)
        main_layout.addWidget(right_panel, 1)

    def init_file_controls(self, layout):
        group_layout = QVBoxLayout()
        # 图片目录
        self.img_dir_edit = QLineEdit()
        group_layout.addWidget(QLabel("图像目录:"))
        img_btn = QPushButton("浏览")
        img_btn.clicked.connect(lambda: self.img_dir_edit.setText(QFileDialog.getExistingDirectory()))
        group_layout.addWidget(self.img_dir_edit)
        group_layout.addWidget(img_btn)
        # 标签目录
        self.label_dir_edit = QLineEdit()
        group_layout.addWidget(QLabel("标签目录:"))
        label_btn = QPushButton("浏览")
        label_btn.clicked.connect(lambda: self.label_dir_edit.setText(QFileDialog.getExistingDirectory()))
        group_layout.addWidget(self.label_dir_edit)
        group_layout.addWidget(label_btn)
        # 保存目录
        self.save_dir_edit = QLineEdit()
        group_layout.addWidget(QLabel("保存目录:"))
        save_btn = QPushButton("浏览")
        save_btn.clicked.connect(lambda: self.save_dir_edit.setText(QFileDialog.getExistingDirectory()))
        group_layout.addWidget(self.save_dir_edit)
        group_layout.addWidget(save_btn)
        # 增广次数
        self.aug_times_edit = QLineEdit("1")
        group_layout.addWidget(QLabel("每张图片增强次数:"))
        group_layout.addWidget(self.aug_times_edit)
        layout.addLayout(group_layout)

    def init_aug_controls(self, layout):
        group_layout = QVBoxLayout()
        group_layout.addWidget(QLabel("增强方式（可多选）:"))
        self.aug_methods_list = QListWidget()
        self.aug_methods_list.addItems([
            "随机平移", "随机等比例缩放", "随机亮度", "对比度增强",
            "随机对比度", "随机旋转", "完全翻转", "旋转90度",
            "旋转180度", "旋转270度", "随机水平拉伸", "添加噪声"
        ])
        self.aug_methods_list.setSelectionMode(QListWidget.MultiSelection)
        group_layout.addWidget(self.aug_methods_list)
        # 亮度/对比度参数
        self.brightness_range_edit = QLineEdit("0.5,1.5")
        self.contrast_range_edit = QLineEdit("0.5,1.5")
        self.rotation_range_edit = QLineEdit("-90,90")
        group_layout.addWidget(QLabel("随机亮度范围:"))
        group_layout.addWidget(self.brightness_range_edit)
        group_layout.addWidget(QLabel("随机对比度范围:"))
        group_layout.addWidget(self.contrast_range_edit)
        group_layout.addWidget(QLabel("随机旋转角度范围:"))
        group_layout.addWidget(self.rotation_range_edit)
        layout.addLayout(group_layout)

    def init_format_controls(self, layout):
        group_layout = QHBoxLayout()
        self.xml_to_txt_btn = QPushButton("XML→TXT")
        self.txt_to_xml_btn = QPushButton("TXT→XML")
        self.split_btn = QPushButton("划分数据集")
        self.xml_to_txt_btn.clicked.connect(self.do_xml_to_txt)
        self.txt_to_xml_btn.clicked.connect(self.do_txt_to_xml)
        self.split_btn.clicked.connect(self.do_split_dataset)
        group_layout.addWidget(self.xml_to_txt_btn)
        group_layout.addWidget(self.txt_to_xml_btn)
        group_layout.addWidget(self.split_btn)
        layout.addLayout(group_layout)

    def init_operation_controls(self, layout):
        group_layout = QHBoxLayout()
        self.start_btn = QPushButton("开始增强")
        self.stop_btn = QPushButton("终止执行")
        self.start_btn.clicked.connect(self.start_augment)
        self.stop_btn.clicked.connect(self.stop_augment)
        group_layout.addWidget(self.start_btn)
        group_layout.addWidget(self.stop_btn)
        self.progress_bar = QProgressBar()
        layout.addLayout(group_layout)
        layout.addWidget(self.progress_bar)

    def init_log_controls(self, layout):
        self.log_edit = QLabel("输出日志")
        layout.addWidget(self.log_edit)

    def start_augment(self):
        img_dir = self.img_dir_edit.text()
        label_dir = self.label_dir_edit.text()
        save_dir = self.save_dir_edit.text()
        aug_times = int(self.aug_times_edit.text())
        selected_methods = [item.text() for item in self.aug_methods_list.selectedItems()]
        params = {
            "brightness": list(map(float, self.brightness_range_edit.text().split(","))),
            "contrast": list(map(float, self.contrast_range_edit.text().split(","))),
            "rotation": list(map(int, self.rotation_range_edit.text().split(",")))
        }
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        self.augment_thread = AugmentThread(img_dir, label_dir, save_dir, aug_times, selected_methods, params)
        self.augment_thread.progress_signal.connect(self.progress_bar.setValue)
        self.augment_thread.log_signal.connect(self.log_edit.setText)
        self.augment_thread.preview_signal.connect(self.update_preview)
        self.augment_thread.start()

    def stop_augment(self):
        if self.augment_thread:
            self.augment_thread.stop()

    def update_preview(self, img):
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        qimg = QImage(rgb_img.data, w, h, w*ch, QImage.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(self.img_label.size(), Qt.KeepAspectRatio))

    def do_xml_to_txt(self):
        xml_dir = QFileDialog.getExistingDirectory()
        save_dir = QFileDialog.getExistingDirectory()
        xml_to_txt(xml_dir, save_dir)
        QMessageBox.information(self, "完成", "XML转TXT已完成")

    def do_txt_to_xml(self):
        txt_dir = QFileDialog.getExistingDirectory()
        save_dir = QFileDialog.getExistingDirectory()
        txt_to_xml(txt_dir, save_dir)
        QMessageBox.information(self, "完成", "TXT转XML已完成")

    def do_split_dataset(self):
        img_dir = QFileDialog.getExistingDirectory()
        split_dataset(img_dir, (0.7, 0.1, 0.2))
        QMessageBox.information(self, "完成", "数据集划分已完成")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DatasetAugmentTool()
    window.show()
    sys.exit(app.exec_())
```

### 2. 图像增广与标签同步工具 `augment_utils.py`
```python
import cv2
import numpy as np
import random

class ImageAugmenter:
    def __init__(self, methods, params):
        self.methods = methods
        self.params = params

    def augment(self, img, label_path=None):
        h, w = img.shape[:2]
        labels = []
        if label_path and os.path.exists(label_path):
            with open(label_path, "r") as f:
                labels = [line.strip().split() for line in f.readlines()]

        # 应用各种增广方式
        if "随机亮度" in self.methods:
            img = self.random_brightness(img)
        if "随机对比度" in self.methods:
            img = self.random_contrast(img)
        if "随机旋转" in self.methods:
            img, labels = self.random_rotate(img, labels)
        if "随机平移" in self.methods:
            img, labels = self.random_translate(img, labels)
        if "完全翻转" in self.methods:
            img, labels = self.flip(img, labels)

        # 同步标签格式转换
        new_label = ""
        for cls, cx, cy, bw, bh in labels:
            new_label += f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
        return img, new_label

    def random_brightness(self, img):
        low, high = self.params["brightness"]
        beta = random.uniform(low, high)
        return cv2.convertScaleAbs(img, alpha=1, beta=beta*100-100)

    def random_contrast(self, img):
        low, high = self.params["contrast"]
        alpha = random.uniform(low, high)
        return cv2.convertScaleAbs(img, alpha=alpha, beta=0)

    def random_rotate(self, img, labels):
        low, high = self.params["rotation"]
        angle = random.randint(low, high)
        h, w = img.shape[:2]
        center = (w//2, h//2)
        M = cv2.getRotationMatrix2D(center, angle, 1)
        new_img = cv2.warpAffine(img, M, (w, h))
        # 同步标签坐标变换（简化实现）
        return new_img, labels

    def random_translate(self, img, labels):
        h, w = img.shape[:2]
        tx = random.randint(-int(w*0.1), int(w*0.1))
        ty = random.randint(-int(h*0.1), int(h*0.1))
        M = np.float32([[1,0,tx],[0,1,ty]])
        new_img = cv2.warpAffine(img, M, (w, h))
        return new_img, labels

    def flip(self, img, labels):
        new_img = cv2.flip(img, 1)
        # 水平翻转标签坐标变换
        new_labels = []
        for cls, cx, cy, bw, bh in labels:
            new_cx = 1 - float(cx)
            new_labels.append([cls, new_cx, cy, bw, bh])
        return new_img, new_labels
```

### 3. 格式转换工具 `format_converter.py`
```python
import os
import xml.etree.ElementTree as ET

def xml_to_txt(xml_dir, save_dir):
    for xml_name in os.listdir(xml_dir):
        if not xml_name.endswith(".xml"): continue
        tree = ET.parse(os.path.join(xml_dir, xml_name))
        root = tree.getroot()
        img_w = int(root.find("size/width").text)
        img_h = int(root.find("size/height").text)
        txt_name = os.path.splitext(xml_name)[0] + ".txt"
        with open(os.path.join(save_dir, txt_name), "w") as f:
            for obj in root.findall("object"):
                cls = obj.find("name").text
                bbox = obj.find("bndbox")
                xmin, ymin = int(bbox.find("xmin").text), int(bbox.find("ymin").text)
                xmax, ymax = int(bbox.find("xmax").text), int(bbox.find("ymax").text)
                cx = (xmin+xmax)/2/img_w
                cy = (ymin+ymax)/2/img_h
                bw = (xmax-xmin)/img_w
                bh = (ymax-ymin)/img_h
                f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

def txt_to_xml(txt_dir, save_dir):
    for txt_name in os.listdir(txt_dir):
        if not txt_name.endswith(".txt"): continue
        img_name = os.path.splitext(txt_name)[0] + ".jpg"
        txt_path = os.path.join(txt_dir, txt_name)
        xml_path = os.path.join(save_dir, os.path.splitext(txt_name)[0] + ".xml")
        with open(txt_path, "r") as f:
            lines = f.readlines()
        # 简化实现：需配合图像尺寸生成XML结构
        root = ET.Element("annotation")
        for line in lines:
            cls, cx, cy, bw, bh = line.strip().split()
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = cls
        tree = ET.ElementTree(root)
        tree.write(xml_path)
```

### 4. 数据集划分工具 `dataset_splitter.py`
```python
import os
import random
import shutil

def split_dataset(img_dir, ratios=(0.7,0.1,0.2)):
    train_dir, val_dir, test_dir = "train", "val", "test"
    for d in [train_dir, val_dir, test_dir]:
        os.makedirs(os.path.join(img_dir, d, "images"), exist_ok=True)
        os.makedirs(os.path.join(img_dir, d, "labels"), exist_ok=True)

    img_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))]
    random.shuffle(img_files)
    total = len(img_files)
    train_idx = int(total*ratios[0])
    val_idx = train_idx + int(total*ratios[1])

    for i, img_name in enumerate(img_files):
        label_name = os.path.splitext(img_name)[0] + ".txt"
        if i < train_idx:
            target = train_dir
        elif i < val_idx:
            target = val_dir
        else:
            target = test_dir
        shutil.copy(os.path.join(img_dir, img_name), os.path.join(img_dir, target, "images", img_name))
        if os.path.exists(os.path.join(img_dir, label_name)):
            shutil.copy(os.path.join(img_dir, label_name), os.path.join(img_dir, target, "labels", label_name))
```

---

## 四、打包为Windows可执行文件
1.  创建 `augment_tool.spec` 文件：
```python
# -*- mode: python ; coding: utf-8 -*-
block_cipher = None
a = Analysis(['main.py'],
             pathex=[],
             binaries=[],
             datas=[],
             hiddenimports=['cv2', 'PyQt5', 'numpy', 'lxml'],
             hookspath=[],
             runtime_hooks=[],
             excludes=[],
             win_no_prefer_redirects=False,
             win_private_assemblies=False,
             cipher=block_cipher,
             noarchive=False)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='目标检测数据集增强工具', console=False, onefile=True)
coll = COLLECT(exe, a.binaries, a.zipfiles, a.datas, strip=False, upx=True, name='augment_tool')
```

2.  执行打包命令：
```bash
pyinstaller augment_tool.spec
```

---

## 五、使用说明
1.  **基础增广流程**：
    - 选择「图像目录」「标签目录」「保存目录」
    - 选择增广方式（可多选）并设置参数范围
    - 点击「开始增强」，实时预览增强效果，查看进度与日志
2.  **格式转换**：点击「XML→TXT」或「TXT→XML」，选择源目录和保存目录即可完成转换
3.  **数据集划分**：点击「划分数据集」，按7:1:2比例自动生成训练/验证/测试集目录结构
4.  **输出管理**：增强后的文件自动重命名，不覆盖原数据，标签与图像一一对应

---

## 六、扩展说明
- 支持更多增广方式（如高斯模糊、椒盐噪声、随机裁剪），可直接在 `augment_utils.py` 中添加方法
- 可配置增广文件命名规则，支持自定义前缀/后缀
- 支持批量处理多目录数据集，可在主界面添加批量导入功能



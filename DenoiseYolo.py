import os
import shutil
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils.downloads import download

# ======================================================
# 1. 定义加噪与经典去噪算法
# ======================================================
def add_gaussian_noise(image, std=30):
    """为图像添加高斯噪声"""
    noise = np.random.normal(0, std, image.shape)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)
## 高斯滤波
def denoise_gaussian(img):
    return cv2.GaussianBlur(img, (5, 5), 0)
## 中值滤波
def denoise_median(img):
    return cv2.medianBlur(img, 5)
## 双边滤波
def denoise_bilateral(img):
    return cv2.bilateralFilter(img, 9, 75, 75)
## 非局部均值去噪
def denoise_nlm(img):
    # 非局部均值去噪 (效果好但较慢)
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

# ======================================================
# 2. 数据集自动管理类
# ======================================================
class COCOEvalManager:
    def __init__(self, root="datasets"):
        self.root = Path(root)
        self.coco_path = self.root / "coco"
        self.val_img_original = self.coco_path / "images/val2017"
        self.val_lab_original = self.coco_path / "labels/val2017"
        # 临时处理后的文件夹
        self.test_img_dir = self.coco_path / "images/val_temp"
        self.test_lab_dir = self.coco_path / "labels/val_temp"

    def download_coco(self):
        """自动下载 COCO 验证集图片和 YOLO 格式标签"""
        if not self.val_img_original.exists():
            print(">>> 正在下载 COCO 验证集图片 (约 1GB)...")
            url = "http://images.cocodataset.org/zips/val2017.zip"
            download(url, dir=self.coco_path / "images")

        if not self.val_lab_original.exists():
            print(">>> 正在下载 COCO YOLO 标签...")
            url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
            download(url, dir=self.root) # 默认解压到 coco 文件夹

    def prepare_test_set(self, denoise_fn, max_images=None):
        """生成加噪并去噪后的数据集，并同步标签"""
        # 清空旧的临时数据
        for d in [self.test_img_dir, self.test_lab_dir]:
            if d.exists(): shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        img_list = sorted(os.listdir(self.val_img_original))
        if max_images:
            img_list = img_list[:max_images]

        print(f">>> 正在处理图像 (去噪算法: {denoise_fn.__name__ if denoise_fn else 'None'})...")
        for img_name in tqdm(img_list):
            # 1. 处理图像
            img = cv2.imread(str(self.val_img_original / img_name))
            if img is None: continue
            
            # 模拟噪声环境
            noisy_img = add_gaussian_noise(img)
            # 应用去噪
            processed_img = denoise_fn(noisy_img) if denoise_fn else noisy_img
            cv2.imwrite(str(self.test_img_dir / img_name), processed_img)

            # 2. 同步拷贝对应的标签文件 (YOLO 评估必需)
            label_name = Path(img_name).with_suffix(".txt")
            if (self.val_lab_original / label_name).exists():
                shutil.copy(self.val_lab_original / label_name, self.test_lab_dir / label_name)

# ======================================================
# 3. 主评估流程
# ======================================================
def main():
    # 配置
    MAX_TEST_IMAGES = None  # 测试用量，若需完整评估请设为 None
    DEVICE = "cpu"        # 建议使用 GPU
    
    manager = COCOEvalManager()
    manager.download_coco()

    # 模型加载
    model = YOLO("yolov8n.pt")

    # 测试方案
    methods = {
        "Only_Noise": None,          # 仅加噪，不处理
        "Gaussian_Blur": denoise_gaussian,
        "Median_Blur": denoise_median,
        "Bilateral_Filter": denoise_bilateral,
        "NLM_Denoise": denoise_nlm
    }

    results_table = []

    for name, func in methods.items():
        print(f"\n--- 评估开始: {name} ---")
        
        # 1. 准备数据
        manager.prepare_test_set(func, max_images=MAX_TEST_IMAGES)

        # 2. 创建一个临时的 yaml 文件
        temp_yaml_path = Path("temp_eval_config.yaml")
        with open(temp_yaml_path, "w", encoding="utf-8") as f:
            # 使用绝对路径以防万一
            abs_root = manager.coco_path.absolute()
            f.write(f"path: {abs_root}\n") 
            
            # YOLO 要求 train 和 val 必须同时存在
            f.write(f"train: images/val2017\n")  # 随便指向一个存在的图片目录
            f.write(f"val: images/val_temp\n")    # 我们真正要评估的去噪图目录
            
            f.write(f"nc: 80\n")
            f.write(f"names: {model.names}\n")

        # 3. 运行评估
        metrics = model.val(
            data=str(temp_yaml_path), # 使用临时 yaml 文件路径
            imgsz=640,
            batch=8 if DEVICE == "cpu" else 16,
            device=DEVICE,
            plots=True,      # 必须为 True 才会生成 runs 里的图片
            save=True,       # 确保保存结果到 runs
            conf=0.001,      # 默认置信度
            iou=0.6,         # 默认 IOU 阈值
            verbose=False
        )

        # 3. 记录结果
        m = metrics.results_dict
        results_table.append({
            "Method": name,
            "mAP50": m['metrics/mAP50(B)'],
            "mAP50-95": m['metrics/mAP50-95(B)'],
            "Precision": m['metrics/precision(B)'],
            "Recall": m['metrics/recall(B)']
        })

    # 4. 打印最终对比结果
    print("\n" + "="*80)
    print(f"{'Method':<20} | {'mAP50':<10} | {'mAP50-95':<10} | {'Precision':<10}")
    print("-" * 80)
    for res in results_table:
        print(f"{res['Method']:<20} | {res['mAP50']:<10.4f} | {res['mAP50-95']:<10.4f} | {res['Precision']:<10.4f}")
    print("="*80)

if __name__ == "__main__":
    main()
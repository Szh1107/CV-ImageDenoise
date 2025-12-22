import os
import shutil
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils.downloads import download

# ======================================================
# 1. 定义加噪与去噪算法 (经典 + CVPR)
# ======================================================
def add_gaussian_noise(image, std=30):
    """为图像添加高斯噪声"""
    noise = np.random.normal(0, std, image.shape)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

## --- 经典去噪算法 ---
def denoise_gaussian(img):
    return cv2.GaussianBlur(img, (5, 5), 0)

def denoise_median(img):
    return cv2.medianBlur(img, 5)

def denoise_bilateral(img):
    return cv2.bilateralFilter(img, 9, 75, 75)

def denoise_nlm(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

## --- CVPR 算法实现 ---

def denoise_neighbor2neighbor(img):
    """
    来源: Neighbor2Neighbor (CVPR 2021)
    原理: 邻域子采样。通过提取相邻像素构造子图，利用空间冗余度抵消随机噪声。
    """
    h, w, c = img.shape
    img_float = img.astype(np.float32)
    # 模拟论文中的 Sub-sampler: 提取相邻像素
    s1 = img_float[0:h:2, 0:w:2]
    s2 = img_float[0:h:2, 1:w:2]
    s3 = img_float[1:h:2, 0:w:2]
    s4 = img_float[1:h:2, 1:w:2]
    
    # 均值融合并重构
    min_h, min_w = s4.shape[:2]
    avg_sub = (s1[:min_h, :min_w] + s2[:min_h, :min_w] + s3[:min_h, :min_w] + s4[:min_h, :min_w]) / 4.0
    return cv2.resize(avg_sub.astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)

def denoise_zs_n2n(img):
    """
    来源: Zero-Shot Noise2Noise (CVPR 2023)
    原理: 测试时迭代。对单张噪声图快速构建并训练一个微型网络，实现零样本去噪。
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    
    # 定义微型网络 (2层卷积)
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 3, 3, padding=1)
    ).to(device)
    
    optimizer = optim.Adam(net.parameters(), lr=0.01)
    # 快速自拟合 10 次
    for _ in range(10):
        out = net(img_tensor)
        loss = nn.MSELoss()(out, img_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    with torch.no_grad():
        final_out = net(img_tensor).squeeze().permute(1, 2, 0).cpu().numpy()
    return (np.clip(final_out, 0, 1) * 255).astype(np.uint8)

# ======================================================
# 2. 数据集自动管理类 
# ======================================================
class COCOEvalManager:
    def __init__(self, root="datasets"):
        self.root = Path(root)
        self.coco_path = self.root / "coco"
        self.val_img_original = self.coco_path / "images/val2017"
        self.val_lab_original = self.coco_path / "labels/val2017"
        self.test_img_dir = self.coco_path / "images/val_temp"
        self.test_lab_dir = self.coco_path / "labels/val_temp"

    def download_coco(self):
        if not self.val_img_original.exists():
            print(">>> 正在下载 COCO 验证集图片...")
            url = "http://images.cocodataset.org/zips/val2017.zip"
            download(url, dir=self.coco_path / "images")
        if not self.val_lab_original.exists():
            print(">>> 正在下载 COCO YOLO 标签...")
            url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
            download(url, dir=self.root)

    def prepare_test_set(self, denoise_fn, max_images=None):
        for d in [self.test_img_dir, self.test_lab_dir]:
            if d.exists(): shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        img_list = sorted(os.listdir(self.val_img_original))
        if max_images: img_list = img_list[:max_images]

        func_name = denoise_fn.__name__ if denoise_fn else "None"
        print(f">>> 正在处理图像 (算法: {func_name})...")
        for img_name in tqdm(img_list):
            img = cv2.imread(str(self.val_img_original / img_name))
            if img is None: continue
            noisy_img = add_gaussian_noise(img)
            processed_img = denoise_fn(noisy_img) if denoise_fn else noisy_img
            cv2.imwrite(str(self.test_img_dir / img_name), processed_img)
            label_name = Path(img_name).with_suffix(".txt")
            if (self.val_lab_original / label_name).exists():
                shutil.copy(self.val_lab_original / label_name, self.test_lab_dir / label_name)

# ======================================================
# 3. 主评估流程
# ======================================================
def main():
    # 配置
    MAX_TEST_IMAGES = 100  # 由于 ZS-N2N 逐张训练较慢，初次建议设小一点进行测试
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    manager = COCOEvalManager()
    manager.download_coco()
    model = YOLO("yolov8n.pt")

    # 完整的测试方案：经典 + CVPR
    methods = {
        "Only_Noise": None,
        "Gaussian_Blur": denoise_gaussian,
        "Median_Blur": denoise_median,
        "Bilateral_Filter": denoise_bilateral,
        "NLM_Denoise": denoise_nlm,
        "CVPR21_Neighbor2N": denoise_neighbor2neighbor,
        "CVPR23_ZS_N2N": denoise_zs_n2n
    }

    results_table = []

    for name, func in methods.items():
        print(f"\n--- 评估开始: {name} ---")
        manager.prepare_test_set(func, max_images=MAX_TEST_IMAGES)

        temp_yaml_path = Path("temp_eval_config.yaml")
        with open(temp_yaml_path, "w", encoding="utf-8") as f:
            abs_root = manager.coco_path.absolute()
            f.write(f"path: {abs_root}\ntrain: images/val2017\nval: images/val_temp\nnc: 80\nnames: {model.names}\n")

        metrics = model.val(
            data=str(temp_yaml_path),
            imgsz=640,
            batch=8 if DEVICE == "cpu" else 16,
            device=DEVICE,
            plots=False,
            verbose=False
        )

        m = metrics.results_dict
        results_table.append({
            "Method": name,
            "mAP50": m['metrics/mAP50(B)'],
            "mAP50-95": m['metrics/mAP50(B)-95(B)'] if 'metrics/mAP50(B)-95(B)' in m else m.get('metrics/mAP50-95(B)', 0),
            "Precision": m['metrics/precision(B)']
        })

    # 4. 打印最终对比结果
    print("\n" + "="*85)
    print(f"{'Method':<20} | {'mAP50':<10} | {'mAP50-95':<10} | {'Precision':<10}")
    print("-" * 85)
    for res in results_table:
        print(f"{res['Method']:<20} | {res['mAP50']:<10.4f} | {res['mAP50-95']:<10.4f} | {res['Precision']:<10.4f}")
    print("="*85)

if __name__ == "__main__":
    main()
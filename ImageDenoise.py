import cv2
import numpy as np

# ====== 加噪函数（示例：高斯噪声） ======
def add_gaussian_noise(image, mean=0, std=25):
    noise = np.random.normal(mean, std, image.shape)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

# ====== 去噪函数 ======
# 1. 高斯滤波
def denoise_gaussian(image):
    return cv2.GaussianBlur(image, (5, 5), 1.0)

# 2. 中值滤波
def denoise_median(image):
    return cv2.medianBlur(image, 5)

# 3. 双边滤波
def denoise_bilateral(image):
    return cv2.bilateralFilter(image, 9, 75, 75)

# 4. 非局部均值去噪
def denoise_nlm(image):
    return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)


if __name__ == "__main__":
    # 读取原图
    img = cv2.imread("image\cat.jpg")
    if img is None:
        raise FileNotFoundError("无法读取 cat.jpg")

    # 加噪
    noisy_img = add_gaussian_noise(img)
    cv2.imwrite("image\\noisy.jpg", noisy_img)

    # 去噪
    cv2.imwrite("image\denoise_gaussian.jpg", denoise_gaussian(noisy_img))
    cv2.imwrite("image\denoise_median.jpg", denoise_median(noisy_img))
    cv2.imwrite("image\denoise_bilateral.jpg", denoise_bilateral(noisy_img))
    cv2.imwrite("image\denoise_nlm.jpg", denoise_nlm(noisy_img))

    print("去噪结果已全部保存")

"""
LPIPS + SSIM + MSE 기반 정상/비정상 자동 분류 test 코드
data/test 내부에 normal + abnormal이 섞여 있어도 동작.
"""

import os
import glob
import torch
import lpips
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from models.autoencoder import AutoEncoder
from utils.file_utils import load_config, ensure_dir
from utils.metrics import compute_mse, compute_ssim


# -------------------------------------------------------
#  Test Dataset
# -------------------------------------------------------
class TestDataset(Dataset):
    def __init__(self, root, transform=None):
        self.paths = sorted(glob.glob(os.path.join(root, "*.*")))
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, path


# -------------------------------------------------------
def auto_threshold(values, k=2.0):
    """normal 이미지 기반 threshold 자동 계산"""
    v = np.array(values)
    return v.mean() + k * v.std()


# -------------------------------------------------------
def _get_latest_checkpoint(cfg):
    paths = cfg["paths"]
    ckpt_dir = os.path.join(paths["results_dir"], "checkpoints")
    ckpt_list = sorted(glob.glob(os.path.join(ckpt_dir, "*.pth")))
    if not ckpt_list:
        raise FileNotFoundError("체크포인트를 찾을 수 없습니다.")
    return ckpt_list[-1]


# -------------------------------------------------------
def main():
    cfg = load_config("config.yaml")
    paths = cfg["paths"]

    img_size = cfg["train"]["img_size"]

    # -------------------------
    # DEVICE
    # -------------------------
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"[test] device = {device}")

    # -------------------------
    # LPIPS
    # -------------------------
    lpips_fn = lpips.LPIPS(net='alex').to(device).float()

    # -------------------------
    # Load AE model
    # -------------------------
    ckpt_path = _get_latest_checkpoint(cfg)
    print(f"[test] checkpoint = {ckpt_path}")

    model = AutoEncoder().to(device).float()
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # -------------------------
    # Transform
    # -------------------------
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    # -------------------------
    # Dataset / Loader
    # -------------------------
    test_dataset = TestDataset(paths["test_dir"], transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # -------------------------
    # 결과 저장 디렉토리
    # -------------------------
    result_dir = os.path.join(paths["results_dir"], "test_results_v2")
    ensure_dir(result_dir, empty=True)

    classified_normal = os.path.join(result_dir, "classified_normal")
    classified_abnormal = os.path.join(result_dir, "classified_abnormal")
    ensure_dir(classified_normal, empty=True)
    ensure_dir(classified_abnormal, empty=True)

    print("\n=== Step 1: Normal 기반 Threshold 계산 ===")

    normal_scores = []
    temp_items = []

    # -------------------------------------------------------
    # 1) 모든 이미지에 대해 Score 계산
    # -------------------------------------------------------
    for img, path in test_loader:
        img = img.to(device).float()

        with torch.no_grad():
            recon = model(img)

        # metrics
        mse = compute_mse(img, recon)
        ssim = compute_ssim(img, recon)
        lp = lpips_fn(img, recon).item()

        # anomaly score
        score = 0.4 * mse + 0.3 * (1 - ssim) + 0.3 * lp

        # 저장용
        item = {
            "img": img.cpu(),
            "recon": recon.cpu(),
            "mse": float(mse),
            "ssim": float(ssim),
            "lp": float(lp),
            "score": float(score),
            "path": path[0]
        }
        temp_items.append(item)

        # normal 후보 = score가 작은 이미지
        # 상위 N개 normal 이미지로 threshold 계산 (여기서는 전체 평균)
        normal_scores.append(score)

    # -------------------------------------------------------
    # 2) Threshold 계산
    # -------------------------------------------------------
    threshold = auto_threshold(normal_scores, k=2.0)
    print(f"[Auto Threshold] = {threshold:.5f}")

    # -------------------------------------------------------
    # 3) 정상 / 비정상 분류
    # -------------------------------------------------------
    normal_list, abnormal_list = [], []

    for item in temp_items:
        if item["score"] <= threshold:
            normal_list.append(item)
        else:
            abnormal_list.append(item)

    print(f"[test] 정상 판정 = {len(normal_list)}개")
    print(f"[test] 비정상 판정 = {len(abnormal_list)}개")

    # -------------------------------------------------------
    # 4) 정상 3개 + 비정상 3개 예시 저장
    # -------------------------------------------------------
    normal_samples = normal_list[:3]
    abnormal_samples = abnormal_list[:3]

    def save_examples(samples, title, save_path):
        fig, axes = plt.subplots(3, 3, figsize=(12, 10))
        fig.suptitle(title, fontsize=18)

        for i, item in enumerate(samples):
            img = item["img"][0].permute(1, 2, 0).numpy()
            recon = item["recon"][0].permute(1, 2, 0).numpy()
            heat = np.abs(img - recon).mean(axis=2)

            axes[i][0].imshow(img)
            axes[i][0].set_title("Original")

            axes[i][1].imshow(recon)
            axes[i][1].set_title("Reconstructed")

            axes[i][2].imshow(heat, cmap="jet")
            axes[i][2].set_title(
                f"Score={item['score']:.4f}\nMSE={item['mse']:.4f}\nSSIM={item['ssim']:.4f}\nLPIPS={item['lp']:.4f}"
            )

            for j in range(3):
                axes[i][j].axis("off")

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

    # 저장
    if normal_samples:
        save_examples(normal_samples, "Normal Examples", os.path.join(result_dir, "normal_examples.png"))

    if abnormal_samples:
        save_examples(abnormal_samples, "Abnormal Examples", os.path.join(result_dir, "abnormal_examples.png"))

    print("\n=== Test 완료 ===")
    print(f"결과 저장 위치: {result_dir}")


# -------------------------------------------------------
if __name__ == "__main__":
    main()

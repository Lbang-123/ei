#!/usr/bin/env python3
"""
数据集下载脚本
从多个来源下载溺水检测数据集

数据来源:
1. Kaggle Infant Swimming Dataset (7000张)
2. Roboflow Drowning Detection (CC BY 4.0)
3. CSDN 泳池溺水数据集 (3523张) - 需要手动下载
"""

import os
import sys
import argparse
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).parent.parent
DATASET_DIR = ROOT / 'datasets' / 'drowning'


def download_kaggle_infant():
    """
    从 Kaggle 下载婴幼儿游泳数据集
    https://www.kaggle.com/datasets/meizhiqiang/dataset-of-infants-swimming

    需要先安装 kaggle CLI: pip install kaggle
    需要配置 API key: ~/.kaggle/kaggle.json
    """
    print("=" * 60)
    print("下载 Kaggle Infant Swimming Dataset...")
    print("=" * 60)

    try:
        import kaggle
    except ImportError:
        print("[ERROR] 请先安装 kaggle: pip install kaggle")
        print("        然后配置 API key: https://www.kaggle.com/settings/account")
        print("        将 kaggle.json 放到 ~/.kaggle/ 目录下")
        return False

    download_path = DATASET_DIR / '_downloads' / 'kaggle_infant'
    download_path.mkdir(parents=True, exist_ok=True)

    try:
        import subprocess
        subprocess.run([
            'kaggle', 'datasets', 'download',
            'meizhiqiang/dataset-of-infants-swimming',
            '-p', str(download_path),
            '--unzip'
        ], check=True)
        print(f"[OK] Kaggle 数据集已下载到: {download_path}")
        return True
    except Exception as e:
        print(f"[ERROR] 下载失败: {e}")
        print("[INFO] 请手动访问: https://www.kaggle.com/datasets/meizhiqiang/dataset-of-infants-swimming")
        return False


def download_roboflow():
    """
    从 Roboflow Universe 下载溺水检测数据集
    https://universe.roboflow.com/yolo-dataset-tu46h/drowning-and-slip-detection-4rizk

    需要先安装 roboflow: pip install roboflow
    需要 API key: https://roboflow.com/settings/api
    """
    print("\n" + "=" * 60)
    print("下载 Roboflow Drowning Detection Dataset...")
    print("=" * 60)

    try:
        from roboflow import Roboflow
    except ImportError:
        print("[ERROR] 请先安装 roboflow: pip install roboflow")
        print("        然后在 https://roboflow.com/settings/api 获取 API key")
        return False

    # 需要用户输入 API key（或从环境变量读取）
    api_key = os.environ.get('ROBOFLOW_API_KEY', '')
    if not api_key:
        print("[INFO] 请访问 https://roboflow.com/settings/api 获取 API key")
        api_key = input("请输入 Roboflow API key: ").strip()

    if not api_key:
        print("[ERROR] 未提供 API key，跳过 Roboflow 下载")
        return False

    try:
        rf = Roboflow(api_key=api_key)
        project = rf.workspace("yolo-dataset-tu46h").project("drowning-and-slip-detection-4rizk")
        dataset = project.version(1).download("yolov5")
        print(f"[OK] Roboflow 数据集已下载到: {dataset.location}")
        return True
    except Exception as e:
        print(f"[ERROR] 下载失败: {e}")
        return False


def download_csdn_dataset():
    """
    CSDN 泳池溺水数据集 (手动下载指引)

    来源:
    1. 游泳池内溺水检测数据集 3523张4类别:
       https://blog.csdn.net/FL1623863129/article/details/156486909
    2. 游泳者溺水检测数据集 8275张4类别:
       https://cloud.tencent.cn/developer/article/2544830
    3. 游泳者溺水检测数据集 4599张2类别:
       https://cloud.tencent.cn/developer/article/2544831
    """
    print("\n" + "=" * 60)
    print("CSDN/腾讯云 数据集下载指引")
    print("=" * 60)
    print()
    print("以下数据集需要手动下载（可能需要注册CSDN/腾讯云账号）:")
    print()
    print("1. 游泳池内溺水检测数据集 (3523张, 4类)")
    print("   下载地址: https://blog.csdn.net/FL1623863129/article/details/156486909")
    print("   类别: drowning, floundering, normal, swimming")
    print("   格式: VOC + YOLO")
    print()
    print("2. 游泳者溺水检测数据集 (8275张, 4类)")
    print("   下载地址: https://cloud.tencent.cn/developer/article/2544830")
    print("   类别: Drowning, Drowning-headdown, Person out of water, Swimming")
    print("   格式: VOC + YOLO")
    print()
    print("3. 游泳者溺水检测数据集 (4599张, 2类)")
    print("   下载地址: https://cloud.tencent.cn/developer/article/2544831")
    print("   类别: drowning, swimming")
    print("   格式: VOC + YOLO")
    print()
    print("下载后请将文件放到: datasets/drowning/_downloads/ 目录下")
    print("然后运行: python scripts/convert_datasets.py 进行格式转换")
    print()

    download_dir = DATASET_DIR / '_downloads'
    download_dir.mkdir(parents=True, exist_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description='下载溺水检测数据集')
    parser.add_argument('--kaggle', action='store_true', help='下载 Kaggle Infant Swimming 数据集')
    parser.add_argument('--roboflow', action='store_true', help='下载 Roboflow Drowning Detection 数据集')
    parser.add_argument('--csdn-info', action='store_true', help='显示 CSDN 数据集下载指引')
    parser.add_argument('--all', action='store_true', help='尝试所有来源')

    args = parser.parse_args()

    if args.all or (not args.kaggle and not args.roboflow and not args.csdn_info):
        args.kaggle = True
        args.roboflow = True
        args.csdn_info = True

    results = {}
    if args.kaggle:
        results['kaggle'] = download_kaggle_infant()
    if args.roboflow:
        results['roboflow'] = download_roboflow()
    if args.csdn_info:
        results['csdn'] = download_csdn_dataset()

    print("\n" + "=" * 60)
    print("下载总结:")
    for src, success in results.items():
        status = "✓ 成功" if success else "✗ 失败/需手动"
        print(f"  {src}: {status}")
    print()
    print("下一步: python scripts/convert_datasets.py")


if __name__ == '__main__':
    main()

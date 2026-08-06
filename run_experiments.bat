@echo off
cd /d C:\Users\Lenovo\Desktop\drowning-detection
echo ===== 开始训练剩余实验 =====

echo [1/7] yolov5n seed2
python train.py --weights weights/yolov5n.pt --cfg models/yolov5n.yaml --data data/drowning_clean.yaml --epochs 100 --batch-size 8 --imgsz 640 --cos-lr --seed 2 --project runs/train_clean --name yolov5n_ota_eiou_seed2 --patience 100 --save-period 10 --device 0

echo [2/7] batnet seed1
python train.py --weights weights/yolov5n.pt --cfg models/BATNet.yaml --data data/drowning_clean.yaml --epochs 100 --batch-size 8 --imgsz 640 --cos-lr --seed 1 --project runs/train_clean --name batnet_ota_eiou_seed1 --patience 100 --save-period 10 --device 0

echo [3/7] batnet seed2
python train.py --weights weights/yolov5n.pt --cfg models/BATNet.yaml --data data/drowning_clean.yaml --epochs 100 --batch-size 8 --imgsz 640 --cos-lr --seed 2 --project runs/train_clean --name batnet_ota_eiou_seed2 --patience 100 --save-period 10 --device 0

echo [4/7] yolov5s seed1 (resume)
python train.py --resume runs/train_clean/yolov5s_ota_eiou_seed1/weights/last.pt

echo [5/7] yolov5s seed2 (resume)
python train.py --resume runs/train_clean/yolov5s_ota_eiou_seed2/weights/last.pt

echo [6/7] 消融实验
python train.py --weights weights/yolov5n.pt --cfg models/BATNet_no_BiFPN_no_CAM.yaml --data data/drowning_clean.yaml --epochs 100 --batch-size 8 --imgsz 640 --seed 0 --project runs/ablation --name ablation_base_seed0 --patience 100 --device 0
python train.py --weights weights/yolov5n.pt --cfg models/BATNet_no_BiFPN.yaml --data data/drowning_clean.yaml --epochs 100 --batch-size 8 --imgsz 640 --seed 0 --project runs/ablation --name ablation_no_bifpn_seed0 --patience 100 --device 0
python train.py --weights weights/yolov5n.pt --cfg models/BATNet_no_CAM.yaml --data data/drowning_clean.yaml --epochs 100 --batch-size 8 --imgsz 640 --seed 0 --project runs/ablation --name ablation_no_cam_seed0 --patience 100 --device 0
python train.py --weights weights/yolov5n.pt --cfg models/BATNet.yaml --data data/drowning_clean.yaml --epochs 100 --batch-size 8 --imgsz 640 --seed 0 --project runs/ablation --name ablation_full_seed0 --patience 100 --device 0

echo ===== 全部完成！=====
echo 运行以下命令查看结果：
echo python scripts/print_results.py
pause

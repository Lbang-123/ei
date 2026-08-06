@echo off
cd /d C:\Users\Lenovo\Desktop\drowning-detection
echo ===== BATNet-v2 实验套件 (GPU RTX 4060) =====
echo 数据集: drowning_clean.yaml  imgsz=640  batch=32  epochs=150
echo 开始时间: %date% %time%

REM ---- 1. 消融基线: yolov5n（默认loss，无OTA）----
echo.
echo [1/6] 消融基线: yolov5n seed0
python train.py ^
  --weights yolov5n.pt ^
  --cfg models/yolov5n.yaml ^
  --data data/drowning_clean.yaml ^
  --epochs 150 --batch-size 32 --imgsz 640 ^
  --cos-lr --label-smoothing 0.1 ^
  --workers 0 ^
  --seed 0 --patience 150 --device 0 ^
  --project runs/train_v2 --name ablation_yolov5n_seed0 --exist-ok
if errorlevel 1 goto :error

REM ---- 2. 消融: BATNet原始（CAM+OTA+EIoU）----
echo.
echo [2/6] 消融: BATNet(原始) seed0
python train.py ^
  --weights yolov5n.pt ^
  --cfg models/BATNet.yaml ^
  --data data/drowning_clean.yaml ^
  --epochs 150 --batch-size 32 --imgsz 640 ^
  --cos-lr --label-smoothing 0.1 --loss ota ^
  --workers 0 ^
  --seed 0 --patience 150 --device 0 ^
  --project runs/train_v2 --name ablation_batnet_seed0 --exist-ok
if errorlevel 1 goto :error

REM ---- 3. 消融: BATNet_v2架构（CAM+ECA+OTA+EIoU，默认aug）----
echo.
echo [3/6] 消融: BATNet_v2架构 seed0
python train.py ^
  --weights yolov5n.pt ^
  --cfg models/BATNet_v2.yaml ^
  --data data/drowning_clean.yaml ^
  --epochs 150 --batch-size 32 --imgsz 640 ^
  --cos-lr --label-smoothing 0.1 --loss ota ^
  --workers 0 ^
  --seed 0 --patience 150 --device 0 ^
  --project runs/train_v2 --name ablation_batnet_v2_arch_seed0 --exist-ok
if errorlevel 1 goto :error

REM ---- 4-6. 主模型: BATNet_v2完整（改进aug + focal loss）seeds 0/1/2 ----
echo.
echo [4/6] 主模型: BATNet_v2完整 seed0
python train.py ^
  --weights yolov5n.pt ^
  --cfg models/BATNet_v2.yaml ^
  --hyp data/hyps/hyp.batnet-v2.yaml ^
  --data data/drowning_clean.yaml ^
  --epochs 150 --batch-size 32 --imgsz 640 ^
  --cos-lr --label-smoothing 0.1 --loss ota ^
  --workers 0 ^
  --seed 0 --patience 150 --device 0 ^
  --project runs/train_v2 --name batnet_v2_full_seed0 --exist-ok
if errorlevel 1 goto :error

echo.
echo [5/6] 主模型: BATNet_v2完整 seed1
python train.py ^
  --weights yolov5n.pt ^
  --cfg models/BATNet_v2.yaml ^
  --hyp data/hyps/hyp.batnet-v2.yaml ^
  --data data/drowning_clean.yaml ^
  --epochs 150 --batch-size 32 --imgsz 640 ^
  --cos-lr --label-smoothing 0.1 --loss ota ^
  --workers 0 ^
  --seed 1 --patience 150 --device 0 ^
  --project runs/train_v2 --name batnet_v2_full_seed1 --exist-ok
if errorlevel 1 goto :error

echo.
echo [6/6] 主模型: BATNet_v2完整 seed2
python train.py ^
  --weights yolov5n.pt ^
  --cfg models/BATNet_v2.yaml ^
  --hyp data/hyps/hyp.batnet-v2.yaml ^
  --data data/drowning_clean.yaml ^
  --epochs 150 --batch-size 32 --imgsz 640 ^
  --cos-lr --label-smoothing 0.1 --loss ota ^
  --workers 0 ^
  --seed 2 --patience 150 --device 0 ^
  --project runs/train_v2 --name batnet_v2_full_seed2 --exist-ok
if errorlevel 1 goto :error

echo.
echo ===== 全部实验完成 =====
echo 结束时间: %date% %time%
echo 查看结果: python scripts/print_results_v2.py
goto :eof

:error
echo 训练失败，错误码 %errorlevel%
exit /b %errorlevel%

# YOLOv5 🚀 by Ultralytics, GPL-3.0 license
"""
Train a YOLOv5 model on a custom dataset.
Models and datasets download automatically from the latest YOLOv5 release.

Usage - Single-GPU training:
    $ python train.py --data coco128.yaml --weights yolov5s.pt --img 640  # from pretrained (recommended)
    $ python train.py --data coco128.yaml --weights '' --cfg yolov5s.yaml --img 640  # from scratch

Usage - Multi-GPU DDP training:
    $ python -m torch.distributed.run --nproc_per_node 4 --master_port 1 train.py --data coco128.yaml --weights yolov5s.pt --img 640 --device 0,1,2,3

Models:     https://github.com/ultralytics/yolov5/tree/master/models
Datasets:   https://github.com/ultralytics/yolov5/tree/master/data
Tutorial:   https://github.com/ultralytics/yolov5/wiki/Train-Custom-Data
"""

import argparse
import math
import os
import random
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import os
import numpy
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.optim import lr_scheduler
from tqdm import tqdm

# Fix for PyTorch 2.6+ weights_only default: make torch.load behave like v2.5
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
torch.cuda.empty_cache()

#用于获取YOLOv5根目录的路径，并将其添加到系统路径中。目的是为了导包的时候可以正常导入，其中包含以下几部分：
FILE = Path(__file__).resolve()                   #将当前Python脚本的绝对路径封装为一个Path对象，__file__是Python内置变量，指代当前文件（模块）的路径。
ROOT = FILE.parents[0]  # YOLOv5 root directory      利用parents属性获取FILE的父级目录，即YOLOv5根目录的路径，在此赋值给变量ROOT。
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH        通过判断ROOT路径是否在sys.path列表（系统路径列表）中来决定是否加入该路径。如果不在的话，会将其转为字符串并添加到sys.path中。
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative         为了保持代码的可移植性，将其相对于当前工作目录的相对路径重新赋值给变量ROOT。最后，返回ROOT路径以供代码中其他地方使用。

import val as validate  # for end-of-epoch mAP
from models.experimental import attempt_load
from models.yolo import Model
from utils.autoanchor import check_anchors
from utils.autobatch import check_train_batch_size
from utils.callbacks import Callbacks
from utils.dataloaders import create_dataloader
from utils.downloads import attempt_download, is_url
from utils.general import (LOGGER, TQDM_BAR_FORMAT, check_amp,  check_dataset, check_file, check_git_info,
                           check_git_status, check_img_size, check_requirements, check_suffix, check_yaml, colorstr,
                           get_latest_run, increment_path, init_seeds, intersect_dicts, labels_to_class_weights,
                           labels_to_image_weights, methods, one_cycle, print_args, print_mutation, strip_optimizer,
                           yaml_save)
from utils.loggers import Loggers
from utils.loggers.comet.comet_utils import check_comet_resume
from utils.loss import ComputeLoss, ComputeLossDynamicK
from utils.metrics import fitness
from utils.plots import plot_evolve
from utils.torch_utils import (EarlyStopping, ModelEMA, de_parallel, select_device, smart_DDP, smart_optimizer,
                               smart_resume, torch_distributed_zero_first)

#进行分布式训练
LOCAL_RANK = int(os.getenv('LOCAL_RANK', -1))  # https://pytorch.org/docs/stable/elastic/run.html
RANK = int(os.getenv('RANK', -1))        #RANK为-1，当为-1时表示不执行分布式训练
WORLD_SIZE = int(os.getenv('WORLD_SIZE', 1))
GIT_INFO = check_git_info()


def train(hyp, opt, device, callbacks):  # hyp is path/to/hyp.yaml or hyp dictionary
    save_dir, epochs, batch_size, weights, single_cls, evolve, data, cfg, resume, noval, nosave, workers, freeze = \
        Path(opt.save_dir), opt.epochs, opt.batch_size, opt.weights, opt.single_cls, opt.evolve, opt.data, opt.cfg, \
        opt.resume, opt.noval, opt.nosave, opt.workers, opt.freeze    #读取opt中赋值的参数，然后赋值给临时变量供后续使用
    callbacks.run('on_pretrain_routine_start')    #通过callbacks.run中的字符串内容去调用日志记录器Loggers中对应的已经定义的方法

    # Directories
    w = save_dir / 'weights'  # weights dir                       #训练好的权重保存的位置
    (w.parent if evolve else w).mkdir(parents=True, exist_ok=True)  # make dir   判断'weights'文件夹是否存在，不存在进行创建，用来存放后续训练好的权重
    last, best = w / 'last.pt', w / 'best.pt'

    # Hyperparameters      加载和保存训练过程中的信息
    if isinstance(hyp, str):   #加载训练过程中使用的超参数
        with open(hyp, errors='ignore') as f:
            hyp = yaml.safe_load(f)  # load hyps dict    以字典键值对的形式加载进来
    LOGGER.info(colorstr('hyperparameters: ') + ', '.join(f'{k}={v}' for k, v in hyp.items()))     #上一步加载完超参数以后将超参数打印下来
    opt.hyp = hyp.copy()  # for saving hyps to checkpoints

    # Save run settings      将运行过程中的配置环境保存下来
    if not evolve:
        yaml_save(save_dir / 'hyp.yaml', hyp)  #将上面加载的超参数给另外保存下来
        yaml_save(save_dir / 'opt.yaml', vars(opt))   #将执行脚本时传入的参数和默认使用的参数保存下来。

    # Loggers    定义了一个日志记录工具，用到了wandb和tensorboard这两个工具
    data_dict = None
    if RANK in {-1, 0}:
        loggers = Loggers(save_dir, weights, opt, hyp, LOGGER)  # loggers instance  日志记录器

        # Register actions    遍历loggers中所有方法中可以将字符串和所有方法进行绑定，意义在于
        for k in methods(loggers):
            callbacks.register_action(k, callback=getattr(loggers, k))

        # Process custom dataset artifact link
        data_dict = loggers.remote_dataset
        if resume:  # If resuming runs from remote artifact
            weights, epochs, hyp, batch_size = opt.weights, opt.epochs, opt.hyp, opt.batch_size

    # Config
    plots = not evolve and not opt.noplots  # create plots   通过true/false控制后续将训练出来的数据图表给画出来，或者画出训练结果
    cuda = device.type != 'cpu'  #判断电脑是否支持cuda
    init_seeds(opt.seed + 1 + RANK, deterministic=True)    #初始随机化种子以便于每一次的random都返回相同的值，从而保证训练过程是可以复现的
    with torch_distributed_zero_first(LOCAL_RANK):#和分布式相关的，如果不进行分布式训练，则不执行
        data_dict = data_dict or check_dataset(data)  # check if None     检查数据集是否存在
    train_path, val_path = data_dict['train'], data_dict['val']
    nc = 1 if single_cls else int(data_dict['nc'])  # number of classes
    names = {0: 'item'} if single_cls and len(data_dict['names']) != 1 else data_dict['names']  # class names
    is_coco = isinstance(val_path, str) and val_path.endswith('coco/val2017.txt')  # COCO dataset

    # Model    模型加载
    check_suffix(weights, '.pt')  # check weights  检查权重文件是否是以pt结尾
    pretrained = weights.endswith('.pt')  #如果是以.pt结尾的话，使用这个权重

    #如果使用预训练的权重
    if pretrained:
        with torch_distributed_zero_first(LOCAL_RANK):
            weights = attempt_download(weights)  # download if not found locally    如果预训练的权重没有则去官网下载
        ckpt = torch.load(weights, map_location='cpu', weights_only=False)  # load checkpoint to CPU to avoid CUDA memory leak      下载好后加载预训练好的权重文件并保存，是在别的训练集跑的，种类和自己的不同
        model = Model(cfg or ckpt['model'].yaml, ch=3, nc=nc, anchors=hyp.get('anchors')).to(device)  # create   新建一个模型，传入数据集中的样本数据在预训练好的权重文件中有些参数不同
        exclude = ['anchor'] if (cfg or hyp.get('anchors')) and not resume else []  # exclude keys
        csd = ckpt['model'].float().state_dict()  # checkpoint state_dict as FP32    将预训练模型的参数加载进来
        csd = intersect_dicts(csd, model.state_dict(), exclude=exclude)  # intersect   判断csd文件里的参数有多少是和创建的 model模型的参数是相同的
        model.load_state_dict(csd, strict=False)  # load    将所以相同的参数加载进来
        LOGGER.info(f'Transferred {len(csd)}/{len(model.state_dict())} items from {weights}')  # report
    else:
        model = Model(cfg, ch=3, nc=nc, anchors=hyp.get('anchors')).to(device)  # create
    amp = check_amp(model)  # check AMP

    # Freeze     冻结哪层网络 ，如果前几层的参数不想改变，只想训练后面的层的话，可以将前面几层进行冻结
    freeze = [f'model.{x}.' for x in (freeze if len(freeze) > 1 else range(freeze[0]))]  # layers to freeze
    for k, v in model.named_parameters():
        v.requires_grad = True  # train all layers
        # v.register_hook(lambda x: torch.nan_to_num(x))  # NaN to 0 (commented for erratic training results)
        if any(x in k for x in freeze):
            LOGGER.info(f'freezing {k}')
            v.requires_grad = False

    # Image size
    gs = max(int(model.stride.max()), 32)  # grid size (max stride)   获取模型的最高级特征相较于原始输入图像缩小多少倍
    imgsz = check_img_size(opt.imgsz, gs, floor=gs * 2)  # verify imgsz is gs-multiple     判断输入是不是32的倍数，进行补全

    # Batch size
    if RANK == -1 and batch_size == -1:  # single-GPU only, estimate best batch size  如果进行定义-1的话，那么会计算一个合适的可以满足设备性能的大小
        batch_size = check_train_batch_size(model, imgsz, amp)     #自动计算出一个合适的batch_size的大小
        loggers.on_params_update({"batch_size": batch_size})

    # Optimizer   创建优化器
    nbs = 64  #定义了一个 nominal batch size，也就是名义上的batch size     针对设置的真实batch size不足64的问题（显存不够无法一次性取64）
    accumulate = max(round(nbs / batch_size), 1)  # accumulate loss before optimizing   专门求出了一个变量来存放累计次数
    hyp['weight_decay'] *= batch_size * accumulate / nbs  # scale weight_decay     #对weight_decay这个权重衰减的超参数进行缩放
    optimizer = smart_optimizer(model, opt.optimizer, hyp['lr0'], hyp['momentum'], hyp['weight_decay'])  #打印缩放后的权重衰减的超参数值

    # Scheduler   学习率
    if opt.cos_lr:    #判断是否传入这个参数
        lf = one_cycle(1, hyp['lrf'], epochs)  # cosine 1->hyp['lrf']     one_cycle变化策略
    else:
        lf = lambda x: (1 - x / epochs) * (1.0 - hyp['lrf']) + hyp['lrf']  # linear    学习率线性变化策略
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)  # plot_lr_scheduler(optimizer, scheduler, epochs)     学习率衰减的策略

    # EMA    学习率- 指数移动平均的方法
    ema = ModelEMA(model) if RANK in {-1, 0} else None

    # Resume
    best_fitness, start_epoch = 0.0, 0
    if pretrained:
        if resume:
            best_fitness, start_epoch, epochs = smart_resume(ckpt, optimizer, ema, weights, epochs, resume)
        del ckpt, csd

    # DP mode     是否有多张显卡
    if cuda and RANK == -1 and torch.cuda.device_count() > 1:
        LOGGER.warning('WARNING ⚠️ DP not recommended, use torch.distributed.run for best DDP Multi-GPU results.\n'
                       'See Multi-GPU Tutorial at https://github.com/ultralytics/yolov5/issues/475 to get started.')
        model = torch.nn.DataParallel(model)

    # SyncBatchNorm    分布式
    if opt.sync_bn and cuda and RANK != -1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).to(device)
        LOGGER.info('Using SyncBatchNorm()')

    # Trainloader   自定义的数据集， 创建训练集的dataloader，加载训练集的数据
    train_loader, dataset = create_dataloader(train_path,
                                              imgsz,
                                              batch_size // WORLD_SIZE,
                                              gs,
                                              single_cls,
                                              hyp=hyp,
                                              augment=True,
                                              cache=None if opt.cache == 'val' else opt.cache,
                                              rect=opt.rect,
                                              rank=LOCAL_RANK,
                                              workers=workers,
                                              image_weights=opt.image_weights,
                                              quad=opt.quad,
                                              prefix=colorstr('train: '),
                                              shuffle=True)
    labels = np.concatenate(dataset.labels, 0)
    mlc = int(labels[:, 0].max())  # max label class    计算标签的最大类别号
    assert mlc < nc, f'Label class {mlc} exceeds nc={nc} in {data}. Possible class labels are 0-{nc - 1}'

    # Process 0   加载验证集的数据，
    if RANK in {-1, 0}:
        val_loader = create_dataloader(val_path,
                                       imgsz,
                                       batch_size // WORLD_SIZE * 2,
                                       gs,
                                       single_cls,
                                       hyp=hyp,
                                       cache=None if noval else opt.cache,
                                       rect=True,
                                       rank=-1,
                                       workers=workers * 2,
                                       pad=0.5,
                                       prefix=colorstr('val: '))[0]

        if not resume:
            if not opt.noautoanchor:
                check_anchors(dataset, model=model, thr=hyp['anchor_t'], imgsz=imgsz)  # run AutoAnchor
            model.half().float()  # pre-reduce anchor precision

        callbacks.run('on_pretrain_routine_end', labels, names)  #日志记录的作用

    # DDP mode
    if cuda and RANK != -1:
        model = smart_DDP(model)

    # Model attributes
    nl = de_parallel(model).model[-1].nl  # number of detection layers (to scale hyps)   从模型中取出检测层的数量（底层、中层和高层三个。利用层数对超参数进行缩放）
    hyp['box'] *= 3 / nl  # scale to layers    平衡框回归损失的系数-超参数
    hyp['cls'] *= nc / 80 * 3 / nl  # scale to classes and layers    平衡类别损失的系数-超参数
    hyp['obj'] *= (imgsz / 640) ** 2 * 3 / nl  # scale to image size and layers   平衡置信度损失的系数-超参数
    hyp['label_smoothing'] = opt.label_smoothing      #做标签平滑时候的一个超参数
    model.nc = nc  # attach number of classes to model     将类别数写到model这个变量里
    model.hyp = hyp  # attach hyperparameters to model
    model.class_weights = labels_to_class_weights(dataset.labels, nc).to(device) * nc  # attach class weights   将类别权重写到model这个变量里
    model.names = names

    # Start training    开始整个训练的过程
    t0 = time.time()  #用来统计一轮需要的时间
    nb = len(train_loader)  # number of batches
    nw = max(round(hyp['warmup_epochs'] * nb), 100)  # number of warmup iterations, max(3 epochs, 100 iterations)   统计warmup的迭代次数
    # nw = min(nw, (epochs - start_epoch) / 2 * nb)  # limit warmup to < 1/2 of training
    last_opt_step = -1    #上一次更新参数的计数器的值（批次号）
    maps = np.zeros(nc)  # mAP per class    maps用来存放训练过程中的计算出来的每一类的 map值
    results = (0, 0, 0, 0, 0, 0, 0)  # P, R, mAP@.5, mAP@.5-.95, val_loss(box, obj, cls)
    scheduler.last_epoch = start_epoch - 1  # do not move
    scaler = torch.cuda.amp.GradScaler(enabled=amp)   #在训练过程中使用自动回归精度进行训练
    stopper, stop = EarlyStopping(patience=opt.patience), False   #在训练过程中如果连续几轮模型的效果都没有得到提升的话，会帮你自动提前终止训练
    # Historical checkpoints stored this dynamic-k implementation as "ota".
    loss_mode = getattr(opt, 'loss', 'ota')
    compute_loss = ComputeLoss(model) if loss_mode == 'yolov5' else ComputeLossDynamicK(model)
    loss_label = 'YOLOv5 CIoU' if loss_mode == 'yolov5' else 'dynamic-k + Focal-EIoU'
    LOGGER.info(f'Using {loss_label} training loss')
    callbacks.run('on_train_start')
    LOGGER.info(f'Image sizes {imgsz} train, {imgsz} val\n'
                f'Using {train_loader.num_workers * WORLD_SIZE} dataloader workers\n'
                f"Logging results to {colorstr('bold', save_dir)}\n"
                f'Starting training for {epochs} epochs...')  #打印一些提示信息
    for epoch in range(start_epoch, epochs):  # epoch ------------------------------------------------------------------遍历训练多少轮的训练过程
        callbacks.run('on_train_epoch_start')
        model.train()   #把模型切换到训练状态

        # Update image weights (optional, single-GPU only)   更新模型训练的权重
        if opt.image_weights:
            cw = model.class_weights.cpu().numpy() * (1 - maps) ** 2 / nc  # class weights  数据集中每一类的数据权重  某一类的不精确度比较高，这一类目标就会算出比较大的类别权重，来增加它被采样到的概率。
            iw = labels_to_image_weights(dataset.labels, nc=nc, class_weights=cw)  # image weights     将刚才识别不精确的类别权重换算成图像的维度，求出每一张图像的采样权重
            dataset.indices = random.choices(range(dataset.n), weights=iw, k=dataset.n)  # rand weighted idx

        # Update mosaic border (optional)
        # b = int(random.uniform(0.25 * imgsz, 0.75 * imgsz + gs) // gs * gs)
        # dataset.mosaic_border = [b - imgsz, -b]  # height, width borders

        mloss = torch.zeros(3, device=device)  # mean losses  #初始化一个变量用来存放损失值（框回归损失、类别损失、置信度损失）
        if RANK != -1:
            train_loader.sampler.set_epoch(epoch)
        pbar = enumerate(train_loader)
        LOGGER.info(('\n' + '%11s' * 7) % ('Epoch', 'GPU_mem', 'box_loss', 'obj_loss', 'cls_loss', 'Instances', 'Size'))
        if RANK in {-1, 0}:
            pbar = tqdm(pbar, total=nb, bar_format=TQDM_BAR_FORMAT)  # progress bar   tqdm让我们在训练过程中展现训练的进度
        optimizer.zero_grad()    #梯度清零
        for i, (imgs, targets, paths, _) in pbar:  # batch -------------------------------------------------------------在这么多轮的训练中，遍历每一个 batch。将训练集上的图片一张张喂给模型
            callbacks.run('on_train_batch_start')
            ni = i + nb * epoch  # number integrated batches (since train start)  从第0轮开始到现在一共训练了多少批数据，来起到记录批次的作用
            imgs = imgs.to(device, non_blocking=True).float() / 255  # uint8 to float32, 0-255 to 0.0-1.0                将图片移到GPU上进行归一化的操作

            # Warmup    它是训练技巧   刚开始训练前几轮数据的时候先用一个比较小的学习率，慢慢升到设置的初始学习率
            if ni <= nw:
                xi = [0, nw]  # x interp
                # compute_loss.gr = np.interp(ni, xi, [0.0, 1.0])  # iou loss ratio (obj_loss = 1.0 or iou)
                accumulate = max(1, np.interp(ni, xi, [1, nbs / batch_size]).round())
                for j, x in enumerate(optimizer.param_groups):   #遍历优化器中的所有参数组
                    # bias lr falls from 0.1 to lr0, all other lrs rise from 0.0 to lr0
                    x['lr'] = np.interp(ni, xi, [hyp['warmup_bias_lr'] if j == 0 else 0.0, x['initial_lr'] * lf(epoch)])
                    if 'momentum' in x:
                        x['momentum'] = np.interp(ni, xi, [hyp['warmup_momentum'], hyp['momentum']])

            # Multi-scale    多尺度训练
            if opt.multi_scale:
                sz = random.randrange(imgsz * 0.5, imgsz * 1.5 + gs) // gs * gs  # size
                sf = sz / max(imgs.shape[2:])  # scale factor
                if sf != 1:
                    ns = [math.ceil(x * sf / gs) * gs for x in imgs.shape[2:]]  # new shape (stretched to gs-multiple)
                    imgs = nn.functional.interpolate(imgs, size=ns, mode='bilinear', align_corners=False)

            # Forward   前向传播
            with torch.cuda.amp.autocast(amp):
                pred = model(imgs)  # forward   将图像传给模型得到预测框
                loss, loss_items = compute_loss(pred, targets.to(device), imgs)  # loss scaled by batch_size  利用预测框和标准框去计算损失值
                if RANK != -1:
                    loss *= WORLD_SIZE  # gradient averaged between devices in DDP mode
                if opt.quad:
                    loss *= 4.

            # Backward   反向传播
            scaler.scale(loss).backward()

            # Optimize - https://pytorch.org/docs/master/notes/amp_examples.html         更新参数
            if ni - last_opt_step >= accumulate:    #对多批参数进行累计，统一进行更新
                scaler.unscale_(optimizer)  # unscale gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)  # clip gradients
                scaler.step(optimizer)  # optimizer.step
                scaler.update()
                optimizer.zero_grad()
                if ema:
                    ema.update(model)
                last_opt_step = ni

            # Log    终端去更新进度条的信息
            if RANK in {-1, 0}:
                mloss = (mloss * i + loss_items) / (i + 1)  # update mean losses
                mem = f'{torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0:.3g}G'  # (GB)
                pbar.set_description(('%11s' * 2 + '%11.4g' * 5) %
                                     (f'{epoch}/{epochs - 1}', mem, *mloss, targets.shape[0], imgs.shape[-1]))
                callbacks.run('on_train_batch_end', model, ni, imgs, targets, paths, list(mloss))   #调用日志记录器执行on_train_batch_end函数，将前三批在训练集上的效果保存起来
                if callbacks.stop_training:
                    return
            # end batch ------------------------------------------------------------------------------------------------

        # Scheduler    根据前面定义好的学习率变化策略更新一下学习率
        lr = [x['lr'] for x in optimizer.param_groups]  # for loggers
        scheduler.step()

        if RANK in {-1, 0}:
            # mAP 一个epoch执行完了之后 会在验证集上去计算map还有其他的一些指标
            callbacks.run('on_train_epoch_end', epoch=epoch)
            ema.update_attr(model, include=['yaml', 'nc', 'hyp', 'names', 'stride', 'class_weights'])   #给ema添加'yaml', 'nc', 'hyp', 'names', 'stride', 'class_weights'这几个属性
            final_epoch = (epoch + 1 == epochs) or stopper.possible_stop   #判断当前的一轮是不是最终的一轮
            if not noval or final_epoch:  # Calculate mAP      如果不是最终一轮，会把这一轮训练好的模型在验证集上再跑一遍，并得到results、maps
                results, maps, _ = validate.run(data_dict,
                                                batch_size=batch_size // WORLD_SIZE * 2,
                                                imgsz=imgsz,
                                                half=amp,
                                                model=ema.ema,
                                                single_cls=single_cls,
                                                dataloader=val_loader,
                                                save_dir=save_dir,
                                                plots=False,
                                                callbacks=callbacks,
                                                compute_loss=compute_loss)

            # Update best mAP
            fi = fitness(np.array(results).reshape(1, -1))  # weighted combination of [P, R, mAP@.5, mAP@.5-.95]        定义了拟合度这个指标，将在验证集上得到的results中的几个指标拟合成fi
            stop = stopper(epoch=epoch, fitness=fi)  # early stop check
            if fi > best_fitness:   #判断当前的拟合度指标是不是最好的，并记录下来
                best_fitness = fi
            log_vals = list(mloss) + list(results) + lr
            callbacks.run('on_fit_epoch_end', log_vals, epoch, best_fitness, fi)     #日志记录器将这轮的一些结果保存起来，并写入到results.csv文件中

            # Save model   判断是否把模型保存下来
            if (not nosave) or (final_epoch and not evolve):  # if save
                ckpt = {
                    'epoch': epoch,
                    'best_fitness': best_fitness,
                    'model': deepcopy(de_parallel(model)).half(),
                    'ema': deepcopy(ema.ema).half(),
                    'updates': ema.updates,
                    'optimizer': optimizer.state_dict(),
                    'opt': vars(opt),
                    'git': GIT_INFO,  # {remote, branch, commit} if a git repo
                    'date': datetime.now().isoformat()}

                # Save last, best and delete
                torch.save(ckpt, last)
                if best_fitness == fi:
                    torch.save(ckpt, best)
                if opt.save_period > 0 and epoch % opt.save_period == 0:
                    torch.save(ckpt, w / f'epoch{epoch}.pt')
                del ckpt
                callbacks.run('on_model_save', last, epoch, final_epoch, best_fitness, fi)

        # EarlyStopping
        if RANK != -1:  # if DDP training
            broadcast_list = [stop if RANK == 0 else None]
            dist.broadcast_object_list(broadcast_list, 0)  # broadcast 'stop' to all ranks
            if RANK != 0:
                stop = broadcast_list[0]
        if stop:
            break  # must break all DDP ranks

        # end epoch ----------------------------------------------------------------------------------------------------
    # end training -----------------------------------------------------------------------------------------------------
    if RANK in {-1, 0}:    #将这么多epoch中最好的权重文件单独取出来
        LOGGER.info(f'\n{epoch - start_epoch + 1} epochs completed in {(time.time() - t0) / 3600:.3f} hours.')
        for f in last, best:
            if f.exists():
                strip_optimizer(f)  # strip optimizers
                if f is best:   #
                    LOGGER.info(f'\nValidating {f}...')
                    #用最好的权重文件在验证集再跑一遍，并将在验证集上的结果打印出来
                    results, _, _ = validate.run(
                        data_dict,
                        batch_size=batch_size // WORLD_SIZE * 2,
                        imgsz=imgsz,
                        model=attempt_load(f, device).half(),
                        iou_thres=0.65 if is_coco else 0.60,  # best pycocotools at iou 0.65
                        single_cls=single_cls,
                        dataloader=val_loader,
                        save_dir=save_dir,
                        save_json=is_coco,
                        verbose=True,
                        plots=plots,
                        callbacks=callbacks,
                        compute_loss=compute_loss)  # val best model with plots
                    if is_coco:
                        callbacks.run('on_fit_epoch_end', list(mloss) + list(results) + lr, epoch, best_fitness, fi)

        callbacks.run('on_train_end', last, best, epoch, results)

    torch.cuda.empty_cache()
    return results
#python train.py --data rise_hand.yaml --weights '' --cfg yolov5l.yaml --img 640 --epochs 200
#nohup python train.py --data rise_hand.yaml --weights yolov5x.pt --cfg yolov5x.yaml --img 640 --epochs 300 --batch-size 4 --workers 4 > my_logs.txt 1>&1 & 服务器离线跑
# nohup python train.py --data RiseHand.yaml --epochs 200 --weights yolov5x.pt --img 960 --batch-size 8 --image-weights --multi-scale > yolov5x_log.txt 1>&1 &
# nohup python train.py --data rise_hand.yaml --weights yolov5m.pt --cfg yolov5s_Res2.yaml --img 960 --epochs 300 --batch-size 8 --workers 4 > my_logs.txt 1>&1 &     c3模块替换成Res2Net
# nohup python train.py --data RiseHand.yaml --epochs 200 --weights yolov5x.pt --img 960 --batch-size 8 --image-weights --multi-scale > yolov5x_log.txt 1>&1 &           yolov5x_fpsz
# nohup python train.py --data RiseHand.yaml --epochs 200 --weights yolov5x.pt --img 960 --batch-size 8 --optimizer AdamW --cos-lr --image-weights --multi-scale > yolov5x_log.txt 1>&1 &     yolov5x_fplr
# nohup python train.py --data RiseHand.yaml --epochs 200 --weights yolov5x.pt --img 640 --batch-size 16 --image-weights --multi-scale > yolov5x_log.txt 1>&1 &     yolov5x_fpim
# nohup python train.py --data RiseHand.yaml --epochs 200 --weights '' --cfg yolov5s.yaml --img 640 --batch-size 16 > yolov5s_log.txt 1>&1 &           yolov5x_fphp
#nohup python train.py --data rise_hand.yaml --weights yolov5x.pt --cfg yolov5x.yaml --img 640 --epochs 300 --batch-size 4 --workers 16 > my_logs.txt 1>&1 &      yolov5x_fphplow
# nohup python train.py --data rise_hand.yaml --epochs 300 --weights yolov5m.pt  --cfg yolov5m.yaml --hyp data/hyps/hyp.scratch-high.yaml --img 960 --batch-size 8 --image-weights --multi-scale  --single-cls > yolov5m_hpims.txt 1>&1 &


# 基础参数相同   --data rise_hand.yaml --epochs 300 --weights yolov5m.pt  --cfg yolov5s.yaml --hyp data/hyps/hyp.scratch-low.yaml --img 960 --batch-size 16
#nohup python train.py  data/hyps/hyp.scratch-high.yaml   > yolov5s_hphigh.txt 1>&1 & 在超参数为高的基础上进行
#nohup python train.py     > yolov5s_hplow.txt 1>&1 &  在超参数为低的基础上进行
#nohup python train.py     > yolov5s_hplowOTA.txt 1>&1 &  在超参数为低的基础上进行loss替换为OTA
#nohup python train.py     > yolov5s_hplowDyhead.txt 1>&1 &   在超参数为低的基础上进行检测头Dyhead的替换





def parse_opt(known=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default=ROOT / 'weights/BATNet.pt', help='initial weights path')    #预测权重路径
    parser.add_argument('--cfg', type=str, default='models/BATNet.yaml', help='model.yaml path')                                #预测权重路径
    parser.add_argument('--data', type=str, default=ROOT / 'data/rise_hand.yaml', help='dataset.yaml path')       #--data: 数据集yaml文件路径
    parser.add_argument('--hyp', type=str, default=ROOT / 'data/hyps/hyp.scratch-low.yaml', help='hyperparameters path')      #训练中超参数配置路径，默认data/hpy.scratch.p5.yaml，比如学习率、动量参数、权重衰减、预热epoch等
    parser.add_argument('--epochs', type=int, default=300, help='total training epochs')   #训练轮次
    parser.add_argument('--batch-size', type=int, default=16, help='total batch size for all GPUs, -1 for autobatch') #batch大小
    parser.add_argument('--imgsz', '--img', '--img-size', type=int, default=960, help='train, val image size (pixels)') #网络输入图像大小
    parser.add_argument('--rect', action='store_true', help='rectangular training')#rectangular training(就是不失真的resize图像训练)    ，是否使用矩阵推理的方式训练模型！！！
    parser.add_argument('--resume', nargs='?', const=True, default=False, help='resume most recent training')   #重新开始最近的训练
    parser.add_argument('--nosave', action='store_true', help='only save final checkpoint')                 #设置为True后只保存最后一个epoch权重
    parser.add_argument('--noval', action='store_true', help='only validate final epoch')                     #设置为True后只测试最后一个epoch
    parser.add_argument('--noautoanchor', action='store_true', help='disable AutoAnchor')                    #设置为True，表示不自动聚类ancho
    parser.add_argument('--noplots', action='store_true', help='save no plot files')               #开启这个参数后将不保存绘图文件
    parser.add_argument('--evolve', type=int, nargs='?', const=300, help='evolve hyperparameters for x generations')      #设置为True，超参数优化，可以选择自己的更有的超参数(但资源消耗也很厉害)，一般情况下用不到
    parser.add_argument('--bucket', type=str, default='', help='gsutil bucket')                                             #谷歌云盘bucket，一般也用不到
    parser.add_argument('--cache',  type=str, default='ram', nargs='?', const='ram', help='image --cache ram/disk')                                   #设置为True，提前缓存图像可用于加速训练
    parser.add_argument('--image-weights', action='store_true', help='use weighted image selection for training')          #  加权图像选择进行训练。指对于那些训练不理想的图像，再下一次训练的时会增加一些权重，使其更关注这些困难样本
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')                    #设备选择，如果是GPU就输入GPU索引【如0，1，2..】，CPU训练就填cpu
    parser.add_argument('--multi-scale', action='store_true', help='vary img-size +/- 50%%')                     #默认为False，是否采用多尺度训练
    parser.add_argument('--single-cls', action='store_true', help='train multi-class data as single-class')            #数据集是单类别还是多类别，默认False
    parser.add_argument('--optimizer', type=str, choices=['SGD', 'Adam', 'AdamW'], default='SGD', help='optimizer')      #优化器；默认为SGD，可选SGD，Adam，AdamW。！！！
    parser.add_argument('--loss', choices=['yolov5', 'dynamic_k_eiou', 'ota'], default='yolov5',
                        help='loss/assignment mode; ota is a legacy alias for dynamic_k_eiou')
    parser.add_argument('--sync-bn', action='store_true', help='use SyncBatchNorm, only available in DDP mode')         #是否使用跨卡同步BN,在DDP模式使用，默认False
    parser.add_argument('--workers', type=int, default=8, help='max dataloader workers (per RANK in DDP mode)')    #线程数，根据自己的电脑设置
    parser.add_argument('--project', default=ROOT / 'runs/train', help='save to project/name')                      #训练模型保存的位置，默认为run/train
    parser.add_argument('--name', default='exp', help='save to project/name')                          #保存项目名字，一般是run/train/exp
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')         #模型目录是否存在，不存在就创建
    parser.add_argument('--quad', action='store_true', help='quad dataloader')                              #好处是在比默认 640 大的数据集上训练效果更好副作用是在 640 大小的数据集上训练效果可能会差一些   ！！！
    parser.add_argument('--cos-lr', action='store_true', help='cosine LR scheduler')                       #是否开启余弦学习率。  ！！！
    parser.add_argument('--label-smoothing', type=float, default=0.0, help='Label smoothing epsilon')     #标签平滑，防止过拟合
    parser.add_argument('--patience', type=int, default=100, help='EarlyStopping patience (epochs without improvement)')    #早停轮数，默认100。如果模型在100轮里没有提升，则停止训练模型
    parser.add_argument('--freeze', nargs='+', type=int, default=[0], help='Freeze layers: backbone=10, first3=0 1 2')       #指定冻结层数量；可以在yolov5s.yaml中查看主干网络层数，改结构时使用
    parser.add_argument('--save-period', type=int, default=-1, help='Save checkpoint every x epochs (disabled if < 1)')    #在每个保存周期的epoch后用于记录模型日志，默认为-1。多少个epoch保存一下checkpoint，default=-1。
    parser.add_argument('--seed', type=int, default=0, help='Global training seed')     #随机种子。v6.2版本更新的一个非常重要的参数，使用torch>=1.12.0的单GPU YOLOv5训练现在完全可再现
    parser.add_argument('--local_rank', type=int, default=-1, help='Automatic DDP Multi-GPU argument, do not modify')       #DistributedDataParallel 单机多卡训练，单GPU设备不需要设置

    # Logger arguments
    parser.add_argument('--entity', default=None, help='Entity')             #在线可视化工具wandb
    parser.add_argument('--upload_dataset', nargs='?', const=True, default=False, help='Upload data, "val" option')  #是否上传dataset到wandb tabel，默认False启用后，将数据集作为交互式 dsviz表 在浏览器中查看、查询、筛选和分析数据集
    parser.add_argument('--bbox_interval', type=int, default=-1, help='Set bounding-box image logging interval')    #设置界框图像记录间隔 Set bounding-box image logging interval for W&B 默认-1
    parser.add_argument('--artifact_alias', type=str, default='latest', help='Version of dataset artifact to use')   #使用数据的版本

    return parser.parse_known_args()[0] if known else parser.parse_args()


def main(opt, callbacks=Callbacks()):  #main函数分为四个步骤
    # Checks  第一部分进行校验工作
    if RANK in {-1, 0}:    #不进行分布式训练的话执行下面操作，开头的时候RANK=-1，满足条件。
        print_args(vars(opt))   #打印opt文件所用到的参数信息,参数包括命令行传进来的参数和默认的信息。
        check_git_status()      #检验yolov5 github中的代码仓中代码是否更新，如果更新进行提示
        check_requirements()    #检查requirements中项目python依赖包是否安装成功，如果未安装成功的话会给予一定的提示。

    # Resume (from specified or most recent last.pt)  判断是否传入了resume参数，来执行不同的操作
    if opt.resume and not check_comet_resume(opt) and not opt.evolve:     #判断在命令行传参数的时候有没有传入resume参数。resume作用是从中断中恢复，恢复之前训练完成的
        last = Path(check_file(opt.resume) if isinstance(opt.resume, str) else get_latest_run())
        opt_yaml = last.parent.parent / 'opt.yaml'  # train options yaml
        opt_data = opt.data  # original dataset
        if opt_yaml.is_file():
            with open(opt_yaml, errors='ignore') as f:
                d = yaml.safe_load(f)
        else:
            d = torch.load(last, map_location='cpu', weights_only=False)['opt']
        opt = argparse.Namespace(**d)  # replace
        opt.cfg, opt.weights, opt.resume = '', str(last), True  # reinstate
        if is_url(opt_data):
            opt.data = check_file(opt_data)  # avoid HUB resume auth timeout
    else:        #没有传入resume这个参数，执行else语句
        opt.data, opt.cfg, opt.hyp, opt.weights, opt.project = \
            check_file(opt.data), check_yaml(opt.cfg), check_yaml(opt.hyp), str(opt.weights), str(opt.project)  # checks    检查几个配置文件的路径  data数据集文件的路径、网络结构配置文件的路径、超参数文件的路径、预训练的权重、训练结果保存的路径。
        if opt.evolve:   #判断是否传入evolve参数（训练结果保存路径）
            if opt.project == str(ROOT / 'runs/train'):  # if default project name, rename to runs/evolve
                opt.project = str(ROOT / 'runs/evolve')
            opt.exist_ok, opt.resume = opt.resume, False  # pass resume to exist_ok and disable resume
        if opt.name == 'cfg':   #判断是否传入name参数，（结果保存的文件夹名字）
            opt.name = Path(opt.cfg).stem  # use model.yaml as name
        opt.save_dir = str(increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok))    #将训练结果用增量的形式保存起来，exp1、exp2.......

    # DDP mode    判断是否使用DDP这种训练方法
    device = select_device(opt.device, batch_size=opt.batch_size)               #CPU/GPU
    if LOCAL_RANK != -1:             #如果用到分布式训练的时候执行以下命令，一般不用分布式训练。
        msg = 'is not compatible with YOLOv5 Multi-GPU DDP training'
        assert not opt.image_weights, f'--image-weights {msg}'
        assert not opt.evolve, f'--evolve {msg}'
        assert opt.batch_size != -1, f'AutoBatch with --batch-size -1 {msg}, please pass a valid --batch-size'
        assert opt.batch_size % WORLD_SIZE == 0, f'--batch-size {opt.batch_size} must be multiple of WORLD_SIZE'
        assert torch.cuda.device_count() > LOCAL_RANK, 'insufficient CUDA devices for DDP command'
        torch.cuda.set_device(LOCAL_RANK)
        device = torch.device('cuda', LOCAL_RANK)
        dist.init_process_group(backend="nccl" if dist.is_nccl_available() else "gloo")

    # Train     模型正式训练代码
    if not opt.evolve:
        train(opt.hyp, opt, device, callbacks)    #调用train函数进行模型训练

    # Evolve hyperparameters (optional)      手动调参太复杂这里给出一种进化超参数的一种方法但是时间较漫长
    else:
        # Hyperparameter evolution metadata (mutation scale 0-1, lower_limit, upper_limit)
        meta = {
            'lr0': (1, 1e-5, 1e-1),  # initial learning rate (SGD=1E-2, Adam=1E-3)
            'lrf': (1, 0.01, 1.0),  # final OneCycleLR learning rate (lr0 * lrf)
            'momentum': (0.3, 0.6, 0.98),  # SGD momentum/Adam beta1
            'weight_decay': (1, 0.0, 0.001),  # optimizer weight decay
            'warmup_epochs': (1, 0.0, 5.0),  # warmup epochs (fractions ok)
            'warmup_momentum': (1, 0.0, 0.95),  # warmup initial momentum
            'warmup_bias_lr': (1, 0.0, 0.2),  # warmup initial bias lr
            'box': (1, 0.02, 0.2),  # box loss gain
            'cls': (1, 0.2, 4.0),  # cls loss gain
            'cls_pw': (1, 0.5, 2.0),  # cls BCELoss positive_weight
            'obj': (1, 0.2, 4.0),  # obj loss gain (scale with pixels)
            'obj_pw': (1, 0.5, 2.0),  # obj BCELoss positive_weight
            'iou_t': (0, 0.1, 0.7),  # IoU training threshold
            'anchor_t': (1, 2.0, 8.0),  # anchor-multiple threshold
            'anchors': (2, 2.0, 10.0),  # anchors per output grid (0 to ignore)
            'fl_gamma': (0, 0.0, 2.0),  # focal loss gamma (efficientDet default gamma=1.5)
            'hsv_h': (1, 0.0, 0.1),  # image HSV-Hue augmentation (fraction)
            'hsv_s': (1, 0.0, 0.9),  # image HSV-Saturation augmentation (fraction)
            'hsv_v': (1, 0.0, 0.9),  # image HSV-Value augmentation (fraction)
            'degrees': (1, 0.0, 45.0),  # image rotation (+/- deg)
            'translate': (1, 0.0, 0.9),  # image translation (+/- fraction)
            'scale': (1, 0.0, 0.9),  # image scale (+/- gain)
            'shear': (1, 0.0, 10.0),  # image shear (+/- deg)
            'perspective': (0, 0.0, 0.001),  # image perspective (+/- fraction), range 0-0.001
            'flipud': (1, 0.0, 1.0),  # image flip up-down (probability)
            'fliplr': (0, 0.0, 1.0),  # image flip left-right (probability)
            'mosaic': (1, 0.0, 1.0),  # image mixup (probability)
            'mixup': (1, 0.0, 1.0),  # image mixup (probability)
            'copy_paste': (1, 0.0, 1.0)}  # segment copy-paste (probability)

        with open(opt.hyp, errors='ignore') as f:
            hyp = yaml.safe_load(f)  # load hyps dict
            if 'anchors' not in hyp:  # anchors commented in hyp.yaml
                hyp['anchors'] = 3
        if opt.noautoanchor:
            del hyp['anchors'], meta['anchors']
        opt.noval, opt.nosave, save_dir = True, True, Path(opt.save_dir)  # only val/save final epoch
        # ei = [isinstance(x, (int, float)) for x in hyp.values()]  # evolvable indices
        evolve_yaml, evolve_csv = save_dir / 'hyp_evolve.yaml', save_dir / 'evolve.csv'
        if opt.bucket:
            os.system(f'gsutil cp gs://{opt.bucket}/evolve.csv {evolve_csv}')  # download evolve.csv if exists

        for _ in range(opt.evolve):  # generations to evolve
            if evolve_csv.exists():  # if evolve.csv exists: select best hyps and mutate
                # Select parent(s)
                parent = 'single'  # parent selection method: 'single' or 'weighted'
                x = np.loadtxt(evolve_csv, ndmin=2, delimiter=',', skiprows=1)
                n = min(5, len(x))  # number of previous results to consider
                x = x[np.argsort(-fitness(x))][:n]  # top n mutations
                w = fitness(x) - fitness(x).min() + 1E-6  # weights (sum > 0)
                if parent == 'single' or len(x) == 1:
                    # x = x[random.randint(0, n - 1)]  # random selection
                    x = x[random.choices(range(n), weights=w)[0]]  # weighted selection
                elif parent == 'weighted':
                    x = (x * w.reshape(n, 1)).sum(0) / w.sum()  # weighted combination

                # Mutate
                mp, s = 0.8, 0.2  # mutation probability, sigma
                npr = np.random
                npr.seed(int(time.time()))
                g = np.array([meta[k][0] for k in hyp.keys()])  # gains 0-1
                ng = len(meta)
                v = np.ones(ng)
                while all(v == 1):  # mutate until a change occurs (prevent duplicates)
                    v = (g * (npr.random(ng) < mp) * npr.randn(ng) * npr.random() * s + 1).clip(0.3, 3.0)
                for i, k in enumerate(hyp.keys()):  # plt.hist(v.ravel(), 300)
                    hyp[k] = float(x[i + 7] * v[i])  # mutate

            # Constrain to limits
            for k, v in meta.items():
                hyp[k] = max(hyp[k], v[1])  # lower limit
                hyp[k] = min(hyp[k], v[2])  # upper limit
                hyp[k] = round(hyp[k], 5)  # significant digits

            # Train mutation
            results = train(hyp.copy(), opt, device, callbacks)
            callbacks = Callbacks()
            # Write mutation results
            keys = ('metrics/precision', 'metrics/recall', 'metrics/mAP_0.5', 'metrics/mAP_0.5:0.95', 'val/box_loss',
                    'val/obj_loss', 'val/cls_loss')
            print_mutation(keys, results, hyp.copy(), save_dir, opt.bucket)

        # Plot results
        plot_evolve(evolve_csv)
        LOGGER.info(f'Hyperparameter evolution finished {opt.evolve} generations\n'
                    f"Results saved to {colorstr('bold', save_dir)}\n"
                    f'Usage example: $ python train.py --hyp {evolve_yaml}')


def run(**kwargs):
    # Usage: import train; train.run(data='coco128.yaml', imgsz=320, weights='yolov5m.pt')
    opt = parse_opt(True)
    for k, v in kwargs.items():
        setattr(opt, k, v)
    main(opt)
    return opt


if __name__ == "__main__":
    opt = parse_opt()     #解析训练过程中用到的参数
    main(opt)             #

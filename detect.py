# YOLOv5 🚀 by Ultralytics, GPL-3.0 license
"""
Run YOLOv5 detection inference on images, videos, directories, globs, YouTube, webcam, streams, etc.

Usage - sources:
    $ python detect.py --weights yolov5s.pt --source 0                               # webcam
                                                     img.jpg                         # image
                                                     vid.mp4                         # video
                                                     screen                          # screenshot
                                                     path/                           # directory
                                                     'path/*.jpg'                    # glob
                                                     'https://youtu.be/Zgi9g1ksQHc'  # YouTube
                                                     'rtsp://example.com/media.mp4'  # RTSP, RTMP, HTTP stream

Usage - formats:
    $ python detect.py --weights yolov5s.pt                 # PyTorch
                                 yolov5s.torchscript        # TorchScript
                                 yolov5s.onnx               # ONNX Runtime or OpenCV DNN with --dnn
                                 yolov5s_openvino_model     # OpenVINO
                                 yolov5s.engine             # TensorRT
                                 yolov5s.mlmodel            # CoreML (macOS-only)
                                 yolov5s_saved_model        # TensorFlow SavedModel
                                 yolov5s.pb                 # TensorFlow GraphDef
                                 yolov5s.tflite             # TensorFlow Lite
                                 yolov5s_edgetpu.tflite     # TensorFlow Edge TPU
                                 yolov5s_paddle_model       # PaddlePaddle
"""

import argparse
import os
import platform
import sys
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.common import DetectMultiBackend
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadScreenshots, LoadStreams
from utils.general import (LOGGER, Profile, check_file, check_img_size, check_imshow, check_requirements, colorstr, cv2,
                           increment_path, non_max_suppression, print_args, scale_boxes, strip_optimizer, xyxy2xywh)
from utils.plots import Annotator, colors, save_one_box
from utils.torch_utils import select_device, smart_inference_mode


@smart_inference_mode()
def run(
        weights=ROOT / 'yolov5s.pt',  # model path or triton URL
        source=ROOT / 'data/images',  # file/dir/URL/glob/screen/0(webcam)
        data=ROOT / 'data/coco128.yaml',  # dataset.yaml path
        imgsz=(640, 640),  # inference size (height, width)
        conf_thres=0.25,  # confidence threshold
        iou_thres=0.45,  # NMS IOU threshold
        max_det=1000,  # maximum detections per image
        device='',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        view_img=False,  # show results
        save_txt=False,  # save results to *.txt
        save_conf=False,  # save confidences in --save-txt labels
        save_crop=False,  # save cropped prediction boxes
        nosave=False,  # do not save images/videos
        classes=None,  # filter by class: --class 0, or --class 0 2 3
        agnostic_nms=False,  # class-agnostic NMS
        augment=False,  # augmented inference
        visualize=False,  # visualize features
        update=False,  # update all models
        project=ROOT / 'runs/detect',  # save results to project/name
        name='exp',  # save results to project/name
        exist_ok=False,  # existing project/name ok, do not increment
        line_thickness=3,  # bounding box thickness (pixels)
        hide_labels=False,  # hide labels
        hide_conf=False,  # hide confidences
        half=False,  # use FP16 half-precision inference
        dnn=False,  # use OpenCV DNN for ONNX inference
        vid_stride=1,  # video frame-rate stride
):
    source = str(source)       #第一部分强制将路径转换成字符串类型。确保一定是字符串类型。source部分对加载来源做了一个判断
    save_img = not nosave and not source.endswith('.txt')  # save inference images  都为true将预测结果保留下来      nosave为上述Run函数中的，定义为false,那这里的not nosave就是 true，后面的 not source.endswith('.txt')也是true 路径信息不是txt结尾
    is_file = Path(source).suffix[1:] in (IMG_FORMATS + VID_FORMATS)       #判断传入路径是不是一个文件地址  suffix[1:]代表文件以什么结尾，并判断是否在可传入文件格式范围内
    is_url = source.lower().startswith(('rtsp://', 'rtmp://', 'http://', 'https://'))   #判断给的地址是不是网络流地址，lower()将source传入的地址全部转换成小写的形式，startswith(('rtsp://', 'rtmp://', 'http://', 'https://'))  判断这个地址是不是以这些网络流的地址开头，这里不是在范围内所以为false
    webcam = source.isnumeric() or source.endswith('.txt') or (is_url and not is_file)  #判断source是不是一个数值（一般是将摄像头作为路径才使用数值，也可以说是不是一个摄像头地址），或传入的是不是以txt结尾，或是一个以网络流开头的地址并且还不是一个地址
    screenshot = source.lower().startswith('screen')
    if is_url and is_file:
        source = check_file(source)  # download    如果传入的source是一个网络流地址并且是一个文件，那么将根据这个source下载这个图片或者视频

    # Directories      第二部分新建一个保存预测结果的文件夹
    save_dir = increment_path(Path(project) / name, exist_ok=exist_ok)  # increment run  increment_path表示增量路径的意思（exp数字递增）   将project和name的路径拼接起来。
    (save_dir / 'labels' if save_txt else save_dir).mkdir(parents=True, exist_ok=True)  # make dir    如果source额外传入了save_txt，那么save_dir路径后面将额外添加一个labels文件夹，用新建的文件夹来存放最终的结果，否则不变

    # Load model                第三部分是加载模型的一个权重
    device = select_device(device)       #选择加载模型的设备
    model = DetectMultiBackend(weights, device=device, dnn=dnn, data=data, fp16=half) #选择模型的后端框架，pytorch等
    stride, names, pt = model.stride, model.names, model.pt      #从加载模型中读取一些值，比如模型的步长、类别名、以及是否是pytorch这一模型类型
    imgsz = check_img_size(imgsz, s=stride)  # check image size     判断imgsz输入的尺寸是不是32的倍数，如果是还是保持不变

    # Dataloader                第四部分是Dataloader 模块，用来加载待预测的一个图片
    bs = 1  # batch_size     给模型喂图片，每次输入一张图片
    if webcam:   #第一部分判断出为false,不执行
        view_img = check_imshow(warn=True)
        dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
        bs = len(dataset)
    elif screenshot:
        dataset = LoadScreenshots(source, img_size=imgsz, stride=stride, auto=pt)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride) #加载图片文件，
    vid_path, vid_writer = [None] * bs, [None] * bs

    # Run inference             第五部分用来执行模型的推理过程
    model.warmup(imgsz=(1 if pt or model.triton else bs, 3, *imgsz))  # warmup      初始化了一张空白的图片传入到模型中让模型执行了一次前馈传播，相当于给GPU热身
    seen, windows, dt = 0, [], (Profile(), Profile(), Profile())      #定义了三个变量用来存储中间的一些结果信息
    for path, im, im0s, vid_cap, s in dataset:                             #热身完后遍历dataset将图片传给模型，依此地进行预测   im代表resize后的图片，im0s代表原始图片，s是打印信息                                                      
        with dt[0]:
            im = torch.from_numpy(im).to(model.device)        #torch.Size([3,640,480])chw   将numpy格式转化成pytorch支持的tensor格式，
            im = im.half() if model.fp16 else im.float()  # uint8 to fp16/32       判断模型有没有用到半径度
            im /= 255  # 0 - 255 to 0.0 - 1.0       将输入图片的像素点除以255，相当于归一化的操作
            if len(im.shape) == 3:                   #判断输入图片的尺寸是否为3   
                im = im[None]  # expand for batch dim     缺少batch这个维度，这里进行扩增一下这个维度， torch.Size([1，3,640,480])

        # Inference
        with dt[1]:
            visualize = increment_path(save_dir / Path(path).stem, mkdir=True) if visualize else False
            pred = model(im, augment=augment, visualize=visualize)   #对输入的图像 im 进行推断（detection）并返回预测结果。其中，
            # 参数 augment 和 visualize 分别用于指定是否使用数据增强技术和是否可视化预测结果。预测结果保存在变量 pred 中，可以用于后续的操作，比如输出检测框、得分和类别等信息。      

        # NMS
        with dt[2]:
            pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)  #参数解释以上均有，置信度的值，类别及一个框中最多检测的目标
#这段代码是基于预测结果 pred 进行非极大值抑制（non-maximum suppression，NMS）处理，以消除高重合度的检测框，并保留预测得分最高的一个框。其中，参数 conf_thres 表示置信度的阈值，低于该值的框将被删除；参数 iou_thres 表示交并比的阈值，若两个检测框之间的交并比超过该值，则删除其中得分较低的框。此外，还可以指定只保留特定类别的检测结果、是否忽略类别信息进行抑制等，参数 max_det 指定最多保留的检测框数量。最终，该函数返回经过 NMS 处理后的检测结果。
        # Second-stage classifier (optional)
        # pred = utils.general.apply_classifier(pred, classifier_model, im, im0s)

        # Process predictions
        for i, det in enumerate(pred):  # per image， det指筛选过后pred中所有检测框的预测信息。一个pred是代表一个batch中的图片，现在要遍历batch中每一个图片     
            seen += 1      #计数功能，每处理一张图片进行加一
            if webcam:  # batch_size >= 1
                p, im0, frame = path[i], im0s[i].copy(), dataset.count
                s += f'{i}: '
            else:
                p, im0, frame = path, im0s.copy(), getattr(dataset, 'frame', 0)

            p = Path(p)  # to Path
            save_path = str(save_dir / p.name)  # im.jpg     图片保存路径
            txt_path = str(save_dir / 'labels' / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')  # im.txt   txt文件保存路径
            s += '%gx%g ' % im.shape[2:]  # print string    尺寸打印信息显示
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh     txt文件用到
            imc = im0.copy() if save_crop else im0  # for save_crop        将检测框那一块裁剪下来
            annotator = Annotator(im0, line_width=line_thickness, example=str(names))     #绘图工具
            if len(det):   #判断是否有预测框，如果为TRUE，将预测框坐标从resize后的图片中映射到原图中
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, 5].unique():
                    n = (det[:, 5] == c).sum()  # detections per class
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                # Write results
                for *xyxy, conf, cls in reversed(det):
                    if save_txt:  # Write to file
                        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
                        line = (cls, *xywh, conf) if save_conf else (cls, *xywh)  # label format
                        with open(f'{txt_path}.txt', 'a') as f:
                            f.write(('%g ' * len(line)).rstrip() % line + '\n')

                    if save_img or save_crop or view_img:  # Add bbox to image
                        c = int(cls)  # integer class
                        label = None if hide_labels else (names[c] if hide_conf else f'{names[c]} {conf:.2f}')
                        annotator.box_label(xyxy, label, color=colors(c, True))
                    if save_crop:        #是否将目标框截下来保存下来
                        save_one_box(xyxy, imc, file=save_dir / 'crops' / names[c] / f'{p.stem}.jpg', BGR=True)

            # Stream results
            im0 = annotator.result()
            if view_img:
                if platform.system() == 'Linux' and p not in windows:
                    windows.append(p)
                    cv2.namedWindow(str(p), cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # allow window resize (Linux)
                    cv2.resizeWindow(str(p), im0.shape[1], im0.shape[0])
                cv2.imshow(str(p), im0)
                cv2.waitKey(1)  # 1 millisecond

            # Save results (image with detections)
            if save_img:      #保存预测结果图片的部分
                if dataset.mode == 'image':
                    cv2.imwrite(save_path, im0)
                else:  # 'video' or 'stream'
                    if vid_path[i] != save_path:  # new video
                        vid_path[i] = save_path
                        if isinstance(vid_writer[i], cv2.VideoWriter):
                            vid_writer[i].release()  # release previous video writer
                        if vid_cap:  # video
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:  # stream
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                        save_path = str(Path(save_path).with_suffix('.mp4'))  # force *.mp4 suffix on results videos
                        vid_writer[i] = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    vid_writer[i].write(im0)

        # Print time (inference-only)
        LOGGER.info(f"{s}{'' if len(det) else '(no detections), '}{dt[1].dt * 1E3:.1f}ms")

    # Print results     第六部分用来打印输出信息
    t = tuple(x.t / seen * 1E3 for x in dt)  # speeds per image    打印耗时      seen记录预测了多少图片，dt记录了总共的耗时
    LOGGER.info(f'Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {(1, 3, *imgsz)}' % t)
    if save_txt or save_img:
        s = f"\n{len(list(save_dir.glob('labels/*.txt')))} labels saved to {save_dir / 'labels'}" if save_txt else ''
        LOGGER.info(f"Results saved to {colorstr('bold', save_dir)}{s}")             #文件被保存在某个文件夹中
    if update:
        strip_optimizer(weights[0])  # update model (to fix SourceChangeWarning)

# python detect.py --data rise_hand.yaml --weights runs/train/yolov5m/weights/best.pt  --source data/images/rise_hand
# python detect.py --data rise_hand.yaml --weights runs/train/hplowDyhead/weights/best.pt   --source data/images/rise_hand/0001001.png
def parse_opt():      #解析命令行传入的参数分为三个步骤
    #1、定义命令行可以传入的参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default=ROOT / 'runs/train/yolov5s_hplowOTA/weights/best.pt', help='model path or triton URL')    ##测试权重路径
    parser.add_argument('--source', type=str, default=ROOT / "data/images/rise_hand/0001001.png", help='file/dir/URL/glob/screen/0(webcam)')    #不在命令行指定的话就默认为 default指定的路径
    parser.add_argument('--data', type=str, default=ROOT / 'data/rise_hand.yaml', help='(optional) dataset.yaml path')         #配置文件路径，和train.py里面的data是一样的
    parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[640], help='inference size h,w')   ##网络输入图像大小
    parser.add_argument('--conf-thres', type=float, default=0.25, help='confidence threshold')    #置信度的阈值超过这个阈值的预测框就会被预测出来。
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IoU threshold')     #iou阈值，对 BBox 按置信度排序，选取置信度最高的 BBox
    parser.add_argument('--max-det', type=int, default=1000, help='maximum detections per image')    #每张图最大检测数量，默认是最多检测1000个目标
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')    #设备选择，如果是GPU就输入GPU索引【如0，1，2..】，CPU训练就填cpu
    parser.add_argument('--view-img', action='store_true', help='show results')                       #展示检测结果，检测的时候是否实时的把检测结果显示出来
    parser.add_argument('--save-txt', action='store_true', help='save results to *.txt')              #保存文本，是否把检测结果保存成一个.txt的格式。txt默认保存物体的类别索引和预测框坐标（YOLO格式），每张图一个txt，txt中每行表示一个物体
    parser.add_argument('--save-conf', action='store_true', help='save confidences in --save-txt labels')   #上面保存的txt中是否包含置信度
    parser.add_argument('--save-crop', action='store_true', help='save cropped prediction boxes')    #是否把模型检测的物体裁剪下来开启了这个参数会在crops文件夹下看到几个以类别命名的文件夹，里面保存的都是裁剪下来的图片。
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')     #不保存预测的结果但是还会生成exp文件夹，只不过是一个空的exp。这个参数应该是和“–view-img”配合使用的
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --classes 0, or --classes 0 2 3')     #只展示哪个类别，指定检测某几种类别。
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')                              #赋值以后可以用增强的NMS进行检测，跨类别nms
    parser.add_argument('--augment', action='store_true', help='augmented inference')                                  #网络检测增强，数据增强。
    parser.add_argument('--visualize', action='store_true', help='visualize features')  #是否可视化特征图。如果开启了这和参数可以看到exp文件夹下又多了一些文件，这里.npy格式的文件就是保存的模型文件，可以使用numpy读写。还有一些png文件。
    parser.add_argument('--update', action='store_true', help='update all models')    #如果指定这个参数，则对所有模型进行strip_optimizer操作，去除pt文件中的优化器等信息
    parser.add_argument('--project', default=ROOT / 'runs/detect', help='save results to project/name')                 #预测结果保存的位置，预测结果保存的路径
    parser.add_argument('--name', default='exp', help='save results to project/name')                                    #预测结果保存的文件夹名
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')             #预测结果是否新建文件名序号，设置为TRUE则不新建（保存在exp).不设置为False.
    parser.add_argument('--line-thickness', default=3, type=int, help='bounding box thickness (pixels)')   #调节预测框线条粗细的，default=3因为有的时候目标重叠太多会产生遮挡，
    parser.add_argument('--hide-labels', default=False, action='store_true', help='hide labels')   #隐藏预测图片上的标签（只有预测框）
    parser.add_argument('--hide-conf', default=False, action='store_true', help='hide confidences')   #隐藏置信度（还有预测框和类别信息，但是没有置信度）
    parser.add_argument('--half', action='store_true', help='use FP16 half-precision inference')  #是否使用 FP16 半精度推理。在training阶段，梯度的更新往往是很微小的，需要相对较高的精度，一般要用到FP32以上。
#在inference的时候，精度要求没有那么高，一般F16（半精度）就可以，甚至可以用INT8（8位整型），精度影响不会很大。同时低精度的模型占用空间更小了，有利于部署在嵌入式模型里面。
    parser.add_argument('--dnn', action='store_true', help='use OpenCV DNN for ONNX inference')   #是否使用 OpenCV DNN 进行 ONNX 推理。
    parser.add_argument('--vid-stride', type=int, default=1, help='video frame-rate stride')
    opt = parser.parse_args()
    #2、对imgsz这个参数做了一个额外的判断
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand    如果输入的只有一个尺寸640，则将尺寸变成640，640。如果本身就是640，640，则不变
    print_args(vars(opt))    #将所有参数打印出来   OPT变量就是用来存储所有的变量信息
    return opt             #将变量进行返回，返回给 parse_opt()函数


def main(opt):
    check_requirements(exclude=('tensorboard', 'thop'))     #检测环境依赖包有没有安装
    run(**vars(opt))                                        #执行run函数，并且将OPt储存的参数传进去。Run函数就是后续的图片加载，预测及结果保存等一系列操作。分为六个部分


if __name__ == "__main__":     #导包执行完毕后就会执行if --name--    使用了两个函数
    opt = parse_opt()         #1、解析命令行传入的参数，执行217  def parse_opt():
    main(opt)                 #执行定义的main函数时用到OPT这个变量，然后在传入给main函数

import cv2
import torch
import yolov5
import logging
import argparse
import time
import os
from datetime import datetime
from pathlib import Path

def detect_objects(model, frame, target_classes=['car', 'truck', 'bus'], conf_threshold=0.30):
    # 输入的frame是 OpenCV 的 BGR 图像
    # 在使用 YOLOv5 模型进行图像推理时，模型期望的输入是 RGB 模式的图像
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = model(frame_rgb)

    # 创建一个字典来保存每个目标类别的计数
    detections = {cls: 0 for cls in target_classes}
    
    # 在调用 crop() 之前，先筛选出高于阈值的检测结果
    #results.xyxy[0] = results.xyxy[0][results.xyxy[0][:, 4] > conf_threshold]
    # 遍历检测到的结果
    for *box, conf, cls in results.xyxy[0]:
        # 获取类别名称
        label = model.names[int(cls)]
        # 检查类别是否在目标类别中
        if label in target_classes:
            # 更新该类别的计数
            detections[label] += 1

    # 返回包含每个目标类别计数的字典
    return detections,results


def process_image(image_path, out_dir, model, show, conf_threshold, crop=False):

    # read image
    frame = cv2.imread(image_path)
    detections, results = detect_objects(model, frame, conf_threshold=conf_threshold)

    if crop:
        # 保存剪切detections
        # results.crop(save_dir=out_dir,exist_ok=True)
        outpath = str(Path(out_dir)/"crops")
        filename = Path(image_path).stem
        timestamp = datetime.now().strftime("%H%M%S")
        #timestamp = int(time.time() * 1000)
 
        for index, det in enumerate(results.xyxy[0]):  # 遍历每个检测结果
            x1, y1, x2, y2, conf, cls = det.tolist()
            crop = frame[int(y1):int(y2), int(x1):int(x2)]
            class_name = results.names[int(cls)]
            
            if class_name not in detections:
                continue
            save_path = f"{outpath}/{class_name}_{index:02d}_{filename}_{timestamp}.jpg"
            cv2.imwrite(save_path, crop)
    
    if show:
        # 在图像上绘制检测结果
        img = results.render()[0]
        frame_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # 缩放图像
        height, width = frame_bgr.shape[:2]
        scale_factor = 0.3
        new_height, new_width = int(height * scale_factor), int(width * scale_factor)
        img_resized = cv2.resize(frame_bgr, (new_width, new_height))

        # 在缩放后的图像上添加文本
        cv2.putText(img_resized, f"file: {image_path}", (10, 30), \
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img_resized, f"{detections}", (10, 60), \
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Detection", img_resized)
        '''
        # 按 'q' 退出
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            break
        '''
        cv2.waitKey(1)
    
    return detections



def main():

    # 设置logging基本配置
    log_filename = f"{__file__.replace('.', '_')}.log"
    logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    handlers=[
                        logging.FileHandler(log_filename),  # 将日志记录到文件
                        logging.StreamHandler()          # 将日志输出到控制台
                    ])

    # 创建日志记录器
    #logger = logging.getLogger()

    # 记录不同级别的日志
    #logging.debug('This is a debug message')
    logging.info('logging start')
    #logging.warning('This is a warning message')
    #logging.error('This is an error message')
    #logging.critical('This is a critical message')
    
    parser = argparse.ArgumentParser(description="Detect persons and cars in images.")
    parser.add_argument("-i", "--input", help="Path to image file or directory containing images")
    parser.add_argument("--show", action="store_true", help="show frame when processing, default is %(default)s")
    parser.add_argument("--model", default="yolov5s", help="model name [yolov5s,yolov5m,yolov5l,yolov5x], default is %(default)s")

    parser.add_argument("--threshold", default="0.30", type=float, help="yolov5 model confidence threshold, default is %(default)s")
    parser.add_argument("--crop", action="store_true", help="crop detections accroding to yolov5 , default is %(default)s")
    parser.add_argument("-o", "--output", default="./images", help="Output directory, default is %(default)s")
    args = parser.parse_args()

    logging.info(f"ops: {vars(args)}")
    
    # 检查输入是文件还是目录
    if os.path.isfile(args.input):
        image_list = [args.input]
    elif os.path.isdir(args.input):
        '''
        image_list = [os.path.join(args.input, f) for f in os.listdir(args.input) 
                      if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
        '''
        image_list =[]
        for root, _, files in os.walk(args.input):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp')):
                    image_list.append(os.path.join(root, file))
    else:
        logging.info("Error: Input is neither a file nor a directory")
        return
    
    
    # 输出目录
    if not os.path.exists(args.output):
        os.makedirs(args.output)
        logging.info(f"create directory: {args.output}")

    if args.crop:
        crops_dir = Path(args.output)/"crops"
        # 确保crops目录存在
        crops_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成唯一的记录输出文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"crop_results_{timestamp}_conf_{args.threshold:.2f}.txt"
    output_file = os.path.join(args.output,output_filename)
 
    # 加载YOLOv5模型
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = yolov5.load(args.weights,device=device)
    model.conf = args.threshold
    model.iou = 0.45
    """
    model = torch.hub.load('ultralytics/yolov5',args.model)
    model.conf = args.threshold
    model.iou = 0.45

    # 处理image列表
    logging.info(f"Processing {args.input}...")
    logging.info(f"image count: {len(image_list)}")     
    
    start_time = time.time()

    with open(output_file, 'a') as f:
        for image_path in image_list: 
            detections = process_image(image_path, args.output, model, args.show, args.threshold, crop = args.crop)
            filename = os.path.basename(image_path)
            print(f"\r{filename}, {detections}", end='', flush=True)
            f.write(f"{image_path} {detections}\n")

    logging.info(f"\nProcess time: {time.time()-start_time}s")
        
    logging.info(f"Detection completed. Results saved to {output_file}")
    
if __name__ == "__main__":
    main()
  
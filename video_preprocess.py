import cv2
import torch
import yolov5
import logging
import argparse
import time
from pathlib import Path
import os
from datetime import datetime,timedelta

def seconds_to_time_string(seconds):
    return str(timedelta(seconds=int(seconds))).zfill(8)

def detect_objects(model, frame, target_classes=['person', 'car'], conf_threshold=0.30):
    #  输入的frame 使用 OpenCV 的 BGR 图像
    rgb_frame = frame[..., ::-1]  # OpenCV image (BGR to RGB)
    # inference input is RGB or PILLOW image
    results = model(rgb_frame)

    # 创建一个字典来保存每个目标类别的计数
    detections = {cls: 0 for cls in target_classes}

    # 遍历检测到的结果
    for *box, conf, cls in results.xyxy[0]:
        # 获取类别名称
        label = model.names[int(cls)]
        # 检查类别是否在目标类别中，并且置信度大于阈值
        if label in target_classes and conf >= conf_threshold:
            # 更新该类别的计数
            detections[label] += 1

    # 返回包含每个目标类别计数的字典
    return detections,results

def merge_segments(segments, max_gap=5.0):
    if not segments:
        return []
    
    merged = [segments[0]]
    for current in segments[1:]:
        previous = merged[-1]
        if current[0] -  previous[1] <= max_gap:
            # 合并片段
            merged[-1] = (previous[0], max(previous[1], current[1]))
        else:
            merged.append(current)
    return merged

def process_video(video_path, output_file, model, show, conf_threshold):
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_duration = total_frames / fps

    segments = []
    start_time = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        current_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
        current_time = current_frame / fps
        detections, results = detect_objects(model, frame, conf_threshold=conf_threshold)
        
        if detections["person"] > 0 :
            detected = True
        else:
            detected = False

        if detected and start_time is None:
            start_time = current_time
        elif not detected and start_time is not None:
            end_time = current_time
            segments.append((start_time, end_time))
            start_time = None

        # 输出每帧的检测结果和时间戳
        print(f"\rTime: {current_time:.3f}s/{total_duration:.3f}s, Frame: {int(current_frame)}, {detections}", end='', flush=True)

        if show:
            # 在图像上绘制检测结果
            img = results.render()[0]

            img = img[..., ::-1]  # OpenCV image (RGB to BGR)
            # 缩放图像
            height, width = img.shape[:2]
            scale_factor = 0.3
            new_height, new_width = int(height * scale_factor), int(width * scale_factor)
            img_resized = cv2.resize(img, (new_width, new_height))

            # 在缩放后的图像上添加文本
            cv2.putText(img_resized, f"Time: {current_time:.3f}s/{total_duration:.3f}s", (10, 30), \
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(img_resized, f"{detections}", (10, 60), \
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Detection", img_resized)
            if cv2.waitKey(1) & 0xFF == ord('q'):  # 按 'q' 退出
                break

    if start_time is not None:
        end_time = total_frames / fps
        segments.append((start_time, end_time))

    cap.release()

    # 合并相近的片段
    max_gap = 5.0
    logging.info(f"merge segments: max_gap={max_gap} seconds")
    merged_segments = merge_segments(segments, max_gap)

    # 写入输出文件
    #write fomat 
    #/path/to/video1.mp4 0.000 5.250, 10.500 8.750, 25.000 15.000,
    #/path/to/video2.mp4 2.500 10.000, 15.750 20.250,
    """
    with open(output_file, 'a') as f:
        f.write(f"{video_path}")
        for start, end in merged_segments:
            f.write(f" {start:.3f} {end:.3f},")
        f.write("\n")
    
    """
    #write format 
    #/path/to/video1.mp4 00:00:00 00:05:00, 00:10:30 00:15:00, 
    #/path/to/video2.mp4 00:10:00 00:20:00,
    #/path/to/video3.mp4
    with open(output_file, 'a') as f:
        f.write(f"{video_path}")
        for start, end in merged_segments:
            start_str = seconds_to_time_string(start)
            end_str = seconds_to_time_string(end)
            f.write(f" {start_str} {end_str},")
        f.write("\n")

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
    
    parser = argparse.ArgumentParser(description="Detect persons and cars in videos.")
    parser.add_argument("-i", "--input", help="Path to video file or directory containing videos")
    parser.add_argument("--show", action="store_true", help="show frame when processing, default is %(default)s")
    parser.add_argument("--model", default="yolov5s", help="model name [yolov5s,yolov5m,yolov5l,yolov5x], default is %(default)s")

    parser.add_argument("--threshold", default="0.30", type=float, help="yolov5 model confidence threshold, default is %(default)s")
    parser.add_argument("-o", "--output", help="Output directory (default: current directory)")
    args = parser.parse_args()
    
    # 检查输入是文件还是目录
    if os.path.isfile(args.input):
        video_list = [args.input]
    elif os.path.isdir(args.input):
        video_list = [os.path.join(args.input, f) for f in os.listdir(args.input) 
                      if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
        """ 
        video_list = []
        for rootdir, dirs, files in os.walk(args.input):
            for file in files:
                if file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    video_list.append(os.path.join(rootdir, file))
        """
    else:
        logging.info("Error: Input is neither a file nor a directory")
        return
    
    # 生成唯一的输出文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"preprocess_results_{timestamp}_conf_{args.threshold:.2f}.txt"
    
    # 如果指定了输出目录，使用该目录；否则使用当前目录
    if args.output:
        os.makedirs(args.output, exist_ok=True)
        output_path = os.path.join(args.output, output_filename)
    else:
        output_path = output_filename
       
    logging.info(f"ops: {vars(args)}")

    # 加载YOLOv5模型
    #model = torch.hub.load('ultralytics/yolov5', 'yolov5s')
    model = torch.hub.load('ultralytics/yolov5', args.model)

    # 设置推理参数
    model.conf = args.threshold  # NMS confidence threshold
    model.iou = 0.45   # NMS IoU threshold

    # 处理视频列表
    for video_path in video_list:
        start_time = time.time()
        logging.info(f"Processing {video_path}...")
        process_video(video_path, output_path, model, args.show, args.threshold)
        logging.info(f"\nProcess time: {time.time()-start_time}s")

    logging.info(f"Detection completed. Results saved to {output_path}")
    
if __name__ == "__main__":
    main()
  
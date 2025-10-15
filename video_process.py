import argparse
from pathlib import Path
import torch
import cv2
import time
import logging
from datetime import datetime

def filtering_frame(curr_gray, prev_gray, dup_threshold):
    """
    重复帧过滤,判断帧是否有用, 返回True表示保留;
    return True to save frame, or discard.
    """
    if prev_gray is None:
        return True
    
    if is_duplicate_frame(prev_gray, curr_gray, duplicate_threshold=dup_threshold):
        # Skip duplicate frames
        return False
    else:
        return True

def is_duplicate_frame(prev_gray, curr_gray, binarize_threshold=20, duplicate_threshold=20):
    
    # Compute absolute difference between frames
    diff = cv2.absdiff(prev_gray, curr_gray)
    
    # Threshold the difference image
    _, thresh = cv2.threshold(diff, binarize_threshold, 255, cv2.THRESH_BINARY)
    
    # Count non-zero pixels in the thresholded image
    non_zero_count = cv2.countNonZero(thresh)
    
    return non_zero_count < duplicate_threshold



def time_string_to_seconds(time_str):
    """将 HH:MM:SS 格式的时间字符串转换为秒数"""
    time_obj = datetime.strptime(time_str, "%H:%M:%S")
    return time_obj.hour * 3600 + time_obj.minute * 60 + time_obj.second

def detect_objects(model, frame, target_classes=['person', 'car'], conf_threshold=0.25):
    # frame 为 OpenCV 的 BGR 图像
    
    # 在使用 YOLOv5 模型进行图像推理时，模型期望的输入是 RGB 模式的图像
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = model(frame_rgb)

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


def detect_frame(model,frame):
    # 推理
    detections, results = detect_objects(model, frame)

    return detections, results


def save_frame(frame, results, frames_dir, frame_number, crop = False):
    # 生成图片文件名
    frame_filename = frames_dir/f"frame_{int(frame_number):06d}.jpg"
    # 保存原始视频帧
    cv2.imwrite(str(frame_filename), frame)
    if crop:
        # 保存剪切detections
        results.crop(save_dir=frames_dir,exist_ok=True)
    # 保存标注视频帧
    #cv2.imwrite(str(frame_filename), results.render()[0])


def detect_video(model, video_path, output_dir,show=False,save_frames=False,crop=False,segments=None,interval=1,dup_threshold=10):

    # 加载视频
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_duration = frame_count / fps
    # 获取视频的宽度和高度
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    logging.info(f"Video file: {video_path}")
    logging.info(f"Video resolution: {width} x {height}")
    logging.info(f"Video fps: {fps}")
    logging.info(f"Total frames: {frame_count}")
    logging.info(f"Total duration: {total_duration:.3f} seconds")
   
    #frames_dir = Path(video_path).parent / (Path(video_path).stem + "_frames")
    out_path = Path(output_dir)
    if not out_path.exists():
        logging.info(f"create directory: {output_dir}")
        out_path.mkdir(exist_ok=True)

    frames_dir = out_path / (Path(video_path).stem + "_frames")
    if save_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)
    # process all frame, if no segments
    if not segments:
        segments = [(0, -1)]
    
    logging.info(f"segments: {segments}")

    # 创建输出文件
    #timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    #results_file = out_path / (Path(video_path).stem + f"_{timestamp}"+'.txt')
    results_file = out_path / (Path(video_path).stem + f"_dup_{dup_threshold}"+'.txt')
    with open(results_file, 'w') as f:
        for start_stamp, end_stamp in segments:
            start_frame = int(start_stamp*fps)
            end_frame = int((end_stamp+1)*fps) if end_stamp > -1 else frame_count
            logging.info(f"segment:{start_stamp:.3f},{end_stamp:.3f}, frame:{start_frame}-{end_frame}")
            
            prev_frame = None
            segment_used = 0
            # start to read from frame_number 
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            for frame_number in range(start_frame, end_frame):
                ret, frame = cap.read()
                if not ret:
                    break
                # skip interval frame
                if frame_number % interval != 0:
                    continue

                timestamp = frame_number/fps
                print(f"\rTime: {timestamp:.3f}s/{total_duration:.3f}s, Frame: {int(frame_number)}/{int(frame_count)}, fine: {segment_used}",end='',flush=True)
                
                # 帧过滤/帧清洗，选出有用的帧图片
                if dup_threshold > 0:
                    frame_resized = resize_frame(frame, scale_factor=0.5)
                    frame_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
                    result = filtering_frame(frame_gray, prev_frame, dup_threshold)
                    prev_frame = frame_gray
                    
                    if not result:
                        continue
                
                segment_used += 1
                # 在这里处理每一帧，检测帧内容，保存帧图片或安照检测结果剪切图片
                detections, results = detect_frame(model,frame)
             
                # 输出每帧的检测结果和时间戳

                # 将检测结果写入记录文件
                f.write(f"Time: {timestamp:.3f}s, Frame: {int(frame_number)}, {detections}\n")

                if save_frames:
                    save_frame(frame, results, frames_dir, frame_number, crop=crop)
                
                if show:
                    show_frame_by_result(results, detections, timestamp, total_duration)

            print()
        #end for start_stamp, duration in segments
    cap.release()

    logging.info(f"Detection results saved to {results_file}")


def resize_frame(frame, scale_factor=0.4):
    # 缩放图像
    height, width = frame.shape[:2]
    scale_factor = 0.4
    new_height, new_width = int(height * scale_factor), int(width * scale_factor)
    img_resized = cv2.resize(frame, (new_width, new_height))
    return img_resized


def show_frame_by_result(results, detections, timestamp, total_duration):
    # 在图像上绘制检测结果
    img = results.render()[0]
    # yolov5推理输出图片格式与输入一致为RGB, 使用opencv需要转换为GBR
    frame_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img_resized = resize_frame(frame_bgr, scale_factor=0.4)

    # 在缩放后的图像上添加文本
    cv2.putText(img_resized, f"Time: {timestamp:.3f}s/{total_duration:.3f}s", (10, 30), \
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(img_resized, f"{detections}", (10, 60), \
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Detection", img_resized)
    cv2.waitKey(1)
    #if cv2.waitKey(1) & 0xFF == ord('q'):  # 按 'q' 退出
    #    break

   
def read_video_list(file_path):
    video_data = {}
    
    with open(file_path, 'r') as file:
        for line in file:
            #parts = line.strip().split()
            # 去除首尾空白字符
            line = line.strip()
            # 跳过空行和注释行
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 1:
                video_path = parts[0]
                segments = []
                
                if len(parts) > 1:
                    segment_data = ' '.join(parts[1:])
                    segment_pairs = segment_data.split(',')
                    
                    for pair in segment_pairs:
                        if pair.strip():
                            start_end = pair.strip().split()
                            # read format "ss.sss ss.sss" timestamp
                            #start = float(start_end[0])
                            #end = float(start_end[1])
                            # read format "HH:MM:SS HH:MM:SS" timestamp
                            start = float(time_string_to_seconds(start_end[0]))
                            end = float(time_string_to_seconds(start_end[1]))
                            segments.append((start, end))
                
                video_data[video_path] = segments
    
    return video_data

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
    
    parser = argparse.ArgumentParser(description="YOLOv5 video detection script")
    parser.add_argument("-i", "--input", type=str, default=None, help="input a video file or a video list file(*.txt)")
    parser.add_argument("-t", "--timestamp", nargs=2, type=float, action='append', metavar=('START', 'END'),
                        help="Timestamp pair (HH:MM:SS HH:MM:SS), Can be used multiple times.")
    parser.add_argument("--show", action="store_true", help="show frame when processing, default is %(default)s")
    parser.add_argument("--model", default="yolov5s", help="model name [yolov5s,yolov5m,yolov5l,yolov5x], default is %(default)s")
    parser.add_argument("--dup-threshold", type=int, default=10, help="duplicate threshold (0, 100), default is %(default)s")

    parser.add_argument("--save-frames", action="store_true", help="save frame when processing, default is %(default)s")
    parser.add_argument("--crop", action="store_true", help="save crop image when processing, default is %(default)s")
    parser.add_argument("-o","--output", type=str, default="./output",help="output directory, default is %(default)s")
    parser.add_argument("--interval", type=int, default=1, help="step value when processing frames, default is %(default)s")

    args = parser.parse_args()
    logging.info(f"ops: {vars(args)}")

    if args.input is None :
        logging.error("Please provide a valid video file path or videolist.txt")
        return
    
    if args.input.endswith('.txt') :
        video_list = read_video_list(args.input)
    else:
        segments = [(time_string_to_seconds(start), time_string_to_seconds(end)) for start, end in args.timestamp] if args.timestamp else None
        video_list = {args.input: segments}
    
    logging.debug(video_list)
    # 加载模型
    #device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    #model = yolov5.load(args.weights,device=device)
    #model = yolov5.load(weights) #auto select device, cuda device firstly
    # load yolov5 standard model from network
    model = torch.hub.load('ultralytics/yolov5', args.model)
    model.conf = 0.25
    model.iou = 0.45
    
    
    for video_path, segments in video_list.items():
        start_time = time.time()
        logging.info(f"Start Process: {video_path}, segments: {segments}")
        detect_video(model, video_path, args.output, show=args.show, save_frames=args.save_frames,\
                 crop=args.crop,segments=segments,interval=args.interval, dup_threshold=args.dup_threshold)
        logging.info(f"Process time: {time.time()-start_time}s")
    
  
if __name__ == "__main__":
    main()


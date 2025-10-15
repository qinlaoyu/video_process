from datetime import datetime
from pathlib import Path
import numpy as np
import cv2
import logging
import time
import argparse
import os
import shutil
import random

FRAME_RESIZE_FACTOR = 1 / 10
"""The factor to scale frames by before finding their difference. This removes
noise and should speed up the algorithm.
"""
DIFFERENCE_THRESHOLD = 0.7
"""The minimum average distance between pixels in two frames for those frames to
be considered distinct.
"""


def frames_different(frame1, frame2, threshold=0.7):
    """Uses a simple algorithm to find the difference between the two frames.

    :param frame1: The first frame to compare
    :param frame2: The second frame to compare
    :return: True if the frame difference is above a threshold
    """
    if frame1 is None or frame2 is None:
        return True
    height, width = frame1.shape[:2]
    #new_height = int(height * FRAME_RESIZE_FACTOR)
    #new_width = int(width * FRAME_RESIZE_FACTOR)
    #resized_size = new_width, new_height

    # Preprocess frames 1 and 2
    preprocessed_frame1 = cv2.cvtColor(frame1, code=cv2.COLOR_BGR2GRAY )
    preprocessed_frame2 = cv2.cvtColor(frame2, code=cv2.COLOR_BGR2GRAY )

    # Get the pixel difference between frames 1 and 2
    diff_frame = cv2.absdiff(preprocessed_frame1, preprocessed_frame2)

    # Check the average difference in pixels for each frame against a threshold
    pixel_delta_sum = cv2.sumElems(diff_frame)[0]

    # Divide the number of pixels over the area of the resized image
    per_pixel_avg_delta = pixel_delta_sum / (height * width)

    return per_pixel_avg_delta > threshold

def size_diffrent(frame1, frame2):
    # 获取图像尺寸
    size1 = frame1.shape[:2]  # (height, width)
    size2 = frame2.shape[:2]  # (height, width)

    # 比较尺寸
    return size1 != size2

def show_images(frame, frame2, index, result):
    # 获取图像的高度和宽度
    height1, width1 = frame.shape[:2]
    height2, width2 = frame2.shape[:2]
    
    # 选择较大的高度
    max_height = max(height1, height2) + 100
    
    # 创建一个新的图像，将frame和frame2并排放置
    combined_image = np.zeros((max_height, width1 + width2 + 200, 3), dtype=np.uint8)
    
    # 将frame和frame2放置在新图像的左右两侧
    combined_image[50:height1+50, 50:width1+50, :] = frame
    combined_image[50:height2+50, width1 + 100:width1 + 100 + width2, :] = frame2
    
    # 在图像上添加文本
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    color = (255, 255, 255)  # 白色
    thickness = 2
    
    # 在frame上添加文本
    cv2.putText(combined_image, 'frame', (10, 30), font, font_scale, color, thickness, cv2.LINE_AA)
    
    # 在frame2上添加文本
    # display differ when different
    display_text = "differ" if result else "same"
    txt2 = f"frame2: {index},{display_text}"
    cv2.putText(combined_image, txt2, (width1 + 10, 30), font, font_scale, color, thickness, cv2.LINE_AA)
    
    # 显示合并后的图像
    cv2.imshow('Combined Image', combined_image)
    cv2.waitKey(1)

def process_image(frame, images, diff_threshold, show):
    
    # read image
    duplicated = 0
    for index, image in enumerate(images):

        if image is None:
            continue
        # check size 
        if size_diffrent(frame, image):
            continue

        # check content
        result = frames_different(frame, image, diff_threshold)
        
        if show:
            show_images(frame, image, index, result)
        
        if not result:
            duplicated +=1
            break
                
    if duplicated > 0:
        return False
    else:
        return True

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
    parser.add_argument("-i", "--input", help="directory containing images")
    parser.add_argument("--show", action="store_true", help="show frame when processing, default is %(default)s")
    parser.add_argument("--threshold", default=10.0, type=float, help="diffrent threshold, default is %(default)s")
    parser.add_argument("--size", type=int, nargs=2, default=[80, 80], help="discard image littler than size, default is %(default)s")
    parser.add_argument("--random-proportion",  default=None, type=float, help="random select image by proportion, example: 0.50 , default is %(default)s")
    parser.add_argument("--save", action="store_true", help="save images by filter result , default is %(default)s")
    parser.add_argument("-o", "--output", default="./image_filter", help="Output directory, default is %(default)s")
    args = parser.parse_args()

    logging.info(f"ops: {vars(args)}")
    
    # 检查输入否是目录
    if os.path.isdir(args.input):
        image_list = [os.path.join(args.input, f) for f in os.listdir(args.input) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp'))]
    else:
        logging.info("Error: Input is not a directory")
        return
        
    # 输出目录
    if not os.path.exists(args.output):
        os.makedirs(args.output)
        logging.info(f"create directory: {args.output}")
    
    # 生成唯一的记录输出文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"filter_results_{timestamp}_diff_{args.threshold:.1f}.txt"
    output_file = os.path.join(args.output,output_filename)

    # 处理image列表
    total_images = len(image_list)
    logging.info(f"Processing {args.input}...")
    logging.info(f"Input image count: {total_images}")
    logging.info(f"size threshold: {args.size}")
    size = args.size[0] * args.size[1]
 
    if args.random_proportion:
        # 设置随机种子（可选）
        # random.seed(seed)
        # 计算需要抽取的图片数量
        sample_size = int(len(image_list) * args.random_proportion)
        logging.info(f"random set {args.random_proportion}")     

        # 随机抽取指定比例的图片
        image_list = random.sample(image_list, sample_size)
        logging.info(f"random select count: {len(image_list)}")
  
    
    start_time = time.time()
    images = []
    count = 0
    for index, image_path in enumerate(image_list):
        filename = os.path.basename(image_path)
        print(f"\rloading: {index}/{len(image_list)}, {filename}", end='', flush=True)
        frame = cv2.imread(image_path)
        images.append(frame)
        
    with open(output_file, 'a') as f:
        for index, image_path in enumerate(image_list):
            image = images[index]
            images[index] = None
            
            # discart small images
            h,w = image.shape[:2]
            if (h*w) < size:
                continue
            
            result = process_image(image, images, args.threshold, args.show)
            filename = os.path.basename(image_path)
            print(f"\rindex: {index}/{len(image_list)}, {filename}, {result}", end='', flush=True)
            
            f.write(f"{image_path}, filter: {result}\n")
            if result:
                count +=1
            if args.save and result:
                filepath = os.path.join(args.output,filename)
                shutil.copy2(image_path,filepath)
 
    logging.info(f"\nProcess time: {time.time()-start_time}s")
    if args.save:
        logging.info(f"Save selected {count} images. Results saved to {args.output}")
    logging.info(f"filtering {count}/{total_images} completed. Results saved to {output_file}")
    
if __name__ == "__main__":
    main()
  
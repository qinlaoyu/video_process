import cv2
import numpy as np
import os
import logging
from datetime import datetime
import shutil
import argparse
import json

def load_cache_labes(cache_file):
    label_images ={}
    try:
        with open(cache_file, 'r') as file:
            label_images = json.load(file)
        return label_images
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        return label_images
 
def show_image(image_path, display_text):
    wsize = (1024,800)
    filename = os.path.basename(image_path)
    image = cv2.imread(image_path)
    orgheight, orgwidth = image.shape[:2]
    height, width = image.shape[:2]

    # 如果图像大于指定尺寸，按0.5比例缩放
    if width > wsize[0] or height > wsize[1]:
        width,height=int(width * 0.5), int(height * 0.5)
        image = cv2.resize(image, (width, height))

    # 创建一个空白的黑色背景
    background = np.zeros((wsize[1], wsize[0], 3), dtype=np.uint8)
    
    # 计算图像在窗口中的起始位置，使其居中
    start_x = int((wsize[0] - width) / 2)
    start_y = int((wsize[1] - height) / 2)
                    
    # 将图像复制到背景中
    background[start_y:start_y+height, start_x:start_x+width] = image
    
    cv2.putText(background, f"{display_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(background, f"{orgwidth}x{orgheight}, {filename}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    #cv2.putText(background, f"index: {index}/{len(image_list)}, status: {file_status}, {orgwidth}x{orgheight}, {filename}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(background, f"press p or n to label, or space to next, esc to exit", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    # 显示图像
    cv2.imshow('Image', background)

def label_images(image_folder, outdir, label_list, output_file, cache_file, is_skip=None):

    logging.info(f"ourdir: {outdir}")
    image_list = [os.path.join(image_folder, f) for f in os.listdir(image_folder) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp'))]
    
    if os.path.exists(cache_file):
        labels = load_cache_labes(cache_file)
    else:
        labels = {}

    for index, image_path in enumerate(image_list):      
        filename = os.path.basename(image_path)
        label = labels.get(filename, None)

        display = f"index: {index}/{len(image_list)}, label: {label}"
        show_image(image_path, display)
        
        if label and is_skip:
            continue
        
        run_code = True
        while run_code:
            key = cv2.waitKey(0)       
            if key == ord('p'):  # 按 'p' 键标注为正类
                labels[filename] = 'positive'
                with open(cache_file,"w") as file:
                    json.dump(labels, file, indent=4)
                break
            elif key == ord('n'):  # 按 'n' 键标注为负类
                labels[filename] = 'negative'
                with open(cache_file,"w") as file:
                    json.dump(labels, file, indent=4)
                break
            elif key == ord(' '):  # 按空格键跳过当前图像
                break
            elif key == 27:  # 按 ESC 键退出程序
                print("Exiting...")
                run_code = False
            elif key == -1:  # 窗口关闭事件
                print("Window closed. Exiting...")
                run_code = False

        print(f"\r{filename}, {labels.get(filename, None)}", end='', flush=True)
        if run_code is False:
            break
    
    # generate label file and copy labeled images.
    with open(output_file,"w") as f:
        for index, image_path in enumerate(image_list):
            filename = os.path.basename(image_path)
            label = labels.get(filename, None)
            if label is None  or label not in label_list:
                continue

            f.write(f"{filename}, {label}\n")  
            """      
            filepath = os.path.join(outdir,label)
            filepath = os.path.join(filepath,filename)
            shutil.copy2(image_path,filepath) 
            """         

    logging.info(f"Label completed. Results saved to {output_file}")


# 使用示例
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
    #parser.add_argument("-o", "--output", default="./dataset", help="Output directory, default is %(default)s")
    parser.add_argument("--skip", action="store_true", help="skip labeled images, default is %(default)s")
    parser.add_argument("--copy", action="store_true", help="copy labeled images to classifier directory, default is %(default)s")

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
    label_path = os.path.join(args.input,"label")
    if not os.path.exists(label_path):
        os.makedirs(label_path)
        logging.info(f"create directory: {label_path}")
    
    # 生成唯一的记录输出文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"labels_{timestamp}.csv"
    cache_file = os.path.join(label_path,"cache_labels.json")
    output_file = os.path.join(label_path,output_filename)

    # 处理image列表
    logging.info(f"Processing {args.input}...")
    logging.info(f"image count: {len(image_list)}")
    label_list = ["positive", "negative"]
  
    if args.copy:
        if os.path.exists(cache_file):
            labels = load_cache_labes(cache_file)
        else:
            labels = {}
        if not labels:
            logging.info(f"No labels in {cache_file} !")
            return

        # confirm label dir  
        for label_dir in label_list:
            label_dir = os.path.join(label_path,label_dir)
            # clear directory content 
            if os.path.exists(label_dir):
                shutil.rmtree(label_dir)
            
            os.makedirs(label_dir, exist_ok=True)
            logging.info(f"create dir: {label_dir}")
                
        for index, image_path in enumerate(image_list):
            filename = os.path.basename(image_path)
            label = labels.get(filename, None)
            if label is None  or label not in label_list:
                continue

            filepath = os.path.join(label_path,label)
            filepath = os.path.join(filepath,filename)
            shutil.copy2(image_path,filepath)
        
        logging.info(f"copy images({index+1}) to {label_path}, classifier: {label_list}, completed")
        return
    
    label_images(args.input, label_path, label_list, output_file, cache_file, is_skip=args.skip)     

if __name__ == "__main__":
    main()


import cv2
import logging
import argparse
import time
import os
from datetime import datetime
from pathlib import Path


def explore_directory(input_path):
    result = {}
    
    # 处理主目录和直接子目录
    for root, dirs, files in os.walk(input_path):
        # 只处理主目录和直接子目录
        if root != input_path and os.path.dirname(root) != input_path:
            continue
        
        # 使用相对路径作为键
        rel_path = os.path.relpath(root, input_path)
        key = '.' if rel_path == '.' else rel_path
        
        result[key] = []
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp')):
                result[key].append(file)
    
    return result


def convert_image_rgb(image_path, out_dir, label_dir):
    # 转换颜色通道
    filepath = Path(image_path)
    if filepath.exists:
        img = cv2.imread(image_path)[...,::-1]
        # create label dir
        if label_dir and label_dir != '.':
            out_dir = os.path.join(out_dir,label_dir)
            os.makedirs(out_dir, exist_ok=True)

        filename = f"{out_dir}/{filepath.name}"
        cv2.imwrite(filename,img)
        return True
    else:
        return False
    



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
    
    parser = argparse.ArgumentParser(description="images utility tools")
    parser.add_argument("-i", "--input", help="Path to image file or directory containing images")
    parser.add_argument("-o", "--output", default="./images_utility", help="Output directory, default is %(default)s")
    parser.add_argument("--show", action="store_true", help="show frame when processing, default is %(default)s")
    parser.add_argument("--rgb", action="store_true", help="convert rgb order, default is %(default)s")
    parser.add_argument("--gen-cvs", action="store_true", help="generate label cvs by dataset dir, default is %(default)s")


    args = parser.parse_args()

    logging.info(f"ops: {vars(args)}")

    # 检查输入是文件还是目录
    if os.path.isfile(args.input):
        filename = os.path.basename(args.input)
        input_images = {'.': [ filename ] if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp')) else [] }
    elif os.path.isdir(args.input):
        '''
        image_list = [os.path.join(args.input, f) for f in os.listdir(args.input) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp'))]
        
        image_list =[]
        for root, _, files in os.walk(args.input):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp')):
                    image_list.append(os.path.join(root, file))
        '''
        input_images = explore_directory(args.input)
    else:
        logging.info("Error: Input is neither a file nor a directory")
        return
        
    # 输出目录
    if not os.path.exists(args.output):
        os.makedirs(args.output)
        logging.info(f"create output directory: {args.output}")
    
    basepath = os.path.abspath(args.input)
     
    # 生成唯一的记录输出文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"images_utility_{timestamp}.txt"
    output_file = os.path.join(args.output,output_filename)
    label_file = os.path.join(args.output,"labels.cvs")
    # 处理image列表
    logging.info(f"Processing {basepath}...")
    labels ={}
    for path, filelist in input_images.items():
        logging.info(f"path: {path}, image count: {len(filelist)}")
      
    start_time = time.time()

    with open(output_file, 'a') as f:
        for path, image_list in input_images.items():
            filepath = os.path.join(basepath, path)
            for filename in image_list:
                image_path = os.path.join(filepath, filename)
                if args.rgb:
                    convert_image_rgb(image_path, args.output, path)
                
                labels[filename] = path
                print(f"\r{filename}, label: {path}", end='', flush=True)
                f.write(f"{image_path}\n")
    
    if args.gen_cvs:
        with open(label_file,'w') as f:
            for filename, label in labels.items():
                f.write(f"{filename}, {label}\n")
        logging.info(f"Labels completed. Results saved to {label_file}")

    logging.info(f"Process time: {time.time()-start_time}s")
        
    logging.info(f"Process completed. Results saved to {output_file}")
    
if __name__ == "__main__":
    main()
  
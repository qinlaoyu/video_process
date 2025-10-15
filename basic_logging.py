
import argparse
from pathlib import Path
import torch
import cv2
import numpy as np
import yolov5
import time
import logging

def main():
    # 设置logging基本配置
    log_filename = f"{__file__.replace('.py', '')}.log"
    logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    handlers=[
                        logging.FileHandler(log_filename, encoding='utf-8'),  # 将日志记录到文件
                        logging.StreamHandler()          # 将日志输出到控制台
                    ])

    # 创建日志记录器
    #logger = logging.getLogger()

    # 记录不同级别的日志
    #logging.debug('This is a debug message')
    logging.info('logging open')
     
    logging.warning('This is a warning message')
    #logging.error('This is an error message')
    #logging.critical('This is a critical message')
    #model = yolov5.load("./yolov5s.pt") #auto select device, cuda device firstly

if __name__ == "__main__":
    main()
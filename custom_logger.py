import logging

# 创建一个logger
logger = logging.getLogger('my_logger')
logger.setLevel(logging.DEBUG)

# 创建一个控制台处理器和文件处理器
console_handler = logging.StreamHandler()
file_handler = logging.FileHandler(f"{__file__.replace('.py', '')}.log", encoding='utf-8')

# 创建格式化器并设置到处理器
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

# 将处理器添加到logger
logger.addHandler(console_handler)
logger.addHandler(file_handler)

# 记录日志
logger.debug('调试信息')
logger.info('信息日志')
logger.warning('警告信息')
logger.error('错误信息')
logger.critical('严重信息')
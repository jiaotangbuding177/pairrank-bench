"""
日志工具类
提供结构化JSON日志记录功能
"""
import logging
import json
import os
from datetime import datetime
from typing import Dict, Any, Optional
from pythonjsonlogger import jsonlogger


class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """自定义JSON日志格式化器"""
    
    def add_fields(self, log_record: Dict[str, Any], record: logging.LogRecord, message_dict: Dict[str, Any]):
        """添加自定义字段到日志记录"""
        super().add_fields(log_record, record, message_dict)
        
        # 添加时间戳
        log_record['timestamp'] = datetime.utcnow().isoformat()
        
        # 添加日志级别
        log_record['level'] = record.levelname
        
        # 添加模块信息
        log_record['module'] = record.module
        log_record['function'] = record.funcName
        log_record['line'] = record.lineno


class Logger:
    """日志管理器"""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        """单例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        """初始化日志管理器"""
        if not self._initialized:
            self.loggers = {}
            Logger._initialized = True
    
    def setup_logger(
        self,
        name: str,
        log_file: Optional[str] = None,
        level: str = 'INFO',
        use_json: bool = True,
        console_output: bool = True
    ) -> logging.Logger:
        """
        设置日志记录器
        
        Args:
            name: 日志记录器名称
            log_file: 日志文件路径（可选）
            level: 日志级别（DEBUG, INFO, WARNING, ERROR）
            use_json: 是否使用JSON格式
            console_output: 是否输出到控制台
            
        Returns:
            配置好的日志记录器
        """
        # 如果已存在，直接返回
        if name in self.loggers:
            return self.loggers[name]
        
        # 创建日志记录器
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, level.upper()))
        logger.handlers = []  # 清空现有handlers
        
        # 创建格式化器
        if use_json:
            formatter = CustomJsonFormatter(
                '%(timestamp)s %(level)s %(name)s %(module)s %(funcName)s %(message)s'
            )
        else:
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
        
        # 添加控制台处理器
        if console_output:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
        
        # 添加文件处理器
        if log_file:
            # 确保日志目录存在
            log_dir = os.path.dirname(log_file)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)
            
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        
        # 缓存日志记录器
        self.loggers[name] = logger
        
        return logger
    
    def get_logger(self, name: str) -> logging.Logger:
        """
        获取日志记录器
        
        Args:
            name: 日志记录器名称
            
        Returns:
            日志记录器
        """
        if name not in self.loggers:
            # 如果不存在，使用默认配置创建
            return self.setup_logger(name)
        return self.loggers[name]


# 全局日志管理器实例
logger_manager = Logger()


def get_logger(name: str, **kwargs) -> logging.Logger:
    """
    获取日志记录器的便捷函数
    
    Args:
        name: 日志记录器名称
        **kwargs: 传递给setup_logger的参数
        
    Returns:
        日志记录器
    """
    if kwargs:
        return logger_manager.setup_logger(name, **kwargs)
    return logger_manager.get_logger(name)

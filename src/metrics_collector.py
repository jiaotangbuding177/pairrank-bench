"""
系统监控指标收集器
收集和统计系统运行指标
"""
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict
import json


@dataclass
class MetricPoint:
    """单个指标数据点"""
    timestamp: datetime
    value: float
    tags: Dict[str, str] = field(default_factory=dict)


class MetricsCollector:
    """指标收集器"""
    
    def __init__(self):
        """初始化指标收集器"""
        self.metrics: Dict[str, List[MetricPoint]] = defaultdict(list)
        self.counters: Dict[str, int] = defaultdict(int)
        self.gauges: Dict[str, float] = defaultdict(float)
        self.timers: Dict[str, List[float]] = defaultdict(list)
        self.start_time = time.time()
    
    def record_metric(self, name: str, value: float, tags: Optional[Dict[str, str]] = None):
        """
        记录指标
        
        Args:
            name: 指标名称
            value: 指标值
            tags: 标签（可选）
        """
        point = MetricPoint(
            timestamp=datetime.now(),
            value=value,
            tags=tags or {}
        )
        self.metrics[name].append(point)
    
    def increment_counter(self, name: str, value: int = 1):
        """
        增加计数器
        
        Args:
            name: 计数器名称
            value: 增加值（默认1）
        """
        self.counters[name] += value
    
    def set_gauge(self, name: str, value: float):
        """
        设置仪表值
        
        Args:
            name: 仪表名称
            value: 值
        """
        self.gauges[name] = value
    
    def record_timer(self, name: str, duration: float):
        """
        记录计时器
        
        Args:
            name: 计时器名称
            duration: 持续时间（秒）
        """
        self.timers[name].append(duration)
    
    def get_counter(self, name: str) -> int:
        """获取计数器值"""
        return self.counters.get(name, 0)
    
    def get_gauge(self, name: str) -> float:
        """获取仪表值"""
        return self.gauges.get(name, 0.0)
    
    def get_timer_stats(self, name: str) -> Dict[str, float]:
        """
        获取计时器统计信息
        
        Args:
            name: 计时器名称
            
        Returns:
            统计信息字典（min, max, avg, count）
        """
        durations = self.timers.get(name, [])
        if not durations:
            return {'min': 0, 'max': 0, 'avg': 0, 'count': 0}
        
        return {
            'min': min(durations),
            'max': max(durations),
            'avg': sum(durations) / len(durations),
            'count': len(durations)
        }
    
    def get_uptime(self) -> float:
        """获取系统运行时间（秒）"""
        return time.time() - self.start_time
    
    def get_all_metrics(self) -> Dict[str, Any]:
        """
        获取所有指标
        
        Returns:
            所有指标的字典
        """
        return {
            'counters': dict(self.counters),
            'gauges': dict(self.gauges),
            'timers': {
                name: self.get_timer_stats(name)
                for name in self.timers.keys()
            },
            'uptime_seconds': self.get_uptime(),
            'timestamp': datetime.now().isoformat()
        }
    
    def export_json(self) -> str:
        """
        导出为JSON格式
        
        Returns:
            JSON字符串
        """
        return json.dumps(self.get_all_metrics(), indent=2, ensure_ascii=False)
    
    def reset(self):
        """重置所有指标"""
        self.metrics.clear()
        self.counters.clear()
        self.gauges.clear()
        self.timers.clear()
        self.start_time = time.time()
    
    def reset_counter(self, name: str):
        """重置特定计数器"""
        if name in self.counters:
            self.counters[name] = 0
    
    def reset_timer(self, name: str):
        """重置特定计时器"""
        if name in self.timers:
            self.timers[name] = []


class Timer:
    """计时器上下文管理器"""
    
    def __init__(self, metrics_collector: MetricsCollector, name: str):
        """
        初始化计时器
        
        Args:
            metrics_collector: 指标收集器
            name: 计时器名称
        """
        self.metrics_collector = metrics_collector
        self.name = name
        self.start_time = None
    
    def __enter__(self):
        """进入上下文"""
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文"""
        duration = time.time() - self.start_time
        self.metrics_collector.record_timer(self.name, duration)


# 全局指标收集器实例
global_metrics = MetricsCollector()


def get_metrics_collector() -> MetricsCollector:
    """获取全局指标收集器"""
    return global_metrics

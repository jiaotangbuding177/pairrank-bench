"""
进度报告器
负责生成评估进度报告，包括已完成Match数、预计剩余Match数和预计完成时间
"""
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from match_storage import MatchStorage

logger = logging.getLogger(__name__)


class ProgressReporter:
    """
    进度报告器
    
    负责生成评估进度报告，帮助用户了解评估进展情况
    """
    
    def __init__(
        self,
        match_storage: MatchStorage,
        capabilities: List[str],
        models: List[str],
        target_matches_per_pair: int = 50
    ):
        """
        初始化进度报告器
        
        Args:
            match_storage: Match存储实例
            capabilities: 能力维度列表
            models: 模型列表
            target_matches_per_pair: 每对模型的目标Match数（默认50）
        """
        self.match_storage = match_storage
        self.capabilities = capabilities
        self.models = models
        self.target_matches_per_pair = target_matches_per_pair
        
        logger.info(
            f"ProgressReporter初始化完成: "
            f"{len(capabilities)}个能力维度, "
            f"{len(models)}个模型, "
            f"目标每对{target_matches_per_pair}场"
        )
    
    def calculate_total_target_matches(self) -> int:
        """
        计算总目标Match数
        
        Returns:
            总目标Match数
        """
        # 模型对数 = C(n, 2) = n * (n-1) / 2
        num_models = len(self.models)
        num_pairs = num_models * (num_models - 1) // 2
        
        # 总Match数 = 模型对数 × 能力维度数 × 每对目标Match数
        total_target = (
            num_pairs * 
            len(self.capabilities) * 
            self.target_matches_per_pair
        )
        
        logger.debug(
            f"总目标Match数: {total_target} "
            f"(模型对数={num_pairs}, 能力维度={len(self.capabilities)}, "
            f"每对目标={self.target_matches_per_pair})"
        )
        
        return total_target
    
    def get_completed_matches_count(self) -> int:
        """
        获取已完成Match数
        
        Returns:
            已完成Match数
        """
        count = self.match_storage.get_match_count()
        
        logger.debug(f"已完成Match数: {count}")
        
        return count
    
    def get_capability_progress(
        self,
        capability: str
    ) -> Dict[str, Any]:
        """
        获取特定能力维度的进度
        
        Args:
            capability: 能力维度
            
        Returns:
            进度信息字典
        """
        # 计算该能力维度的目标Match数
        num_models = len(self.models)
        num_pairs = num_models * (num_models - 1) // 2
        target_matches = num_pairs * self.target_matches_per_pair
        
        # 获取已完成Match数
        completed_matches = self.match_storage.get_match_count(
            capability=capability
        )
        
        # 计算进度百分比
        progress_percentage = (
            (completed_matches / target_matches * 100)
            if target_matches > 0
            else 0.0
        )
        
        # 计算剩余Match数
        remaining_matches = max(0, target_matches - completed_matches)
        
        result = {
            'capability': capability,
            'completed_matches': completed_matches,
            'target_matches': target_matches,
            'remaining_matches': remaining_matches,
            'progress_percentage': progress_percentage
        }
        
        logger.debug(
            f"能力维度 {capability} 进度: "
            f"{completed_matches}/{target_matches} "
            f"({progress_percentage:.1f}%)"
        )
        
        return result
    
    def estimate_completion_time(
        self,
        avg_match_duration_seconds: float = 30.0
    ) -> Optional[datetime]:
        """
        估算预计完成时间
        
        Args:
            avg_match_duration_seconds: 平均每场Match耗时（秒）
            
        Returns:
            预计完成时间，如果无法估算返回None
        """
        # 获取已完成和目标Match数
        completed = self.get_completed_matches_count()
        target = self.calculate_total_target_matches()
        
        if completed >= target:
            logger.info("评估已完成")
            return datetime.now()
        
        # 计算剩余Match数
        remaining = target - completed
        
        # 估算剩余时间
        remaining_seconds = remaining * avg_match_duration_seconds
        remaining_time = timedelta(seconds=remaining_seconds)
        
        # 计算预计完成时间
        estimated_completion = datetime.now() + remaining_time
        
        logger.info(
            f"预计完成时间: {estimated_completion.strftime('%Y-%m-%d %H:%M:%S')}, "
            f"剩余{remaining}场Match, "
            f"预计需要{remaining_time}"
        )
        
        return estimated_completion
    
    def generate_progress_report(
        self,
        avg_match_duration_seconds: float = 30.0
    ) -> Dict[str, Any]:
        """
        生成完整的进度报告
        
        Args:
            avg_match_duration_seconds: 平均每场Match耗时（秒）
            
        Returns:
            进度报告字典
        """
        # 获取总体进度
        completed_matches = self.get_completed_matches_count()
        target_matches = self.calculate_total_target_matches()
        remaining_matches = max(0, target_matches - completed_matches)
        
        overall_progress = (
            (completed_matches / target_matches * 100)
            if target_matches > 0
            else 0.0
        )
        
        # 获取各能力维度进度
        capability_progress = []
        for capability in self.capabilities:
            progress = self.get_capability_progress(capability)
            capability_progress.append(progress)
        
        # 估算完成时间
        estimated_completion = self.estimate_completion_time(
            avg_match_duration_seconds
        )
        
        # 计算预计剩余时间
        if estimated_completion:
            remaining_time = estimated_completion - datetime.now()
            remaining_hours = remaining_time.total_seconds() / 3600
        else:
            remaining_hours = None
        
        # 生成报告
        report = {
            'timestamp': datetime.now().isoformat(),
            'overall': {
                'completed_matches': completed_matches,
                'target_matches': target_matches,
                'remaining_matches': remaining_matches,
                'progress_percentage': overall_progress
            },
            'by_capability': capability_progress,
            'estimation': {
                'avg_match_duration_seconds': avg_match_duration_seconds,
                'estimated_completion_time': (
                    estimated_completion.isoformat()
                    if estimated_completion
                    else None
                ),
                'estimated_remaining_hours': remaining_hours
            },
            'configuration': {
                'num_capabilities': len(self.capabilities),
                'num_models': len(self.models),
                'target_matches_per_pair': self.target_matches_per_pair
            }
        }
        
        logger.info(
            f"进度报告生成完成: "
            f"总体进度={overall_progress:.1f}%, "
            f"已完成={completed_matches}/{target_matches}, "
            f"预计剩余{remaining_hours:.1f}小时"
            if remaining_hours
            else f"进度报告生成完成: 总体进度={overall_progress:.1f}%"
        )
        
        return report
    
    def get_slowest_capabilities(
        self,
        top_n: int = 5
    ) -> List[Dict[str, Any]]:
        """
        获取进度最慢的能力维度
        
        Args:
            top_n: 返回前N个最慢的维度
            
        Returns:
            进度最慢的能力维度列表
        """
        # 获取所有能力维度的进度
        all_progress = []
        for capability in self.capabilities:
            progress = self.get_capability_progress(capability)
            all_progress.append(progress)
        
        # 按进度百分比排序（升序）
        sorted_progress = sorted(
            all_progress,
            key=lambda x: x['progress_percentage']
        )
        
        # 返回前N个
        slowest = sorted_progress[:top_n]
        
        logger.info(
            f"进度最慢的{top_n}个能力维度: "
            + ", ".join([
                f"{p['capability']}({p['progress_percentage']:.1f}%)"
                for p in slowest
            ])
        )
        
        return slowest
    
    def is_evaluation_complete(self) -> bool:
        """
        检查评估是否完成
        
        Returns:
            是否完成
        """
        completed = self.get_completed_matches_count()
        target = self.calculate_total_target_matches()
        
        is_complete = completed >= target
        
        logger.info(
            f"评估完成状态: {is_complete} "
            f"({completed}/{target})"
        )
        
        return is_complete

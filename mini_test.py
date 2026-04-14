"""
迷你测试脚本
- 3个模型: ecnu-plus, gpt-4o, qwen
- 前10个 query
- 只测试 semantic_coherence 维度
- 排名完全由 MLE beta 得出
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import logging
import json
from run_v2_full_evaluation import V2Evaluator

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/mini_test.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    """迷你测试主函数"""
    logger.info("=" * 80)
    logger.info("迷你测试 - 3模型 x 10query x semantic_coherence")
    logger.info("=" * 80)
    
    # 创建评测器
    evaluator = V2Evaluator(
        db_path='data/database/pairrank_v2.db',
        query_file='data/queries/benchmark_all_annotated.jsonl',
        models_config={},
        use_bidirectional=True,
    )
    
    # 模型列表
    model_names = evaluator.list_available_models()
    
    # 初始化模型
    logger.info(f"初始化{len(model_names)}个模型...")
    evaluator.initialize_models(model_names)
    logger.info("模型初始化完成")
    
    # 加载Query
    logger.info("加载Query...")
    queries = evaluator._load_annotated_queries('data/queries/benchmark_all_annotated.jsonl')
    
    if not queries:
        logger.error("没有可用的Query")
        return
    
    # 只取前10个Query
    queries = queries[:10]
    logger.info(f"使用前{len(queries)}个Query")
    
    # 筛选包含semantic_coherence的Query
    capability_queries = [
        q for q in queries
        if 'semantic_coherence' in q.capability_mask
    ]
    
    logger.info(f"包含semantic_coherence的Query数: {len(capability_queries)}")
    
    if not capability_queries:
        logger.warning("没有Query包含semantic_coherence,使用所有Query")
        capability_queries = queries
    
    # 执行对战 - 每对模型打3场
    total_matches = 0
    match_results = []
    
    for i, model_a in enumerate(model_names):
        for model_b in model_names[i+1:]:
            logger.info(f"\n{'='*60}")
            logger.info(f"对战: {model_a} vs {model_b}")
            logger.info(f"{'='*60}")
            
            matches_count = evaluator._run_matches_for_pair(
                model_a=model_a,
                model_b=model_b,
                capability='semantic_coherence',
                queries=capability_queries,
                max_matches=3  # 每对只打3场
            )
            total_matches += matches_count
            match_results.append({
                'pair': f"{model_a} vs {model_b}",
                'matches': matches_count
            })
            
            logger.info(f"完成: {matches_count}场对战")
    
    logger.info("")
    logger.info("=" * 80)
    logger.info(f"对战完成! 总对战数: {total_matches}")
    logger.info("=" * 80)
    
    # 显示对战统计
    logger.info("\n对战统计:")
    for result in match_results:
        logger.info(f"  {result['pair']}: {result['matches']}场")
    
    # 生成排行榜
    logger.info("\n" + "=" * 80)
    logger.info("生成semantic_coherence排行榜")
    logger.info("=" * 80)
    
    leaderboard = evaluator.leaderboard_generator.generate_capability_leaderboard(
        capability='semantic_coherence'
    )
    
    logger.info("\n最终排名:")
    logger.info("-" * 80)
    for entry in leaderboard.entries:
        logger.info(
            f"{entry.rank}. {entry.model_name:15s} | "
            f"Beta: {entry.beta_score:7.4f} | "
            f"胜率: {entry.win_rate:6.1%} | "
            f"对战: {entry.match_count:3d}场"
        )
    logger.info("-" * 80)
    
    # 保存结果
    output_data = {
        'test_config': {
            'models': model_names,
            'queries_used': len(capability_queries),
            'total_matches': total_matches
        },
        'match_results': match_results,
        'leaderboard': {
            'capability': 'semantic_coherence',
            'last_updated': leaderboard.last_updated.isoformat(),
            'entries': [
                {
                    'rank': e.rank,
                    'model_name': e.model_name,
                    'beta_score': e.beta_score,
                    'display_score': e.display_score,
                    'win_rate': e.win_rate,
                    'match_count': e.match_count
                }
                for e in leaderboard.entries
            ]
        }
    }
    
    output_file = 'data/mini_test_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\n结果已保存到: {output_file}")
    logger.info("\n测试完成!")


if __name__ == '__main__':
    main()

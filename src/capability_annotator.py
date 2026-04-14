"""
Capability Mask 标注器
使用规则识别 + LLM确认纠偏的方式为Query标注能力维度
"""
import re
import json
import yaml
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class CapabilityAnnotation:
    """能力标注结果"""
    capability: str
    confidence: float
    source: str  # "rule" 或 "llm"
    reason: str = ""


@dataclass
class AnnotationResult:
    """完整的标注结果"""
    query_id: int
    meta_capabilities: List[str]  # 9大元能力
    domain_tags: List[str]  # 领域标签
    language_tags: List[str]  # 语言标签
    annotations: List[CapabilityAnnotation] = field(default_factory=list)
    needs_review: bool = False  # 是否需要人工复核
    review_reason: str = ""


class RuleBasedAnnotator:
    """基于规则的标注器"""
    
    def __init__(self, config_path: str):
        """
        初始化规则标注器
        
        Args:
            config_path: capability_taxonomy.yaml配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.meta_capabilities = self.config['meta_capabilities']
        self.domain_tags = self.config['domain_tags']
        self.language_tags = self.config['language_tags']
        self.rule_patterns = self.config['rule_patterns']
        
        logger.info(f"规则标注器初始化完成，加载了{len(self.meta_capabilities)}个元能力")
    
    def annotate(self, query: Dict) -> AnnotationResult:
        """
        对单个Query进行规则标注
        
        Args:
            query: Query字典，包含index, query, checklist等字段
            
        Returns:
            AnnotationResult对象
        """
        query_text = query['query']
        query_id = query['index']
        
        annotations = []
        
        # ========== 能力簇1：默认状态 - 语言构建（通常全局激活）==========
        
        # 1. 语意连贯性（全局激活）
        annotations.append(CapabilityAnnotation(
            capability="semantic_coherence",
            confidence=0.95,
            source="rule",
            reason="语意连贯性是基础写作能力，全局激活"
        ))
        
        # 2. 结构稳健性（全局激活）
        annotations.append(CapabilityAnnotation(
            capability="structural_robustness",
            confidence=0.90,
            source="rule",
            reason="结构稳健性是基础写作能力，全局激活"
        ))
        
        # 3. 信息密度（全局激活）
        annotations.append(CapabilityAnnotation(
            capability="information_density",
            confidence=0.90,
            source="rule",
            reason="信息密度是基础写作能力，全局激活"
        ))
        
        # ========== 能力簇2：内容策略 ==========
        
        # 4. 内容深度（条件激活）
        depth_caps = self._detect_depth(query_text)
        annotations.extend(depth_caps)
        
        # 5. 素材融合力（视是否有输入而定）
        material_caps = self._detect_material(query_text, query)
        annotations.extend(material_caps)
        
        # 6. 事实一致性（条件激活）
        factual_caps = self._detect_factual(query_text, query)
        annotations.extend(factual_caps)
        
        # ========== 能力簇3：环境适应（视具体Prompt约束而定）==========
        
        # 7. 多维指令遵循（条件激活）
        instruction_caps = self._detect_instruction(query_text)
        annotations.extend(instruction_caps)
        
        # 8. 长程一致性（条件激活）
        long_range_caps = self._detect_long_range(query_text)
        annotations.extend(long_range_caps)
        
        # 9. 领域术语精准度（条件激活）
        terminology_caps = self._detect_terminology(query_text, query)
        annotations.extend(terminology_caps)
        
        # 领域标签识别
        domain_tags = self._detect_domain(query_text, query.get('domain1'), query.get('domain2'))
        
        # 语言标签识别
        language_tags = self._detect_language(query_text, query.get('lang'))
        
        # 去重并按置信度排序
        unique_caps = self._deduplicate_annotations(annotations)
        
        # 提取元能力列表
        meta_caps = [ann.capability for ann in unique_caps]
        
        # 判断是否需要LLM确认
        needs_review, review_reason = self._check_needs_llm_verification(
            unique_caps, query_text
        )
        
        return AnnotationResult(
            query_id=query_id,
            meta_capabilities=meta_caps,
            domain_tags=domain_tags,
            language_tags=language_tags,
            annotations=unique_caps,
            needs_review=needs_review,
            review_reason=review_reason
        )
    
    
    def _detect_depth(self, query_text: str) -> List[CapabilityAnnotation]:
        """检测内容深度能力（能力簇2：内容策略）"""
        annotations = []
        
        # 检测分析、论证、观点等关键词
        depth_patterns = [
            (r'分析|剖析|解析', 0.85, "包含分析要求"),
            (r'论证|论述|阐述', 0.85, "包含论证要求"),
            (r'深入|深刻|透彻', 0.80, "要求深入分析"),
            (r'观点|见解|洞察', 0.75, "需要提出观点"),
            (r'详细|全面|系统', 0.70, "要求详细论述")
        ]
        
        for pattern, confidence, reason in depth_patterns:
            if re.search(pattern, query_text, re.IGNORECASE):
                annotations.append(CapabilityAnnotation(
                    capability="content_depth",
                    confidence=confidence,
                    source="rule",
                    reason=reason
                ))
                break  # 只添加一次
        
        return annotations
    
    def _detect_material(self, query_text: str, query: Dict) -> List[CapabilityAnnotation]:
        """检测素材融合力（能力簇2：内容策略，视是否有输入而定）"""
        annotations = []
        
        # 检查是否有materials字段
        has_materials = 'materials' in query and query['materials']
        
        # 检测材料相关关键词
        material_patterns = [
            (r'根据.*材料|参考.*材料', 0.90, "明确要求使用材料"),
            (r'结合.*内容|运用.*素材', 0.85, "要求结合素材"),
            (r'引用|借鉴', 0.80, "涉及引用"),
            (r'阅读.*总结|分析.*文字', 0.85, "需要阅读理解材料")
        ]
        
        for pattern, confidence, reason in material_patterns:
            if re.search(pattern, query_text, re.IGNORECASE):
                annotations.append(CapabilityAnnotation(
                    capability="material_integration",
                    confidence=confidence,
                    source="rule",
                    reason=reason
                ))
                return annotations  # 找到一个就返回
        
        # 如果有materials字段但没有明确关键词，也添加
        if has_materials:
            annotations.append(CapabilityAnnotation(
                capability="material_integration",
                confidence=0.75,
                source="rule",
                reason="Query包含参考材料"
            ))
        
        return annotations
    
    def _detect_factual(self, query_text: str, query: Dict) -> List[CapabilityAnnotation]:
        """检测事实一致性（能力簇2：内容策略）"""
        annotations = []
        
        # 检测专业领域（需要事实准确性）
        domain1 = query.get('domain1', '')
        professional_domains = [
            "Academic & Engineering",
            "Finance & Business", 
            "Politics & Law",
            "Education"
        ]
        
        is_professional = domain1 in professional_domains
        has_materials = 'materials' in query and query['materials']
        
        # 检测事实相关关键词
        factual_patterns = [
            (r'准确|精确|正确', 0.85, "要求准确性"),
            (r'事实|真实|客观', 0.85, "强调事实性"),
            (r'数据|统计|证据', 0.80, "涉及数据事实"),
            (r'科学|技术|专业', 0.75, "专业领域内容")
        ]
        
        for pattern, confidence, reason in factual_patterns:
            if re.search(pattern, query_text, re.IGNORECASE):
                annotations.append(CapabilityAnnotation(
                    capability="factual_consistency",
                    confidence=confidence,
                    source="rule",
                    reason=reason
                ))
                return annotations
        
        # 专业领域或有参考材料时，也需要事实一致性
        if is_professional or has_materials:
            annotations.append(CapabilityAnnotation(
                capability="factual_consistency",
                confidence=0.70,
                source="rule",
                reason="专业领域或有参考材料，需要事实一致性"
            ))
        
        return annotations
    
    def _detect_instruction(self, query_text: str) -> List[CapabilityAnnotation]:
        """检测多维指令遵循（能力簇3：环境适应，视具体Prompt约束而定）"""
        annotations = []
        
        # 检测约束关键词
        instruction_patterns = [
            (r'要求|限制|约束', 0.85, "包含明确约束"),
            (r'必须|应当|需要', 0.80, "包含强制要求"),
            (r'按照|根据|遵循', 0.80, "要求遵循规则"),
            (r'不得|禁止|避免', 0.85, "包含禁止项"),
            (r'格式|字数|篇幅', 0.75, "包含格式或长度约束")
        ]
        
        # 计算约束数量
        constraint_count = 0
        for pattern, _, _ in instruction_patterns:
            if re.search(pattern, query_text, re.IGNORECASE):
                constraint_count += 1
        
        # 如果有多个约束，激活多维指令遵循
        if constraint_count >= 2:
            annotations.append(CapabilityAnnotation(
                capability="instruction_following",
                confidence=0.85,
                source="rule",
                reason=f"检测到{constraint_count}个约束条件"
            ))
        elif constraint_count == 1:
            annotations.append(CapabilityAnnotation(
                capability="instruction_following",
                confidence=0.70,
                source="rule",
                reason="检测到约束条件"
            ))
        
        return annotations
    
    def _detect_long_range(self, query_text: str) -> List[CapabilityAnnotation]:
        """检测长程一致性（能力簇3：环境适应，视具体Prompt约束而定）"""
        annotations = []
        
        # 检测长文本要求
        long_text_patterns = [
            (r'长文|长篇', 0.90, "明确要求长文"),
            (r'\d{4,}字', 0.85, "要求超过1000字"),
            (r'文章|论文|报告', 0.70, "可能是长文体裁"),
            (r'全文|整体|通篇', 0.75, "强调整体性")
        ]
        
        for pattern, confidence, reason in long_text_patterns:
            match = re.search(pattern, query_text, re.IGNORECASE)
            if match:
                # 如果匹配到字数，检查是否超过阈值
                if r'\d{4,}字' in pattern:
                    word_count = int(re.search(r'\d+', match.group()).group())
                    if word_count >= 1000:
                        annotations.append(CapabilityAnnotation(
                            capability="long_range_consistency",
                            confidence=confidence,
                            source="rule",
                            reason=f"要求{word_count}字，需要长程一致性"
                        ))
                        return annotations
                else:
                    annotations.append(CapabilityAnnotation(
                        capability="long_range_consistency",
                        confidence=confidence,
                        source="rule",
                        reason=reason
                    ))
                    return annotations
        
        # 检查query文本本身是否很长（超过2000字符）
        if len(query_text) > 2000:
            annotations.append(CapabilityAnnotation(
                capability="long_range_consistency",
                confidence=0.75,
                source="rule",
                reason="Query文本较长，可能需要长程一致性"
            ))
        
        return annotations
    
    def _detect_terminology(self, query_text: str, query: Dict) -> List[CapabilityAnnotation]:
        """检测领域术语精准度（能力簇3：环境适应，视具体Prompt约束而定）"""
        annotations = []
        
        # 检测专业领域
        domain1 = query.get('domain1', '')
        professional_domains = [
            "Academic & Engineering",
            "Finance & Business",
            "Politics & Law",
            "Education"
        ]
        
        is_professional = domain1 in professional_domains
        
        # 检测术语相关关键词
        terminology_patterns = [
            (r'术语|专业|技术', 0.85, "明确涉及专业术语"),
            (r'规范|标准|准则', 0.80, "要求规范性"),
            (r'学术|科研|研究', 0.75, "学术领域"),
            (r'法律|金融|工程', 0.80, "专业领域")
        ]
        
        for pattern, confidence, reason in terminology_patterns:
            if re.search(pattern, query_text, re.IGNORECASE):
                annotations.append(CapabilityAnnotation(
                    capability="domain_terminology",
                    confidence=confidence,
                    source="rule",
                    reason=reason
                ))
                return annotations
        
        # 如果是专业领域（除文学艺术外），激活术语精准度
        if is_professional:
            annotations.append(CapabilityAnnotation(
                capability="domain_terminology",
                confidence=0.70,
                source="rule",
                reason=f"专业领域({domain1})需要术语精准度"
            ))
        
        return annotations
    
    def _detect_format(self, query_text: str) -> List[CapabilityAnnotation]:
        """检测格式相关能力（已废弃，保留用于兼容）"""
        return []
    
    def _detect_length(self, query_text: str) -> List[CapabilityAnnotation]:
        """检测长度相关能力（已废弃，保留用于兼容）"""
        return []
    
    def _detect_style(self, query_text: str) -> List[CapabilityAnnotation]:
        """检测风格相关能力（已废弃，保留用于兼容）"""
        return []
    
    def _detect_logic(self, query_text: str) -> List[CapabilityAnnotation]:
        """检测逻辑推理能力（已废弃，保留用于兼容）"""
        return []
    
    def _detect_domain(self, query_text: str, domain1: Optional[str], domain2: Optional[str]) -> List[str]:
        """检测领域标签"""
        domains = []
        
        # 优先使用WritingBench提供的domain信息
        if domain1:
            # 映射WritingBench的domain到我们的标签
            domain_mapping = {
                "Academic & Engineering": "academic_engineering",
                "Finance & Business": "finance_business",
                "Politics & Law": "politics_law",
                "Literature & Arts": "literature_arts",
                "Education": "education",
                "Advertising & Marketing": "advertising_marketing"
            }
            mapped_domain = domain_mapping.get(domain1)
            if mapped_domain:
                domains.append(mapped_domain)
        
        # 如果没有domain信息，使用关键词匹配
        if not domains:
            for domain_key, domain_config in self.domain_tags.items():
                keywords = domain_config['keywords']
                for keyword in keywords:
                    if keyword in query_text:
                        domains.append(domain_key)
                        break
        
        # 如果还是没有，标记为通用
        if not domains:
            domains.append("popular_science")
        
        return list(set(domains))  # 去重
    
    def _detect_language(self, query_text: str, lang: Optional[str]) -> List[str]:
        """检测语言标签"""
        languages = []
        
        # 优先使用WritingBench提供的lang信息
        if lang:
            if lang == "zh":
                languages.append("chinese")
            elif lang == "en":
                languages.append("english")
        
        # 检测双语
        has_chinese = bool(re.search(r'[\u4e00-\u9fff]', query_text))
        has_english = bool(re.search(r'[a-zA-Z]', query_text))
        
        if has_chinese and has_english:
            languages.append("bilingual")
        elif has_chinese and "chinese" not in languages:
            languages.append("chinese")
        elif has_english and "english" not in languages:
            languages.append("english")
        
        # 检测长上下文
        if len(query_text) > self.language_tags['long_context']['threshold']:
            languages.append("long_context")
        
        return list(set(languages))
    
    def _deduplicate_annotations(self, annotations: List[CapabilityAnnotation]) -> List[CapabilityAnnotation]:
        """去重标注，保留置信度最高的"""
        cap_dict = {}
        
        for ann in annotations:
            if ann.capability not in cap_dict or ann.confidence > cap_dict[ann.capability].confidence:
                cap_dict[ann.capability] = ann
        
        # 按置信度排序
        result = sorted(cap_dict.values(), key=lambda x: x.confidence, reverse=True)
        return result
    
    def _check_needs_llm_verification(
        self, 
        annotations: List[CapabilityAnnotation], 
        query_text: str
    ) -> Tuple[bool, str]:
        """检查是否需要LLM确认"""
        llm_config = self.config['llm_verification']
        trigger_conditions = llm_config['trigger_conditions']
        
        # 1. 检查是否有低置信度标注
        low_confidence_threshold = trigger_conditions['rule_confidence_low']
        has_low_confidence = any(ann.confidence < low_confidence_threshold for ann in annotations)
        
        if has_low_confidence:
            return True, "存在低置信度标注"
        
        # 2. 检查是否没有规则匹配（除了默认的task_comprehension和language_expression）
        non_default_annotations = [
            ann for ann in annotations 
            if ann.capability not in ['task_comprehension', 'language_expression']
        ]
        
        if not non_default_annotations and trigger_conditions['no_rules_matched']:
            return True, "没有规则匹配到特定能力"
        
        # 3. 检查是否是复杂查询
        if len(query_text) > 500 and trigger_conditions['complex_query']:
            return True, "查询文本较长，可能较复杂"
        
        return False, ""


class LLMVerifier:
    """基于LLM的标注验证器"""
    
    def __init__(self, config_path: str, api_key: Optional[str] = None):
        """
        初始化LLM验证器
        
        Args:
            config_path: capability_taxonomy.yaml配置文件路径
            api_key: API密钥（如果使用云端LLM）
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.meta_capabilities = self.config['meta_capabilities']
        self.llm_config = self.config['llm_verification']
        self.api_key = api_key
        
        logger.info("LLM验证器初始化完成")
    
    def verify_and_correct(
        self, 
        query: Dict, 
        rule_result: AnnotationResult
    ) -> AnnotationResult:
        """
        使用LLM验证并纠正规则标注结果
        
        Args:
            query: 原始Query
            rule_result: 规则标注结果
            
        Returns:
            纠正后的AnnotationResult
        """
        query_text = query['query']
        
        # 构建LLM提示词
        prompt = self._build_verification_prompt(query_text, rule_result)
        
        # 调用LLM
        llm_response = self._call_llm(prompt)
        
        # 解析LLM响应
        llm_annotations = self._parse_llm_response(llm_response)
        
        # 合并规则结果和LLM结果
        final_result = self._merge_results(rule_result, llm_annotations)
        
        return final_result
    
    def _build_verification_prompt(
        self, 
        query_text: str, 
        rule_result: AnnotationResult
    ) -> str:
        """构建LLM验证提示词"""
        
        # 能力维度说明
        capability_descriptions = []
        for cap_key, cap_config in self.meta_capabilities.items():
            capability_descriptions.append(
                f"- {cap_key}: {cap_config['name']} - {cap_config['description']}"
            )
        
        capabilities_text = "\n".join(capability_descriptions)
        
        # 规则识别结果
        rule_caps = ", ".join(rule_result.meta_capabilities)
        
        prompt = f"""你是一个专业的写作任务分析专家。请分析以下写作任务，判断它主要考察哪些写作能力。

**可选的能力维度：**
{capabilities_text}

**写作任务：**
{query_text}

**规则识别的初步结果：**
{rule_caps}

**请你完成以下任务：**
1. 验证规则识别的结果是否准确
2. 补充遗漏的重要能力维度
3. 移除不相关的能力维度
4. 为每个能力维度给出0-1的置信度评分

**输出格式（JSON）：**
```json
{{
    "capabilities": [
        {{
            "name": "capability_key",
            "confidence": 0.9,
            "reason": "简短的理由"
        }}
    ],
    "corrections": {{
        "added": ["新增的能力"],
        "removed": ["移除的能力"],
        "kept": ["保留的能力"]
    }}
}}
```

请只输出JSON，不要其他内容。
"""
        
        return prompt
    
    def _call_llm(self, prompt: str) -> str:
        """
        调用LLM API
        
        Args:
            prompt: 提示词
            
        Returns:
            LLM响应文本
        """
        # TODO: 实现实际的LLM调用
        # 这里可以使用OpenAI API、本地模型等
        
        # 示例：使用OpenAI API
        try:
            from openai import OpenAI
            
            client = OpenAI(api_key=self.api_key)
            
            response = client.chat.completions.create(
                model=self.llm_config['model'],
                messages=[{"role": "user", "content": prompt}],
                temperature=self.llm_config['temperature'],
                max_tokens=self.llm_config['max_tokens']
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"LLM调用失败: {e}")
            return "{}"
    
    def _parse_llm_response(self, response: str) -> List[CapabilityAnnotation]:
        """解析LLM响应"""
        try:
            # 提取JSON
            json_str = response.strip()
            if json_str.startswith("```json"):
                json_str = json_str[7:]
            if json_str.startswith("```"):
                json_str = json_str[3:]
            if json_str.endswith("```"):
                json_str = json_str[:-3]
            json_str = json_str.strip()
            
            data = json.loads(json_str)
            
            annotations = []
            for cap in data.get('capabilities', []):
                annotations.append(CapabilityAnnotation(
                    capability=cap['name'],
                    confidence=cap['confidence'],
                    source="llm",
                    reason=cap.get('reason', '')
                ))
            
            return annotations
            
        except Exception as e:
            logger.error(f"解析LLM响应失败: {e}")
            return []
    
    def _merge_results(
        self, 
        rule_result: AnnotationResult, 
        llm_annotations: List[CapabilityAnnotation]
    ) -> AnnotationResult:
        """合并规则结果和LLM结果"""
        
        # 创建能力字典
        merged_caps = {}
        
        # 先添加规则结果
        for ann in rule_result.annotations:
            merged_caps[ann.capability] = ann
        
        # 用LLM结果更新或添加
        min_confidence = self.llm_config['min_llm_confidence']
        for ann in llm_annotations:
            if ann.confidence >= min_confidence:
                # LLM结果优先级更高
                merged_caps[ann.capability] = ann
        
        # 提取最终能力列表
        final_annotations = list(merged_caps.values())
        final_caps = [ann.capability for ann in final_annotations]
        
        # 更新结果
        rule_result.meta_capabilities = final_caps
        rule_result.annotations = final_annotations
        rule_result.needs_review = False  # LLM已确认
        
        return rule_result


class CapabilityAnnotatorPipeline:
    """完整的标注流水线"""
    
    def __init__(
        self, 
        config_path: str, 
        use_llm: bool = True,
        api_key: Optional[str] = None
    ):
        """
        初始化标注流水线
        
        Args:
            config_path: 配置文件路径
            use_llm: 是否使用LLM验证
            api_key: LLM API密钥
        """
        self.rule_annotator = RuleBasedAnnotator(config_path)
        self.use_llm = use_llm
        
        if use_llm:
            self.llm_verifier = LLMVerifier(config_path, api_key)
        
        logger.info(f"标注流水线初始化完成，LLM验证: {use_llm}")
    
    def annotate_query(self, query: Dict) -> AnnotationResult:
        """
        标注单个Query
        
        Args:
            query: Query字典
            
        Returns:
            AnnotationResult
        """
        try:
            # 阶段1：规则识别
            rule_result = self.rule_annotator.annotate(query)
            
            logger.info(
                f"Query {rule_result.query_id} 规则识别完成: "
                f"{len(rule_result.meta_capabilities)}个能力, "
                f"需要LLM确认: {rule_result.needs_review}"
            )
            
            # 阶段2：LLM确认（如果需要）
            if self.use_llm and rule_result.needs_review:
                final_result = self.llm_verifier.verify_and_correct(query, rule_result)
                logger.info(f"Query {final_result.query_id} LLM确认完成")
                return final_result
            
            return rule_result
        except Exception as e:
            logger.error(f"Query {query.get('index', 'unknown')} 标注失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise
    
    def annotate_batch(
        self, 
        queries: List[Dict],
        save_path: Optional[str] = None
    ) -> List[AnnotationResult]:
        """
        批量标注Query
        
        Args:
            queries: Query列表
            save_path: 保存路径（可选）
            
        Returns:
            AnnotationResult列表
        """
        results = []
        
        for i, query in enumerate(queries):
            try:
                result = self.annotate_query(query)
                results.append(result)
                
                if (i + 1) % 10 == 0:
                    logger.info(f"已完成 {i + 1}/{len(queries)} 个Query的标注")
                    
            except Exception as e:
                logger.error(f"Query {query.get('index')} 标注失败: {e}")
        
        # 保存结果
        if save_path:
            self._save_results(results, save_path)
        
        logger.info(f"批量标注完成，共 {len(results)} 个Query")
        return results
    
    def _save_results(self, results: List[AnnotationResult], save_path: str):
        """保存标注结果"""
        output_data = []
        
        for result in results:
            output_data.append({
                "query_id": result.query_id,
                "meta_capabilities": result.meta_capabilities,
                "domain_tags": result.domain_tags,
                "language_tags": result.language_tags,
                "annotations": [
                    {
                        "capability": ann.capability,
                        "confidence": ann.confidence,
                        "source": ann.source,
                        "reason": ann.reason
                    }
                    for ann in result.annotations
                ],
                "needs_review": result.needs_review,
                "review_reason": result.review_reason
            })
        
        with open(save_path, 'w', encoding='utf-8') as f:
            for item in output_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        logger.info(f"标注结果已保存到: {save_path}")

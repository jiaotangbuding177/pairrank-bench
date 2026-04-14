# Manual Review 榜单表格总结

数据来源：

- `pairrank-bench/data/manual_review/manual_review_leaderboards.json`
- `pairrank-bench/data/manual_review/manual_review_domain_leaderboards.json`

说明：

- 统一采用 `display_score` 作为表格主指标，数值越高表示模型相对表现越强。
- `manual_review_domain_leaderboards.json` 中的 `domain_tags` 与 `domain1` 为同一层级的两套命名方式，下面正文表格统一使用更适合汇报展示的 `domain1` 名称，不再重复列出 `domain_tags`。

## 表1 能力维度总览

| 模型 | 维度冠军数（共9项） | 平均名次 | 平均 display_score |
| --- | ---: | ---: | ---: |
| ecnu-plus | 9 | 1.00 | 72.04 |
| gpt-4o | 0 | 2.33 | -8.47 |
| deepseekr1 | 0 | 2.67 | -7.69 |
| qwen | 0 | 4.00 | -55.88 |

## 表2 九项能力维度详细结果

| 能力维度 | ecnu-plus | gpt-4o | deepseekr1 | qwen | 排名顺序 |
| --- | ---: | ---: | ---: | ---: | --- |
| 内容深度 | 94.43 | -29.05 | 6.56 | -71.94 | ecnu-plus > deepseekr1 > gpt-4o > qwen |
| 领域术语 | 63.17 | 1.00 | -17.40 | -46.78 | ecnu-plus > gpt-4o > deepseekr1 > qwen |
| 事实一致性 | 63.48 | -0.04 | -15.93 | -47.52 | ecnu-plus > gpt-4o > deepseekr1 > qwen |
| 信息密度 | 61.73 | 1.48 | -14.03 | -49.19 | ecnu-plus > gpt-4o > deepseekr1 > qwen |
| 指令遵循 | 92.38 | -28.95 | 3.95 | -67.38 | ecnu-plus > deepseekr1 > gpt-4o > qwen |
| 长程一致性 | 60.54 | 3.62 | -10.66 | -53.50 | ecnu-plus > gpt-4o > deepseekr1 > qwen |
| 材料整合 | 89.13 | -27.31 | 6.37 | -68.19 | ecnu-plus > deepseekr1 > gpt-4o > qwen |
| 语义连贯 | 61.73 | 1.48 | -14.03 | -49.19 | ecnu-plus > gpt-4o > deepseekr1 > qwen |
| 结构稳健性 | 61.73 | 1.48 | -14.03 | -49.19 | ecnu-plus > gpt-4o > deepseekr1 > qwen |

## 表3 一级领域总览

| 模型 | 一级领域冠军数（共6项） | 平均名次 | 平均 display_score |
| --- | ---: | ---: | ---: |
| ecnu-plus | 6 | 1.00 | 65.61 |
| gpt-4o | 0 | 2.33 | -3.70 |
| deepseekr1 | 0 | 2.67 | -9.30 |
| qwen | 0 | 4.00 | -52.61 |

## 表4 六个一级领域详细结果

| 一级领域 | Query数 | ecnu-plus | gpt-4o | deepseekr1 | qwen | 排名顺序 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 学术与工程（Academic & Engineering） | 167 | 53.23 | -9.90 | -16.74 | -26.59 | ecnu-plus > gpt-4o > deepseekr1 > qwen |
| 广告与营销（Advertising & Marketing） | 128 | 67.17 | -8.68 | 2.99 | -61.48 | ecnu-plus > deepseekr1 > gpt-4o > qwen |
| 教育（Education） | 111 | 53.15 | 1.80 | -16.16 | -38.79 | ecnu-plus > gpt-4o > deepseekr1 > qwen |
| 金融与商业（Finance & Business） | 210 | 72.21 | 2.01 | -16.47 | -57.74 | ecnu-plus > gpt-4o > deepseekr1 > qwen |
| 文学与艺术（Literature & Arts） | 183 | 78.32 | -16.41 | 13.53 | -75.44 | ecnu-plus > deepseekr1 > gpt-4o > qwen |
| 政治与法律（Politics & Law） | 201 | 69.56 | 8.98 | -22.94 | -55.60 | ecnu-plus > gpt-4o > deepseekr1 > qwen |

## 表5 二级领域（100类）整体分布

| 模型 | 二级领域冠军数（共100项） | 平均名次 | 平均 display_score | 代表性冠军类别 |
| --- | ---: | ---: | ---: | --- |
| ecnu-plus | 79 | 1.25 | 74.89 | Host Script, Fan Fiction, Sales Letter, Multimedia Script, Product Proposal |
| gpt-4o | 11 | 2.48 | -3.71 | Judgment Document, Legal Awareness Campaign, Business Correspondence, Lesson Plan |
| deepseekr1 | 9 | 2.84 | -11.88 | Poetry, Lyric Writing, Novel Manuscript, Prose |
| qwen | 1 | 3.43 | -59.29 | Evaluation Comments |

## 表6 非 ecnu-plus 的二级领域冠军清单

| 二级领域 | 冠军模型 | 冠军分数 | Query数 |
| --- | --- | ---: | ---: |
| Poetry | deepseekr1 | 171.04 | 9 |
| Lyric Writing | deepseekr1 | 157.31 | 3 |
| Judgment Document | gpt-4o | 137.26 | 7 |
| Legal Awareness Campaign | gpt-4o | 115.09 | 9 |
| Business Correspondence | gpt-4o | 97.03 | 4 |
| Lesson Plan | gpt-4o | 73.68 | 13 |
| Novel Manuscript | deepseekr1 | 70.57 | 11 |
| Defense Plea | gpt-4o | 58.38 | 6 |
| Sales Report | gpt-4o | 56.64 | 7 |
| Prose | deepseekr1 | 54.64 | 11 |
| Slogans | deepseekr1 | 54.52 | 17 |
| Literature Review | deepseekr1 | 50.79 | 12 |
| Tender Document | gpt-4o | 43.19 | 14 |
| Legal Opinion | gpt-4o | 41.56 | 12 |
| Screenplay | gpt-4o | 39.76 | 12 |
| Promotional Copy | deepseekr1 | 39.23 | 6 |
| Travel Guide | deepseekr1 | 36.64 | 13 |
| Promotional Voiceover | deepseekr1 | 33.98 | 13 |
| Evaluation Comments | qwen | 33.15 | 7 |
| Assignment Grading | gpt-4o | 29.61 | 6 |
| Experiments | gpt-4o | 26.27 | 12 |

## 可直接引用的结论表述

| 结论项 | 可直接用于正文/汇报的表述 |
| --- | --- |
| 能力维度层面 | `ecnu-plus` 在9项能力维度上均排名第1，表现出最稳定的综合优势。 |
| 一级领域层面 | 在6个一级领域中，`ecnu-plus` 全部位列第1；`gpt-4o` 与 `deepseekr1` 主要竞争第2名，`qwen` 整体相对靠后。 |
| 二级领域层面 | 在100个二级领域中，`ecnu-plus` 获得79个冠军，显示出最强的跨场景泛化能力；`gpt-4o` 与 `deepseekr1` 分别在11个和9个细分场景取得领先，说明二者在局部任务上仍有明显特长。 |
| 模型特长分布 | `gpt-4o` 的优势细分场景主要集中在法律、公文、商务与教学类任务；`deepseekr1` 的优势细分场景更多集中在诗歌、歌词、小说、散文等文学创作类任务；`qwen` 仅在 `Evaluation Comments` 这一类任务中排名第1。 |


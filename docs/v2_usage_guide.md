# PairRank-Bench v2 Usage Guide

## Core Principles

- Use the WritingBench raw benchmark queries as the text source.
- Use the annotated v2 query file as the capability/domain metadata source.
- Use only the 9 meta capability dimensions.
- Use bidirectional critic judgments for every match.
- Use weighted Bradley-Terry / am-MLE batch solving for ranking.
- Do not use online Elo updates.

## Data Files

- Annotated query file: `data/queries/benchmark_all_annotated.jsonl`
- Raw query source: `../WritingBench-main/benchmark_query/benchmark_all.jsonl`
- Taxonomy: `config/capability_taxonomy.yaml`
- Evaluation model registry: `config/models.yaml`
- Critic runtime config: `config/critic.yaml`

## Critic

- Default critic repo: `AQuarterMile/WritingBench-Critic-Model-Qwen-7B`
- Source page: `https://huggingface.co/AQuarterMile/WritingBench-Critic-Model-Qwen-7B/tree/main`
- Runtime mode: `transformers`
- Quantization: `4bit`

`V2Evaluator` can accept:
- a local critic path
- a Hugging Face repo id
- a Hugging Face model page URL

If omitted, it uses `config/critic.yaml`.

## Evaluation Models

The evaluation model list is managed centrally in `config/models.yaml`.

Current providers:
- `ecnu_openapi` -> `https://chat.ecnu.edu.cn/open/api/v1`
- `gpt4o_openapi` -> `https://api.mjdjourney.cn/v1`
- `qwen_openapi` -> `https://dashscope.aliyuncs.com/compatible-mode/v1`

Current enabled models:
- `ecnu-plus`
- `gpt-4o`
- `qwen`

To print the currently enabled model list:

```bash
python manage_models.py
```

## Main Pipeline

1. Load annotated queries with `QueryManager`.
2. Join raw query text from WritingBench by `query_id`.
3. Register models in `MLEEngine`.
4. Generate `R_A` and `R_B`.
5. Run `(Q, A, B)` and `(Q, B, A)` with `CriticEvaluator`.
6. If inconsistent or high entropy, record a tie.
7. Otherwise record the winner and distribute the match to all active dimensions.
8. Solve rankings from `dimension_match_records` with `MLEEngine`.

## Key Modules

- `src/query_manager.py`: v2 query protocol loader
- `src/match_executor.py`: bidirectional critic execution
- `src/match_storage.py`: match persistence and multi-dimension distribution
- `src/mle_engine.py`: model registry and per-dimension MLE solving
- `src/model_registry.py`: evaluation model registry
- `src/leaderboard_generator.py`: MLE-only leaderboards
- `run_v2_full_evaluation.py`: high-level orchestration entry
- `manage_models.py`: print enabled evaluation models

## Ranking Output

- `beta_score` is the primary ranking value.
- `display_score` is only a scaled presentation of beta.
- No leaderboard should treat `display_score` as Elo.

## Mini Test

Run:

```bash
python mini_test.py
```

This script:
- loads the first 10 annotated queries
- loads the enabled evaluation models from `config/models.yaml`
- runs bidirectional critic comparisons for those models
- stores multi-dimension match history
- solves the `semantic_coherence` leaderboard via MLE

## Simple Smoke Test

If you want to run the full evaluation pipeline on only the first 10 queries,
use:

```bash
python smoke_test_pipeline.py --query-limit 10
```

This script:
- loads the first 10 annotated queries
- loads all enabled evaluation models from `config/models.yaml`
- generates responses through the provider API
- runs bidirectional critic judgment for each match
- persists full match history and multi-dimension records
- solves MLE leaderboards for every dimension activated by those 10 queries

Useful options:

```bash
python smoke_test_pipeline.py --query-limit 10 --preferred-dimension semantic_coherence
python smoke_test_pipeline.py --query-limit 10 --db-path data/database/pairrank_smoke_test.db
```

## Manual Review For Tie Matches

All tie matches can be queued for human adjudication and then written back into
the same match history used by the MLE solver.

Export pending tie cases:

```bash
python manual_review_workflow.py export --db-path data/database/pairrank_position_v2.db --output data/manual_review/pending_tie_reviews.jsonl
```

Fill `manual_winner` with `A`, `B`, or the concrete model name, then import:

```bash
python manual_review_workflow.py import --db-path data/database/pairrank_position_v2.db --input data/manual_review/pending_tie_reviews.jsonl --solve --leaderboard-output data/manual_review/manual_review_leaderboards.json --domain-leaderboard-output data/manual_review/manual_review_domain_leaderboards.json
```

After import:
- `manual_review_queue` stores the human decision
- `matches` is updated to the manual final result
- `dimension_match_records` is rewritten into usable MLE observations
- leaderboards can be regenerated directly from the same database
- `manual_review_domain_leaderboards.json` stores domain-scoped rankings grouped by `domain_tags`, `domain1`, and `domain2`
- each label includes `query_count`, `usable_query_count`, `record_count`, `has_data`, `overall`, and `by_dimension`

To regenerate leaderboards later from an existing database without re-importing:

```bash
python manual_review_workflow.py solve --db-path data/database/pairrank_position_v2.db --leaderboard-output data/manual_review/manual_review_leaderboards.json --domain-leaderboard-output data/manual_review/manual_review_domain_leaderboards.json
```

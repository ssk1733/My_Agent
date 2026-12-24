# My_Agent

My_Agent 使用 分子图反应模板分类器 和 结构感知前体序列预测器 预测候选前体，通过 MCTS* 和 AND/OR 搜索树构建逆合成路线。规划工具还提供候选融合、候选验证、反应目录查询、搜索记忆和局部修复。

目录与模型路径见 [项目布局](docs/PROJECT_LAYOUT.md)。

## 快速检查

```bash
cd /root/My_Agent
conda run --no-capture-output -n retro_planner_env python benchmarks/evaluate_paroutes_route_search.py --help
```

## PaRoutes 测试示例

```bash
conda run --no-capture-output -n retro_planner_env python benchmarks/evaluate_paroutes_route_search.py \
  --datasets n1 n5 \
  --data-root /root/1/enzretro/enzretro-master/my_data/PaRoutes_multistep_test \
  --output-dir results/paroutes --iterations 10 --max-depth 10 --expansion-topk 20 --gpu 0 \
  --database --database-path data/runtime/enzyme_retro.db
```

规划接口为 `route_planner.planner_api.RetrosynthesisPlanner`。选择库存和单步预测器后调用 `initialize_search()`，再用 `plan_route()` 规划。`get_planning_tools().tools` 列出可调用的工具。结构感知前体序列预测器在独立的 `structure_sequence_env` 环境中推理。

两个单步预测器的配置名为 `graph_template_models.uspto_full` 和
`structure_sequence_models.biochemical_precursors`。可通过 `predict_precursors_with_structure_sequence`
直接调用结构感知序列预测器。

## PaRoutes 严格参考路线评估

使用 `n1.references.jsonl` 和 `n5.references.jsonl`，每组 500 条路线。以下设置启用两个预测器的融合、反应库、在线记忆、局部修复及基础候选验证。每一步须命中参考前体才能继续，最终指标读取各组 `summary.json` 中的 `route_top1`、`route_top3`、`route_top5` 和 `route_top10`。

```bash
cd /root/My_Agent
conda run --no-capture-output -n retro_planner_env python benchmarks/evaluate_paroutes_reference_ranking.py \
  --splits n1 n5 --conditions db_memory_repair --improved \
  --data-root /root/1/enzretro/enzretro-master/my_data/PaRoutes_multistep_test \
  --database-path data/runtime/enzyme_retro.db --database-top-k 20 \
  --candidate-beam-width 50 --repair-max-top-k 50 \
  --repair-rank-scale 1.0 --repair-retry-growth 1.5 \
  --repair-min-increment 2 --repair-max-attempts 1 \
  --fusion-beam-width 50 --fusion-method noisy_or --top1-safe-tie-epsilon 1e-6 \
  --sequence-augmentation 10 --sequence-beam-size 50 --sequence-max-top-k 50 \
  --sequence-request-timeout 600 --validation-mode basic --gpu 0 \
  --output-dir results/paroutes_strict_full_recheck --fresh
```

序列预测器会先批量预取参考路线上的分子，再逐条写入评估结果。复现整套实验时使用上面的分组顺序、完整输入与新的输出目录。

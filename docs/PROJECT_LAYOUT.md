# My_Agent 项目布局

从项目根目录运行基准或训练脚本。模型数据和检查点使用原有格式。

| 路径 | 职责 |
| --- | --- |
| `route_planner/planner_api.py` | 规划接口与 Notebook 界面 |
| `route_planner/search/mcts_star/` | MCTS* 搜索、AND/OR 树及求解路线表示 |
| `route_planner/runtime/` | 加载库存、构建预测器、解析参数 |
| `route_planner/planning_tools/` | 工具注册、融合、验证、搜索记忆及局部修复 |
| `route_planner/reaction_catalog/` | SQLite 反应目录、索引和化学比较 |
| `route_planner/rendering/` | 绘制分子图与路线图 |
| `configs/planner/route_planning.yaml` | 规划器默认配置 |
| `models/backbones/` | 分子图反应模板分类器 等预测模型及检查点 |
| `models/structure_sequence/` | 结构感知前体序列预测器 实现和检查点 |
| `models/search_guidance/` | 参考回放的排序与修复检查点，以及多步搜索的动作排序检查点 |
| `data/stocks/`、`data/runtime/` | 库存和运行时数据库 |
| `benchmarks/`、`scripts/` | 评估、训练、消融实验和 结构感知前体序列预测器 子进程入口 |

## 模型和数据路径

- 分子图反应模板分类器 权重为 `models/backbones/graph_template_predictor/graph_template_predictor/model/train_all_model/`。
- 结构感知前体序列预测器 权重为 `models/structure_sequence/structure_aware_transformer/checkpoints/biochemical_precursors/`。
- 路线代价模型为 `models/structure_sequence/value_guided_search/saved_model/biochemical_route_cost.pt`。
- 本地反应数据库为 `data/runtime/enzyme_retro.db`。
- ZINC 库存为 `data/stocks/zinc_stock_2021_10_3_canonical_smiles_total_10312151_add_8546.csv`。

## 安装与入口

`bootstrap_planner_environment.sh` 安装环境和模型资产，`install_planner_packages.sh` 安装 Python 包。评估脚本位于 benchmarks/。

工具注册对外公开 `plan_synthesis_route`、`predict_precursors`、`fuse_precursor_predictions`、`predict_precursors_with_structure_sequence`、`validate_precursor_candidates`、`check_stock_membership`、`estimate_search_cost`、`resolve_search_profile`、`query_search_history`、`lookup_reaction_precursors` 和 `calculate_repair_width`。注册运行记录后可另用 `recall_tool_observation`、`record_tool_observation` 和 `summarize_tool_outcomes`，其中汇总工具需要提供历史任务 ID。

需要自定义默认搜索记忆库时，可设置 MY_AGENT_MEMORY_PATH，或在规划配置中指定 memory_path。

`benchmarks/evaluate_paroutes_reference_replay.py` 从 `models/search_guidance/reference_steps/`
加载各数据集的训练式记忆和参考步修复检查点。使用 `--checkpoint-root` 可指定重新训练的产物目录。
多步搜索的 `--local-repair-checkpoint` 可指向 `models/search_guidance/search_actions/` 中对应数据集的动作排序检查点。

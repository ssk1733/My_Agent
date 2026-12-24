import argparse
import os
import torch
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKBONE_ROOT = PROJECT_ROOT / "models" / "backbones"

parser = argparse.ArgumentParser()


parser.add_argument('--gpu', type=int, default=-1)


parser.add_argument('--seed', type=int, default=1234)


parser.add_argument('--test_routes',
                    default='dataset/routes_possible_test_hard.pkl')
parser.add_argument('--starting_molecules',
                    default=str(PROJECT_ROOT / "data" / "stocks" / "zinc_stock_2021_10_3_canonical_smiles_total_10312151_add_8546.csv"))


parser.add_argument('--value_root', default='merge_data_path')
parser.add_argument(
    '--value_train', default='value_data_dic_142400_train_convert.pkl')
parser.add_argument(
    '--value_val', default='value_data_dic_142400_val_convert.pkl')


parser.add_argument('--iterations', type=int, default=500)
parser.add_argument('--expansion_topk', type=int, default=50)
parser.add_argument('--exclude_target', action='store_true')
parser.add_argument('--keep_search', action='store_true')
parser.add_argument('--viz', action='store_true')
parser.add_argument('--viz_dir', default='viz')
parser.add_argument('--output_name', type=str, default='plan')
parser.add_argument('--search_strategy', type=str,
                    default='DFS', help='DFS, MCTS, MCTS_STAR')


parser.add_argument('--fp_dim', type=int, default=2048)
parser.add_argument('--n_layers', type=int, default=1)
parser.add_argument('--latent_dim', type=int, default=128)
parser.add_argument('--mlp_model_dump', type=str,
                    default=str(BACKBONE_ROOT / "mlp_retrosyn/mlp_retrosyn/model/saved_rollout_state_1_2048_2021-10-07_00_24_16.ckpt"))
parser.add_argument('--mlp_templates', type=str,
                    default=str(BACKBONE_ROOT / "single_step_datasets/train_test_dataset/train_val_template_rules_1.dat"))


parser.add_argument('--use_graph_single', action='store_true')
parser.add_argument('--graph_checkpoint_path', type=str,
                    default=str(BACKBONE_ROOT / "graph_template_predictor/graph_template_predictor/model/train_all_model/uspto_full_graph_template_classifier.ckpt"))
parser.add_argument('--graph_template_data_dir', type=str,
                    default=str(BACKBONE_ROOT / "graph_template_predictor/graph_template_predictor/data/raw"))


parser.add_argument('--n_epochs', type=int, default=1)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--value_fn_n_epochs', type=int, default=100)
parser.add_argument('--value_fn_save_epoch_int', type=int, default=10)
parser.add_argument('--value_fn_save_folder',
                    default='value_function/save_model')


parser.add_argument('--use_value_fn', action='store_true')
parser.add_argument('--value_model', default='best_epoch_final_4.pt')
parser.add_argument('--test_file', default='',
                    help='CSV path for target molecules.')
parser.add_argument('--result_folder', default='results')


parser.add_argument('--use_depth_value_fn', action='store_true')
parser.add_argument('--depth_output_dim', type=int, default=10)


parser.add_argument('--use_filter', action='store_true')
parser.add_argument(
    '--filter_path', default=str(BACKBONE_ROOT / "rxn_filter/rxn_filter/model/filter_train_data_random_gen_aizynth_filter_dataset_2021-12-22_12h-15m-45s.pkl"))
parser.add_argument('--keep_score', action='store_true')

args = parser.parse_args()


os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

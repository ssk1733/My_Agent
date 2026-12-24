#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import unicode_literals
import os
import sys
if os.path.dirname(__file__) not in sys.path:
    sys.path.append(os.path.dirname(__file__))

from structure_aware_transformer.data_utils.generate_edge_index import get_single_edge_index
from structure_aware_transformer.data_utils.src_aug_res_rerank import \
    atom_map_src_smi, atom_mapped_src_aug, compute_rank_rerank, smi_tokenizer, canonicalize_smiles

from onmt.utils.logging import init_logger

from onmt.translate.translator import build_translator

import onmt.opts as opts
from onmt.utils.parse import ArgumentParser
import numpy as np


def _get_parser():
    parser = ArgumentParser(description='translate.py')

    opts.config_opts(parser)
    opts.translate_opts(parser)
    return parser

def build_structure_aware_translator(model_path,  beam, expansion_topk, device_bool):
    parser = _get_parser()
    opt = parser.parse_args()

    if isinstance(model_path, str):
        model_path = [model_path]
    opt.models = model_path
    opt.gpu = device_bool-1




    opt.beam = beam
    opt.n_best = beam

    opt.expansion_topk = expansion_topk
    opt.multi_step = True
    ArgumentParser.validate_translate_opts(opt)
    translator = build_translator(opt, report_score=True)
    return translator, opt

def translate_precursor_candidates(src, translator, opt):


    if isinstance(src, str):
        src = smi_tokenizer(src.strip().replace(' ', ''))

    src_aug_time = 10
    if src_aug_time > 1:

        mapped_src_smi = atom_map_src_smi(src)

        auged_src_lst, _ = atom_mapped_src_aug(mapped_src_smi, src_aug_time)

        opt.src = auged_src_lst
    else:
        opt.src = [src]

    src_shards = opt.src
    edge_index_shards = [get_single_edge_index(smi) for smi in opt.src]
    all_scores, all_predictions = translator.translate(
        src=src_shards,
        tgt=None,
        src_dir=opt.src_dir,
        batch_size=opt.batch_size,
        attn_debug=opt.attn_debug,
        edge_index=edge_index_shards,
    )

    if src_aug_time > 1:
        all_predictions_cano = [[canonicalize_smiles(smi) for smi in all_predictions[i]] for i in range(len(all_predictions))]

        rank_pred, rank_score = compute_rank_rerank(all_predictions_cano, opt.expansion_topk)
        cano_preds = rank_pred

        scores_cano = list(np.exp(rank_score))
        sum_scores = sum(scores_cano)
        cano_scores = [score / sum_scores for score in scores_cano]


    else:
        all_scores = all_scores[0]
        all_predictions = all_predictions[0]

        all_predictions_cano = [canonicalize_smiles(smi) for smi in all_predictions]
        scores = [float(each) for each in all_scores]
        all_scores_cano = list(np.exp(scores))

        filter_preds = []
        filter_scores = []
        for pred_smi, pred_score in zip(all_predictions_cano, all_scores_cano):
            if pred_smi != '' and pred_smi not in filter_preds:
                filter_preds.append(pred_smi)
                filter_scores.append(pred_score)

        cano_preds = filter_preds[:opt.expansion_topk]
        sum_scores = sum(filter_scores)
        cano_scores = [score / sum_scores for score in filter_scores][:opt.expansion_topk]


    res_dict = {}
    res_dict['reactants'] = cano_preds
    res_dict['scores'] = cano_scores
    templates = []
    res_dict['templates'] = [None for _ in range(len(res_dict['scores']))]
    res_dict['retrieved'] = [False for _ in range(len(res_dict['scores']))]

    return res_dict

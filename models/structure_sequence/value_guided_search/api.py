import torch
import pandas as pd
import os
from value_guided_search.common import prepare_starting_molecules, \
     prepare_molstar_planner, smiles_to_fp
from value_guided_search.model import ValueMLP
from value_guided_search.utils import setup_logger
from value_guided_search.retriever import Retriever, neutralize_atoms, kegg_search, pathRetriever,\
                    run_retriever_only, predict_with_reaction_retrieval, predict_with_path_retrieval, predict_with_combined_retrieval

from rdkit import Chem
import random

class ValueGuidedRetrosynthesisPlanner:
    root_dir_path = os.path.dirname(os.path.dirname(__file__))
    def __init__(self,
                 cuda=True,
                 beam_size=10,
                 iterations=500,
                 expansion_topk=10,
                 use_value_fn=True,
                 starting_molecules=f'{root_dir_path}/data/building_block.csv',
                 value_model=f'{os.path.dirname(__file__)}/saved_model/biochemical_route_cost.pt',
                 model_type='ensemble',
                 model_path=None,
                 retrieval_db=f'{root_dir_path}/data/train_canonicalized.txt',
                 path_retrieval_db=f'{root_dir_path}/data/pathways.pickle',
                 kegg_mol_db=f'{root_dir_path}/data/kegg_neutral_iso_smi.csv',
                 route_topk=10,
                 retrieval=True,
                 path_retrieval=True,
                 seed=3435):

        setup_logger()

        if cuda and torch.cuda.is_available():
            device = torch.device('cuda')
            device_bool = True
        else:
            device = torch.device('cpu')
            device_bool = False
        random.seed(seed)
        torch.manual_seed(seed)

        starting_mols = prepare_starting_molecules(starting_molecules)

        self.path_retrieve_token = None
        self.kegg_mol_db = None
        self.path_retrieval_db = None

        if model_path is not None:
            sequence_model_path = model_path
        else:
            sequence_model_path = os.path.join(self.root_dir_path, 'structure_aware_transformer', 'checkpoints', 'biochemical_precursors', 'biochemical_precursor_transformer.pt')


        if model_type == 'AugTransformer':
            from AugTransformer.precursor_translation import prepare_onmt_translator, run_onmt_translate

            onmt_model_path = '/home/zhangmeng/OpenNMT-py-0.9.1/experiments/final_biochem_npl_clean_20xaug_Cano/model_best_ppl_step_155000.pt'
            translator, opt = prepare_onmt_translator(onmt_model_path,  beam_size, expansion_topk, device)
            print(onmt_model_path)
            expansion_handler = lambda x: run_onmt_translate(x, translator, opt)

        elif model_type == 'Chemformer':
            from Chemformer.precursor_translation import prepare_MolBART_translator, run_MolBART_translate

            MolBART_model_path = '/data/zhangmeng/Chemformer-main/tb_logs/backward_prediction/version_2/checkpoints/epoch=199-step=137799.ckpt'
            load_model, tokeniser, args = prepare_MolBART_translator(MolBART_model_path, beam_size, expansion_topk, device)
            expansion_handler = lambda x: run_MolBART_translate(x, load_model, tokeniser, args)

        elif model_type == 'GTA':
            from GTA.precursor_translation import prepare_GTA_translator, run_GTA_translate

            model_path = '/data/zhangmeng/GTA-master/experiments/sdd_biochem_npl/models/model_step_160000.pt'
            translator, opt = prepare_GTA_translator(model_path,  beam_size, expansion_topk, device)
            expansion_handler = lambda x: run_GTA_translate(x, translator, opt)

        elif model_type == 'megan':
            from megan.translate import prepare_megan, run_megan
            model_path = model_path or os.path.join(self.root_dir_path, 'megan', 'model_megan', 'saved_models', 'biochem_model_best.pt')
            model_megan, action_vocab, base_action_masks = prepare_megan(cuda,
                                                                         path=model_path)
            expansion_handler = lambda x: run_megan(model_megan, action_vocab, base_action_masks, x)

        elif model_type == 'TTWTransformer':
            from TTWTransformer.precursor_translation import prepare_TTWTransformer_translator, \
                run_TTWTransformer_translate

            model_path = '/data/zhangmeng/tied-twoway-transformer-main/onmt-runs/sdd_biochem_npl_clean/model_step_70000.pt'
            translator_x2y, opt = prepare_TTWTransformer_translator(model_path, beam_size, expansion_topk, device)
            translator_y2x, opt = prepare_TTWTransformer_translator(model_path, beam_size, expansion_topk, device)
            expansion_handler = lambda x: run_TTWTransformer_translate(x, translator_x2y, translator_y2x, opt)


        elif model_type == 'structure_aware_transformer':
            from structure_aware_transformer.precursor_translation import build_structure_aware_translator, translate_precursor_candidates
            translator, opt = build_structure_aware_translator(sequence_model_path,  beam_size, expansion_topk, device_bool)
            expansion_handler = lambda x: translate_precursor_candidates(x, translator, opt)


        elif model_type == "retriever_only":
            print('retriever_only')
            self.path_retrieve_token = 'keggpath'
            self.kegg_mol_db = pd.read_csv(kegg_mol_db)
            self.path_retrieval_db = pd.read_pickle(path_retrieval_db)

            starting_mols.add(self.path_retrieve_token)
            path_retriever = pathRetriever(kegg_mol_db, path_retrieval_db, self.path_retrieve_token)
            retriever = Retriever(retrieval_db)
            expansion_handler = lambda x: run_retriever_only(x, path_retriever, retriever)

        elif path_retrieval and retrieval:
            print('path_retrieval and retrieval')
            self.path_retrieve_token = 'keggpath'
            self.kegg_mol_db = pd.read_csv(kegg_mol_db)
            self.path_retrieval_db = pd.read_pickle(path_retrieval_db)

            from structure_aware_transformer.precursor_translation import build_structure_aware_translator
            translator, opt = build_structure_aware_translator(sequence_model_path, beam_size, expansion_topk, device_bool)

            starting_mols.add(self.path_retrieve_token)
            path_retriever = pathRetriever(kegg_mol_db, path_retrieval_db, self.path_retrieve_token)
            retriever = Retriever(retrieval_db)
            expansion_handler = lambda x: predict_with_combined_retrieval(x, path_retriever, retriever, translator, opt)


        elif path_retrieval and not retrieval:
            print('path_retrieval and not retrieval')
            self.path_retrieve_token = 'keggpath'
            self.kegg_mol_db = pd.read_csv(kegg_mol_db)
            self.path_retrieval_db = pd.read_pickle(path_retrieval_db)

            from structure_aware_transformer.precursor_translation import build_structure_aware_translator
            translator, opt = build_structure_aware_translator(sequence_model_path, beam_size, expansion_topk, device_bool)

            starting_mols.add(self.path_retrieve_token)
            path_retriever = pathRetriever(kegg_mol_db, path_retrieval_db, self.path_retrieve_token)
            expansion_handler = lambda x: predict_with_path_retrieval(x, path_retriever, translator, opt)

        elif not path_retrieval and retrieval:
            print('not path_retrieval and retrieval')
            from structure_aware_transformer.precursor_translation import build_structure_aware_translator
            translator, opt = build_structure_aware_translator(sequence_model_path, beam_size, expansion_topk, device_bool)

            retriever = Retriever(retrieval_db)
            expansion_handler = lambda x: predict_with_reaction_retrieval(x, retriever, translator, opt)

        else:
            from structure_aware_transformer.precursor_translation import build_structure_aware_translator, translate_precursor_candidates
            translator, opt = build_structure_aware_translator(sequence_model_path, beam_size, expansion_topk, device_bool)
            expansion_handler = lambda x: translate_precursor_candidates(x, translator, opt)



        self.top_k = route_topk

        if use_value_fn:
            model = ValueMLP(
                n_layers=1,
                fp_dim=2048,
                latent_dim=128,
                dropout_rate=0.1,
                device=device
            ).to(device)
            model.load_state_dict(torch.load(value_model, map_location=device))
            model.eval()

            def value_fn(mol, retrieved):
                if retrieved: return 0.

                fp = smiles_to_fp(mol, fp_dim=2048).reshape(1, -1)
                fp = torch.FloatTensor(fp).to(device)
                v = model(fp).item()
                return v
        else:
            value_fn = lambda x, r: 0.

        self.plan_handle = prepare_molstar_planner(
            expansion_handler=expansion_handler,
            value_fn=value_fn,
            starting_mols=starting_mols,
            iterations=iterations
        )

    def __keggpath_find(self,routes,token,mol_db,path_db,top_k):
        print(routes)
        modi_list = []
        for route in routes[:top_k]:
            r = route.split(">")
            token_position = [i for i,j in enumerate(r) if token in j]
            for pos in token_position:
                cid, _ = kegg_search(neutralize_atoms(r[pos-2].split("|")[-1]),mol_db)
                target_maps = path_db["Map"][path_db['Pathways'].apply(lambda x: any(cid in sublist for sublist in x))].to_list()
                map = target_maps[0]
                r[pos] = r[pos].replace(token,f'{token}=kegg.jp/pathway/{map}+{cid}')
                if target_maps == []:
                    modi_list.append(route)

            modi_route = '>'.join(r)
            modi_list.append(modi_route)
        print(modi_list)
        return modi_list

    def _single_plan_handle(self, plan_handle, target_mol_in):
        try:
            target_mol = Chem.MolToSmiles(Chem.MolFromSmiles(target_mol_in))
            succ, msg = plan_handle(target_mol)
            if succ:
                routes_list = []
                for route in msg:
                    routes_list.append(route.serialize())
                if self.path_retrieve_token != None:
                    routes_list = self.__keggpath_find(routes_list,self.path_retrieve_token,self.kegg_mol_db,self.path_retrieval_db,self.top_k)
                return succ, routes_list[:self.top_k]

            elif target_mol != Chem.MolToSmiles(Chem.MolFromSmiles(target_mol), isomericSmiles=False):
                no_stereo_target_mol = Chem.MolToSmiles(Chem.MolFromSmiles(target_mol), isomericSmiles=False)
                succ, msg = plan_handle(no_stereo_target_mol)
                if succ:
                    routes_list = []
                    for route in msg:
                        routes_list.append(route.serialize())
                    modified_routes_list = []
                    for route_seq in routes_list:
                        modified_route = route_seq.replace(no_stereo_target_mol+'>', target_mol+'>')
                        modified_routes_list.append(modified_route)
                    if self.path_retrieve_token != None:
                        modified_routes_list = self.__keggpath_find(modified_routes_list,self.path_retrieve_token,self.kegg_mol_db,self.path_retrieval_db,self.top_k)
                    return succ, modified_routes_list[:self.top_k]
                else:
                    return succ, None

            else:
                return succ, None
        except:
            print(f'invalid smiles:{target_mol_in}')
            return False, None

    def plan(self, target_mol_in):
        succ, routes_list = self._single_plan_handle(self.plan_handle, target_mol_in)
        if succ:
            print(routes_list)
        return routes_list
import csv
import os
from queue import Queue
import random
import signal
from collections import OrderedDict
import numpy as np
import pandas as pd

from rdkit import Chem
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_curve, precision_score, recall_score, \
    f1_score, auc
import torch

class timeout:
    """
    Function for counting time. If a process takes too long to finish, it will be exited by this function.
    """

    def __init__(self, seconds=1, error_message='Timeout'):
        self.seconds = seconds

        self.error_message = error_message

    def handle_timeout(self, signum, frame):
        raise TimeoutError(self.error_message)

    def __enter__(self):
        signal.signal(signal.SIGALRM, self.handle_timeout)
        signal.alarm(self.seconds)

    def __exit__(self, type, value, traceback):
        signal.alarm(0)


def canonicalize_smiles(smi, clear_map=True):
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        if clear_map:
            [atom.ClearProp('molAtomMapNumber') for atom in mol.GetAtoms() if atom.HasProp('molAtomMapNumber')]
        return Chem.MolToSmiles(mol)
    else:
        return ''

def split_reaction_participants(rxn_smiles):
    if '>' not in rxn_smiles:
        return ''
    else:
        try:
            reactants, _, products = rxn_smiles.split('>')
        except:
            return ''
        
        reactants = canonicalize_smiles(reactants)
        products = canonicalize_smiles(products)
        if '' in [reactants, products]:
            return ''
        else:
            return f'{reactants}>>{products}'
        
        
        
    
def max_reaction_depth(node):
    if node['type'] == 'reaction':

        max_depth = 1
        if 'children' in node:
            children_depths = [max_reaction_depth(child) for child in node['children']]
            if children_depths:
                max_depth += max(children_depths)
        return max_depth
    elif 'children' in node:

        return max(max_reaction_depth(child) for child in node['children'])
    else:

        return 0

def open_csv_writer(output_name, header):

    fout = open(output_name, 'w')
    writer = csv.writer(fout)
    writer.writerow(header)
    return fout, writer

def binary_metrics(y_true, y_score, y_pred=None, threshod=0.5):
    auc_score = roc_auc_score(y_true, y_score)
    if y_pred is None: y_pred = (y_score >= threshod).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prauc = auc(precision_recall_curve(y_true, y_score)[1], precision_recall_curve(y_true, y_score)[0])
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    d = {'auc': auc_score, 'prauc': prauc, 'acc': acc, 'precision': precision, 'recall': recall, 'f1': f1}
    return d

def multiclass_metrics(y_true, y_pred=None):
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    d = {'acc': acc, 'precision': precision, 'recall': recall, 'f1': f1}
    return d


def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def predict_condition_for_dict_route(predictor, dict_route, topk=10):
    rxn2condition_dict = OrderedDict()
    node_queue = Queue()
    node_queue.put(dict_route)
    while not node_queue.empty():
        mol_node = node_queue.get()
        assert mol_node['type'] == 'mol'
        if 'children' not in mol_node: continue
        assert len(mol_node['children']) == 1
        reaction_node = mol_node['children'][0]
        reactants = []
        for c_mol_node in reaction_node['children']:
            reactants.append(c_mol_node['smiles'])
            node_queue.put(c_mol_node)
        reactants = '.'.join(reactants)
        rxn_smiles = '{}>>{}'.format(reactants, mol_node['smiles'])
        if predictor.model_name =='rcr':
            context_combos, context_combo_scores = predictor(rxn_smiles, topk, return_scores=True)
            condition_df = pd.DataFrame(context_combos)
            condition_df.columns = ['Temperature', 'Solvent', 'Reagent', 'Catalyst', 'null1', 'null2']
            condition_df['Score'] = [f"{num:.4f}" for num in context_combo_scores]
        elif predictor.model_name =='parrot':
            condition_df = predictor(rxn_smiles, topk, return_scores=True)
        rxn2condition_dict[rxn_smiles] = condition_df.round(2)
    return rxn2condition_dict


def convert_route_format(data):
    """
    Convert JSON from the first format to the second format.

    Args:
        data (dict): Input JSON data in the first format.

    Returns:
        dict: Converted JSON data in the second format.
    """
    def parse_children(node):

        new_children = []
        for child in node.get("children", []):
            if child["type"] == "reaction":
                reaction_node = {
                    "plausibility": 0.0,
                    "template_score": 0.0,
                    "num_examples": 0,
                    "necessary_reagent": "",
                    "is_reaction": True,
                    "children": [],
                    "smiles": child["rxn_smiles"]
                }
                reaction_node["children"].extend(parse_children(child))
                new_children.append(reaction_node)
            elif child["type"] == "mol":
                mol_node = {
                    "smiles": child["smiles"],
                    "as_reactant": 0,
                    "as_product": 0,
                    "is_chemical": True,
                    "children": []
                }
                new_children.append(mol_node)
        return new_children


    root = {
        "smiles": data["smiles"],
        "as_reactant": 0,
        "as_product": 0,
        "is_chemical": True,
        "children": []
    }

    root["children"] = parse_children(data)

    return root



def load_normalized_routes(synth_route_json_path):
    with open(synth_route_json_path, 'r') as f:
        dict_routes = json.load(f)
    
    routes_for_ranking = {
        'trees':[convert_route_format(route) for route in dict_routes]
        }
    return routes_for_ranking

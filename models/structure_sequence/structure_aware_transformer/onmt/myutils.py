import re
import numpy as np

import rdkit
from rdkit import Chem
from rdkit import RDConfig
from rdkit.Chem import ChemicalFeatures
import os 
import torch
import time


import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import multiprocessing
import shutil
import torch.utils.data as data

ATOMS = ['C', 'Si','F','I','Sn','N','P','Cl','B','Se','S','O','Br']


EMB_ATOMS = ['Si', 'S', 'C', 'O', 'Se', 'P', 'F', 'Br', 'I', 'B', 'Cl', 'Sn', 'N','c','n','o','s','p']
def extend_atoms_in_smiles(smiles):
    patterns = ['B r', 'C l', 'S i']
    t_patterns = ['Br', 'Cl', 'Si']
    for i in range(len(patterns)):
        smiles = smiles.replace(patterns[i], t_patterns[i])
    return smiles

def get_atoms(smiles):
    atoms = []
    smiles = smiles.strip().split(' ')
    for i in range(len(smiles)):
        if smiles[i] in ATOMS:
            atoms.append(smiles[i])
    return atoms


def rawsmiles2graph(smiles):

        m = Chem.MolFromSmiles(smiles)
        g = nx.Graph()

        fdef_name = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
        factory = ChemicalFeatures.BuildFeatureFactory(fdef_name)
        feats = factory.GetFeaturesForMol(m)


        for i in range(0, m.GetNumAtoms()):
            atom_i = m.GetAtomWithIdx(i)

            g.add_node(i, a_type=atom_i.GetSymbol(), a_num=atom_i.GetAtomicNum(), acceptor=0, donor=0,
            aromatic=atom_i.GetIsAromatic(), hybridization=atom_i.GetHybridization(),
            num_h=atom_i.GetTotalNumHs())
            

        for i in range(0, len(feats)):
            if feats[i].GetFamily() == 'Donor':
                node_list = feats[i].GetAtomIds()
                for i in node_list:
                    g.nodes[i]['donor'] = 1
            elif feats[i].GetFamily() == 'Acceptor':
                node_list = feats[i].GetAtomIds()
                for i in node_list:
                    g.nodes[i]['acceptor'] = 1


        for i in range(0, m.GetNumAtoms()):
            for j in range(0, m.GetNumAtoms()):
                e_ij = m.GetBondBetweenAtoms(i, j)
                if e_ij is not None:
                    g.add_edge(i, j, b_type=e_ij.GetBondType())
                else:

                    g.add_edge(i, j, b_type=None,)

        return g



def extract_graph_feature(g, hydrogen = True):

    h = []
    for n, d in list(g.nodes()(data=True)):
        is_atom = True
        try:
            a = d['a_type']
        except:
            is_atom = False
        if is_atom:
            h_t = []

            h_t += [int(d['a_type'] == x) for x in ATOMS]

            h_t.append(d['a_num'])

            h_t.append(d['acceptor'])

            h_t.append(d['donor'])

            h_t.append(int(d['aromatic']))

            h_t += [int(d['hybridization'] == x) for x in [rdkit.Chem.rdchem.HybridizationType.SP, rdkit.Chem.rdchem.HybridizationType.SP2, rdkit.Chem.rdchem.HybridizationType.SP3]]

            if hydrogen:
                h_t.append(d['num_h'])

        else:
            h_t = [0]*21

        h.append(h_t)


    remove_edges = []
    e={}    
    for n1, n2, d in list(g.edges()(data=True)):
        e_t = []
        if d['b_type'] is None:
            remove_edges += [(n1, n2)]
        else:
            e_t += [int(d['b_type'] == x) for x in [rdkit.Chem.rdchem.BondType.SINGLE, rdkit.Chem.rdchem.BondType.DOUBLE,
                                                    rdkit.Chem.rdchem.BondType.TRIPLE, rdkit.Chem.rdchem.BondType.AROMATIC]]
        if e_t:
            e[(n1, n2)] = e_t
    for edg in remove_edges:
        g.remove_edge(*edg)

    return h, e



class MolData(data.Dataset):

    def __init__(self, data, lengths):
        self.data = data
        self.lengths = lengths
        self.gs = []
        for i in range(len(data)):
            self.gs.append(smiles2graph(self.data[i], self.lengths[i]))

    def __getitem__(self, index):
        return self.gs[index]


    def __len__(self):
        return len(self.data)


def collate_dgl(samples):

    batched_graph = dgl.batch(samples)
    
    return batched_graph
    

def collate_g(batch):

    batch_sizes = np.max(np.array([[len(input_b[1]), len(input_b[1][0]), len(input_b[2]),
                                len(list(input_b[2].values())[0])]
                                if input_b[2] else
                                [len(input_b[1]), len(input_b[1][0]), 0,0]
                                for (input_b, target_b) in batch]), axis=0)

    g = np.zeros((len(batch), batch_sizes[0], batch_sizes[0]))
    h = np.zeros((len(batch), batch_sizes[0], batch_sizes[1]))
    e = np.zeros((len(batch), batch_sizes[0], batch_sizes[0], batch_sizes[3]))

    target = np.zeros((len(batch), len(batch[0][1])))

    for i in range(len(batch)):

        num_nodes = len(batch[i][0][1])


        g[i, 0:num_nodes, 0:num_nodes] = batch[i][0][0]
       

        h[i, 0:num_nodes, :] = batch[i][0][1]


        for edge in batch[i][0][2].keys():
            e[i, edge[0], edge[1], :] = batch[i][0][2][edge]
            e[i, edge[1], edge[0], :] = batch[i][0][2][edge]


        target[i, :] = batch[i][1]

    g = torch.FloatTensor(g)
    h = torch.FloatTensor(h)
    e = torch.FloatTensor(e)
    target = torch.FloatTensor(target)

    return g, h, e, target


def get_all_atoms(filenames, with_reaction_type=True):
    atom_set = set()
    for filename in filenames:
        data = []
        with open(filename, 'r') as f:
            data = f.readlines()
        for i in range(len(data)):
            if with_reaction_type:
                data[i] = ''.join(data[i].strip().split()[1:])
            else:
                data[i] = ''.join(data[i].strip().split())
            m = Chem.MolFromSmiles(data[i])
            for i in range(0, m.GetNumAtoms()):
                atom_i = m.GetAtomWithIdx(i)
                symbol = atom_i.GetSymbol()
                atom_set.add(symbol)
    return atom_set


def canonicalize(filenames, atom_set):
    for filename in filenames:
        with open(filename, 'r') as f:
            data = f.readlines()
        for i in range(len(data)):
            for atom in atom_set:
                if len(atom) > 1:
                    data[i] = data[i].strip().replace(atom[0] + ' ' + atom[1], atom)
        
        with open('modify_data/' + filename , 'w') as f:
            for line in data:
                f.write(line)
                f.write('\n')
vocab = {'<unk>': 0, '<blank>': 1, '<s>': 2, '</s>': 3, 'c': 4, 'C': 5, '(': 6, ')': 7, '1': 8, 'O': 9, '2': 10, '=': 11, 'N': 12, 'n': 13, '3': 14, 'F': 15, '[': 16, ']': 17, '@': 18, 'H': 19, '-': 20, 'Cl': 21, '.': 22, '4': 23, 'S': 24, 'Br': 25, '#': 26, 's': 27, '+': 28, 'o': 29, '5': 30, '/': 31, 'B': 32, 'I': 33, 'Si': 34, '\\': 35, '6': 36, 'P': 37, 'M': 38, 'g': 39, 'Sn': 40, '7': 41, 'Z': 42, 'u': 43, 'e': 44, 'L': 45, 'i': 46, '8': 47, 'Se': 48, '9': 49, 'K': 50, 't': 51, 'd': 52}


inver_vocab = {vocab[key]:key for key in vocab}

invalid_words = ['<unk>', '<RX_9>', '<RX_5>', '<RX_2>', '<blank>', '<RX_10>', '<RX_8>', '</s>', '<RX_6>', '<s>', '<RX_3>', '<RX_4>', '<RX_1>', '<RX_7>']

def recover_to_raw(src):
    src = src.transpose(0, 1).contiguous()
    
    w_batch, w_len = src.size()
    rawstr = []
    for i in range(w_batch):
        smile = []
        for j in range(w_len):
            word = inver_vocab[src[i][j].item()]
            smile.append(word)
        rawstr.append(smile)
    return rawstr



def mpnn_emb(model, g_loader, ccuda = 1):

    for i, (g, h, e, target) in enumerate(g_loader): 
        if ccuda>=0:
            g = g.cuda(ccuda)
            h = h.cuda(ccuda)
            e = e.cuda(ccuda)
        
        return model(g, h, e)
       

def gcn_emb(model, gs):
    batched_graph = dgl.batch(gs)
    batched_graph.to(torch.device('cuda:0'))
    return model(batched_graph, batched_graph.ndata['init_h'])

def check_num_zero(emb):
    num = []
    e1,e2,e3 = emb.size()
    for i in range(e1):
        n = 0
        for j in range(e2):
            if torch.sum(emb[i][j] == torch.zeros(e3).cuda()).item() == e3:
                n += 1
        num.append(n)
    return num








    















def need_emb(word, EMB_ATOMS):
    return word in EMB_ATOMS
        


def str2molgraph(rawstr, length):

    smiles = ''.join(rawstr[:length])
    
    m = Chem.MolFromSmiles(smiles)

    g = nx.Graph()
    fdef_name = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    factory = ChemicalFeatures.BuildFeatureFactory(fdef_name)
    feats = factory.GetFeaturesForMol(m)

    atom_true_index = {}
    atom_index = 0

    for i in range(len(rawstr)):
        if not need_emb(rawstr[i], EMB_ATOMS):
            g.add_node(i)
           
        else:
            atom_true_index[atom_index] = i
            atom_i = m.GetAtomWithIdx(atom_index)
            atom_index += 1
            g.add_node(i, a_type=atom_i.GetSymbol(), a_num=atom_i.GetAtomicNum(), acceptor=0, donor=0,
        aromatic=atom_i.GetIsAromatic(), hybridization=atom_i.GetHybridization(), num_h=atom_i.GetTotalNumHs())
           
        

    for i in range(0, len(feats)):
        if feats[i].GetFamily() == 'Donor':
            node_list = feats[i].GetAtomIds()
            for i in node_list:
                g.nodes[atom_true_index[i]]['donor'] = 1
        elif feats[i].GetFamily() == 'Acceptor':
            node_list = feats[i].GetAtomIds()
            for i in node_list:
                g.nodes[atom_true_index[i]]['acceptor'] = 1


    for i in range(0, m.GetNumAtoms()):
        for j in range(0, m.GetNumAtoms()):
            e_ij = m.GetBondBetweenAtoms(i, j)
            if e_ij is not None:
                g.add_edge(atom_true_index[i], atom_true_index[j], b_type=e_ij.GetBondType())

    return g






def smiles2graph(rawstr, length):
    g = str2molgraph(rawstr, length)
    h = extract_graph_feature(g)
    g = dgl.DGLGraph(g)
  
    g.ndata['init_h'] = torch.tensor(h).float()
    return g

    




def str2graph(rawstr):
    g = str2molgraph(rawstr, len(rawstr))
    h, e = extract_graph_feature(g)
    g = dgl.DGLGraph(g)
    g.ndata['init_h'] = torch.tensor(h).float()
    for key in e:
        a,b = key[0],key[1]
        g.edges[a,b].data['w'] = torch.tensor(e[key]).unsqueeze(0).float()
        g.edges[b,a].data['w'] = torch.tensor(e[key]).unsqueeze(0).float()
    return g

def pad_for_graph(gs, length): 
    for i in range(len(gs)):
        if gs[i].number_of_nodes() < length:
            n = length - gs[i].number_of_nodes()
            gs[i].add_nodes(n)


    return gs


def samegraph(rawstr):
    g = dgl.DGLGraph()
    g.add_nodes(len(rawstr))
    g.ndata['init_h'] = torch.zeros(len(rawstr), 21).float()
    return g


from rdkit.Chem import rdmolops
def str2edge_index(smi_in):

    if isinstance(smi_in, (list, tuple)):
        chars_lst = smi_in
        smi = ''.join(smi_in)
    elif isinstance(smi_in, str):
        chars_lst = smi_in.strip().split(' ')
        smi = ''.join(chars_lst)

    smi_token_adjacency = torch.zeros(len(chars_lst), len(chars_lst))
    not_atom_indices = list()
    atom_indices = list()
    atom_lst = []
    pad_indices = list()
    for j, cha in enumerate(chars_lst):
        if (len(cha) == 1 and not cha.isalpha()) or (len(cha) > 1 and cha[0] not in ['[', 'B', 'C']):
            not_atom_indices.append(j)
        else:
            atom_indices.append(j)
            atom_lst.append(cha)

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        mol = Chem.MolFromSmiles(smi, sanitize=False)





    mol_adjacency = rdmolops.GetAdjacencyMatrix(mol)
    length = len(chars_lst)
    for x in range(length):
        for y in range(length):
            if x in pad_indices or y in pad_indices:
                smi_token_adjacency[x, y] = 0
            elif x in atom_indices and y in atom_indices:
                smi_token_adjacency[x, y] = mol_adjacency[atom_indices.index(x), atom_indices.index(y)]
            elif x == y and x in not_atom_indices:
                smi_token_adjacency[:, y] = 0
                smi_token_adjacency[x, :] = 0
                smi_token_adjacency[x, y] = 0

    index_row_x2 = torch.where(smi_token_adjacency == 1)
    edge_index = torch.stack(index_row_x2)
    return edge_index

def pad_for_edge_index(batch_graph, max_len):

    row_index = torch.tensor([], dtype=torch.int32)
    column_index = torch.tensor([], dtype=torch.int32)
    for i in range(len(batch_graph)):
        row_ = batch_graph[i][0, :] + max_len * i
        column_ = batch_graph[i][1, :] + max_len * i
        row_index = torch.cat((row_index, row_))
        column_index = torch.cat((column_index, column_))

    edge_index = torch.stack((row_index, column_index))
    return edge_index

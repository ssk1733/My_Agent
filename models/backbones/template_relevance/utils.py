import datetime
import gzip
import json
import logging
import math
import misc
import numpy as np
import os
import pandas as pd
import random
import sys
import torch
import torch.distributed as dist
import torch.nn as nn
from models import TemplRel
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy import sparse
from torch.nn.init import xavier_uniform_
from torch.nn.parallel import DistributedDataParallel as DDP
from typing import Any, Dict, List, Tuple


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def init_dist(args):
    if args.local_rank != -1:
        dist.init_process_group(backend=args.backend,
                                init_method='env://',
                                timeout=datetime.timedelta(0, 7200))
        torch.cuda.set_device(args.local_rank)
        torch.backends.cudnn.benchmark = False

    if dist.is_initialized():
        logging.info(f"Device rank: {dist.get_rank()}")
        sys.stdout.flush()


def canonicalize_smiles(smiles: str, remove_atom_number: bool = True) -> str:
    """Adapted from Molecular Transformer"""
    smiles = "".join(smiles.split())
    cano_smiles = ""

    mol = Chem.MolFromSmiles(smiles)

    if mol is not None:
        if remove_atom_number:
            [a.ClearProp('molAtomMapNumber') for a in mol.GetAtoms()]

        cano_smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

        mol = Chem.MolFromSmiles(cano_smiles)
        if mol is not None:
            cano_smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

    return cano_smiles


def canonicalize_smarts(smarts: str) -> str:
    templ = Chem.MolFromSmarts(smarts)
    if templ is None:
        logging.info(f'Could not parse {smarts}')
        return smarts

    canon_smarts = Chem.MolToSmarts(templ)
    if '[[se]]' in canon_smarts:
        canon_smarts = smarts

    return canon_smarts


def mol_smi_to_count_fp_min_htoo(
    mol_smi: str, radius: int = 2, fp_size: int = 2048, dtype: str = "int32"
) -> sparse.csr_matrix:
    fp_gen = GetMorganGenerator(
        radius=radius, countSimulation=True, includeChirality=True, fpSize=fp_size
    )
    mol = Chem.MolFromSmiles(mol_smi)
    uint_count_fp = fp_gen.GetCountFingerprint(mol)
    count_fp = np.empty((1, fp_size), dtype=dtype)
    DataStructs.ConvertToNumpyArray(uint_count_fp, count_fp)

    return sparse.csr_matrix(count_fp, dtype=dtype)


def mol_smi_to_count_fp(
    mol_smi: str, radius: int = 2, fp_size: int = 2048, dtype: str = "int32"
) -> sparse.csr_matrix:
    mol = Chem.MolFromSmiles(mol_smi)
    fp_bit = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=radius,
        nBits=fp_size,
        useChirality=True
    )
    fp = np.empty((1, fp_size), dtype=dtype)
    DataStructs.ConvertToNumpyArray(fp_bit, fp)

    return sparse.csr_matrix(fp, dtype=dtype)


def parse_weight(value: Any) -> float:
    """Parse an optional per-reaction training weight; missing or empty -> 1.0"""
    if value is None or str(value).strip() == "":
        return 1.0

    weight = float(value)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(f"Invalid weight {value!r}, "
                         f"weights must be finite and non-negative")

    return weight


def get_model(args, device) -> Tuple[nn.Module, Dict[str, Any]]:
    state = {}
    if args.load_from:
        misc.log_rank_0(f"Loading pretrained state from {args.load_from}")
        state = torch.load(args.load_from, map_location=torch.device("cpu"))
        pretrain_args = state["args"]
        misc.log_args(pretrain_args, message="Logging pretraining args")

        model = TemplRel(pretrain_args)
        pretrain_state_dict = state["state_dict"]
        pretrain_state_dict = {k.replace("module.", ""): v
                               for k, v in pretrain_state_dict.items()}
        model.load_state_dict(pretrain_state_dict)
        misc.log_rank_0("Loaded pretrained model state_dict.")


        args.fp_size = pretrain_args.fp_size
        args.radius = pretrain_args.radius
    else:
        args.n_templates = sum(1 for _ in open(os.path.join(args.processed_data_path, "templates.jsonl")))
        model = TemplRel(args)
        for p in model.parameters():
            if p.dim() > 1 and p.requires_grad:
                xavier_uniform_(p)

    model.to(device)
    if args.local_rank != -1:
        model = DDP(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank
        )
        misc.log_rank_0("DDP setup finished")

    return model, state


def save_reactions_from_list(
    reactions: List[Dict[str, Any]],
    template_set: str,
    reaction_file_for_preprocessing: str,
    reaction_file_for_db: str
) -> None:
    logging.info(f"Saving unique reactions for preprocessing to "
                 f"{reaction_file_for_preprocessing}")

    with open(reaction_file_for_preprocessing, "w") as of:
        of.write("rxn_id,rxn_smiles,weight\n")

        for reaction in reactions:
            weight = parse_weight(reaction.get("weight"))
            of.write(f"{reaction['id']},{reaction['rxn_smiles']},{weight}\n")

            reaction["reaction_id"] = reaction.pop("id")
            reaction["reaction_smiles"] = reaction.pop("rxn_smiles")
            if "_id" not in reaction:
                reaction["_id"] = f"{template_set}_{reaction['reaction_id']}"
            if "template_set" not in reaction:
                reaction["template_set"] = template_set

    logging.info(f"Saving reactions for db seeding to {reaction_file_for_db}")
    with gzip.open(reaction_file_for_db, "wt", encoding="UTF-8") as zipfile:
        json.dump(reactions, zipfile)

    del reactions


def save_templates_from_list(templates: List[Dict[str, Any]], template_file: str):
    with open(template_file, "w") as of:
        for template in templates:
            if "rxn" in template:
                del template["rxn"]
            of.write(f"{json.dumps(template)}\n")


def save_templates_from_dict(
    templates: Dict[str, Dict[str, Any]],
    template_file: str,
    template_file_for_db: str
) -> None:
    templates_as_list = []

    logging.info(f"Saving templates to {template_file}")
    with open(template_file, "w") as of:
        for canon_templ, metadata in templates.items():
            assert metadata["reaction_smarts"] == canon_templ
            if "rxn" in metadata:
                del metadata["rxn"]
            of.write(f"{json.dumps(metadata)}\n")

            templates_as_list.append(metadata)

    logging.info(f"Saving templates for db seeding to {template_file_for_db}")
    with gzip.open(template_file_for_db, "wt", encoding="UTF-8") as zipfile:
        json.dump(templates_as_list, zipfile)


def load_templates_as_list(template_file: str
                           ) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    templates = []
    template_attributes = []

    with open(template_file, "r") as f:
        for line in f:
            template = json.loads(line.strip())
            del template["references"]

            templates.append(template)
            template_attributes.append(template.get("attributes", {}))
    template_attributes = pd.DataFrame(template_attributes)

    return templates, template_attributes


def load_templates_as_dict(template_file: str) -> Dict[str, Dict[str, Any]]:
    templates = {}

    with open(template_file, "r") as f:
        for line in f:
            template = json.loads(line.strip())
            templates[template["reaction_smarts"]] = template

    return templates


def get_lr(optimizer) -> float:
    for param_group in optimizer.param_groups:
        return param_group["lr"]


def param_count(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def param_norm(m: nn.Module) -> float:
    return math.sqrt(sum([p.norm().item() ** 2 for p in m.parameters()]))


def grad_norm(m: nn.Module) -> float:
    return math.sqrt(sum([p.grad.norm().item() ** 2
                          for p in m.parameters() if p.grad is not None]))

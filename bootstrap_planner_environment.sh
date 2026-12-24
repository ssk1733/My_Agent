#!/bin/bash



export CONDA_HOME=$(conda info --base)
export PLANNER_ROOT=$(pwd)
echo "Configuring the My_Agent environment..."
git clone https://gitlab.com/mlpds_mit/askcosv2/retro/template_relevance.git models/backbones/template_relevance

cd models/backbones/template_relevance



declare -A models
models=(
    ["bkms_metabolic.mar"]="<URL_FOR_BKMS_METABOLIC>"
    ["pistachio.mar"]="<URL_FOR_PISTACHIO>"
    ["pistachio_ringbreaker.mar"]="<URL_FOR_PISTACHIO_RINGBREAKER>"
    ["reaxys_biocatalysis.mar"]="<URL_FOR_REAXYS_BIOCATALYSIS>"
    ["reaxys.mar"]="<URL_FOR_REAXYS>"
)


MODEL_DIR="./mars"
mkdir -p "$MODEL_DIR"


for model in "${!models[@]}"; do
    if [ -f "$MODEL_DIR/$model" ]; then
        echo "$model already exists, skipping download."
    else
        echo "$model not found, downloading..."
        bash scripts/download_trained_models.sh
        if [ $? -eq 0 ]; then
            echo "$model downloaded successfully."
            break
        else
            echo "Failed to download $model. Please check the URL or your connection."
        fi
    fi
done

cd $PLANNER_ROOT
mkdir -p metadata





mkdir -vp $CONDA_HOME/envs


mkdir -vp ~/.cache/torch/hub/checkpoints/
if [ ! -f ~/.cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt ]; then
    echo "Downloading ESM model..."
    wget https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt -O ~/.cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt
else
    echo "ESM model already exists, skipping download."
fi


if [ ! -f $CONDA_HOME/envs/retro_planner_env.tar.gz ]; then
    echo "Downloading retro_planner_env.tar.gz..."
    curl -L -o $CONDA_HOME/envs/retro_planner_env.tar.gz "https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/resolve/main/retro_planner_env.tar.gz?download=true"
else
    echo "retro_planner_env.tar.gz already exists, skipping download."
fi


if [ ! -d $CONDA_HOME/envs/retro_planner_env ]; then
    echo "Extracting retro_planner_env.tar.gz..."
    mkdir $CONDA_HOME/envs/retro_planner_env
    tar -xvf $CONDA_HOME/envs/retro_planner_env.tar.gz -C $CONDA_HOME/envs/retro_planner_env
fi


source activate $CONDA_HOME/envs/retro_planner_env
conda unpack


if [ ! -f $PLANNER_ROOT/metadata/building_block_dataset.zip ]; then
    echo "Downloading building_block_dataset.zip..."
    curl -L -o $PLANNER_ROOT/metadata/building_block_dataset.zip "https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/resolve/main/building_block_dataset.zip?download=true"
else
    echo "building_block_dataset.zip already exists, skipping download."
fi


if [ ! -f $PLANNER_ROOT/metadata/condition_predictor_metadata.zip ]; then
    echo "Downloading condition_predictor_metadata.zip..."
    curl -L -o $PLANNER_ROOT/metadata/condition_predictor_metadata.zip "https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/resolve/main/condition_predictor_metadata.zip?download=true"
else
    echo "condition_predictor_metadata.zip already exists, skipping download."
fi


if [ ! -f $PLANNER_ROOT/metadata/easifa_metadata.zip ]; then
    echo "Downloading easifa_metadata.zip..."
    curl -L -o $PLANNER_ROOT/metadata/easifa_metadata.zip "https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/resolve/main/easifa_metadata.zip?download=true"
else
    echo "easifa_metadata.zip already exists, skipping download."
fi


GRAPH_TEMPLATE_ARCHIVE="$PLANNER_ROOT/metadata/graph_template_assets.zip"
if [ ! -s "$GRAPH_TEMPLATE_ARCHIVE" ]; then
    echo "Downloading graph template assets..."
    python3 scripts/extract_graph_template_assets.py "$GRAPH_TEMPLATE_ARCHIVE" --download || exit 1
else
    echo "graph_template_assets.zip already exists, skipping download."
fi


if [ ! -f $PLANNER_ROOT/metadata/onmt_metadata.zip.zip ]; then
    echo "Downloading onmt_metadata.zip.zip ..."
    curl -L -o $PLANNER_ROOT/metadata/onmt_metadata.zip "https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/resolve/main/onmt_metadata.zip?download=true"
else
    echo "onmt_metadata.zip already exists, skipping download."
fi


if [ ! -f $PLANNER_ROOT/metadata/rxn_filter_metadata.zip ]; then
    echo "Downloading rxn_filter_metadata.zip ..."
    curl -L -o $PLANNER_ROOT/metadata/rxn_filter_metadata.zip "https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/resolve/main/rxn_filter_metadata.zip?download=true"
else
    echo "rxn_filter_metadata.zip already exists, skipping download."
fi


if [ ! -f $PLANNER_ROOT/metadata/value_fun_metadata.zip ]; then
    echo "Downloading value_fun_metadata.zip ..."
    curl -L -o $PLANNER_ROOT/metadata/value_fun_metadata.zip "https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/resolve/main/value_fun_metadata.zip?download=true"
else
    echo "value_fun_metadata.zip already exists, skipping download."
fi


if [ ! -f $PLANNER_ROOT/metadata/enzyme_cls_metadata.zip ]; then
    echo "Downloading enzyme_cls_metadata.zip ..."
    curl -L -o $PLANNER_ROOT/metadata/enzyme_cls_metadata.zip "https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/resolve/main/enzyme_cls_metadata.zip?download=true"
else
    echo "enzyme_cls_metadata.zip already exists, skipping download."
fi


if [ ! -f $PLANNER_ROOT/models/backbones/parrot/mars/USPTO_condition.mar ]; then
    echo "Downloading USPTO_condition.mars ..."
    mkdir -vp $PLANNER_ROOT/models/backbones/parrot/mars/
    curl -L -o $PLANNER_ROOT/models/backbones/parrot/mars/USPTO_condition.mar "https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/resolve/main/USPTO_condition.mar?download=true"
else
    echo "USPTO_condition.zip already exists, skipping download."
fi



mkdir -vp $PLANNER_ROOT/models/backbones/easifa/easifa/interface/chebi/
if [ ! -f $PLANNER_ROOT/models/backbones/easifa/easifa/interface/chebi/structures.csv.gz ]; then
    echo "Downloading structures.csv.gz..."
    wget https://ftp.ebi.ac.uk/pub/databases/chebi/Flat_file_tab_delimited/structures.csv.gz -O $PLANNER_ROOT/models/backbones/easifa/easifa/interface/chebi/structures.csv.gz
else
    echo "structures.csv.gz already exists, skipping download."
fi


cd $PLANNER_ROOT

chmod +x ./extract_model_assets.sh
bash extract_model_assets.sh

bash install_planner_packages.sh
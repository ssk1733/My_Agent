#!/bin/bash


export CONDA_HOME=$(conda info --base)

if [ ! -f $CONDA_HOME/envs/parrot_env.tar.gz ]; then
    echo "Downloading parrot_env.tar.gz..."
    curl -L -o $CONDA_HOME/envs/parrot_env.tar.gz "https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/resolve/main/parrot_env.tar.gz?download=true"
else
    echo "parrot_env.tar.gz already exists, skipping download."
fi


if [ ! -f ./parrot_env.tar.gz ]; then
    echo "File does not exist in the current directory, copying it..."
    cp $CONDA_HOME/envs/parrot_env.tar.gz ./
else
    echo "File already exists in the current directory, skipping copy."
fi


docker build -t wangxiaorui/parrot_image:latest -f Dockerfile_gpu .
rm parrot_env.tar.gz

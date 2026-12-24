#!/bin/bash
echo "正在解压metadata..."

METADATA_DIR="metadata"

mkdir -p "$METADATA_DIR"


BUILDING_BLOCK_ZIP="$METADATA_DIR/building_block_dataset.zip"
GRAPH_TEMPLATE_ARCHIVE="$METADATA_DIR/graph_template_assets.zip"
ONMT_ZIP="$METADATA_DIR/onmt_metadata.zip"
CONDITION_PREDICTOR_ZIP="$METADATA_DIR/condition_predictor_metadata.zip"
EASIFA_ZIP="$METADATA_DIR/easifa_metadata.zip"
RXN_FILTER_ZIP="$METADATA_DIR/rxn_filter_metadata.zip"
ENZYME_CLS_ZIP="$METADATA_DIR/enzyme_cls_metadata.zip"
VALUE_FUN_ZIP="$METADATA_DIR/value_fun_metadata.zip"


if [ -f "$BUILDING_BLOCK_ZIP" ]; then
    unzip -o "$BUILDING_BLOCK_ZIP" 
    echo "$BUILDING_BLOCK_ZIP 解压完成."
else
    echo "$BUILDING_BLOCK_ZIP 文件不存在."
fi


if [ -f "$GRAPH_TEMPLATE_ARCHIVE" ]; then
    python3 scripts/extract_graph_template_assets.py "$GRAPH_TEMPLATE_ARCHIVE" || exit 1
    echo "$GRAPH_TEMPLATE_ARCHIVE 解压完成."
else
    echo "$GRAPH_TEMPLATE_ARCHIVE 文件不存在."
fi


if [ -f "$ONMT_ZIP" ]; then
    unzip -o "$ONMT_ZIP"
    echo "$ONMT_ZIP 解压完成."
else
    echo "$ONMT_ZIP 文件不存在."
fi


if [ -f "$CONDITION_PREDICTOR_ZIP" ]; then
    unzip -o "$CONDITION_PREDICTOR_ZIP" 
    echo "$CONDITION_PREDICTOR_ZIP 解压完成."
else
    echo "$CONDITION_PREDICTOR_ZIP 文件不存在."
fi


if [ -f "$EASIFA_ZIP" ]; then
    unzip -o "$EASIFA_ZIP"
    echo "$EASIFA_ZIP 解压完成."
else
    echo "$EASIFA_ZIP 文件不存在."
fi


if [ -f "$RXN_FILTER_ZIP" ]; then
    unzip -o "$RXN_FILTER_ZIP"
    echo "$RXN_FILTER_ZIP 解压完成."
else
    echo "$RXN_FILTER_ZIP 文件不存在."
fi


if [ -f "$ENZYME_CLS_ZIP" ]; then
    unzip -o "$ENZYME_CLS_ZIP"
    echo "$ENZYME_CLS_ZIP 解压完成."
else
    echo "$ENZYME_CLS_ZIP 文件不存在."
fi


if [ -f "$VALUE_FUN_ZIP" ]; then
    unzip -o "$VALUE_FUN_ZIP"
    echo "$VALUE_FUN_ZIP 解压完成."
else
    echo "$VALUE_FUN_ZIP 文件不存在."
fi


echo "所有解压任务完成."

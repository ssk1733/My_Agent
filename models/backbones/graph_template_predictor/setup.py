from setuptools import find_namespace_packages, setup

setup(
    name="graph_template_predictor",
    packages=find_namespace_packages(include=["graph_template_predictor", "graph_template_predictor.*"]),
)

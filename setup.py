from setuptools import find_namespace_packages, setup

setup(
    name="route_planner",
    version="0.0",
    packages=find_namespace_packages(
        include=[
            "route_planner",
            "route_planner.diagnostics",
            "route_planner.planning_tools",
            "route_planner.reaction_catalog",
            "route_planner.rendering",
            "route_planner.runtime",
            "route_planner.search",
            "route_planner.search.*",
        ]
    ),
    include_package_data=True,
)

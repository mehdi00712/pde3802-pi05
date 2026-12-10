from glob import glob
from setuptools import setup

package_name = "pde3802_vision"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
        ("share/" + package_name + "/models/best_ncnn_model", glob("models/best_ncnn_model/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="PDE3802 Group 05",
    description="Object detection + TF publishing for PDE3802 Assessment 2",
    license="MIT",
    entry_points={
        "console_scripts": [
            "vision_node = pde3802_vision.vision_node:main",
        ],
    },
)

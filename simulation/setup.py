from glob import glob
from setuptools import find_packages, setup


package_name = "pointit"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/pointit"]),
        (f"share/{package_name}", ["package.xml", "README.md"]),
        (f"share/{package_name}/config", glob("config/*.yaml")),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools", "numpy<2", "PyYAML>=6.0"],
    zip_safe=False,
    description="PointIt simulation and control package",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "vector_manager=pointit.ros.vector_manager:main",
            "mover=pointit.ros.mover:main",
            "control_panel=pointit.ros.control_panel:main",
        ],
    },
)

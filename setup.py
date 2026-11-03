import os
from setuptools import find_packages, setup

this_directory = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(this_directory, "README.md"), encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="MetaLore",
    version="8.0.0",
    author="Elif Ebru Ohri and Georges Salem",
    description="MetaLore PPO with simple per-device load-aware radio and MEC scheduling.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/GeorgesSalem/Metalore-simulator",
    packages=find_packages(),
    python_requires=">=3.10.0",
    install_requires=[
        "gymnasium==0.29.1",
        "stable-baselines3==2.9.0",
        "torch>=2.0,<3",
        "matplotlib>=3.8,<4",
        "numpy>=1.26,<3",
        "pandas>=2.0,<4",
        "tqdm>=4.66",
        "pygame",
        "shapely",
        "svgpath2mpl",
    ],
    zip_safe=False,
    license="MIT",
)

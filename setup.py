import os

from setuptools import find_packages, setup

# read the contents of the README file
this_directory = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(this_directory, "README.md"), encoding="utf-8") as f:
    long_description = f.read()


requirements = [
    "gymnasium==0.29.1",
    "stable-baselines3==2.9.0",
    "torch>=2.12,<2.14",
    "matplotlib>=3.10,<4",
    "numpy>=2.4,<3",
    "pandas>=3.0,<4",
    "requests>=2.31,<3",
    "tqdm>=4.66",
    "rich>=13.9",
    "pygame",
    "shapely",
    "svgpath2mpl",
]

setup(
    name="MetaLore",
    version="3.0.0",
    author="Elif Ebru Ohri and Georges Salem",
    description="MetaLore simulator with event-gated iterative Qwen/PPO reward adaptation.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/GeorgesSalem/Metalore-simulator",
    packages=find_packages(),
    python_requires=">=3.10.0",
    install_requires=requirements,
    zip_safe=False,
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    license="MIT",
)

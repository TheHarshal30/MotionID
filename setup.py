from setuptools import find_packages, setup

setup(
    name="motionid",
    version="0.1.0",
    packages=find_packages(include=["motionid", "motionid.*"]),
    python_requires=">=3.10",
    install_requires=["numpy>=1.24", "scikit-learn>=1.3"],
    extras_require={"dev": ["pytest>=7.4"]},
)

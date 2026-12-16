from pathlib import Path

import setuptools


def _read_requirements(path: str) -> list:
    """Read non-comment, non-option lines from a requirements file."""
    requirements = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith("-"):
                requirements.append(line)
    return requirements


with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

about = {}
ROOT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT_DIR / "restricted_boltzmann"
with open(PACKAGE_DIR / "VERSION") as f:
    _version = f.read().strip()
    about["__version__"] = _version

setuptools.setup(
    name="restricted_boltzmann",
    version=about["__version__"],
    author="J. A. Moreno-Guerra",
    author_email="jzs.gm27@gmail.com",
    description=(
        "Restricted Boltzmann Machine implementation with contrastive "
        "divergence training, genetic algorithm training, sampling, and "
        "interactive HTML reports."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/jzsmoreno/restricted_boltzmann",
    project_urls={"Bug Tracker": "https://github.com/jzsmoreno/restricted_boltzmann"},
    license="MIT",
    packages=["restricted_boltzmann"],
    install_requires=_read_requirements("requirements.txt"),
    extras_require={"dev": _read_requirements("requirements-dev.txt")},
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
)

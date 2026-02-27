"""
Setup script for RAG Thesis Assistant
"""
from setuptools import setup, find_packages
from pathlib import Path

# Read README

readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding='utf-8') if readme_file.exists() else ""

# Read requirements

requirements_file = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_file.exists():
    requirements = [
        line.strip() 
        for line in requirements_file.read_text().splitlines() 
        if line.strip() and not line.startswith('#')
    ]

setup(
    name="rag-thesis-assistant",
    version="1.0.0",
    author="Vishal Shendge",
    author_email="your.email@example.com",
    description="A grounded RAG system for research papers with proper citations",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/rag-thesis-assistant",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.10,<3.12",
    install_requires=requirements,
    entry_points={
        'console_scripts': [
            'rag-assistant=cli:main',
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
import runpy
from setuptools import setup, find_packages
import runpy

__version__ = runpy.run_path('micro_match/__version__.py")["__version__"]

__version__ = runpy.run_path("micro_match/__version__.py")["__version__"]

setup(
    name='micro_match',
    version=__version__,
    packages=find_packages(include=['micro_match', 'micro_match.*']),
)

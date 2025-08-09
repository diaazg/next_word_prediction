from setuptools import setup, find_packages

setup(
    name="next_word_prediction",
    version="0.1",
    packages=find_packages(where="src"),  # Look inside 'src'
    package_dir={"": "src"},              # Root package is in 'src'
)
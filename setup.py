from setuptools import setup, find_packages

setup(
    name="trashscan",
    version="1.0.0",
    description="TrashSCAN — Waste Detection & Classification CLI (YOLOv8 + EfficientNet)",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="Muhammad Rizky Ramadhan",
    author_email="if22.muhammadramadhan@mhs.ubpkarawang.ac.id",
    url="https://github.com/rizky-rmdhn/sampah-klasifikasi-YOLOv8-dan-EfficientNet",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
    install_requires=[
        "ultralytics>=8",
        "tensorflow>=2.19",
        "opencv-python>=4.8",
        "pillow>=10",
        "numpy",
        "streamlit",
    ],
    entry_points={
        "console_scripts": [
            "trashscan=trashscan.cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
)

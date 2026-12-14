from glob import glob

from setuptools import find_packages, setup

package_name = "so101_ibvs"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Oussama Errouji",
    maintainer_email="107694414+ErroujiOussama@users.noreply.github.com",
    description="Image-based visual servoing for the SO-101 with learned feature matching",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "matcher = so101_ibvs.nodes.matcher_node:main",
        "servo = so101_ibvs.nodes.servo_node:main",
        "viz = so101_ibvs.nodes.viz_node:main",
    ]},
)

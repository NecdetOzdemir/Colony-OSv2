import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'colony_worker'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Necdet Özdemir',
    maintainer_email='necdet@todo.todo',
    description='Worker robot exploration, detection, and task execution for Colony-OS',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'worker_node = colony_worker.worker_node:main',
        ],
    },
)

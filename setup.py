from setuptools import setup, find_packages

setup(
    name='xycar_vit_drive',
    version='1.0.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/xycar_vit_drive']),
        ('share/xycar_vit_drive', ['package.xml']),
        ('share/xycar_vit_drive/launch', ['launch/vit_drive.launch.py']),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=False,
    description='ViT-Small autoregressive camera driving and traffic mission control',
    entry_points={'console_scripts': ['vit_drive = vit_state.vit_drive_node:main']},
)

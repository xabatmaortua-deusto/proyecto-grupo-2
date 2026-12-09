from setuptools import find_packages, setup

package_name = 'signos_fichas'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='laboratorio',
    maintainer_email='laboratorio@todo.todo',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'calibrador = signos_fichas.calibrador:main',
            'calibrar_camara = signos_fichas.calibrar_camara:main',
            'comprobar_calibracion = signos_fichas.comprobar_calibracion:main',
            'corrector_distorsion = signos_fichas.corrector_distorsion:main',
            'nodo_fichas = signos_fichas.nodo_fichas:main',
            'ver_fichas = signos_fichas.cadena:main',
        ],
    },
)

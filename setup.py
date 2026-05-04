import os


def _has_cuda_h(root):
    return bool(root) and os.path.isfile(os.path.join(root, 'include', 'cuda.h'))


def _resolve_cuda_home():
    home = os.environ.get('CUDA_HOME', '').strip()
    if _has_cuda_h(home):
        home = os.path.realpath(home)
        os.environ['CUDA_HOME'] = home
        return home

    candidates = []
    if home:
        parent = os.path.dirname(home.rstrip(os.sep))
        if os.path.isdir(parent):
            for name in sorted(os.listdir(parent)):
                if name.startswith('cuda-'):
                    candidates.append(os.path.join(parent, name))
    for c in ('/usr/local/cuda', '/usr/local/cuda-13.0', '/usr/local/cuda-12.2', '/opt/cuda'):
        candidates.append(c)

    for cand in dict.fromkeys(candidates):
        cand = os.path.realpath(cand)
        if _has_cuda_h(cand):
            os.environ['CUDA_HOME'] = cand
            return cand
    return None


_resolve_cuda_home()

import torch
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension

_resolved = os.environ.get('CUDA_HOME', '')
if _has_cuda_h(_resolved):
    import torch.utils.cpp_extension as _cpp_ext
    _cpp_ext.CUDA_HOME = os.path.realpath(_resolved)


def make_cuda_ext(name, module, sources, sources_cuda=None, extra_args=None, extra_include_path=None):
    sources_cuda    = sources_cuda or []
    extra_args      = extra_args or []
    extra_include_path = extra_include_path or []
    define_macros   = []
    extra_compile   = {'cxx': extra_args[:]}
    if torch.cuda.is_available() or os.getenv('FORCE_CUDA', '0') == '1':
        define_macros += [('WITH_CUDA', None)]
        extension = CUDAExtension
        extra_compile['nvcc'] = extra_args + [
            '-D__CUDA_NO_HALF_OPERATORS__',
            '-D__CUDA_NO_HALF_CONVERSIONS__',
            '-D__CUDA_NO_HALF2_OPERATORS__',
        ]
        sources += sources_cuda
    else:
        extension = CppExtension
    return extension(
        name=f'{module}.{name}',
        sources=[os.path.join(*module.split('.'), p) for p in sources],
        include_dirs=extra_include_path,
        define_macros=define_macros,
        extra_compile_args=extra_compile,
    )


setup(
    name='DRUM',
    version='0.1.0',
    description=(
        'DRUM (Dense Reliability Utilization Module): uncertainty-driven multi-modal '
        'BEV fusion for 3D object detection'
    ),
    packages=find_packages(),
    classifiers=[
        'Programming Language :: Python :: 3',
        'Operating System :: OS Independent',
    ],
    install_requires=[],
    ext_modules=[
        make_cuda_ext(
            name='voxel_pooling_ext',
            module='ops.voxel_pooling',
            sources=['src/voxel_pooling_forward.cpp'],
            sources_cuda=['src/voxel_pooling_forward_cuda.cu'],
        ),
    ],
    cmdclass={'build_ext': BuildExtension},
)

"""Build only the CUDA scan extension. The Python kernels are loaded from this repository."""

from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

src = Path("csrc/selective_scan")
includes = [str(src.resolve())]
if CUDA_HOME:
    conda_headers = Path(CUDA_HOME) / "targets/x86_64-linux/include"
    if conda_headers.is_dir():
        includes.append(str(conda_headers))

flags = [
    "-O3",
    "-std=c++17",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT162_OPERATORS__",
    "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--use_fast_math",
    "-lineinfo",
]
setup(
    name="coupled-bimamba3-selective-scan",
    version="0.1.0",
    packages=[],
    ext_modules=[
        CUDAExtension(
            name="selective_scan_cuda",
            sources=[str(src / "selective_scan.cpp"), *sorted(map(str, src.glob("*.cu")))],
            include_dirs=includes,
            extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

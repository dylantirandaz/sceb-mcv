"""scEB-MCV: Self-Calibrated Empirical Bayes Multi-Scale Diffusion for scRNA-seq UMI denoising."""
from .core import denoise_eb_mcv, denoise_adata, build_adaptive_diffusion_operator

__all__ = ["denoise_eb_mcv", "denoise_adata", "build_adaptive_diffusion_operator"]
__version__ = "0.1.0"

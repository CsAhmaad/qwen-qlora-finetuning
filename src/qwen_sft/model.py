import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise SystemExit(
            f"No CUDA GPU visible to torch {torch.__version__}. "
            "Install a CUDA build of torch (see README)."
        )


def compute_dtype() -> torch.dtype:
    """bf16 where the GPU supports it natively (RTX 30-series and newer), else fp16."""
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def load_tokenizer(model_name: str, local_files_only: bool = False):
    return AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)


def load_quantized_model(model_name: str, local_files_only: bool = False):
    require_cuda()
    dtype = compute_dtype()
    return AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        ),
        dtype=dtype,
        # Everything on GPU 0: "auto" can silently offload layers to the CPU.
        device_map={"": 0},
        local_files_only=local_files_only,
        use_kernels=False,  # don't download and run optional compiled kernels
    )

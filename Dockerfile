FROM rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0
WORKDIR /vllm

RUN pip install /opt/rocm/share/amd_smi
RUN git clone https://github.com/vllm-project/vllm.git
RUN apt-get update
RUN apt-get install -y cmake

WORKDIR /vllm/vllm
RUN pip install -r requirements/rocm.txt

ENV PYTORCH_ROCM_ARCH="gfx1201"
RUN python3 setup.py install

RUN pip install huggingface-hub[cli]

EXPOSE 8000
CMD ["vllm", "serve", "google/gemma-4-31B-it", "--quantization", "fp8", "--tensor-parallel-size", "2", "--port", "8000", "--host", "0.0.0.0", "--max-model-len", "180000", "--gpu_memory_utilization", "0.95", "--enforce-eager", "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4", "--chat-template", "examples/tool_chat_template_gemma4.jinja"]


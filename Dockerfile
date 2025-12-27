FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

WORKDIR /workspace

COPY nlp_project_code/ /workspace/nlp_project_code/

RUN pip install --no-cache-dir -r /workspace/nlp_project_code/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121

ENV TOKENIZERS_PARALLELISM=false

CMD ["bash"]

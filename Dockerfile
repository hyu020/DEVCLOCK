FROM continuumio/miniconda3:24.7.1-0
LABEL org.opencontainers.image.title="DEVCLOCK" \
      org.opencontainers.image.version="2.0.2" \
      org.opencontainers.image.authors="Huichuan Yu <yuhch5@mail.sysu.edu.cn>" \
      org.opencontainers.image.source="https://github.com/hyu020/DEVCLOCK"
WORKDIR /workspace/DEVCLOCK
COPY . /workspace/DEVCLOCK
RUN conda env create -f environment.yml && conda clean -afy
CMD ["conda", "run", "--no-capture-output", "-n", "devclock-env", "python", "examples/quickstart_synthetic.py"]

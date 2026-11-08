FROM continuumio/miniconda3:24.7.1-0

LABEL org.opencontainers.image.title="DEVCLOCK" \
      org.opencontainers.image.version="2.0.1" \
      org.opencontainers.image.authors="Huichuan Yu <yuhch5@mail.sysu.edu.cn>" \
      org.opencontainers.image.source="https://github.com/hyu020/DEVCLOCK" \
      org.opencontainers.image.description="Developmental & Cross-Platform Epigenetic Clock Calibration Framework"

WORKDIR /workspace/DEVCLOCK
COPY . /workspace/DEVCLOCK

RUN conda install -y -c conda-forge \
        python=3.11 \
        numpy>=1.24 \
        scipy>=1.10 \
        pandas>=2.0 \
        matplotlib>=3.7 \
        jupyterlab>=4.0 \
        && pip install --no-cache-dir -e . \
        && conda clean -afy

CMD ["python", "examples/quickstart_synthetic.py"]

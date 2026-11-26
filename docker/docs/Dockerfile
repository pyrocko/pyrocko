FROM pyrocko-nest-debian-13
ENV DEBIAN_FRONTEND=noninteractive

# docs requirements
RUN apt-get update -y && apt-get install -y \
    texlive-fonts-recommended texlive-latex-extra \
    texlive-latex-recommended python3-sphinx \
    && pip3 install sphinx-qt-documentation \
    git+https://git.pyrocko.org/pyrocko/sphinx-pyrocko-theme.git

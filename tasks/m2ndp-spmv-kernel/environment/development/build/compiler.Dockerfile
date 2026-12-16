FROM --platform=linux/amd64 python:3.12-slim-bookworm@sha256:0f086103b026048cc50cb5da25ec435c023c5241a83fc44daea593377abc61c4
COPY os-packages.json download_os_packages.py public_downloads.py safe_artifacts.py /opt/build-inputs/
RUN python3 /opt/build-inputs/download_os_packages.py --root /opt/build-packages && dpkg -i /opt/build-packages/*.deb && rm -f /opt/build-packages/*.deb

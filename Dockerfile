# RCPCC (ICRA 2025) - real-time LiDAR point cloud compression, CPU-only.
#
# Build:   docker build -t rcpcc .
#
# Headless demo (default): encode + decode the 5 bundled KITTI Velodyne scans at
# compression levels 0-5 plus the paper's Table III setting
# (level 6 = 0.5,0.5,0.3,0.2), print compression ratio, encode/decode time and
# nearest-neighbour reconstruction error, and end with "[demo] RESULT: PASS|FAIL".
#          docker run --rm rcpcc
#          docker run --rm -e RCPCC_LEVELS=3 rcpcc                       # one level
#          docker run --rm -v /path/to/velodyne:/data:ro -e RCPCC_DATA=/data rcpcc
#
# Upstream example with the PCL viewer (Linux host with X11):
#          xhost +local:docker
#          docker run --rm -it -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix -w /tmp \
#              rcpcc /rcpcc/build/rcpcc/example /rcpcc/test_file/0000000000.bin 0
#
# Build parallelism is capped with MAKE_JOBS (default 3).

FROM ubuntu:22.04

ARG MAKE_JOBS=3
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake \
        libopencv-dev libfftw3-dev libzstd-dev libpcl-dev libboost-all-dev \
    && rm -rf /var/lib/apt/lists/*

COPY . /rcpcc
WORKDIR /rcpcc

# src/CMakeLists.txt hard-codes OpenCV_DIR to the authors' home directory;
# point that path at the distribution's OpenCV config instead of editing upstream.
RUN mkdir -p /home/zoratt/opencv-4.4.0 \
    && ln -s /usr/lib/x86_64-linux-gnu/cmake/opencv4 /home/zoratt/opencv-4.4.0/build \
    && cmake -S docker -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j"${MAKE_JOBS}" \
    && chmod +x docker/run_demo.sh

RUN useradd -m -u 1000 rcpcc
USER rcpcc

CMD ["/rcpcc/docker/run_demo.sh"]

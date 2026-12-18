---
venue: ICRA
year: 2025
repo: HITSZ-NRSL__RCPCC
url: https://github.com/HITSZ-NRSL/RCPCC
commit: f05c304
paper: Real-Time LiDAR Point Cloud Compression and Transmission for Resource-Constrained Robots
languages: C++
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/CMakeLists.txt, docker/rcpcc_bench.cpp, docker/run_demo.sh
base_image: ubuntu:22.04
gpu_required: "no"
data: bundled (5 KITTI raw Velodyne scans in test_file/, 9.4 MB)
demo: headless encode+decode of the 5 bundled KITTI scans at compression levels 0-5 plus the paper's Table III setting (0.5,0.5,0.3,0.2), reporting compression ratio, encode/decode time and nearest-neighbour reconstruction error
run_command: docker build -t osrr/hitsz-nrsl__rcpcc:demo . && docker run --rm --cpus=3 osrr/hitsz-nrsl__rcpcc:demo
result: partial
result_detail: "5 scans x 7 settings encoded and decoded, [demo] RESULT: PASS. Levels 0-5 give mean ratios 53/64/72/148/179/570x, encode 59-7 ms, decode 16-2 ms, restored-to-original NN error 3.9-10.1 cm. The paper's Table III setting gives 118x, encode 28 ms, decode 9 ms (paper: about 60x, 41.06/11.35 ms on an i7-12650H), NN error 6.2 cm. Upstream example (level 0) gives the same 53.38:1 ratio before it aborts at the PCL viewer with no X display."
fixes: OpenCV_DIR hard-coded to the authors' home (/home/zoratt/opencv-4.4.0/build) so it is symlinked in the image to the system OpenCV 4.5 cmake dir; headless benchmark driver added because example.cpp always opens two PCL viewers; benchmark decodes with ksample=1 because example.cpp passes q_level as the decoder's up-sampling factor (RCPCC_KSAMPLE=level reproduces that)
image_size: 2.9 GB
build_minutes: 3
work_minutes: 40
date: "2026-12-18"
---

## Summary

RCPCC is a CPU-only C++ library that compresses LiDAR point clouds: range-image projection, surface fitting on 4x4 tiles, SA-DCT on the unfitted points, then quantization and zstd. It builds on Ubuntu 22.04 (PCL 1.12, OpenCV 4.5, Boost 1.74). The only change needed is a symlink for the authors' hard-coded `OpenCV_DIR`. The upstream `example` needs an X display, so I added a headless benchmark (`docker/rcpcc_bench.cpp`). It is linked against the unmodified `pcc_lib`. It encodes and decodes the 5 bundled KITTI scans at every compression level and prints the compression ratio, the encode/decode time and the reconstruction error. Every run decodes correctly. Timings are in the same range as the paper's (tens of ms to encode, about 10 ms to decode). The paper's Table III parameter tuple gives about 2x the paper's ratio (see Limitations).

## Repository

- `src/`: `pcc_lib` (encoder/decoder modules, SA-DCT, serializer with `quantization_dict`, zstd binary compressor) and `example.cpp` (encode, decode, write `decompressed.ply`, two PCL viewers).
- `test_file/`: 5 KITTI raw Velodyne `.bin` scans.
- No tests and no Docker files. The transmission framework from the paper is not released (stated in the README).

## Steps

1. Read the README, `src/CMakeLists.txt` and `example.cpp`. CMake 3.20 or newer is required and PCL 1.10 or newer, so I chose Ubuntu 22.04 (cmake 3.22, PCL 1.12). All dependencies come from apt.
2. `src/CMakeLists.txt` contains `set(OpenCV_DIR "/home/zoratt/opencv-4.4.0/build")`. Instead of editing it, the Dockerfile symlinks that path to `/usr/lib/x86_64-linux-gnu/cmake/opencv4`. `docker/CMakeLists.txt` runs `add_subdirectory(../src)` and adds the benchmark target. The build passes with `-j3` (MAKE_JOBS=3), with only `-Wnarrowing` warnings in `serializer.cpp`.
3. Upstream `example` (`-w /tmp`, level 0): prints `Compression ratio: 53.38:1` and `Saved decompressed point cloud to decompressed.ply`, then aborts at `vtkXOpenGLRenderWindow ... bad X server connection` (no display, as expected).
4. Wrote `docker/rcpcc_bench.cpp`. My first version redirected `std::cout` to hide the library's progress prints. After the redirect, none of the benchmark's own lines were printed. I dropped the redirect, and `run_demo.sh` now filters the output down to `[bench]/[summary]/[demo]` lines (`RCPCC_VERBOSE=1` keeps everything).
5. At levels 2, 4 and 6, the decoder returned 1.3x to 6.4x more points than the input. Cause: `DecoderModule(data, tile, use_compress, ksample)` takes an up-sampling factor for fitted tiles as its 4th argument, and `example.cpp` passes `q_level` there. The benchmark now uses ksample=1 by default, which is plain reconstruction; the decoder reads the quantization parameters from the stream anyway. `RCPCC_KSAMPLE=level` reproduces the example's behaviour.
6. Added level 6: the bench fills the unused `quantization_dict[6]` (declared `extern` in `serializer.h`) from `RCPCC_PARAMS`, which defaults to the paper's Table III setting `0.5,0.5,0.3,0.2`.
7. Runs used `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void` and ran as the non-root user `rcpcc`. A whole run takes about 7 s.

## Result

Default run (`docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/hitsz-nrsl__rcpcc:demo`):

```
[demo] 5 scans from /rcpcc/test_file, levels 0,1,2,3,4,5,6, nproc=16
[bench] level 6 = RCPCC_PARAMS 0.5,0.5,0.3,0.2
[bench] decoder ksample = 1
[bench] level scan points restored ratio enc_ms dec_ms mae_rest2orig_cm mae_orig2rest_cm
[summary] level=0 scans=5 mean_ratio=53.02 mean_enc_ms=59.18 mean_dec_ms=16.24 restored_points_pct=35.22 mae_rest2orig_cm=3.88 mae_orig2rest_cm=5.93
[summary] level=1 scans=5 mean_ratio=64.09 mean_enc_ms=46.86 mean_dec_ms=14.16 restored_points_pct=35.22 mae_rest2orig_cm=5.45 mae_orig2rest_cm=7.18
[summary] level=2 scans=5 mean_ratio=71.95 mean_enc_ms=43.17 mean_dec_ms=12.53 restored_points_pct=35.22 mae_rest2orig_cm=6.61 mae_orig2rest_cm=8.35
[summary] level=3 scans=5 mean_ratio=147.94 mean_enc_ms=22.99 mean_dec_ms=7.64 restored_points_pct=13.97 mae_rest2orig_cm=6.22 mae_orig2rest_cm=14.33
[summary] level=4 scans=5 mean_ratio=178.61 mean_enc_ms=18.89 mean_dec_ms=6.61 restored_points_pct=13.97 mae_rest2orig_cm=6.52 mae_orig2rest_cm=14.68
[summary] level=5 scans=5 mean_ratio=570.03 mean_enc_ms=7.06 mean_dec_ms=1.82 restored_points_pct=3.77 mae_rest2orig_cm=10.06 mae_orig2rest_cm=31.33
[bench] 6 0000000000.bin 122626 33766 120.49 28.94 9.35 6.16 10.67
[bench] 6 0000000001.bin 122619 33737 113.73 27.85 9.12 6.15 10.77
[bench] 6 0000000002.bin 122662 33697 120.04 29.71 9.68 6.08 10.70
[bench] 6 0000000003.bin 122581 33709 120.35 27.74 9.15 6.16 10.72
[bench] 6 0000000004.bin 122504 33732 117.17 26.53 9.11 6.18 10.63
[summary] level=6 scans=5 mean_ratio=118.36 mean_enc_ms=28.15 mean_dec_ms=9.28 restored_points_pct=27.51 mae_rest2orig_cm=6.15 mae_orig2rest_cm=10.70
[demo] RESULT: PASS
```

Ratio = `.bin` file size (16 bytes/point, xyz+intensity) / compressed stream size. Errors are the mean nearest-neighbour distance, restored->original (accuracy) and original->restored (coverage), in cm. `restored_points_pct` is low because the range image keeps one point per pixel (for example 0.5 deg azimuth at level 0 gives about 43k of the 122k points).

With `RCPCC_KSAMPLE=level` (example.cpp behaviour), level 6 restores 645% of the input points and decodes in 73 ms, with NN error 5.2 cm.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/HITSZ-NRSL__RCPCC.git
cd HITSZ-NRSL__RCPCC
docker build -t osrr/hitsz-nrsl__rcpcc:demo .
docker run --rm osrr/hitsz-nrsl__rcpcc:demo
# options: -e RCPCC_LEVELS=0,6  -e RCPCC_PARAMS=0.5,0.5,0.3,0.2  -e RCPCC_KSAMPLE=level
#          -v <velodyne_dir>:/data:ro -e RCPCC_DATA=/data
```

## Limitations / notes

- Evaluated only on the 5 bundled scans. The paper's KITTI, MaiCity and detection experiments need data that requires registration (KITTI) and downstream pipelines (KISS-ICP, VDBFusion, PointPillars), so they were not run. The transmission framework is not released.
- Compression ratio at the paper's Table III setting (0.5,0.5,0.3,0.2): 118x here against about 60x in the paper. The ratio definition, original size / final binary size, is the same, but the paper does not say which original size it uses or in what order the tuple's entries are given. In the code, entry 0 of the dict is used as the vertical (row) resolution, while the README calls it "pitch". So the parameter mapping may differ. Encode/decode times (28/9 ms on 3 CPU cores) match the paper's 41/11 ms on an i7-12650H in magnitude.
- The NN errors are my own metric, not the paper's MAE, which is not precisely defined.
- Upstream quirk to note: `example.cpp` passes the compression level as the decoder's `ksample` up-sampling factor, so levels 2 and up return densified clouds.
- CPU only. The host GPU was not used and is not needed.

## Reviewer note (2026-12-18)

Downgraded from success to partial.

Reasons:
- At the paper's Table III setting the compression ratio is 118x, against about 60x in the paper. The gap is unexplained: the paper's size reference and parameter order are unclear.
- The NN error is our own metric, not the paper's MAE.
- Only the 5 bundled scans were used (KITTI needs registration), and the downstream experiments were not run.
- Encode and decode times (28/9 ms vs 41.06/11.35 ms) match in magnitude.

Confirmed in the source:
- `src/CMakeLists.txt:11` hard-codes `OpenCV_DIR "/home/zoratt/opencv-4.4.0/build"`.
- `example.cpp:120` constructs `DecoderModule(encoded_data, 4, true, q_level)`, but the 4th parameter is `ksample` (`decoder_module.cpp:16`). It triggers the up-sampling path when greater than 1 (`:38-41`), so the example decodes levels 2 and up with up-sampling.
- Only untracked files were added to the repo.

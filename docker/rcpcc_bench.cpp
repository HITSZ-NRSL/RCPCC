// Headless benchmark for RCPCC (replication helper, not part of upstream).
//
// For every input KITTI-style .bin scan and every compression level, it encodes the
// scan with EncoderModule, decodes it with DecoderModule (the same calls as
// src/example.cpp) and reports:
//   - compression ratio  = input .bin size / compressed byte stream size (paper definition)
//   - encode / decode wall time (ms)
//   - restored point count vs. input point count
//   - accuracy: mean nearest-neighbour distance restored->original and original->restored (cm)
// Level 6 is free in upstream's quantization_dict; if RCPCC_PARAMS="a,b,c,d" is set
// it is filled with those four values (pitch res, yaw res, fitting threshold,
// DCT quantization step), e.g. the paper's Table III setting 0.5,0.5,0.3,0.2.
// The 4th DecoderModule argument is an up-sampling factor ("ksample") for fitted
// surface tiles, not the compression level: src/example.cpp passes q_level there,
// which densifies the output for levels >= 2. Here it is RCPCC_KSAMPLE (default 1,
// plain reconstruction); RCPCC_KSAMPLE=level reproduces example.cpp's behaviour.
// Usage: rcpcc_bench <level list, e.g. 0,1,2,3,4,5> <scan.bin> [scan.bin ...]
// Exit code 0 only if every run decoded a non-empty cloud with a ratio > 1.

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_types.h>

#include "modules/decoder_module.h"
#include "modules/encoder_module.h"
#include "modules/serializer.h"
#include "../utils/struct.h"
#include "../utils/utils.h"

namespace
{
pcl::PointCloud<pcl::PointXYZ>::Ptr toPcl(const std::vector<point_cloud> &pts)
{
  pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
  cloud->reserve(pts.size());
  for (const auto &p : pts)
  {
    cloud->push_back(pcl::PointXYZ(p.x, p.y, p.z));
  }
  return cloud;
}

double meanNnDistance(const pcl::PointCloud<pcl::PointXYZ>::Ptr &query,
                      const pcl::PointCloud<pcl::PointXYZ>::Ptr &reference)
{
  if (query->empty() || reference->empty())
  {
    return NAN;
  }
  pcl::KdTreeFLANN<pcl::PointXYZ> tree;
  tree.setInputCloud(reference);
  std::vector<int> idx(1);
  std::vector<float> sq(1);
  double sum = 0.0;
  for (const auto &p : query->points)
  {
    tree.nearestKSearch(p, 1, idx, sq);
    sum += std::sqrt(sq[0]);
  }
  return sum / static_cast<double>(query->size());
}

}  // namespace

int main(int argc, char **argv)
{
  if (argc < 3)
  {
    std::cerr << "Usage: " << argv[0] << " <levels e.g. 0,2,4> <scan.bin> [scan.bin ...]" << std::endl;
    return 2;
  }
  std::vector<int> levels;
  {
    std::stringstream ss(argv[1]);
    std::string tok;
    while (std::getline(ss, tok, ','))
    {
      levels.push_back(std::stoi(tok));
    }
  }

  const char *custom = std::getenv("RCPCC_PARAMS");
  if (custom != nullptr && *custom != '\0')
  {
    std::stringstream ss(custom);
    std::string tok;
    for (int k = 0; k < 4 && std::getline(ss, tok, ','); ++k)
    {
      quantization_dict[6][k] = std::stod(tok);
    }
    std::cout << "[bench] level 6 = RCPCC_PARAMS " << custom << std::endl;
  }

  const char *ks_env = std::getenv("RCPCC_KSAMPLE");
  const std::string ks_str = (ks_env != nullptr && *ks_env != '\0') ? ks_env : "1";
  std::cout << "[bench] decoder ksample = " << ks_str << std::endl;

  bool ok = true;
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "[bench] level scan points restored ratio enc_ms dec_ms mae_rest2orig_cm mae_orig2rest_cm" << std::endl;
  for (int level : levels)
  {
    double s_ratio = 0, s_enc = 0, s_dec = 0, s_e1 = 0, s_e2 = 0, s_keep = 0;
    int n = 0;
    for (int f = 2; f < argc; ++f)
    {
      const std::string fname = argv[f];
      std::vector<point_cloud> pts;
      load_pcloud(fname, pts);
      auto original = toPcl(pts);

      std::ifstream in(fname, std::ios::binary | std::ios::ate);
      const double in_size = static_cast<double>(in.tellg());

      std::vector<char> data;
      std::vector<point_cloud> restored;
      double enc_ms, dec_ms;
      {
        auto t0 = std::chrono::steady_clock::now();
        EncoderModule encoder(4, level);
        data = encoder.encodeToData(pts, true);
        auto t1 = std::chrono::steady_clock::now();
        const int ksample = (ks_str == "level") ? level : std::stoi(ks_str);
        DecoderModule decoder(data, 4, true, ksample);
        auto t2 = std::chrono::steady_clock::now();
        restored = decoder.restored_pcloud;
        enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        dec_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
      }
      auto rest = toPcl(restored);
      const double ratio = data.empty() ? 0.0 : in_size / static_cast<double>(data.size());
      const double e1 = 100.0 * meanNnDistance(rest, original);
      const double e2 = 100.0 * meanNnDistance(original, rest);
      const std::string base = fname.substr(fname.find_last_of('/') + 1);
      std::cout << "[bench] " << level << " " << base << " " << original->size() << " " << rest->size() << " "
                << ratio << " " << enc_ms << " " << dec_ms << " " << e1 << " " << e2 << std::endl;
      if (rest->empty() || !(ratio > 1.0) || std::isnan(e1))
      {
        ok = false;
      }
      s_ratio += ratio;
      s_enc += enc_ms;
      s_dec += dec_ms;
      s_e1 += e1;
      s_e2 += e2;
      s_keep += static_cast<double>(rest->size()) / static_cast<double>(original->size());
      ++n;
    }
    std::cout << "[summary] level=" << level << " scans=" << n << " mean_ratio=" << s_ratio / n
              << " mean_enc_ms=" << s_enc / n << " mean_dec_ms=" << s_dec / n
              << " restored_points_pct=" << 100.0 * s_keep / n << " mae_rest2orig_cm=" << s_e1 / n
              << " mae_orig2rest_cm=" << s_e2 / n << std::endl;
  }
  std::cout << "[demo] RESULT: " << (ok ? "PASS" : "FAIL") << std::endl;
  return ok ? 0 : 1;
}

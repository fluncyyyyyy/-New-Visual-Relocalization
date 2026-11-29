/*
Copyright (c) 2010-2016, Mathieu Labbe - IntRoLab - Universite de Sherbrooke
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the Universite de Sherbrooke nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#include <algorithm>
#include <rtabmap/core/DBDriver.h>
#include <rtabmap/core/Signature.h>
#include <rtabmap/core/RegistrationVis.h>
#include <rtabmap/core/RegistrationInfo.h>
#include <rtabmap/core/util3d_transforms.h>
#include <rtabmap/utilite/UException.h>
#include <rtabmap/utilite/ULogger.h>
#include <rtabmap/utilite/UStl.h>
#include <opencv2/opencv.hpp>
#include <mutex>
#include <memory>
#include <functional>
#include <chrono>
#include <iostream>
#include <fstream>
#include <tuple>
#include <cmath>
#define RCLCPP_WARN(logger, ...) fprintf(stderr, __VA_ARGS__)
#define RCLCPP_ERROR(logger, ...) fprintf(stderr, __VA_ARGS__)
#define RCLCPP_INFO(logger, ...) fprintf(stderr, __VA_ARGS__)
struct rmw_request_id_t {};
namespace rtabmap_msgs { namespace srv { struct RegisterKfToRef {
  struct Request { int new_id=0, ref_id=0, min_inliers=15; double fx=0,fy=0,cx=0,cy=0,ref_stamp=0;
    std::string ref_image_path,ref_depth_path; std::vector<double> ref_local_transform; };
  struct Response { bool success=false; int inliers=0; std::string message; double fit=0;
    rtabmap::Transform transform,pnp_transform; bool pnp_available=false;
    double pnp_variance=0,pnp_distribution=0,pnp_ratio=0,pnp_xy_covariance=0,pnp_yaw_covariance=0; };
}; }}
namespace rtabmap_conversions {
void transformToGeometryMsg(const rtabmap::Transform &t,rtabmap::Transform &out) {out=t;}
}
struct QueryStore {
  rtabmap::Signature query;
  bool getMemory() const {return query.id()!=0;}
  rtabmap::Signature getSignatureCopy(int id,bool,bool,bool,bool,bool,bool) const {
    return id==query.id()?query:rtabmap::Signature();
  }
};
struct PairRunner {
  QueryStore rtabmap_; rtabmap::ParametersMap parameters_;
  std::string querySource_;
  int genRegScanMinCount_=5, regGate2dMin_=20;
  template<class F> bool runOnProcessing(F f) { f();return true; }
  int get_logger() {return 0;}
  void registerKfToRefCallback(const std::shared_ptr<rmw_request_id_t>,
    const std::shared_ptr<rtabmap_msgs::srv::RegisterKfToRef::Request>,
    std::shared_ptr<rtabmap_msgs::srv::RegisterKfToRef::Response>);
};

static void generateRegScanFromDepth(rtabmap::SensorData & data, int minCount,
		std::vector<cv::Vec2f> * floorCellsOut = 0)
{
	cv::Mat depth = data.depthRaw();
	if(depth.empty() || data.cameraModels().size() != 1 || !data.laserScanRaw().isEmpty())
		return;
	const rtabmap::CameraModel & m = data.cameraModels()[0];
	if(!m.isValidForProjection())
		return;
	const int ds = 2;
	cv::Mat d2;
	cv::resize(depth, d2, cv::Size(depth.cols / ds, depth.rows / ds), 0, 0, cv::INTER_NEAREST);
	float fx = m.fx() / ds, fy = m.fy() / ds, cx = m.cx() / ds, cy = m.cy() / ds;
	// flatten pitch/roll of base->camera (matches the validated python pipeline)
	rtabmap::Transform body = m.localTransform() * rtabmap::CameraModel::opticalRotation().inverse();
	float rr_, pp_, yw_;
	body.getEulerAngles(rr_, pp_, yw_);
	rtabmap::Transform T = rtabmap::Transform(body.x(), body.y(), body.z(), 0, 0, yw_) *
			rtabmap::CameraModel::opticalRotation();
	const float RES = 0.05f;
	std::map<std::pair<int, int>, int> cells;
	std::map<std::pair<int, int>, int> floorCells;
	const bool mm = d2.type() == CV_16UC1;
	for(int v = 0; v < d2.rows; ++v)
	{
		for(int u = 0; u < d2.cols; ++u)
		{
			float z = mm ? d2.at<uint16_t>(v, u) * 0.001f : d2.at<float>(v, u);
			if(z < 0.25f || z > 6.0f || !std::isfinite(z)) continue;
			cv::Point3f pb = rtabmap::util3d::transformPoint(cv::Point3f((u - cx) * z / fx, (v - cy) * z / fy, z), T);
			if(pb.z >= 0.05f && pb.z <= 0.50f)
			{
				cells[{(int)std::floor(pb.x / RES), (int)std::floor(pb.y / RES)}]++;
			}
			else if(floorCellsOut && pb.z >= -0.10f && pb.z < 0.05f &&
					pb.x * pb.x + pb.y * pb.y <= 6.0f * 6.0f)
			{
				// observed-floor band, same recipe as LocalGridMaker Grid/FloorFromDepth
				floorCells[{(int)std::floor(pb.x / RES), (int)std::floor(pb.y / RES)}]++;
			}
		}
	}
	if(floorCellsOut)
	{
		for(const auto & c : floorCells)
			if(c.second >= 2)
				floorCellsOut->push_back(cv::Vec2f(c.first.first * RES + RES / 2, c.first.second * RES + RES / 2));
	}
	std::vector<cv::Point2f> pts;
	for(const auto & c : cells)
		if(c.second >= minCount)
			pts.emplace_back(c.first.first * RES + RES / 2, c.first.second * RES + RES / 2);
	// radius SOR: keep cells with >=4 neighbours (incl. self) within 0.15m (N~300: brute force)
	std::vector<cv::Point2f> kept;
	for(size_t i = 0; i < pts.size(); ++i)
	{
		int nb = 0;
		for(size_t j = 0; j < pts.size(); ++j)
		{
			float dx = pts[i].x - pts[j].x, dy = pts[i].y - pts[j].y;
			if(dx * dx + dy * dy <= 0.15f * 0.15f && ++nb >= 4) break;
		}
		if(nb >= 4) kept.push_back(pts[i]);
	}
	if(kept.size() < 5) return;
	cv::Mat scan(1, (int)kept.size(), CV_32FC2);
	for(size_t i = 0; i < kept.size(); ++i)
		scan.at<cv::Vec2f>(0, (int)i) = cv::Vec2f(kept[i].x, kept[i].y);
	data.setLaserScan(rtabmap::LaserScan(scan, (int)kept.size(), 6.0f, rtabmap::LaserScan::kXY));
}

struct OrbFeat { std::vector<cv::KeyPoint> kp; cv::Mat desc; };
static std::mutex gRegCacheMtx;
using OrbKey = std::tuple<std::string, int, double>;
static std::map<OrbKey, OrbFeat> gOrbCache;
static std::map<int, std::vector<double> > gArsSpecCache;
static void clearRegistrationCaches()
{
	std::lock_guard<std::mutex> lk(gRegCacheMtx);
	gOrbCache.clear();gArsSpecCache.clear();
}


static OrbFeat orbOf(const std::string & source, int id, double stamp, const cv::Mat & img)
{
	std::lock_guard<std::mutex> lk(gRegCacheMtx);
	const OrbKey key(source, id, stamp);
	auto it = gOrbCache.find(key);
	if(it != gOrbCache.end()) return it->second;
	OrbFeat f;
	if(!img.empty())
	{
		cv::Mat g = img;
		if(img.channels() == 3) cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
		cv::Ptr<cv::ORB> orb = cv::ORB::create(1500);
		orb->detectAndCompute(g, cv::noArray(), f.kp, f.desc);
	}
	// Return by value (Mat retains shared ownership) so eviction cannot invalidate a caller.
	if(gOrbCache.size() >= 512) gOrbCache.erase(gOrbCache.begin());
	return gOrbCache.emplace(key, std::move(f)).first->second;
}

static int match2dInliers(int idA, const cv::Mat & imgA, int idB, const cv::Mat & imgB,
		const std::string & sourceA, double stampA, const std::string & sourceB, double stampB)
{
	const OrbFeat A = orbOf(sourceA, idA, stampA, imgA);
	const OrbFeat B = orbOf(sourceB, idB, stampB, imgB);
	const std::vector<cv::KeyPoint> & ka = A.kp; const cv::Mat & da = A.desc;
	const std::vector<cv::KeyPoint> & kb = B.kp; const cv::Mat & db = B.desc;
	if(da.rows < 20 || db.rows < 20) return 0;
	cv::BFMatcher bf(cv::NORM_HAMMING);
	std::vector<std::vector<cv::DMatch> > knn;
	bf.knnMatch(da, db, knn, 2);
	std::vector<cv::Point2f> pa, pb;
	for(const auto & m : knn)
		if(m.size() == 2 && m[0].distance < 0.75f * m[1].distance)
		{ pa.push_back(ka[m[0].queryIdx].pt); pb.push_back(kb[m[0].trainIdx].pt); }
	if((int)pa.size() < 8) return 0;
	std::vector<uchar> mask;
	cv::findFundamentalMat(pa, pb, cv::FM_RANSAC, 2.0, 0.999, mask);
	int n = 0; for(uchar v : mask) n += v ? 1 : 0;
	return n;
}


// Candidate-only secondary visual identity gate. Independent of truth/pose IDs.
static int sift2dInliers(const cv::Mat & imgA,const cv::Mat & imgB)
{
    cv::Mat a,b,da,db;std::vector<cv::KeyPoint> ka,kb;
    if(imgA.channels()==3) cv::cvtColor(imgA,a,cv::COLOR_BGR2GRAY);else a=imgA;
    if(imgB.channels()==3) cv::cvtColor(imgB,b,cv::COLOR_BGR2GRAY);else b=imgB;
    auto sift=cv::SIFT::create(2500);
    sift->detectAndCompute(a,cv::noArray(),ka,da);
    sift->detectAndCompute(b,cv::noArray(),kb,db);
    if(da.rows<20 || db.rows<20) return 0;
    std::vector<std::vector<cv::DMatch>> ab,ba;
    cv::BFMatcher matcher(cv::NORM_L2);matcher.knnMatch(da,db,ab,2);matcher.knnMatch(db,da,ba,2);
    std::vector<cv::Point2f> pa,pb;
    for(const auto & m:ab) if(m.size()==2 && m[0].distance<.75f*m[1].distance) {
        const auto & reverse=ba[m[0].trainIdx];
        if(reverse.size()==2 && reverse[0].trainIdx==m[0].queryIdx && reverse[0].distance<.75f*reverse[1].distance) {
            pa.push_back(ka[m[0].queryIdx].pt);pb.push_back(kb[m[0].trainIdx].pt);
        }
    }
    if(pa.size()<20)return 0;
    std::vector<uchar> mask;cv::findFundamentalMat(pa,pb,cv::FM_RANSAC,2.,.999,mask);
    int n=0;for(uchar v:mask)n+=v?1:0;return n;
}

static std::vector<cv::Point2f> scanPoints(const rtabmap::LaserScan & ls, size_t maxN = 200)
{
	std::vector<cv::Point2f> P;
	const cv::Mat & m = ls.data();
	if(m.empty()) return P;
	int ch = m.channels();
	for(int i = 0; i < m.cols; ++i)
	{
		const float * p = m.ptr<float>(0) + i * ch;
		if(std::isfinite(p[0]) && std::isfinite(p[1])) P.emplace_back(p[0], p[1]);
	}
	if(P.size() > maxN)   // deterministic decimation (keeps spatial spread)
	{
		std::vector<cv::Point2f> Q; Q.reserve(maxN);
		double step = (double)P.size() / maxN;
		for(size_t k = 0; k < maxN; ++k) Q.push_back(P[(size_t)(k * step)]);
		P.swap(Q);
	}
	return P;
}

static std::vector<double> arsSpectrum(const std::vector<cv::Point2f> & P, double sigma, int nT)
{
	std::vector<double> S(nT, 0.0);
	const int n = (int)P.size();
	if(n < 2) return S;
	const double v = 2.0 * sigma * sigma, coef = 2.0 / std::sqrt(2.0 * M_PI * v), inv2v = 1.0 / (2.0 * v);
	std::vector<double> ct(nT), st(nT);
	for(int k = 0; k < nT; ++k) { double th = k * M_PI / nT; ct[k] = std::cos(th); st[k] = std::sin(th); }
	for(int i = 0; i < n; ++i)
		for(int j = i + 1; j < n; ++j)
		{
			const double dx = P[i].x - P[j].x, dy = P[i].y - P[j].y;
			for(int k = 0; k < nT; ++k)
			{
				const double pr = dx * ct[k] + dy * st[k];
				S[k] += coef * std::exp(-pr * pr * inv2v);
			}
		}
	return S;
}

static cv::Point2d arsTranslation(const std::vector<cv::Point2f> & A,
		const std::vector<cv::Point2f> & B, const cv::Point2d & initial = cv::Point2d())
{
	cv::Point2d t = initial;  // trimmed ICP, translation only (A already derotated)
	for(int it = 0; it < 25; ++it)
	{
		std::vector<std::pair<double, cv::Point2d> > dm; dm.reserve(A.size());
		for(const auto & a : A)
		{
			double best = 1e18; cv::Point2f bp;
			for(const auto & b : B)
			{
				double dx = b.x - (a.x + t.x), dy = b.y - (a.y + t.y), d = dx * dx + dy * dy;
				if(d < best) { best = d; bp = b; }
			}
			dm.push_back({best, cv::Point2d(bp.x - (a.x + t.x), bp.y - (a.y + t.y))});
		}
		std::vector<double> ds; for(auto & e : dm) ds.push_back(e.first);
		std::nth_element(ds.begin(), ds.begin() + (size_t)(ds.size() * 0.7), ds.end());
		double q = ds[(size_t)(ds.size() * 0.7)];
		cv::Point2d step(0, 0); int cnt = 0;
		for(auto & e : dm) if(e.first <= q) { step += e.second; ++cnt; }
		if(cnt == 0) break;
		step *= 1.0 / cnt; t += step;
		if(std::hypot(step.x, step.y) < 1e-4) break;
	}
	return t;
}

// SE2 of NEW (to) in OLD (from) frame via ARS rotation + trimmed-ICP translation, with the
// overlap-aware gates: n_match>=40 (<0.2m), matched median <=8cm, matched minor-axis >=0.25m.
static const std::vector<double> & arsSpecOf(int id, const std::vector<cv::Point2f> & P, int nT)
{
	std::lock_guard<std::mutex> lk(gRegCacheMtx);
	auto it = gArsSpecCache.find(id);
	if(it != gArsSpecCache.end()) return it->second;
	return gArsSpecCache.emplace(id, arsSpectrum(P, 0.10, nT)).first->second;
}

static bool arsIcpSE2(int idOld, const std::vector<cv::Point2f> & oldP,
		int idNew, const std::vector<cv::Point2f> & newP,
		float & ox, float & oy, float & oyaw, float & ofit)
{
	if(oldP.size() < 20 || newP.size() < 20) return false;
	const int nT = 180;   // 1° grid; parabolic peak interp keeps sub-degree accuracy
	std::vector<double> Ss = arsSpecOf(idNew, newP, nT), Sd = arsSpecOf(idOld, oldP, nT);
	double ms = 0, md = 0;
	for(int k = 0; k < nT; ++k) { ms += Ss[k]; md += Sd[k]; }
	ms /= nT; md /= nT;
	int m0 = 0; double c0 = -1e18;
	for(int sh = 0; sh < nT; ++sh)      // circular corr of zero-mean spectra
	{
		double c = 0;
		for(int k = 0; k < nT; ++k) c += (Ss[(k + sh) % nT] - ms) * (Sd[k] - md);
		if(c > c0) { c0 = c; m0 = sh; }
	}
	double base = -(double)m0 * 180.0 / nT;   // deg; true rotation = base (mod 180)
	int bestN = -1; double bAng = 0; cv::Point2d bT; std::vector<double> bDist; std::vector<cv::Point2f> bRot;
	for(int q = 0; q < 4; ++q)
	{
		double ang = base + q * 90.0, ca = std::cos(ang * M_PI / 180.0), sa = std::sin(ang * M_PI / 180.0);
		std::vector<cv::Point2f> R; R.reserve(newP.size());
		for(const auto & p : newP) R.emplace_back(ca * p.x - sa * p.y, sa * p.x + ca * p.y);
		cv::Point2d t = arsTranslation(R, oldP);
		std::vector<double> dist; dist.reserve(R.size()); int nm = 0;
		for(const auto & a : R)
		{
			double best = 1e18;
			for(const auto & b : oldP)
			{
				double dx = b.x - (a.x + t.x), dy = b.y - (a.y + t.y), d = dx * dx + dy * dy;
				if(d < best) best = d;
			}
			dist.push_back(std::sqrt(best));
			if(dist.back() < 0.20) ++nm;
		}
		if(nm > bestN) { bestN = nm; bAng = ang; bT = t; bDist = dist; std::vector<cv::Point2f> RT; for(size_t i=0;i<R.size();++i) RT.emplace_back(R[i].x + t.x, R[i].y + t.y); bRot = RT; }
	}
	if(bestN < 40 || std::hypot(bT.x, bT.y) > 3.0) return false;
	std::vector<double> md2; std::vector<cv::Point2f> M;
	for(size_t i = 0; i < bDist.size(); ++i) if(bDist[i] < 0.20) { md2.push_back(bDist[i]); M.push_back(bRot[i]); }
	std::nth_element(md2.begin(), md2.begin() + md2.size() / 2, md2.end());
	if(md2[md2.size() / 2] > 0.08) return false;
	double mx = 0, my = 0;                       // minor-axis spread of matched points (kills wall-slide)
	for(const auto & p : M) { mx += p.x; my += p.y; }
	mx /= M.size(); my /= M.size();
	double sxx = 0, syy = 0, sxy = 0;
	for(const auto & p : M) { double dx = p.x - mx, dy = p.y - my; sxx += dx * dx; syy += dy * dy; sxy += dx * dy; }
	sxx /= M.size(); syy /= M.size(); sxy /= M.size();
	double tr = sxx + syy, det = sxx * syy - sxy * sxy;
	double lmin = tr / 2.0 - std::sqrt(std::max(tr * tr / 4.0 - det, 0.0));
	if(std::sqrt(std::max(lmin, 0.0)) < 0.25) return false;
	double yawRad = std::atan2(std::sin(bAng * M_PI / 180.0), std::cos(bAng * M_PI / 180.0));
	ox = (float)bT.x; oy = (float)bT.y; oyaw = (float)yawRad; ofit = (float)bestN / (float)newP.size();
	return true;
}

static float wrappedAngle(float angle)
{
	return std::atan2(std::sin(angle), std::cos(angle));
}

// Count significant, separated orientation peaks in a circular [0,pi) ARS spectrum.
// Two peaks mean that 2-D translation is observable; one dominant line leaves the
// along-line component unconstrained and trimmed ICP can slide along the wall.
static int arsStructuralPeakCount(const std::vector<double> & spectrum,
		double minProminence = 0.10, double minSeparationDeg = 15.0)
{
	if(spectrum.size() < 8) return 0;
	const int n = (int)spectrum.size();
	auto mm = std::minmax_element(spectrum.begin(), spectrum.end());
	const double range = *mm.second - *mm.first;
	if(range <= 1e-12) return 0;
	const int halfWindow = std::max(2, (int)std::lround(minSeparationDeg * n / 180.0));
	std::vector<std::pair<double, int> > candidates;
	for(int i = 0; i < n; ++i)
	{
		const double value = (spectrum[i] - *mm.first) / range;
		const double left1 = (spectrum[(i+n-1)%n] - *mm.first) / range;
		const double right1 = (spectrum[(i+1)%n] - *mm.first) / range;
		if(value < left1 || value <= right1) continue;
		double leftMin = value, rightMin = value;
		for(int k = 1; k <= halfWindow; ++k)
		{
			leftMin = std::min(leftMin, (spectrum[(i+n-k)%n] - *mm.first) / range);
			rightMin = std::min(rightMin, (spectrum[(i+k)%n] - *mm.first) / range);
		}
		const double prominence = value - std::max(leftMin, rightMin);
		if(prominence >= minProminence) candidates.push_back({value, i});
	}
	std::sort(candidates.begin(), candidates.end(),
			[](const auto & a, const auto & b){return a.first > b.first;});
	std::vector<int> selected;
	for(const auto & candidate : candidates)
	{
		bool separated = true;
		for(int index : selected)
		{
			int d = std::abs(candidate.second-index); d = std::min(d, n-d);
			if(d < halfWindow) {separated = false; break;}
		}
		if(separated) selected.push_back(candidate.second);
	}
	return (int)selected.size();
}

static float scanOverlap(const std::vector<cv::Point2f> & target,
		const std::vector<cv::Point2f> & source, float x, float y, float yaw,
		float distanceThreshold = 0.10f)
{
	if(target.empty() || source.empty()) return 0.0f;
	const float c = std::cos(yaw), s = std::sin(yaw);
	int matched = 0;
	const float threshold2 = distanceThreshold * distanceThreshold;
	for(const auto & point : source)
	{
		const float px = c*point.x-s*point.y+x;
		const float py = s*point.x+c*point.y+y;
		float best = std::numeric_limits<float>::max();
		for(const auto & reference : target)
		{
			const float dx = reference.x-px, dy = reference.y-py;
			best = std::min(best, dx*dx+dy*dy);
		}
		matched += best < threshold2 ? 1 : 0;
	}
	return (float)matched / (float)source.size();
}

void PairRunner::registerKfToRefCallback(
		const std::shared_ptr<rmw_request_id_t>,
		const std::shared_ptr<rtabmap_msgs::srv::RegisterKfToRef::Request> req,
		std::shared_ptr<rtabmap_msgs::srv::RegisterKfToRef::Response> res)
{
	res->success = false; res->inliers = 0; res->message = ""; res->fit = 0.0;
	if(!rtabmap_.getMemory())
	{
		res->message = "Memory not initialized";
		return;
	}
	int newId = req->new_id;
	int refId = req->ref_id;
	int minInliers = req->min_inliers > 0 ? req->min_inliers : 15;

	// --- NEW keyframe (the query, "to") from working memory, copied ON the processing group ---
	struct CopyJob { rtabmap::Signature newS; };
	auto job = std::make_shared<CopyJob>();
	bool copied = runOnProcessing([this, job, newId]()
	{
		job->newS = rtabmap_.getSignatureCopy(newId, true, true, false, false, true, false);
	});
	if(!copied)
	{
		res->message = "signature copy timed out";
		RCLCPP_WARN(get_logger(), "register_kf_to_ref: %s (new=%d)", res->message.c_str(), newId);
		return;
	}
	rtabmap::Signature toS = std::move(job->newS);
	if(toS.id() == 0)
	{
		res->message = "new keyframe not found in working memory";
		RCLCPP_WARN(get_logger(), "register_kf_to_ref: %s (new=%d)", res->message.c_str(), newId);
		return;
	}
	toS.sensorData().uncompressData();

	// --- REFERENCE keyframe (the anchor, "from") built straight from the map FOLDER ---
	cv::Mat refRgb = cv::imread(req->ref_image_path, cv::IMREAD_COLOR);
	if(refRgb.empty())
	{
		res->message = "cannot read reference RGB";
		return;
	}

	// gate1: raw 2D matching (scene similarity, depth-free) — identical to register_and_add_link
	const std::string liveSource = querySource_.empty()
		? "live:" + std::to_string(reinterpret_cast<std::uintptr_t>(this)) : querySource_;
	int inl2d = match2dInliers(refId, refRgb, newId, toS.sensorData().imageRaw(),
		"reference:" + req->ref_image_path, req->ref_stamp, liveSource, toS.getStamp());
    bool useSiftFallback = false;
    if(inl2d < regGate2dMin_) {
        int alternative=sift2dInliers(refRgb,toS.sensorData().imageRaw());
        if(alternative>=regGate2dMin_) {inl2d=alternative;useSiftFallback=true;}
    }
    const bool weakVisualGate = inl2d < regGate2dMin_;

	cv::Mat refDepth = cv::imread(req->ref_depth_path, cv::IMREAD_UNCHANGED);
	if(refDepth.empty())
	{
		res->message = uFormat("cannot read ref folder files (%s / %s)",
				req->ref_image_path.c_str(), req->ref_depth_path.c_str());
		RCLCPP_WARN(get_logger(), "register_kf_to_ref: %s", res->message.c_str());
		return;
	}
	if(req->ref_local_transform.size() != 12)
	{
		res->message = "ref_local_transform must have 12 elements (3x4 row-major)";
		return;
	}
	const std::vector<double> & L = req->ref_local_transform;
	rtabmap::Transform refLocal(
			(float)L[0], (float)L[1], (float)L[2],  (float)L[3],
			(float)L[4], (float)L[5], (float)L[6],  (float)L[7],
			(float)L[8], (float)L[9], (float)L[10], (float)L[11]);
	rtabmap::CameraModel refModel(req->fx, req->fy, req->cx, req->cy, refLocal, 0.0,
			cv::Size(refRgb.cols, refRgb.rows));
	rtabmap::SensorData refData(refRgb, refDepth, refModel, refId, req->ref_stamp);
	rtabmap::Signature fromS(refId, -1, 0, req->ref_stamp, std::string(),
			rtabmap::Transform(), rtabmap::Transform(), refData);

	// New cross-session policy (the historical independent ARS implementation remains
	// available above for old experiment reproduction): PnP establishes identity and pose;
	// ARS validates its yaw. Only two-direction scans make xy observable enough to permit
	// PnP-initialized ARS(yaw)+trimmed-ICP(xy) refinement. ARS never recalls failed PnP.
	rtabmap::RegistrationInfo info;
	rtabmap::Transform tPnp;
    bool depthVerified=false;std::string depthReport="insufficient query-depth support";
	try
	{
        rtabmap::Transform bestPnp;rtabmap::RegistrationInfo bestInfo;
        bool bestDepthVerified=false;std::string bestDepthReport;
        for(int visualAttempt=useSiftFallback?1:0;visualAttempt<3;++visualAttempt) {
        depthVerified=false;depthReport="insufficient query-depth support";
        info=rtabmap::RegistrationInfo();
        rtabmap::ParametersMap registrationParameters=parameters_;
        if(visualAttempt>=1) {
            registrationParameters["Vis/FeatureType"]="1";
            registrationParameters["Vis/MaxFeatures"]="2500";
            registrationParameters["Vis/CorNNType"]="1";
            // RGB-only observations can still constrain PnP when their query
            // depth is missing. Query depth is validated separately when present.
            registrationParameters["Vis/DepthAsMask"]="false";
            registrationParameters["Vis/CorNNDR"]="0.75";
            registrationParameters["Vis/Iterations"]="1000";
        }
        if(visualAttempt==2) {
            // Retain more low-contrast/repeated-scene features for metric matching.
            // No change to residual, spatial support, planarity or consensus gates.
            registrationParameters["Vis/MaxFeatures"]="5000";
            // Include weak-texture features only in the metric fallback.
            // All depth residual, support/spread and consensus gates stay fixed.
            registrationParameters["SIFT/ContrastThreshold"]="0.005";
            registrationParameters["Vis/EstimationType"]="0";
            registrationParameters["Vis/BundleAdjustment"]="0";
            // Exact matching avoids approximate-neighbor variability in the
            // low-support fallback; allow more robust-estimation hypotheses.
            registrationParameters["Vis/CorNNType"]="3";
            registrationParameters["Vis/Iterations"]="10000";
        }
        rtabmap::RegistrationVis reg(registrationParameters);
		rtabmap::Signature fromMod = fromS, toMod = toS;
		fromMod.removeAllWords();
		toMod.removeAllWords();
		tPnp = reg.computeTransformationMod(
				fromMod, toMod, rtabmap::Transform(), &info);
        if(!tPnp.isNull()) {

        // PnP uses reference 3D -> query 2D. Check the independent query depth
        // at the same matched features before trusting it over changed structure.
        std::vector<double> residuals;std::vector<cv::Point2f> imageSupport;
        for(int id:info.inliersIDs) {
            if(fromMod.getWords().count(id)!=1 || toMod.getWords().count(id)!=1)continue;
            int ia=fromMod.getWords().find(id)->second,ib=toMod.getWords().find(id)->second;
            if(ia<0 || ib<0 || ia>=(int)fromMod.getWords3().size() || ib>=(int)toMod.getWords3().size())continue;
            cv::Point3f a=fromMod.getWords3()[ia],b=toMod.getWords3()[ib];
            if(!std::isfinite(a.x)||!std::isfinite(a.y)||!std::isfinite(a.z)||
               !std::isfinite(b.x)||!std::isfinite(b.y)||!std::isfinite(b.z))continue;
            cv::Point3f p=rtabmap::util3d::transformPoint(b,tPnp);
            residuals.push_back(cv::norm(a-p));
            if(ib<(int)toMod.getWordsKpts().size())imageSupport.push_back(toMod.getWordsKpts()[ib].pt);
        }
        if(!tPnp.isNull() && residuals.size()>=30 && imageSupport.size()>=30) {
            std::sort(residuals.begin(),residuals.end());
            float roll,pitch,yaw;tPnp.getEulerAngles(roll,pitch,yaw);
            cv::Rect bounds=cv::boundingRect(imageSupport);
            double spread=(double)bounds.area()/toS.sensorData().imageRaw().total();
            depthVerified=info.inliers>=50 && residuals.size()>=50 &&
                residuals[residuals.size()/2]<=.04 && residuals[(residuals.size()-1)*9/10]<=.10 &&
                spread>=.10 && std::abs(tPnp.z())<=.06f && std::abs(roll)<=.06f && std::abs(pitch)<=.06f;
            // Fewer metric matches require substantially tighter residual and
            // wider image support. This alternative is only for 3D-3D RANSAC.
            if(visualAttempt==2 && info.inliers>=30 && residuals.size()>=30 &&
                residuals[residuals.size()/2]<=.02 && residuals[(residuals.size()-1)*9/10]<=.05 &&
                spread>=.25 && std::abs(tPnp.z())<=.06f && std::abs(roll)<=.06f && std::abs(pitch)<=.06f)
                depthVerified=true;
            depthReport=uFormat("depth=%d median=%.3f p90=%.3f spread=%.2f",(int)residuals.size(),
                residuals[residuals.size()/2],residuals[(residuals.size()-1)*9/10],spread);
        }

        }
        depthReport += visualAttempt==2?" estimator=metric3d":" estimator=visual_pnp";
        if((visualAttempt<2 || depthVerified) && !tPnp.isNull() && (bestPnp.isNull() ||
           (depthVerified && !bestDepthVerified) ||
           (depthVerified==bestDepthVerified && info.inliers>bestInfo.inliers))) {
            bestPnp=tPnp;bestInfo=info;bestDepthVerified=depthVerified;bestDepthReport=depthReport;
        }
        if(depthVerified)break;
        }
        if(!bestPnp.isNull()) {
            tPnp=bestPnp;info=bestInfo;depthVerified=bestDepthVerified;depthReport=bestDepthReport;
        } else { tPnp=rtabmap::Transform();info.rejectedMsg="no verified metric fallback"; }
    }
	catch(const UException & e)
	{
		res->message = std::string("registration exception: ") + e.what();
		RCLCPP_ERROR(get_logger(), "register_kf_to_ref: %s (ref%d<-new%d)", res->message.c_str(), refId, newId);
		return;
	}
	res->inliers = info.inliers;
    // Offline diagnostics only: observe pre-ARS PnP without altering acceptance.
    res->pnp_available = !tPnp.isNull(); res->pnp_transform = tPnp;
    res->pnp_variance=info.variance;res->pnp_distribution=info.inliersDistribution;res->pnp_ratio=info.inliersRatio;
    if(!info.covariance.empty()) {
      res->pnp_xy_covariance=info.covariance.at<double>(0,0)+info.covariance.at<double>(1,1);
      res->pnp_yaw_covariance=info.covariance.at<double>(5,5);
    }
	if(tPnp.isNull() || info.inliers < minInliers)
	{
		res->message = "PnP rejected: " + info.rejectedMsg +
			uFormat(" (inliers=%d/%d, 2D=%d)", info.inliers, minInliers, inl2d);
		return;
	}

	rtabmap::Transform t = tPnp.to3DoF();
	// PnP uses visual correspondences and depth. The projected scan is needed by ARS and ICP.
	generateRegScanFromDepth(fromS.sensorData(), genRegScanMinCount_, 0);
	generateRegScanFromDepth(toS.sensorData(), genRegScanMinCount_);
	std::vector<cv::Point2f> oldP = scanPoints(fromS.sensorData().laserScanRaw());
	std::vector<cv::Point2f> newP = scanPoints(toS.sensorData().laserScanRaw());
	if(oldP.size() >= 20 && newP.size() >= 20)
	{
		const int nT = 180;
		const std::vector<double> oldSpectrum = arsSpectrum(oldP, 0.10, nT);
		const std::vector<double> newSpectrum = arsSpectrum(newP, 0.10, nT);
		double oldMean = 0.0, newMean = 0.0, oldNorm = 0.0, newNorm = 0.0;
		for(int k = 0; k < nT; ++k) {oldMean += oldSpectrum[k]; newMean += newSpectrum[k];}
		oldMean /= nT; newMean /= nT;
		for(int k = 0; k < nT; ++k)
		{
			oldNorm += (oldSpectrum[k]-oldMean)*(oldSpectrum[k]-oldMean);
			newNorm += (newSpectrum[k]-newMean)*(newSpectrum[k]-newMean);
		}
		int bestShift = 0; double bestCorrelation = -std::numeric_limits<double>::max();
		std::vector<double> correlation(nT);
		for(int shift = 0; shift < nT; ++shift)
		{
			double value = 0.0;
			for(int k = 0; k < nT; ++k)
				value += (newSpectrum[(k+shift)%nT]-newMean)*(oldSpectrum[k]-oldMean);
			correlation[shift] = value / std::sqrt(std::max(oldNorm*newNorm, 1e-18));
			if(correlation[shift] > bestCorrelation)
				{bestCorrelation = correlation[shift]; bestShift = shift;}
		}
		float rr, rp, pnpYaw; tPnp.getEulerAngles(rr, rp, pnpYaw);
		const float baseYaw = (float)(-bestShift*M_PI/nT);
		float arsYaw = baseYaw, yawError = std::numeric_limits<float>::max();
		for(int quarter = -4; quarter <= 4; ++quarter)
		{
			const float candidate = wrappedAngle(baseYaw + quarter*(float)M_PI_2);
			const float error = std::fabs(wrappedAngle(candidate-pnpYaw));
			if(error < yawError) {yawError = error; arsYaw = candidate;}
		}
		const int pnpShift = ((int)std::lround(-pnpYaw*nT/M_PI)%nT+nT)%nT;
		const double nccAtPnp = correlation[pnpShift];
		const int oldPeaks = arsStructuralPeakCount(oldSpectrum);
		const int newPeaks = arsStructuralPeakCount(newSpectrum);
		res->fit = scanOverlap(oldP, newP, tPnp.x(), tPnp.y(), pnpYaw, 0.10f);

		// ARS disagrees with PnP: reject the EDGE, not merely the refinement.
		if(!depthVerified && (yawError > 5.0f*(float)M_PI/180.0f || nccAtPnp < 0.50))
		{
			res->message = uFormat(
					"PnP/ARS inconsistent: peakErr=%.2fdeg NCC@PnP=%.3f peaks=%d/%d overlap=%.2f",
					yawError*180.0f/(float)M_PI, nccAtPnp, oldPeaks, newPeaks, res->fit);
            res->message += " " + depthReport;
			return;
		}

        // Candidate-only: high-support PnP plus high depth overlap already
        // agrees with ARS above. Preserve its continuous pose; coarse ARS yaw
        // and geometry-only translation may bias a correct visual solution.
        if(depthVerified || (info.inliers >= 50 && info.inliersRatio >= 0.20f && res->fit >= 0.60f))
        {
            t = tPnp.to3DoF();
            res->message = uFormat("PnP preserved strong inl=%d ratio=%.2f overlap=%.2f ARSerr=%.2fdeg NCC=%.2f",
                info.inliers, info.inliersRatio, res->fit, yawError*180.0f/(float)M_PI, nccAtPnp);
        }
        else if(oldPeaks >= 2 && newPeaks >= 2)
		{
			const float c = std::cos(arsYaw), s = std::sin(arsYaw);
			std::vector<cv::Point2f> rotated; rotated.reserve(newP.size());
			for(const auto & point : newP)
				rotated.emplace_back(c*point.x-s*point.y, s*point.x+c*point.y);
			const cv::Point2d refinedXY = arsTranslation(
					rotated, oldP, cv::Point2d(tPnp.x(), tPnp.y()));
			const float refinedOverlap = scanOverlap(
					oldP, newP, (float)refinedXY.x, (float)refinedXY.y, arsYaw, 0.10f);
			const float dxy = (float)std::hypot(refinedXY.x-tPnp.x(), refinedXY.y-tPnp.y());
			if(dxy <= 0.25f && yawError <= 3.0f*(float)M_PI/180.0f &&
			   refinedOverlap >= 0.50f && refinedOverlap >= res->fit-0.02f)
			{
				t = rtabmap::Transform((float)refinedXY.x, (float)refinedXY.y, 0, 0, 0, arsYaw);
				res->fit = refinedOverlap;
				res->message = uFormat(
						"PnP->ARS+ICP refined inl=%d overlap=%.2f dxy=%.0fcm dyaw=%.2fdeg peaks=%d/%d NCC=%.2f",
						info.inliers, refinedOverlap, dxy*100.0f,
						wrappedAngle(arsYaw-pnpYaw)*180.0f/(float)M_PI,
						oldPeaks, newPeaks, nccAtPnp);
			}
			else
				res->message = uFormat(
						"PnP kept inl=%d refine-gate overlap %.2f->%.2f dxy=%.0fcm dyaw=%.2fdeg peaks=%d/%d",
						info.inliers, res->fit, refinedOverlap, dxy*100.0f,
						yawError*180.0f/(float)M_PI, oldPeaks, newPeaks);
		}
		else
			res->message = uFormat(
					"PnP kept inl=%d single-direction peaks=%d/%d peakErr=%.2fdeg NCC=%.2f overlap=%.2f",
					info.inliers, oldPeaks, newPeaks,
					yawError*180.0f/(float)M_PI, nccAtPnp, res->fit);
	}
	else
		res->message = uFormat("PnP kept inl=%d scan too sparse (%zu/%zu)",
				info.inliers, oldP.size(), newP.size());

	if(!t.isNull())
	{
		rtabmap_conversions::transformToGeometryMsg(t, res->transform);  // pose of new (to) in ref (from) frame
	    res->message += " " + depthReport + (depthVerified?" verified":" unverified");
    // A weak 2D scene gate can only be replaced by verified metric evidence.
    if(weakVisualGate && !depthVerified) {
        res->message="gate1(2D): insufficient joint metric verification "+depthReport;
        return;
    }
	res->success = true;
		RCLCPP_INFO(get_logger(), "register_kf_to_ref: OK ref%d<-new%d [%s] 2D=%d", refId, newId, res->message.c_str(), inl2d);
	}
}

int run_manifest(const char *manifest) {
  ULogger::setLevel(ULogger::kError);
  try {
    cv::FileStorage in(manifest,cv::FileStorage::READ);
    if(!in.isOpened()) throw std::runtime_error("cannot open manifest");
    if(in["gen_reg_scan_min_count"].empty() || in["reg_gate_2d_min_inliers"].empty())
      throw std::runtime_error("explicit recorded scan/gate parameters are required; source and launch defaults differ");
    std::string dbpath;in["database"]>>dbpath;
    // Explicit read-only mode; never opens a recording for writing.
    std::unique_ptr<rtabmap::DBDriver> db(rtabmap::DBDriver::create());
    PairRunner runner;
    if(!dbpath.empty()) {
      if(!db->openConnection(dbpath,false,true)) throw std::runtime_error("read-only database open failed");
      runner.parameters_=db->getLastParameters();
    } else if(in["query_image_path"].empty()) {
      throw std::runtime_error("database or synthetic RGB-D query required");
    }
    for(auto it=in["parameters"].begin();it!=in["parameters"].end();++it) {
      std::string value;(*it)>>value;runner.parameters_[(*it).name()]=value;
    }
    if(!in["gen_reg_scan_min_count"].empty()) in["gen_reg_scan_min_count"]>>runner.genRegScanMinCount_;
    if(!in["reg_gate_2d_min_inliers"].empty()) in["reg_gate_2d_min_inliers"]>>runner.regGate2dMin_;
    auto req=std::make_shared<rtabmap_msgs::srv::RegisterKfToRef::Request>();
    in["new_id"]>>req->new_id;in["ref_id"]>>req->ref_id;
    in["ref_image_path"]>>req->ref_image_path;in["ref_depth_path"]>>req->ref_depth_path;
    in["fx"]>>req->fx;in["fy"]>>req->fy;in["cx"]>>req->cx;in["cy"]>>req->cy;
    in["ref_stamp"]>>req->ref_stamp;in["ref_local_transform"]>>req->ref_local_transform;
    if(!in["min_inliers"].empty()) in["min_inliers"]>>req->min_inliers;
    const auto start=std::chrono::steady_clock::now();
    std::unique_ptr<rtabmap::Signature> signature;
    if(!in["query_image_path"].empty()) {
      std::string imagePath,depthPath;in["query_image_path"]>>imagePath;in["query_depth_path"]>>depthPath;
      runner.querySource_ = "synthetic:" + imagePath;
      cv::Mat image=cv::imread(imagePath,cv::IMREAD_COLOR),depth=cv::imread(depthPath,cv::IMREAD_UNCHANGED);
      if(image.empty()||depth.empty()) throw std::runtime_error("synthetic query files unreadable");
      std::vector<double> L;in["query_local_transform"]>>L;
      if(L.empty())L=req->ref_local_transform;
      if(L.size()!=12)throw std::runtime_error("query local transform requires 12 values");
      rtabmap::Transform local((float)L[0],(float)L[1],(float)L[2],(float)L[3],
        (float)L[4],(float)L[5],(float)L[6],(float)L[7],(float)L[8],(float)L[9],(float)L[10],(float)L[11]);
      double stamp=req->new_id; if(!in["query_stamp"].empty())in["query_stamp"]>>stamp;
      std::vector<double> intrinsics;
      in["query_intrinsics"] >> intrinsics;
      if(intrinsics.empty()) {
        intrinsics = {req->fx, req->fy, req->cx, req->cy};
      }
      if(intrinsics.size() != 4 || !std::all_of(intrinsics.begin(), intrinsics.end(),
              [](double value) { return std::isfinite(value); }) ||
          intrinsics[0] <= 0.0 || intrinsics[1] <= 0.0) {
        throw std::runtime_error("query intrinsics require finite fx, fy, cx, cy with fx/fy > 0");
      }
      rtabmap::CameraModel model(intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[3],
                                  local, 0., image.size());
      rtabmap::SensorData sensor(image,depth,model,req->new_id,stamp);
      signature.reset(new rtabmap::Signature(req->new_id,0,0,stamp,std::string(),
        rtabmap::Transform(),rtabmap::Transform(),sensor));
    } else {
      signature.reset(db->loadSignature(req->new_id));
      if(!signature) throw std::runtime_error("query keyframe not found");
      db->loadNodeData(*signature,true,true,false,false);
    }
    signature->sensorData().uncompressData();
    // Retain the recorded scan if present. Missing scans follow the copied recipe.
    runner.rtabmap_.query=*signature;
    const auto regstart=std::chrono::steady_clock::now();
    auto res=std::make_shared<rtabmap_msgs::srv::RegisterKfToRef::Response>();
    runner.registerKfToRefCallback(nullptr,req,res);
    const auto end=std::chrono::steady_clock::now();
    cv::FileStorage out("",cv::FileStorage::WRITE|cv::FileStorage::MEMORY|cv::FileStorage::FORMAT_JSON);
    out<<"success"<<(int)res->success<<"inliers"<<res->inliers<<"fit"<<res->fit<<"message"<<res->message;
    out<<"query_id"<<req->new_id<<"reference_id"<<req->ref_id;
    out<<"registration_wall_s"<<std::chrono::duration<double>(end-regstart).count();
    out<<"load_and_registration_wall_s"<<std::chrono::duration<double>(end-start).count();
    out<<"transform"<<"[";
    if(res->success) {float r,p,y;res->transform.getEulerAngles(r,p,y);out<<res->transform.x()<<res->transform.y()<<y;}
    out<<"]"<<"scope"<<"pair geometry only; synchronous read-only adapter; not end-to-end latency";
    out<<"pnp_available"<<(int)res->pnp_available<<"pnp_transform"<<"[";
    if(res->pnp_available) {float r,p,y;res->pnp_transform.getEulerAngles(r,p,y);out<<res->pnp_transform.x()<<res->pnp_transform.y()<<y;}
    out<<"]"<<"pnp_variance"<<res->pnp_variance<<"pnp_distribution"<<res->pnp_distribution
       <<"pnp_ratio"<<res->pnp_ratio<<"pnp_xy_covariance"<<res->pnp_xy_covariance<<"pnp_yaw_covariance"<<res->pnp_yaw_covariance;
    std::cout<<out.releaseAndGetString()<<std::endl;
    return 0;
  } catch(const std::exception &e) {std::cerr<<e.what()<<std::endl;return 1;}
}

int main(int argc,char **argv) {
  ULogger::setLevel(ULogger::kError);
  if(argc==4 && std::string(argv[1])=="--gate-only") {
    auto a=cv::imread(argv[2]), b=cv::imread(argv[3]);
    if(a.empty()||b.empty()) return 2;
    const auto t=std::chrono::steady_clock::now();
    int n=match2dInliers(1,a,2,b,argv[2],0,argv[3],0);
    std::cout<<"{\"scope\":\"2D gate only; no pose estimate\",\"inliers\":"<<n
      <<",\"wall_s\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()<<"}\n";
    return 0;
  }

  if(argc==2 && std::string(argv[1])=="--server") {
    std::string line;
    while(std::getline(std::cin,line)) {
      if(line.empty()) continue;
      int status=run_manifest(line.c_str());
      if(status) std::cout<<"{\"error\":\"native manifest execution failed\"}\n";
      std::cout<<"__END__"<<std::endl;
    }
    return 0;
  }
  if(argc!=2) {std::cerr<<"Usage: pair_replay manifest.json | --server | --gate-only ref.jpg query.jpg\n";return 2;}
  return run_manifest(argv[1]);
}

// Cusift's SIFT extraction as Metal compute kernels (derived from Cusift, COLMAP PR #4971 at
// 7a05c142, and VLFeat; notices in THIRD_PARTY_LICENSES).
#include <metal_stdlib>
using namespace metal;

// Octave layout: 6 Gaussian levels of w*h floats, one after another. The octaves lie one after
// another too, each `offset` floats from the first.
struct Octave { int w, h; ulong offset; };
// level: the octave's level + 8 * the octave; cell: the pixel it was found at, row * width + column
struct Kp { float x, y, sigma, ori; int level, cell; };

inline float px(device const uchar* p, int w, int x, int y) {
  return float(p[(ulong)y * w + x]) * (1.0f / 255.0f);
}

kernel void upsample(device const uchar* src [[buffer(0)]], device float* dst [[buffer(1)]],
                     constant int2& size [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  // between two pixels their mean, on a pixel its own value (the mean with itself)
  int w = size.x, h = size.y, x0 = p.x / 2, y0 = p.y / 2;
  int x1 = min(x0 + int(p.x & 1), w - 1), y1 = min(y0 + int(p.y & 1), h - 1);
  float a = 0.5f * (px(src, w, x0, y0) + px(src, w, x1, y0));
  float b = 0.5f * (px(src, w, x0, y1) + px(src, w, x1, y1));
  dst[(ulong)p.y * (2 * w) + p.x] = 0.5f * (a + b);
}

kernel void decimate(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                     constant int2& size [[buffer(2)]],  // source width, own width
                     uint2 p [[thread_position_in_grid]]) {
  dst[(ulong)p.y * size.y + p.x] = src[(ulong)(2 * p.y) * size.x + 2 * p.x];
}

kernel void blur_h(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                   constant float* k [[buffer(2)]], constant packed_int3& c [[buffer(3)]],
                   uint2 p [[thread_position_in_grid]]) {
  int w = c.x, r = c.z; device const float* row = src + (ulong)p.y * w; int x = p.x; float s = 0;
  if (x >= r && x < w - r) { for (int j = -r; j <= r; j++) s += k[j + r] * row[x + j]; }
  else { for (int j = -r; j <= r; j++) s += k[j + r] * row[clamp(x + j, 0, w - 1)]; }
  dst[(ulong)p.y * w + p.x] = s;
}

kernel void blur_v(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                   constant float* k [[buffer(2)]], constant packed_int3& c [[buffer(3)]],
                   uint2 p [[thread_position_in_grid]]) {
  int w = c.x, h = c.y, r = c.z; int y = p.y; float s = 0;
  for (int j = -r; j <= r; j++) s += k[j + r] * src[(ulong)clamp(y + j, 0, h - 1) * w + p.x];
  dst[(ulong)p.y * w + p.x] = s;
}

// The DoG is not stored: it is the difference of two stored levels.
struct Dog {
  device const float* g; int w; ulong so;
  float at(int x, int y, int s) const {  // s: the DoG plane, 0 to 4
    ulong i = (ulong)y * w + x; return g[(ulong)(s + 1) * so + i] - g[(ulong)s * so + i];
  }
};

// The quadratic fitted to the 27 values: the offset of its vertex, the value there and the edge score.
struct Fit { float3 offset; float value, score; };
inline Fit newton(thread const float* v) {
  #define AT(dx, dy, ds) v[((ds) + 1) * 9 + ((dy) + 1) * 3 + (dx) + 1]
  float Dx = 0.5f * (AT(1,0,0) - AT(-1,0,0)), Dy = 0.5f * (AT(0,1,0) - AT(0,-1,0));
  float Ds = 0.5f * (AT(0,0,1) - AT(0,0,-1)), c2 = 2.0f * AT(0,0,0);
  float Dxx = AT(1,0,0) + AT(-1,0,0) - c2, Dyy = AT(0,1,0) + AT(0,-1,0) - c2;
  float Dss = AT(0,0,1) + AT(0,0,-1) - c2;
  float Dxy = 0.25f * (AT(1,1,0) + AT(-1,-1,0) - AT(-1,1,0) - AT(1,-1,0));
  float Dxs = 0.25f * (AT(1,0,1) + AT(-1,0,-1) - AT(-1,0,1) - AT(1,0,-1));
  float Dys = 0.25f * (AT(0,1,1) + AT(0,-1,-1) - AT(0,-1,1) - AT(0,1,-1));
  float tr = Dxx + Dyy, score = tr * tr / (Dxx * Dyy - Dxy * Dxy);
  float A[9] = {Dxx, Dxy, Dxs, Dxy, Dyy, Dys, Dxs, Dys, Dss};
  float b[3] = {-Dx, -Dy, -Ds};
  for (int j = 0; j < 3; j++) {
    float best = 0, a = 0; int m = -1;
    for (int i = j; i < 3; i++) { float t = fabs(A[i + j * 3]); if (t > best) { best = t; a = A[i + j * 3]; m = i; } }
    if (best < 1e-10f) return {float3(0), AT(0,0,0), score};
    for (int q = j; q < 3; q++) { float t = A[m + q * 3]; A[m + q * 3] = A[j + q * 3]; A[j + q * 3] = t / a; }
    float t = b[j]; b[j] = b[m]; b[m] = t; b[j] /= a;
    for (int i = j + 1; i < 3; i++) { float f = A[i + j * 3]; for (int q = j; q < 3; q++) A[i + q * 3] -= f * A[j + q * 3]; b[i] -= f * b[j]; }
  }
  b[1] -= b[2] * A[1 + 6]; b[0] -= b[2] * A[0 + 6]; b[0] -= b[1] * A[0 + 3];
  float3 o(b[0], b[1], b[2]);
  return {o, AT(0,0,0) + 0.5f * dot(float3(Dx, Dy, Ds), o), score};
  #undef AT
}

kernel void extrema(device const float* g [[buffer(0)]], device Kp* out [[buffer(1)]],
                    device atomic_uint* count [[buffer(2)]], constant int4& c [[buffer(3)]],
                    constant float4& limit [[buffer(4)]],  // scan, peak, edge score; base sigma
                    uint3 p [[thread_position_in_grid]]) {
  int w = c.x, h = c.y, cap = c.z;
  int x = p.x + 1, y = p.y + 1, s = p.z + 1;
  Dog d{g, w, (ulong)w * h};
  float v = d.at(x, y, s), th = limit.x;
  if (fabs(v) < th) return;
  bool hi = v >= th; float sgn = hi ? 1.0f : -1.0f; v *= sgn;
  for (int ds = 0; ds < 3; ds++) { int q = s + (ds == 0 ? 0 : (ds == 1 ? -1 : 1));
    for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
      if (ds == 0 && dx == 0 && dy == 0) continue;
      if (v <= sgn * d.at(x + dx, y + dy, q)) return; } }
  float n[27]; Fit fit;
  int mx = 0, my = 0;
  for (int it = 0; it < 5; it++) {
    x += mx; y += my;
    if (x < 1 || x > w - 2 || y < 1 || y > h - 2) return;
    for (int k = 0; k < 27; k++) n[k] = d.at(x + k % 3 - 1, y + (k / 3) % 3 - 1, s + k / 9 - 1);
    fit = newton(n); float3 b = fit.offset;
    mx = (b.x > 0.6f && x < w - 2) ? 1 : 0; mx += (b.x < -0.6f && x > 1) ? -1 : 0;
    my = (b.y > 0.6f && y < h - 2) ? 1 : 0; my += (b.y < -0.6f && y > 1) ? -1 : 0;
    if (mx == 0 && my == 0) break;
  }
  float3 at = float3(x, y, s - 1) + fit.offset;
  if (!(fabs(fit.value) > limit.y && fit.score >= 0.0f && fit.score < limit.z && all(fabs(fit.offset) < 1.5f)
        && all(at >= float3(0, 0, -1)) && all(at <= float3(w - 1, h - 1, 4)))) return;
  uint i = atomic_fetch_add_explicit(count, 1, memory_order_relaxed);
  if ((int)i >= cap) return;
  out[i] = {at.x, at.y, limit.w * precise::exp2(at.z / 3.0f), 0.0f, s - 1 + 8 * c.w, y * w + x};
}

inline float fast_sqrt(float x) {
  if (x < 1e-8f) return 0.0f;
  float half_x = 0.5f * x, u = as_type<float>(0x5f3759df - (as_type<int>(x) >> 1));
  u = u * (1.5f - half_x * u * u); u = u * (1.5f - half_x * u * u); return x * u;
}
constant float TWO_PI = 6.283185307179586f;
inline float fast_atan2(float y, float x) {
  float ay = fabs(y) + 1.19209290e-07f, r, a;
  if (x >= 0.0f) { r = (x - ay) / (x + ay); a = 0.7853981633974483f; }
  else { r = (x + ay) / (ay - x); a = 2.356194490192345f; }
  a += (0.1821f * r * r - 0.9675f) * r; return y < 0.0f ? -a : a;
}
// VLFeat's gradient of one level: magnitude and angle in [0, 2 pi).
inline float2 gradient(device const float* l, int w, int h, int x, int y) {
  device const float* c = l + (ulong)y * w + x;
  float gx = (x == 0) ? c[1] - c[0] : (x == w - 1) ? c[0] - c[-1] : 0.5f * (c[1] - c[-1]);
  float gy = (y == 0) ? c[w] - c[0] : (y == h - 1) ? c[0] - c[-w] : 0.5f * (c[w] - c[-w]);
  float a = fast_atan2(gy, gx) + TWO_PI; a -= TWO_PI * floor(a / TWO_PI);
  return float2(fast_sqrt(gx * gx + gy * gy), a);
}
inline float expn(constant float* t, float x) {
  if (x >= 25.0f) return 0.0f;
  x *= 10.24f; int i = (int)x; return t[i] + (x - i) * (t[i + 1] - t[i]);
}

kernel void orient(device const float* g [[buffer(0)]], device const Kp* kps [[buffer(1)]],
                   device float* out [[buffer(2)]], constant float* table [[buffer(3)]],
                   constant Octave* octaves [[buffer(4)]], uint id [[thread_position_in_grid]]) {
  Kp k = kps[id]; Octave octave = octaves[k.level >> 3]; int w = octave.w, h = octave.h;
  device const float* l = g + octave.offset + (ulong)((k.level & 7) + 1) * w * h;
  float sw = 1.5f * k.sigma; int W = max((int)floor(3.0f * sw), 1);
  int xi = (int)(k.x + 0.5f), yi = (int)(k.y + 0.5f);
  float hist[36]; for (int i = 0; i < 36; i++) hist[i] = 0;
  float lim = (float)W * W + 0.6f, inv = 1.0f / (2.0f * sw * sw);
  for (int y = max(yi - W, 0); y <= min(yi + W, h - 1); y++)
    for (int x = max(xi - W, 0); x <= min(xi + W, w - 1); x++) {
      float dx = x - k.x, dy = y - k.y, r2 = dx * dx + dy * dy;
      if (r2 >= lim) continue;
      float2 m = gradient(l, w, h, x, y); float q = m.x * expn(table, r2 * inv);
      float f = 36.0f * m.y / TWO_PI; int b = (int)floor(f - 0.5f); float r = f - b - 0.5f;
      hist[(b + 36) % 36] += (1.0f - r) * q; hist[(b + 1) % 36] += r * q;
    }
  for (int it = 0; it < 6; it++) {
    float prev = hist[35], first = hist[0]; int i;
    for (i = 0; i < 35; i++) { float n = (prev + hist[i] + hist[i + 1]) / 3.0f; prev = hist[i]; hist[i] = n; }
    hist[i] = (prev + hist[i] + first) / 3.0f;
  }
  float top = 0; for (int i = 0; i < 36; i++) top = max(top, hist[i]);
  device float* o = out + id * 5; int n = 0;
  for (int i = 0; i < 36 && n < 4; i++) {
    float a = hist[i], m = hist[(i + 35) % 36], p = hist[(i + 1) % 36];
    if (a > 0.8f * top && a > m && a > p) o[n++] = TWO_PI * ((float)i - 0.5f * (p - m) / (p + m - 2.0f * a) + 0.5f) / 36.0f;
  }
  for (int i = n; i < 4; i++) o[i] = 0;
  o[4] = n;
}

// One thread per keypoint and spatial cell: each sums the samples in its own reach, so no two
// threads add to one bin.
kernel void describe(device const float* g [[buffer(0)]], device const Kp* kps [[buffer(1)]],
                     device float* out [[buffer(2)]], constant float* table [[buffer(3)]],
                     constant Octave* octaves [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
  Kp k = kps[id.y]; Octave octave = octaves[k.level >> 3]; int w = octave.w, h = octave.h;
  device const float* l = g + octave.offset + (ulong)((k.level & 7) + 1) * w * h;
  float SBP = 3.0f * k.sigma + 1e-10f; int W = (int)floor(1.41421356f * SBP * 5.0f / 2.0f + 0.5f);
  int xi = (int)(k.x + 0.5f), yi = (int)(k.y + 0.5f);
  float ct = precise::cos(k.ori), st = precise::sin(k.ori);
  float cx = (float)(id.x & 3) - 1.5f, cy = (float)(id.x >> 2) - 1.5f;
  float mx = k.x + SBP * (ct * cx - st * cy), my = k.y + SBP * (st * cx + ct * cy);
  float reach = SBP * (fabs(ct) + fabs(st));
  int x0 = max(max(xi - W, 1), (int)floor(mx - reach)), x1 = min(min(xi + W, w - 2), (int)ceil(mx + reach));
  int y0 = max(max(yi - W, 1), (int)floor(my - reach)), y1 = min(min(yi + W, h - 2), (int)ceil(my + reach));
  float d[8] = {0, 0, 0, 0, 0, 0, 0, 0}; float inv = 1.0f / SBP;
  for (int y = y0; y <= y1; y++)
    for (int x = x0; x <= x1; x++) {
      float dx = x - k.x, dy = y - k.y;
      float nx = (ct * dx + st * dy) * inv, ny = (-st * dx + ct * dy) * inv;
      float wx = 1.0f - fabs(nx - cx), wy = 1.0f - fabs(ny - cy);
      if (wx <= 0.0f || wy <= 0.0f) continue;
      float2 m = gradient(l, w, h, x, y);
      float t = m.y - k.ori; t -= TWO_PI * floor(t / TWO_PI);
      float nt = 8.0f * t / TWO_PI, q = m.x * expn(table, (nx * nx + ny * ny) / 8.0f) * wx * wy;
      int b = (int)floor(nt); float r = nt - b;
      d[(8 - (b & 7)) & 7] += q * (1.0f - r); d[(8 - ((b + 1) & 7)) & 7] += q * r;
    }
  for (int i = 0; i < 8; i++) out[id.y * 128 + id.x * 8 + i] = d[i];
}

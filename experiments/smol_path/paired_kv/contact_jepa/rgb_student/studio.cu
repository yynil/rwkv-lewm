// Ray-cast a tilted 3D tabletop, two T prisms and a cylinder from the physical
// PushT coordinates. The projection is evaluated independently at every sample.
#include <cuda_runtime.h>

#include <cmath>
namespace {
struct Ray {
  float x, y, z, a, b, c;
};
__device__ float slab(float x, float y, float a, float b, float za, float zb, float x0,
                      float x1, float y0, float y1) {
  float xa = (x0 - x) * a, xb = (x1 - x) * a, ya = (y0 - y) * b, yb = (y1 - y) * b;
  float near = fmaxf(za, fmaxf(fminf(xa, xb), fminf(ya, yb)));
  float far = fminf(zb, fminf(fmaxf(xa, xb), fmaxf(ya, yb)));
  return near < far ? near : 1.e6f;
}
__device__ float3 ray_color(const Ray& ray, const float* s, bool goal, const float* look) {
  float f = -ray.z / ray.c;  // hit the ground
  float gx = ray.x + f * ray.a, gy = ray.y + f * ray.b;
  float edge = fmaxf(fabsf(gx - 256.f), fabsf(gy - 256.f));
  float shade = edge > 254 ? 219.f : (edge > 248 ? 184.f : 249.f);
  float3 col = make_float3(shade, shade, shade);
  if (look && look[0] > 0.f) {
    // Printed distractors are stationary in the world, behind the real bodies.
    float cs, sn;
    __sincosf(look[1], &sn, &cs);
    float X = gx - 256.f, Y = gy - 256.f;
    float x = cs * X + sn * Y + look[2], y = cs * Y - sn * X + look[3];
    float f = look[4], v = look[5];
    float q = x / f, r = y / f;
    float patch;
    if (look[0] < 1.5f) {
      // Grain and a low-frequency wood stain.
      patch = .5f + .22f * __sinf(12 * r + .8f * __sinf(q)) + .25f * __sinf(3 * r + .4f * q);
    } else if (look[0] < 2.5f) {
      float a = fabsf(q - roundf(q)), b = fabsf(r - roundf(r));
      patch = fminf(a, b) < .055f ? .97f : .19f;
    } else {
      // Reserved for testing.
      patch = __sinf(3 * q) * __sinf(3 * r) > 0 ? .86f : .02f;
    }
    if (edge > 254.f) {
      float tile = __cosf(2 * q) * __cosf(3 * r);
      col = make_float3(166 + tile * 22, 175 + tile * 23, 167 + tile * 16);
    } else if (edge < 248.f) {
      float g = 248.f - v * (.3f + patch);
      col = make_float3(g + 4.f * look[6], g, g - 6.f * look[6]);
      if ((fabsf(x) < 48.f && fabsf(y) < 13.f) ||
          (x - 105) * (x - 105) + (y + 103) * (y + 103) < 660.f)
        col = make_float3(209 + 14 * look[6], 153 + 28 * look[6], 103 + 12 * look[6]);
      if ((x + 95) * (x + 95) + (y - 106) * (y - 106) < 875.f ||
          (fabsf(y + 25) < 42 && fabsf(x + 174) < 10))
        col = make_float3(125 + 20 * look[6], 198 + 17 * look[6], 141 - 16 * look[6]);
      if (look[0] > 2.5f && fabsf(x - 70.f) + fabsf(y - 70.f) < 40.f)
        col = make_float3(172, 108, 184);
    }
  }
  if (goal) {
    float u = .70710678f * (gx + gy - 512.f), v = .70710678f * (gy - gx);
    if ((fabsf(u) < 60 && v > 0 && v < 30) || (fabsf(u) < 15 && v > 30 && v < 120))
      col = make_float3(144, 238, 144);
  }
  float st, ct;
  __sincosf(s[2], &st, &ct);
  float px = ray.x - s[0], py = ray.y - s[1];
  float x = ct * px + st * py, y = ct * py - st * px;
  float a = 1.f / (ct * ray.a + st * ray.b + 1.e-10f),
        b = 1.f / (ct * ray.b - st * ray.a + 1.e-10f);
  float za = f + 10.f / ray.c;
  float hit =
      fminf(slab(x, y, a, b, za, f, -60, 60, 0, 30), slab(x, y, a, b, za, f, -15, 15, 30, 120));
  if (hit < f) {
    float k = hit < za + .01f ? 1.f : .74f;
    col = make_float3(119 * k, 136 * k, 153 * k);
  }
  float X = ray.x - s[3], Y = ray.y - s[4];
  float q = ray.a * ray.a + ray.b * ray.b + 1.e-14f;
  float dot = X * ray.a + Y * ray.b;
  float cross = X * ray.b - Y * ray.a;
  float discr = 225.f * q - cross * cross;
  if (discr > 0) {
    float r = sqrtf(discr), z = f + 16.f / ray.c;
    float t = fmaxf(z, (-dot - r) / q);
    if (t < fminf(fminf(f, hit), (-dot + r) / q)) {
      float k = t < z + .01f ? 1.f : .74f + .10f * (X + t * ray.a) / 15.f;
      col = make_float3(65 * k, 105 * k, 225 * k);
    }
  }
  return col;
}
__device__ unsigned char byte(float x) {
  return (unsigned char)fminf(255.f, fmaxf(0.f, roundf(x)));
}
__device__ float grain(unsigned int x) {
  x ^= x >> 17;
  x *= 0xed5ad4bbU;
  x ^= x >> 11;
  x *= 0xac4c1b51U;
  x ^= x >> 15;
  return (x & 65535) * (.000030517578125f) - 1.f;
}
__device__ unsigned char curve(float intensity, float gray, float tint, float exposure,
                               float sat, float gamma, float noise, unsigned int seed) {
  float y = fmaxf((gray + sat * (intensity - gray)) * exposure * tint / 255.f, .001f);
  return byte(255.f * __powf(y, gamma) + noise * grain(seed));
}
template <int AA>
__global__ void frame(const float* scenes, const float* cameras, unsigned char* out, int size,
                      int length, bool goal, const float* styles) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= length) return;
  int id = i / (size * size), ix = i % size, iy = (i / size) % size;
  const float* p = cameras + id * 13;
  const float* look = styles ? styles + id * 16 : nullptr;
  float vy, vx, si, co, sr, cr;
  __sincosf(p[0], &vy, &vx);
  __sincosf(p[1], &si, &co);
  __sincosf(p[2], &sr, &cr);
  float D = p[3] * 256.f;
  float3 sum = make_float3(0.f, 0.f, 0.f);
#pragma unroll
  for (int j = 0; j < AA * AA; ++j) {
    float a = 2.f * (ix + (j % AA + .5f) / AA) / size - 1.f;
    float b = 2.f * (iy + (j / AA + .5f) / AA) / size - 1.f;
    // Inverse radial lens model. Its center is the image center.
    float k = 1.f + p[6] * (a * a + b * b);
    float u = (a * k - p[4]) / (p[3] * p[12]), v = (b * k - p[5]) / (p[3] * p[12]);
    float U = cr * u - sr * v, V = sr * u + cr * v;
    float h = U * vx + V * vy;
    float g = si + (co - 1) * h;
    Ray ray{256.f - D * si * vx, 256.f - D * si * vy, D * co,
            U + g * vx,          V + g * vy,          -co + si * h};
    auto col = ray_color(ray, scenes + id * 5, goal, look);
    float brightness = (1.f + p[10] * a + p[11] * b) / (AA * AA);
    sum.x += col.x * brightness;
    sum.y += col.y * brightness;
    sum.z += col.z * brightness;
  }
  if (look && look[7] > 0.f) {
    float x = 2.f * (ix + .5f) / size - 1.f, y = 2.f * (iy + .5f) / size - 1.f;
    float gain = look[7] * (1.f - look[10] * (x * x + y * y));
    float r = sum.x * p[7], g = sum.y * p[8], b = sum.z * p[9];
    float lum = (r + 2 * g + b) * .25f;
    unsigned int seed = (unsigned int)(look[13] * 16777216.f) + iy * size + ix;
    float common = look[12] * grain(seed);
    out[3 * i] = curve(r + common, lum + common, 1 + look[8], gain, look[11], look[9],
                       look[12] * .52f, seed + 123451);
    out[3 * i + 1] = curve(g + common, lum + common, 1 + look[14], gain, look[11], look[9],
                           look[12] * .52f, seed + 212233);
    out[3 * i + 2] = curve(b + common, lum + common, 1 - look[8], gain, look[11], look[9],
                           look[12] * .52f, seed + 312455);
    return;
  }
  out[3 * i] = byte(sum.x * p[7]);
  out[3 * i + 1] = byte(sum.y * p[8]);
  out[3 * i + 2] = byte(sum.z * p[9]);
}
}  // namespace
extern "C" int render(const float* s, const float* p, unsigned char* out, int batch, int side,
                      int goal, int aa, cudaStream_t stream) {
  int n = batch * side * side;
  if (aa == 2)
    frame<2><<<(n + 255) / 256, 256, 0, stream>>>(s, p, out, side, n, goal, nullptr);
  else
    frame<3><<<(n + 255) / 256, 256, 0, stream>>>(s, p, out, side, n, goal, nullptr);
  return (int)cudaGetLastError();
}

extern "C" int styled(const float* s, const float* p, unsigned char* out, int batch, int side,
                      int goal, int aa, cudaStream_t stream, const float* styles) {
  int n = batch * side * side;
  if (aa == 2)
    frame<2><<<(n + 255) / 256, 256, 0, stream>>>(s, p, out, side, n, goal, styles);
  else
    frame<3><<<(n + 255) / 256, 256, 0, stream>>>(s, p, out, side, n, goal, styles);
  return (int)cudaGetLastError();
}

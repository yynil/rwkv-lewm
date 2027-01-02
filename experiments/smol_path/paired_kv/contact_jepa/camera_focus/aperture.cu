// Use the existing ray intersections and materials. The extra four camera
// values are position along world X/Y, aperture radius and focus depth.
// Distances are in half-table widths. One sensor exposure per physics state.
#include "studio.cu"
namespace {
__global__ void frame_lens(const float* worlds, const float* params, unsigned char* out,
                           int count, int rays, const float* styles, int side) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int id = i/(side*side), ix = i%side, iy = (i/side)%side;
  const float* p = params+17*id;
  const float* s = worlds+id*5;
  const float* look = styles ? styles+id*16 : nullptr;
  float vx,vy,si,co,sr,cr;
  __sincosf(p[0], &vy, &vx);
  __sincosf(p[1], &si, &co);
  __sincosf(p[2], &sr, &cr);
  float D = p[3]*256.f, F = p[16]*256.f;
  float X = 256.f+p[13]*256.f-D*si*vx, Y = 256.f+p[14]*256.f-D*si*vy;
  float3 sum = make_float3(0,0,0);
  // Deterministic symmetric equal-area pupil quadrature. Every sub-aperture
  // has the same four sub-pixel samples, including the pinhole reference.
  int n = p[15]>0 ? rays : 1;
  for(int j=0;j<n;++j) {
    float a0,b0;
    __sincosf((j/2)*2.399963229728653f, &b0,&a0);
    float radius = p[15]*256.f*sqrtf((2*(j/2)+1.f)/n)*(j%2 ? -1.f : 1.f);
    float ax = a0*radius, ay=b0*radius;
    float av = ax*vx+ay*vy;
    float lx = ax+(co-1.f)*av*vx, ly=ay+(co-1.f)*av*vy, lz=si*av;
    #pragma unroll
    for(int t=0;t<4;t++){
      float a=2.f*(ix+((t%2)+.5f)*.5f)/side-1.f;
      float b=2.f*(iy+((t/2)+.5f)*.5f)/side-1.f;
      float k=1.f+p[6]*(a*a+b*b);
      float u=(a*k-p[4])/(p[3]*p[12]),v=(b*k-p[5])/(p[3]*p[12]);
      float U=cr*u-sr*v, V=sr*u+cr*v;
      float h=U*vx+V*vy;
      float g=si+(co-1.f)*h;
      // All aperture rays from a subpixel meet on the chosen focal plane.
      Ray ray{X+lx,Y+ly,D*co+lz,U+g*vx-lx/F,V+g*vy-ly/F,-co+si*h-lz/F};
      auto col=ray_color(ray,s,false,look);
      float scale=(1.f+p[10]*a+p[11]*b)/(4*n);
      sum.x+=col.x*scale;sum.y+=col.y*scale;sum.z+=col.z*scale;
    }
  }
  out[3*i]=byte(sum.x*p[7]);
  out[3*i+1]=byte(sum.y*p[8]);
  out[3*i+2]=byte(sum.z*p[9]);
}
}
extern "C" int aperture(const float* world, const float* param, unsigned char* rgb,
                        int n, int rays, cudaStream_t stream, const float* styles, int side){
  int count=n*side*side;
  frame_lens<<<(count+127)/128,128,0,stream>>>(world,param,rgb,count,rays,styles,side);
  return (int)cudaGetLastError();
}

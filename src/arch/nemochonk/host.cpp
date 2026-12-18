// MXFP4 values in the GGUF base. Each exponent precedes two 16-value planes.
#include "host.hpp"
#include <cmath>
#include <algorithm>
#include <vector>
#include <numeric>
#include <cstddef>
#include <stdexcept>
#if defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace xenithium::nemochonk {
namespace {
alignas(64) constexpr float lut[16]={0,.5,1,1.5,2,3,4,6,-0.f,-.5,-1,-1.5,-2,-3,-4,-6};
template<int N> inline float dot(const uint8_t *p,const float *x) {
#if defined(__AVX512BW__)
  const auto table=_mm512_load_ps(lut);
  auto acc=_mm512_setzero_ps();
  for(int j=0;j<N;j+=32,p+=17) {
    auto z=_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+1)));
    auto lo=_mm512_permutexvar_ps(z,table);
    auto hi=_mm512_permutexvar_ps(_mm512_srli_epi32(z,4),table);
    auto scale=_mm512_castsi512_ps(_mm512_set1_epi32(int(p[0])<<23));
    auto pair=_mm512_fmadd_ps(lo,_mm512_loadu_ps(x+j),_mm512_mul_ps(hi,_mm512_loadu_ps(x+j+16)));
    acc=_mm512_fmadd_ps(pair,scale,acc);
  }
  return _mm512_reduce_add_ps(acc);
#else
  float sum=0;
  for(int j=0;j<N;j+=32,p+=17){
    float v=0;
    for(int b=0;b<16;b++)v+=lut[p[1+b]&15]*x[j+b]+lut[p[1+b]>>4]*x[j+b+16];
    sum+=std::ldexp(v,int(p[0])-127);
  }
  return sum;
#endif
}
}
void host_moe(const uint8_t* up,const uint8_t* down,const float* latent,
              const int* ids,const float* weights,float* out,int rows) {
  if(rows<1 || rows>32) throw std::invalid_argument("invalid CPU row count");
  if(rows>1){
    // Sort the task list only. Each projection writes to the original
    // (token,route) slot, so the final ten-term reduction keeps its order.
    const int count=rows*10;
    for(int i=0;i<count;++i)
      if(unsigned(ids[i])>=512)throw std::runtime_error("invalid CPU expert");
    thread_local std::vector<float> scratch;
    scratch.resize(count*(4096+768));
    auto* mid=scratch.data();
    auto* result=mid+count*4096;
    int order[320];
    std::iota(order,order+count,0);
    std::sort(order,order+count,[&](int a,int b){return ids[a]<ids[b];});
    #pragma omp parallel num_threads(8)
    {
      #pragma omp for schedule(static)
      for(int k=0;k<count;++k){
        int i=order[k];
        const auto* a=up+size_t(ids[i])*4096*408;
        for(int j=0;j<4096;++j){
          float v=dot<768>(a+j*408,latent+(i/10)*768);
          v=v<=0.f?0.f:16.f*std::tanh(v/16.f);
          mid[i*4096+j]=v*v;
        }
      }
      #pragma omp for schedule(static)
      for(int k=0;k<count;++k){
        int i=order[k];
        const auto* a=down+size_t(ids[i])*768*2176;
        for(int j=0;j<768;++j) result[i*768+j]=dot<4096>(a+j*2176,mid+i*4096);
      }
      #pragma omp for schedule(static)
      for(int j=0;j<rows*768;++j){
        float v=0;
        for(int r=0;r<10;++r){
          int i=(j/768)*10+r;
          v+=weights[i]*result[i*768+j%768];
        }
        out[j]=v;
      }
    }
    return;
  }
  for(int r=0;r<10;++r)if(unsigned(ids[r])>=512)throw std::runtime_error("invalid CPU expert");
  alignas(64) float mid[10][4096], z[10][768];
  #pragma omp parallel num_threads(8)
  {
    #pragma omp for schedule(static)
    for(int i=0;i<10*4096;i++){
      int r=i/4096, j=i%4096;
      float value=dot<768>(up+(size_t(ids[r])*4096+j)*408,latent);
      value=value<=0.f?0.f:16.f*std::tanh(value/16.f);
      mid[r][j]=value*value;
    }
    #pragma omp for schedule(static)
    for(int i=0;i<10*768;i++){
      int r=i/768, j=i%768;
      z[r][j]=dot<4096>(down+(size_t(ids[r])*768+j)*2176,mid[r]);
    }
    #pragma omp for schedule(static)
    for(int j=0;j<768;j++){
      float v=0;
      for(int r=0;r<10;r++)v+=weights[r]*z[r][j];
      out[j]=v;
    }
  }
}
}

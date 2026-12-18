// MXFP4 values in the GGUF base. Each exponent precedes two 16-value planes.
#include "host.hpp"
#include <cmath>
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
              const int* ids,const float* weights,float* out) {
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

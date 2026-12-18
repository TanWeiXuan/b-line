#include "layer.hpp"
#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::nemochonk {
using bf=sycl::ext::oneapi::bfloat16;
void Layer::mv(const std::string& key,const float* x,float* y) {
  const auto& t=tensors.at(key);
  const int n=t.n,k=t.k;
  if(t.bf16 && n%16==0) {
    if (!converted) converted=alloc<bf>(4*12288);
    auto a=converted;
    q.parallel_for(sycl::range<1>(k),[=](sycl::id<1> i){a[i]=bf(x[i]);});
    kernels::dense_gemm(q,1,a,{t.data,nullptr,kernels::DenseKind::bf16,n,k},y);
    return;
  }
  // Route scores and the small projections with <16 or unaligned outputs.
  const float* w=static_cast<const float*>(t.data);
  const bf* h=static_cast<const bf*>(t.data);
  const bool half=t.bf16;
  q.parallel_for(sycl::nd_range<1>(size_t(n)*128,128),[=](sycl::nd_item<1> it){
    int row=it.get_group(0);
    float v=0;
    for (int j=it.get_local_id(0);j<k;j+=128) {
      const float wij=half?float(h[row*k+j]):w[row*k+j];
      v=sycl::fma(x[j],wij,v);
    }
    v=sycl::reduce_over_group(it.get_group(),v,sycl::plus<float>());
    if(it.get_local_id(0)==0)y[row]=v;
  });
}
void Layer::rms(const float* x,const float* scale,float* out,int n,float eps) {
  q.parallel_for(sycl::nd_range<1>(256,256),[=](sycl::nd_item<1> it){
    float v=0;
    for(int i=it.get_local_id(0);i<n;i+=256)v+=x[i]*x[i];
    float inv=sycl::rsqrt(sycl::reduce_over_group(it.get_group(),v,sycl::plus<float>())/n+eps);
    for(int i=it.get_local_id(0);i<n;i+=256)out[i]=(x[i]*inv)*scale[i];
  });
}
}

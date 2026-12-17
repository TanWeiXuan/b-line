#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdint>
#include "attn_core.hpp"
namespace A = xenithium::arch::ds41;
static std::vector<float> rd(const char*p){FILE*f=fopen(p,"rb");if(!f){puts("nofile");exit(2);}fseek(f,0,SEEK_END);long n=ftell(f);fseek(f,0,SEEK_SET);std::vector<float> v(n/4);fread(v.data(),4,v.size(),f);fclose(f);return v;}
int main(){
  struct C{const char*n;int w;int blk;int kind;} cs[]={{"fp8kv",512,32,0},{"fp8o",4096,32,0},{"fp4c",512,16,1},{"fp4i",128,32,2}};
  int bad_all=0;
  for(auto&c:cs){
    char p[128];snprintf(p,128,"/tmp/ds41rev/fq/%s.in",c.n);auto in=rd(p);snprintf(p,128,"/tmp/ds41rev/fq/%s.out",c.n);auto out=rd(p);
    size_t rows=in.size()/c.w, bad=0, tot=0; double mx=0;
    for(size_t r=0;r<rows;++r){ std::vector<float> x(in.begin()+r*c.w,in.begin()+(r+1)*c.w);
      if(c.kind==0)A::fq_fp8_block(x.data(),c.w,c.blk); else A::fq_fp4_block(x.data(),c.w,c.blk,c.kind==1);
      for(int j=0;j<c.w;++j){++tot; float w=out[r*c.w+j]; if(x[j]!=w){++bad; mx=fmax(mx,fabs(x[j]-w));}}}
    printf("%s rows %zu values %zu mismatches %zu maxdiff %g\n",c.n,rows,tot,bad,mx); bad_all+=bad;}
  return bad_all!=0;}

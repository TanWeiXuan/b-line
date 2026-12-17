import re,sys
s=open('src/c673-kit/ds41_1214_server.cpp').read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(a[:60],s.count(a))
    s=s.replace(a,b)
rep('#include "xenithium/rt/device.hpp"','#include "iq_loader.hpp"\n#include "xenithium/rt/device.hpp"')
rep('// Xenithium · DeepSeek-V4.1-Flash-1214 4-Card PP4 Test Server (Job c673).','// c676 IQ PREVIEW variant of the c673 server: IQ1_XS/IQ2_XXS experts all resident in VRAM, own SYCL kernels (iq/inc/moe_iq.hpp) via Forward::set_remote_moe.\n// Xenithium · DeepSeek-V4.1-Flash-1214 4-Card PP4 Test Server (Job c673).')
# store: optional extra dir with config.json
rep('const ld::Store store = ld::Store::open({cfg_cli.model});','''std::vector<std::string> store_dirs{cfg_cli.model};
      if (!env_or("C676_CFG_DIR").empty()) store_dirs.push_back(env_or("C676_CFG_DIR"));
      const ld::Store store = ld::Store::open(store_dirs);''')
rep('const E::Plan eplan = E::Plan::load(cfg_cli.model + "/engram.json");','const E::Plan eplan = E::Plan::load((env_or("C676_ENGRAM_DIR").empty() ? cfg_cli.model : env_or("C676_ENGRAM_DIR")) + "/engram.json");')
rep('        s.src = ld::make_store_source(store, 1, ld::ExpertFmt::xf4, true);\n','')
# IQ stage struct
rep('  std::unique_ptr<ld::ExpertSource> src;\n','  c676::IqStage iq;\n')
# replace the pool/cache/provider/cpu block
a=s.index('        ld::PoolOptions po;')
b=s.index('        std::fflush(stdout);\n      }\n\n      const double load_s')
new='''        {  // c676: every routed expert of this stage's layers resident in VRAM (no pool, no slab, no CPU experts)
          const auto t_ex = Clock::now();
          const int64_t rmax = cfg_cli.max_rows;
          s.iq.act = static_cast<float *>(s.budget->alloc(static_cast<size_t>(rmax) * mcfg.topk * mcfg.moe_inter * 4, 256));
          s.iq.part = static_cast<uint16_t *>(s.budget->alloc(static_cast<size_t>(rmax) * mcfg.topk * mcfg.hidden * 2, 256));
          s.iq.owned.push_back(s.iq.act);
          s.iq.owned.push_back(s.iq.part);
          for (int L : s.layers) {
            if (g_stop) break;
            c676::iq_load_layer(*s.budget, cfg_cli.model, L, mcfg.n_routed, mcfg.hidden, mcfg.moe_inter, s.iq);
          }
          s.dev->compute().wait();
          s.live_gib = gib(s.budget->live());
          s.slab_gib = gib(s.iq.bytes);
          s.slab_slots = static_cast<int64_t>(s.layers.size()) * mcfg.n_routed;
          int n2 = 0, n1 = 0;
          for (auto &kv : s.iq.L) { n2 += kv.second.n_down_iq2; n1 += kv.second.n_down_iq1; }
          std::printf("stage %d (%s): trunk %.2f GiB, scratch %.2f GiB, seq x%d %.3f GiB, IQ experts %.2f GiB (%lld experts, down IQ2_XXS %d / IQ1_XS %d, %.1f s), live %.2f/%.2f GiB\\n",
                      s.index, s.bdf.c_str(), s.trunk_gib, s.scratch_gib, cfg_cli.slots, s.seq_total_gib, s.slab_gib,
                      static_cast<long long>(s.slab_slots), n2, n1, since(t_ex), s.live_gib, cfg_cli.card_gib);
          Stage *sp = &s;
          sycl::queue *qp = &s.dev->compute();
          const int topk = mcfg.topk, hid = mcfg.hidden, inter = mcfg.moe_inter;
          const float lim = static_cast<float>(mcfg.swiglu_limit);
          s.fwd->set_remote_moe(
              [sp, qp, topk, hid, inter, lim](int layer, int rows, const int32_t *, const float *, const uint16_t *, const uint16_t *x_dev, const int32_t *idx_dev, const float *w_dev) {
                const c676::IqLayer &le = sp->iq.L.at(layer);
                c676::iq_gate_up(*qp, rows, topk, hid, inter, lim, x_dev, idx_dev, w_dev, le.tab, sp->iq.act);
                ld::ops::fq_fp8_rows_f32(*qp, sp->iq.act, static_cast<int64_t>(rows) * topk, inter);  // w2's input: bf16, then the fp8 round trip
                sp->iq.cur_idx = idx_dev;
                sp->iq.cur_layer = layer;
              },
              [sp, qp, topk, hid, inter](int rows, float *y_dev) {
                const c676::IqLayer &le = sp->iq.L.at(sp->iq.cur_layer);
                c676::iq_down(*qp, rows, topk, hid, inter, sp->iq.cur_idx, le.tab, sp->iq.act, sp->iq.part, y_dev);
              });
        }
'''
s=s[:a]+new+s[b:]
rep('o.set("resident_experts", J::Value::integer(s->cache->resident_count()));','o.set("resident_experts", J::Value::integer(s->slab_slots));')
rep('o.set("pooled_experts", J::Value::integer(s->pool->pooled_total()));','o.set("pooled_experts", J::Value::integer(0));')
rep('      s->cache.reset();\n','      for (void *p : s->iq.owned) s->budget->release(p);\n      s->iq.owned.clear();\n')
rep('const ld::ExpertSlot slot = ld::slice_slot(mcfg.hidden, mcfg.moe_inter, 1, ld::ExpertFmt::xf4);','const ld::ExpertSlot slot = ld::slice_slot(mcfg.hidden, mcfg.moe_inter, 1, ld::ExpertFmt::xf4);\n      (void)slot;')
open('ds41_1214_iq_server.cpp','w').write(s)

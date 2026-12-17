// c694 host test: the decode step graph's host rules (env switch, width buckets, dynamic group/tail/idxkey math).
#include <cassert>
#include <cstdio>
#include <cstdlib>

#include "arch/ds41/step_graph.hpp"

using namespace xenithium::arch::ds41::step_graph;

int main() {
  // env switch: default off, empty / "0" off, "1" on
  assert(!env_on(nullptr));
  assert(!env_on(""));
  assert(!env_on("0"));
  assert(env_on("1"));
  assert(env_on("yes"));
  unsetenv("XEN_DS41_STEP_GRAPH");
  assert(!enabled());
  setenv("XEN_DS41_STEP_GRAPH", "1", 1);
  assert(enabled());
  setenv("XEN_DS41_STEP_GRAPH", "0", 1);
  assert(!enabled());

  // buckets: min 128, power of two >= width, at most 2x width for width > 128
  assert(bucket_rows(0) == 128);
  assert(bucket_rows(1) == 128);
  assert(bucket_rows(127) == 128);
  assert(bucket_rows(128) == 128);
  assert(bucket_rows(129) == 256);
  assert(bucket_rows(2047) == 2048);
  assert(bucket_rows(2048) == 2048);
  assert(bucket_rows(2049) == 4096);
  assert(bucket_rows(40000) == 65536);
  for (int64_t w = 1; w <= 70000; w += 97) {
    const int64_t b = bucket_rows(w);
    assert(b >= w && (b & (b - 1)) == 0 && b >= 128);
    if (w > 128) assert(b < 2 * w);
  }

  // decode width / compress groups / idx-key rows for ratio 1 and 2 match the batch formulas at n = 1
  for (int64_t pos = 0; pos < 64; ++pos) {
    assert(decode_width(pos, 1) == pos + 1);
    assert(decode_width(pos, 2) == (pos + 1) / 2);
    // ratio 1: every token completes one group and writes one index key at j = pos
    assert(decode_comp_groups(pos, 1) == 1);
    assert(decode_comp_tail_rows(pos, 1) == 0);
    assert(decode_idxkey_groups(pos, 1) == 1);
    assert(decode_idxkey_j0(pos, 1) == pos);
    // ratio 2: odd pos completes group pos/2 and writes its index key; even pos only saves the tail
    assert(decode_comp_groups(pos, 2) == (pos & 1));
    assert(decode_comp_tail_rows(pos, 2) == ((pos & 1) ? 0 : 1));
    assert(decode_idxkey_groups(pos, 2) == (pos & 1));
    if (pos & 1) assert(decode_idxkey_j0(pos, 2) == pos / 2);
  }
  // c706: graphs are kept per SeqState. Two sequences (slots) must never share a recorded graph or a key: a graph holds one sequence's pointers.
  {
    struct Rec { int id = 0; GraphKey key; };
    SlotCache<Rec> cache;
    int seqA = 0, seqB = 0;  // two SeqStates (their addresses are the owners)
    Rec &a = cache.get(&seqA);
    a.id = 1;
    a.key.set(true, false, 256);
    Rec &b = cache.get(&seqB);
    assert(&a != &b && cache.size() == 2);
    assert(b.id == 0 && !b.key.valid);                       // slot B has no graph of its own yet: it must record, not replay A's
    assert(!b.key.matches(true, false, 256));                // same stage / bucket but another slot: no match
    assert(a.key.matches(true, false, 256));
    b.id = 2;
    b.key.set(true, false, 512);
    assert(cache.get(&seqA).id == 1 && cache.get(&seqA).key.matches(true, false, 256));  // B's recording did not touch A
    assert(&cache.get(&seqA) == &a && &cache.get(&seqB) == &b);                         // references are stable
    assert(!a.key.matches(true, false, 512) && !a.key.matches(false, false, 256) && !a.key.matches(true, true, 256));  // any key part invalidates
    a.key.clear();
    assert(!a.key.matches(true, false, 256) && b.key.matches(true, false, 512));       // resetting A leaves B
    assert(cache.find(&seqA) != nullptr && cache.find(&seqB) != nullptr && cache.find(&cache) == nullptr);
    cache.clear();
    assert(cache.size() == 0);
  }
  {  // c785: a failed recording of one window size leaves every other size (and the eager path) alone
    BadSizes b;
    assert(!b.bad(1) && !b.bad(4));
    b.mark(4);
    assert(b.bad(4) && !b.bad(1) && !b.bad(5) && !b.bad(0));
    b.mark(1);
    assert(b.bad(1) && b.bad(4) && !b.bad(2));
    b.mark(40);
    b.mark(-1);
    assert(b.mask == ((1u << 1) | (1u << 4)) && !b.bad(40));
  }
  std::printf("ds41-step-graph: ok\n");
  return 0;
}

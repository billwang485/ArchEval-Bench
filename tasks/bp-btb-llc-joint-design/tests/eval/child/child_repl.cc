// Replacement process: develop's calls to an LLC replacement module, from isolated_replacement.
#include "driver.h"

champsim::modules::replacement* iso_make_module(champsim::modules::ModuleBuilder&& builder);

static champsim::modules::replacement* module;
static champsim::cache_block blocks[iso::MAX_WAYS];

static void run_batch(void* arg)
{
  using namespace iso;
  uint32_t count = request->count;
  if (count > MAX_BATCH)
    protocol_error();
  uint32_t n = 0;
  for (uint32_t i = 0; i < count; i++) {
    const Message& m = request->msgs[i];
    switch (m.kind) {
    case MSG_REPL_UPDATE:
      module->update_replacement_state(m.cpu, m.set, m.way, champsim::address{m.a}, champsim::address{m.b}, champsim::address{m.c},
                                       static_cast<access_type>(m.type), m.flag != 0);
      break;
    case MSG_REPL_FILL:
      module->replacement_cache_fill(m.cpu, m.set, m.way, champsim::address{m.a}, champsim::address{m.b}, champsim::address{m.c},
                                     static_cast<access_type>(m.type));
      break;
    case MSG_REPL_VICTIM: {
      // current_set is a copy of the set's blocks; it is cleared once find_victim returns.
      for (uint64_t w = 0; w < setup.num_ways; w++) {
        const Block& b = request->blocks[w];
        blocks[w].valid = b.valid != 0;
        blocks[w].prefetch = b.prefetch != 0;
        blocks[w].dirty = b.dirty != 0;
        blocks[w].address = champsim::address{b.address};
        blocks[w].v_address = champsim::address{b.v_address};
        blocks[w].data = champsim::address{b.data};
        blocks[w].pf_metadata = b.pf_metadata;
      }
      long way = module->find_victim(m.cpu, m.d, m.set, blocks, champsim::address{m.b}, champsim::address{m.a}, static_cast<access_type>(m.type));
      memset(static_cast<void*>(blocks), 0, sizeof blocks);
      reply->answers[0].value = static_cast<uint64_t>(way);
      n = 1;
      break;
    }
    case MSG_INIT:
      module->initialize_replacement();
      break;
    case MSG_REPL_FINAL:
      module->replacement_final_stats();
      break;
    case MSG_END:
      reply->count = n;
      *static_cast<int*>(arg) = 1;
      return;
    default:
      protocol_error();
    }
  }
  reply->count = n;
}

int main()
{
  static iso::stub_cache parent;
  auto builder = iso::prepare(iso::KIND_REPL, parent);
  module = iso::construct_module(builder, iso_make_module, parent);
  iso::serve(run_batch);
}

// BTB process: develop's calls to a btb module, from fe_pass.
#include "driver.h"

champsim::modules::btb* iso_make_module(champsim::modules::ModuleBuilder&& builder);

static champsim::modules::btb* module;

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
    case MSG_BTB_PREDICT: {
      if (n >= MAX_ANSWERS)
        protocol_error();
      auto [target, always_taken] = module->btb_prediction(champsim::address{m.a}, m.type);
      reply->answers[n].value = target.to<uint64_t>();
      reply->answers[n].flag = always_taken ? 1 : 0;
      n++;
      break;
    }
    case MSG_BTB_UPDATE:
      module->update_btb(champsim::address{m.a}, champsim::address{m.b}, m.flag != 0, m.type);
      break;
    case MSG_INIT:
      module->initialize_btb();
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
  static iso::stub_core parent;
  auto builder = iso::prepare(iso::KIND_BTB, parent);
  module = iso::construct_module(builder, iso_make_module, parent);
  iso::serve(run_batch);
}

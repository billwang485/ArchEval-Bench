// Branch predictor process: develop's calls to a branch_predictor module, from fe_pass.
#include "driver.h"

champsim::modules::branch_predictor* iso_make_module(champsim::modules::ModuleBuilder&& builder);

static champsim::modules::branch_predictor* module;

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
    case MSG_BP_PREDICT:
      if (n >= MAX_ANSWERS)
        protocol_error();
      reply->answers[n++].flag = module->predict_branch(champsim::address{m.a}, champsim::address{m.b}, m.flag != 0, m.type) ? 1 : 0;
      break;
    case MSG_BP_RESULT:
      module->last_branch_result(champsim::address{m.a}, champsim::address{m.b}, m.flag != 0, m.type);
      break;
    case MSG_INIT:
      module->initialize_branch_predictor();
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
  auto builder = iso::prepare(iso::KIND_BP, parent);
  module = iso::construct_module(builder, iso_make_module, parent);
  iso::serve(run_batch);
}

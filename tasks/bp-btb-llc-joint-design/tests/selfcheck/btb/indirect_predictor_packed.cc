#include "indirect_predictor_packed.h" // [repack]

std::pair<champsim::address, bool> indirect_predictor_packed::prediction(champsim::address ip)
{
  using namespace champsim::data::data_literals;
  auto hash = ip.slice_upper<2_b>().to<unsigned long long>() ^ conditional_history.to_ullong();
  return {champsim::address{predictor[hash % std::size(predictor)]}, true}; // [repack] explicit conversion from the proxy
}

void indirect_predictor_packed::update_target(champsim::address ip, champsim::address branch_target)
{
  using namespace champsim::data::data_literals;
  auto hash = ip.slice_upper<2_b>().to<unsigned long long>() ^ conditional_history.to_ullong();
  predictor[hash % std::size(predictor)] = branch_target;
}

void indirect_predictor_packed::update_direction(bool taken)
{
  conditional_history <<= 1;
  conditional_history.set(0, taken);
}

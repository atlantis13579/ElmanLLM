#pragma once
#include <string>

namespace elman {
int robotics_ppo_client(int port, const std::string& model_path, const std::string& loss_path,
                       const std::string& backend);
}

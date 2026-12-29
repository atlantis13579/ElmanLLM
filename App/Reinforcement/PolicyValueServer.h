#pragma once
#include "Core/backend.h"
#include "IO/json.h"
#include "Networking/TcpServer.h"

namespace elman {
void serve_policy_value(const Json& config, const std::filesystem::path& base,
                        Backend backend, const std::function<bool()>& stop);
}

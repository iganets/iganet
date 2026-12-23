#include <charconv>

template <typename T> bool round_trip(T value) {
  char buffer[64];
  auto out = std::to_chars(buffer, buffer + sizeof(buffer), value);
  T parsed{};
  auto in = std::from_chars(buffer, out.ptr, parsed);
  return out.ec == std::errc{} && in.ec == std::errc{} && parsed == value;
}

int main() { return round_trip(1.5f) && round_trip(1.5) ? 0 : 1; }

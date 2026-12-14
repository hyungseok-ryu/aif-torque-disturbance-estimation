// aif_exp: experiment program for the paper revision
// (1-DoF link, AK10-9 V2 + ATSB50-D84 on one CAN bus, 500 Hz).
//
// Stage S0: skeleton only (--help, --version). Hardware (S1), common model /
// reference / logging (S2) and controllers (S3-S5) are added in later stages.
// See material/05_code_stages.md.

#include "code_version.h"

#include <cstdio>
#include <cstring>

static void print_version() {
  std::printf("aif_exp code hash %s (%d files)\n", AIF_CODE_HASH,
              AIF_CODE_FILE_COUNT);
}

static void print_help(const char *prog) {
  std::printf(
      "usage: %s [--help] [--version]\n"
      "\n"
      "Experiment program (stage S0: skeleton).\n"
      "  --help      show this help\n"
      "  --version   print the code hash (stands in for a git commit hash)\n",
      prog);
}

int main(int argc, char **argv) {
  if (argc < 2 || std::strcmp(argv[1], "--help") == 0) {
    print_help(argv[0]);
    return 0;
  }
  if (std::strcmp(argv[1], "--version") == 0) {
    print_version();
    return 0;
  }
  std::fprintf(stderr, "unknown option: %s\n", argv[1]);
  print_help(argv[0]);
  return 1;
}

#include "glue.hpp"

#include <emscripten.h>
#include <iostream>
#include <istream>
#include <string>

#include "engine.h"
#include "evaluate.h"
#include "uci.h"

extern Stockfish::UCIEngine* uci_global;

static void load_nnue_from_buffer(char* buf, size_t sz) {
    if (!buf || sz == 0 || !uci_global) {
        if (buf) std::free(buf);
        return;
    }
    BufferStream bs(buf, sz);
    std::istream in(&bs);
    if (!uci_global->engine.load_big_network(in)) {
        std::cerr << "ERROR: Failed to load NNUE network from buffer (" << sz << " bytes)\n";
    }
}

#ifndef FAST_SF_SINGLE_THREADED

static CommandQueue inQ;

extern "C" {
EMSCRIPTEN_KEEPALIVE void uci(const char* utf8) {
    inQ.push(Command(utf8));
}

EMSCRIPTEN_KEEPALIVE void setNnueBuffer(char* buf, size_t sz) {
    inQ.push(Command(buf, sz));
}

EMSCRIPTEN_KEEPALIVE const char* getRecommendedNnue() {
    return EvalFileDefaultName;
}
}

std::string js_getline() {
    Command cmd = inQ.pop();
    if (cmd.type == Command::UCI) {
        return cmd.uci;
    } else if (cmd.type == Command::NNUE) {
        load_nnue_from_buffer(cmd.ptr, cmd.sz);
        return "";
    }
    return "";
}

#else

#ifdef FAST_SF_PGO_GEN
extern "C" int __llvm_profile_write_file(void);
#endif

extern "C" {
EMSCRIPTEN_KEEPALIVE void uci(const char* utf8) {
    std::string cmd(utf8);
    std::free(const_cast<char*>(utf8));
    if (uci_global) {
        bool keepGoing = uci_global->process_command(cmd);
#ifdef FAST_SF_PGO_GEN
        if (!keepGoing) {
            __llvm_profile_write_file();
        }
#else
        (void)keepGoing;
#endif
    }
}

EMSCRIPTEN_KEEPALIVE void setNnueBuffer(char* buf, size_t sz) {
    load_nnue_from_buffer(buf, sz);
}

EMSCRIPTEN_KEEPALIVE const char* getRecommendedNnue() {
    return EvalFileDefaultName;
}
}

std::string js_getline() {
    return "quit";
}

#endif

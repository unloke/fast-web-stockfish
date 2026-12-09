#!/usr/bin/env python3
"""
Fast Web Stockfish parallel build & experiment runner.
Runs inside WSL2 Ubuntu using Emscripten 7.0.3 (~/sf-opt/emsdk).
"""
import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

EMSDK_ROOT = Path.home() / "sf-opt" / "emsdk"
EM_BIN = EMSDK_ROOT / "upstream" / "emscripten"
LLVM_BIN = EMSDK_ROOT / "upstream" / "bin"
NODE_BIN = EMSDK_ROOT / "node" / "24.19.0_64bit" / "bin" / "node"
SF_SRC = Path.home() / "sf-opt" / "Stockfish"
WORK_ROOT = Path.home() / "sf-opt" / "work"
WIN_PROJECT = Path("/mnt/d/auto_art/fast-web-stockfish")
GLUE_DIR = WIN_PROJECT / "build" / "glue"
NNUE_FILE = SF_SRC / "src" / "nn-1a298aa575a0.nnue"
LITE_NNUE_FILE = SF_SRC / "src" / "nn-61e7af4bb97d.nnue"
LITE_GIT_REF = "refs/remotes/sscg13/sf19-1mb"

IGNORE_SOURCES = {
    "universal/entry_arm64.cpp",
    "universal/entry_x86.cpp",
    "universal/entry_riscv64.cpp",
    "universal/nnue_embed.cpp",
}


def em_env():
    env = os.environ.copy()
    env["EMSDK"] = str(EMSDK_ROOT)
    env["EMSDK_NODE"] = str(NODE_BIN)
    env["PATH"] = f"{EM_BIN}:{LLVM_BIN}:{NODE_BIN.parent}:{env.get('PATH', '')}"
    return env


def apply_base_web_patch(src_dir: Path, single_threaded: bool):
    """Apply minimal non-functional web glue changes to Stockfish 19 source."""
    # 1. engine.h: expose load_big_network(std::istream&)
    p = src_dir / "engine.h"
    txt = p.read_text()
    if "load_big_network" not in txt:
        old = "    void save_network(const std::optional<std::filesystem::path>& file);"
        new = old + """
    bool load_big_network(std::istream& is) {
        bool ok = false;
        network.modify_and_replicate(
          [&is, &ok](Eval::NNUE::Network& network_) { ok = network_.load(is).has_value(); });
        if (!ok)
            return false;
        threads.clear();
        threads.ensure_network_replicated();
        return true;
    }"""
        assert old in txt, "engine.h anchor missing"
        p.write_text(txt.replace(old, new, 1))

    # 2. nnue/network.h: make load(std::istream&) public
    p = src_dir / "nnue" / "network.h"
    txt = p.read_text()
    if "public_load_patched" not in txt:
        old_priv = "    std::optional<std::string> load(std::istream&);"
        old_pub = "    void load_internal(EvalFile&);"
        assert old_priv in txt and old_pub in txt, "network.h anchor missing"
        txt = txt.replace(old_priv, "// moved public", 1).replace(
            old_pub,
            old_pub + "\n    std::optional<std::string> load(std::istream&); // public_load_patched",
            1,
        )
        p.write_text(txt)

    # 3. nnue/network.cpp: skip filesystem verify() since NNUE is loaded via buffer
    p = src_dir / "nnue" / "network.cpp"
    txt = p.read_text()
    old = """void Network::verify(const std::function<void(std::string_view)>& f,
                     const EvalFile&                              evalFile,
                     fs::path                                     evalfilePath) const {"""
    if old in txt and "// skip_fs_verify" not in txt:
        p.write_text(txt.replace(old, old + "\n    return; // skip_fs_verify", 1))

    # 4. misc.cpp: get_binary_directory returns empty path on wasm
    p = src_dir / "misc.cpp"
    txt = p.read_text()
    old = "fs::path CommandLine::get_binary_directory(fs::path argv0) {"
    if old in txt and "// wasm_empty_dir" not in txt:
        p.write_text(txt.replace(old, old + "\n    return {}; // wasm_empty_dir", 1))

    # 5. timeman.h: ensure elapsed_time >= 1ms
    p = src_dir / "timeman.h"
    txt = p.read_text()
    old = "TimePoint elapsed_time() const { return now() - startTime; }"
    new = "TimePoint elapsed_time() const { return std::max(now() - startTime, TimePoint(1)); }"
    if old in txt:
        p.write_text(txt.replace(old, new, 1))

    # 6. thread_native.h: 2MB stack in NDEBUG on WASM (avoid 8MB eager linear memory per thread)
    p = src_dir / "thread_native.h"
    txt = p.read_text()
    old = "    static constexpr usize TH_STACK_SIZE = 8 * 1024 * 1024;"
    new = """#if defined(__wasm__) && defined(NDEBUG)
    static constexpr usize TH_STACK_SIZE = 2 * 1024 * 1024;
#else
    static constexpr usize TH_STACK_SIZE = 8 * 1024 * 1024;
#endif"""
    if old in txt and "__wasm__" not in txt:
        p.write_text(txt.replace(old, new, 1))

    # 7. uci.h: expose engine publicly and add process_command(const std::string&)
    p = src_dir / "uci.h"
    txt = p.read_text()
    if "process_command" not in txt:
        old = "    void loop();"
        new = "    void loop();\n    bool process_command(const std::string& cmd);"
        assert old in txt
        txt = txt.replace(old, new, 1)
        old2 = "   private:\n    Engine      engine;"
        new2 = "    Engine      engine;\n   private:"
        assert old2 in txt
        txt = txt.replace(old2, new2, 1)
        p.write_text(txt)

    # 8. uci.cpp: split process_command from loop() and use js_getline()
    p = src_dir / "uci.cpp"
    txt = p.read_text()
    if "js_getline()" not in txt:
        old_inc = '#include "ucioption.h"'
        new_inc = '#include "ucioption.h"\n\nstd::string js_getline();'
        assert old_inc in txt
        txt = txt.replace(old_inc, new_inc, 1)

        old_loop_start = """void UCIEngine::loop() {
    set_console_utf8();
    std::string token, cmd;

    for (int i = 1; i < cli.argc; ++i)
        cmd += std::string(cli.argv[i]) + " ";

    do
    {
        if (cli.argc == 1
            && !getline(std::cin, cmd))  // Wait for an input or an end-of-file (EOF) indication
            cmd = "quit";

        currentCmd = cmd;
        std::istringstream is(cmd);"""

        new_loop_start = """void UCIEngine::loop() {
    set_console_utf8();
    std::string cmd;
    do
    {
        cmd = js_getline();
    } while (process_command(cmd));
}

bool UCIEngine::process_command(const std::string& cmd) {
    std::string token;
    {
        currentCmd = cmd;
        std::istringstream is(cmd);"""
        assert old_loop_start in txt, "uci.cpp loop start anchor missing"
        txt = txt.replace(old_loop_start, new_loop_start, 1)

        old_loop_end = "} while (token != \"quit\" && cli.argc <= 1);  // The command-line arguments are one-shot"
        new_loop_end = "    }\n    return token != \"quit\";"
        assert old_loop_end in txt, "uci.cpp loop end anchor missing"
        txt = txt.replace(old_loop_end, new_loop_end, 1)
        p.write_text(txt)

    # 9. main.cpp: wire uci_global for MT loop or ST non-blocking init
    p = src_dir / "main.cpp"
    p.write_text("""#include <iostream>
#include <memory>
#include <utility>

#include "attacks.h"
#include "misc.h"
#include "position.h"
#include "tune.h"
#include "uci.h"

using namespace Stockfish;

UCIEngine* uci_global = nullptr;

int main(int, char**) {
    std::cout << engine_info() << std::endl;

    Attacks::init();
    Position::init();

    auto cli = CommandLine(0, nullptr);
    uci_global = new UCIEngine(std::move(cli));

    Tune::init(uci_global->engine_options());

#ifndef FAST_SF_SINGLE_THREADED
    uci_global->loop();
    delete uci_global;
    uci_global = nullptr;
#endif

    return 0;
}
""")

    # 10. Single-threaded mode: eliminate pthread spawn/mutex/cv overhead completely
    if single_threaded:
        p = src_dir / "thread.cpp"
        txt = p.read_text()
        if "FAST_SF_SINGLE_THREADED" not in txt:
            old_ctor = """    stdThread(
      create_native_thread(NativeThreadOptions{}.setLargeStack(true), &Thread::idle_loop, this)) {

    if (!stdThread.joinable())
    {
        std::cerr << "Failed to create search thread\\n";
        std::exit(EXIT_FAILURE);
    }

    wait_for_search_finished();

    run_custom_job([this, &binder, &sharedState, &sm, n]() {
        // Use the binder to [maybe] bind the threads to a NUMA node before doing
        // the Worker allocation. Ideally we would also allocate the SearchManager
        // here, but that's minor.
        this->numaAccessToken = binder();
        this->worker          = make_unique_large_page<Search::Worker>(
          sharedState, std::move(sm), n, idxInNuma, totalNuma, this->numaAccessToken);
    });

    wait_for_search_finished();
}"""
            new_ctor = """    stdThread() {
    this->numaAccessToken = binder();
    this->worker          = make_unique_large_page<Search::Worker>(
      sharedState, std::move(sm), n, idxInNuma, totalNuma, this->numaAccessToken);
    searching = false;
}"""
            assert old_ctor in txt, "thread.cpp ctor anchor missing"
            txt = txt.replace(old_ctor, new_ctor, 1)

            old_dtor = """Thread::~Thread() {

    assert(!searching);

    exit = true;
    start_searching();
    stdThread.join();
}"""
            new_dtor = """Thread::~Thread() {
}"""
            assert old_dtor in txt
            txt = txt.replace(old_dtor, new_dtor, 1)

            old_wait = """void Thread::wait_for_search_finished() {

    std::unique_lock<std::mutex> lk(mutex);
    cv.wait(lk, [&] { return !searching; });
}

// Launching a function in the thread
void Thread::run_custom_job(std::function<void()> f) {
    {
        std::unique_lock<std::mutex> lk(mutex);
        cv.wait(lk, [&] { return !searching; });
        jobFunc   = std::move(f);
        searching = true;
    }
    cv.notify_one();
}"""
            new_wait = """void Thread::wait_for_search_finished() {}

void Thread::run_custom_job(std::function<void()> f) {
    if (f) f();
}"""
            assert old_wait in txt
            txt = txt.replace(old_wait, new_wait, 1)

            old_req = '    const usize requested = sharedState.options["Threads"];'
            new_req = '    const usize requested = 1; // FAST_SF_SINGLE_THREADED'
            assert old_req in txt
            txt = txt.replace(old_req, new_req, 1)

            old_nth = '    nthreads(sharedState.options["Threads"]),'
            new_nth = '    nthreads(1),'
            assert old_nth in txt
            txt = txt.replace(old_nth, new_nth, 1)
            p.write_text(txt)

    # 11. shm.h + numa.h: eliminate 110MB duplicate Network allocation during Engine() construction on WASM
    p = src_dir / "shm.h"
    txt = p.read_text()
    if "wasm_move_unique_patched" not in txt:
        old_fb_ctor = """    SharedMemoryBackendFallback(const std::string&, const T& value) :
        fallback_object(make_unique_large_page<T>(value)) {}"""
        new_fb_ctor = """#ifdef __wasm__
    // wasm_move_unique_patched
    SharedMemoryBackendFallback(const std::string&, const T& value) :
        fallback_object(std::make_unique<T>(value)) {}

    explicit SharedMemoryBackendFallback(std::unique_ptr<T>&& ptr) :
        fallback_object(std::move(ptr)) {}
#else
    SharedMemoryBackendFallback(const std::string&, const T& value) :
        fallback_object(make_unique_large_page<T>(value)) {}
#endif"""
        assert old_fb_ctor in txt, "shm.h fallback ctor anchor missing"
        txt = txt.replace(old_fb_ctor, new_fb_ctor, 1)

        old_fb_mem = "    LargePagePtr<T> fallback_object;"
        new_fb_mem = """#ifdef __wasm__
    std::unique_ptr<T> fallback_object;
#else
    LargePagePtr<T> fallback_object;
#endif"""
        assert old_fb_mem in txt, "shm.h fallback member anchor missing"
        txt = txt.replace(old_fb_mem, new_fb_mem, 1)

        old_swc_ctor = "    SystemWideSharedConstant(const T& value, usize discriminator = 0) {"
        new_swc_ctor = """#ifdef __wasm__
    explicit SystemWideSharedConstant(std::unique_ptr<T>&& ptr) :
        backend(SharedMemoryBackendFallback<T>(std::move(ptr))) {}
#endif

    SystemWideSharedConstant(const T& value, usize discriminator = 0) {"""
        assert old_swc_ctor in txt, "shm.h SystemWideSharedConstant ctor anchor missing"
        txt = txt.replace(old_swc_ctor, new_swc_ctor, 1)
        p.write_text(txt)

    p = src_dir / "numa.h"
    txt = p.read_text()
    if "wasm_no_dup_network_patched" not in txt:
        old_prep = """    void prepare_replicate_from(std::unique_ptr<T>&& source) {
        instances.clear();"""
        new_prep = """    void prepare_replicate_from(std::unique_ptr<T>&& source) {
#ifdef __wasm__
        // wasm_no_dup_network_patched
        instances.clear();
        instances.emplace_back(SystemWideSharedConstant<T>(std::move(source)));
        return;
#endif
        instances.clear();"""
        assert old_prep in txt, "numa.h prepare_replicate_from anchor missing"
        txt = txt.replace(old_prep, new_prep, 1)

        old_on_cfg = """    void on_numa_config_changed() override {
        // Use the first one as the source. It doesn't matter which one we use,
        // because they all must be identical, but the first one is guaranteed to exist.
        auto source = std::make_unique<T>(*instances[0]);
        prepare_replicate_from(std::move(source));
    }"""
        new_on_cfg = """    void on_numa_config_changed() override {
#ifdef __wasm__
        if (instances.size() == 1 && instances[0] != nullptr)
            return;
#endif
        // Use the first one as the source. It doesn't matter which one we use,
        // because they all must be identical, but the first one is guaranteed to exist.
        auto source = std::make_unique<T>(*instances[0]);
        prepare_replicate_from(std::move(source));
    }"""
        assert old_on_cfg in txt, "numa.h on_numa_config_changed anchor missing"
        txt = txt.replace(old_on_cfg, new_on_cfg, 1)
        p.write_text(txt)

    # 12. tt.h / tt.cpp / engine.cpp: avoid redundant TT realloc and defer initial TT alloc on ST
    p = src_dir / "tt.h"
    txt = p.read_text()
    if "is_allocated()" not in txt:
        old_r = "    void resize(usize mbSize, ThreadPool& threads);"
        new_r = old_r + "\n    bool is_allocated() const { return table != nullptr; }"
        assert old_r in txt, "tt.h resize anchor missing"
        p.write_text(txt.replace(old_r, new_r, 1))

    p = src_dir / "tt.cpp"
    txt = p.read_text()
    if "tt_skip_same_size" not in txt:
        old_tr = """void TranspositionTable::resize(usize mbSize, ThreadPool& threads) {
    aligned_large_pages_free(table);"""
        new_tr = """void TranspositionTable::resize(usize mbSize, ThreadPool& threads) {
    // tt_skip_same_size
    const usize newClusterCount = mbSize * 1024 * 1024 / sizeof(Cluster);
    if (table && clusterCount == newClusterCount)
    {
        clear(threads);
        return;
    }
    aligned_large_pages_free(table);
    table = nullptr;"""
        assert old_tr in txt, "tt.cpp resize anchor missing"
        p.write_text(txt.replace(old_tr, new_tr, 1))

    if single_threaded:
        p = src_dir / "engine.cpp"
        txt = p.read_text()
        if "lazy_tt_alloc" not in txt:
            old_rt = """    // Reallocate the hash with the new threadpool size
    set_tt_size(options["Hash"]);"""
            new_rt = """    // Reallocate the hash with the new threadpool size (lazy_tt_alloc on ST)
    if (tt.is_allocated())
        set_tt_size(options["Hash"]);"""
            assert old_rt in txt, "engine.cpp resize_threads TT anchor missing"
            txt = txt.replace(old_rt, new_rt, 1)

            old_go = """void Engine::go(Search::LimitsType& limits) {
    assert(limits.perft == 0);
    verify_network();"""
            new_go = """void Engine::go(Search::LimitsType& limits) {
    assert(limits.perft == 0);
    if (!tt.is_allocated())
        set_tt_size(options["Hash"]);
    verify_network();"""
            assert old_go in txt, "engine.cpp go anchor missing"
            txt = txt.replace(old_go, new_go, 1)

            old_sc = """void Engine::search_clear() {
    wait_for_search_finished();

    tt.clear(threads);"""
            new_sc = """void Engine::search_clear() {
    wait_for_search_finished();

    if (!tt.is_allocated())
        set_tt_size(options["Hash"]);
    else
        tt.clear(threads);"""
            assert old_sc in txt, "engine.cpp search_clear anchor missing"
            txt = txt.replace(old_sc, new_sc, 1)

            old_hf = "int Engine::get_hashfull(int maxAge) const { return tt.hashfull(maxAge); }"
            new_hf = "int Engine::get_hashfull(int maxAge) const { return tt.is_allocated() ? tt.hashfull(maxAge) : 0; }"
            assert old_hf in txt, "engine.cpp get_hashfull anchor missing"
            txt = txt.replace(old_hf, new_hf, 1)
            p.write_text(txt)

        # 13. search.cpp: lock-free SharedArrayBuffer stop polling on ST
        p = src_dir / "search.cpp"
        txt = p.read_text()
        if "fast_sf_check_stop" not in txt:
            old_inc = '#include "uci.h"'
            new_inc = '#include "uci.h"\n\nextern "C" int fast_sf_check_stop();'
            assert old_inc in txt, "search.cpp uci.h include anchor missing"
            txt = txt.replace(old_inc, new_inc, 1)

            old_inf = """    while (!threads.stop && (main_manager()->ponder || limits.infinite))
    {}"""
            new_inf = """    while (!threads.stop && (main_manager()->ponder || limits.infinite))
    {
        if (fast_sf_check_stop())
            threads.stop = true;
    }"""
            assert old_inf in txt, "search.cpp infinite loop anchor missing"
            txt = txt.replace(old_inf, new_inf, 1)

            old_ct = """    // When using nodes, ensure checking rate is not lower than 0.1% of nodes
    callsCnt = worker.limits.nodes ? std::min(512, int(worker.limits.nodes / 1024)) : 512;"""
            new_ct = """    // When using nodes, ensure checking rate is not lower than 0.1% of nodes
    callsCnt = worker.limits.nodes ? std::min(512, int(worker.limits.nodes / 1024)) : 512;

    if (fast_sf_check_stop())
    {
        worker.threads.stop = true;
        return;
    }"""
            assert old_ct in txt, "search.cpp check_time anchor missing"
            txt = txt.replace(old_ct, new_ct, 1)
            p.write_text(txt)


def compile_sources(work_dir: Path, cxx_flags: list[str], ld_flags: list[str], out_js: Path, env: dict):
    src_dir = work_dir / "src"
    obj_dir = work_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    sources = []
    for f in sorted(src_dir.rglob("*.cpp")):
        rel = f.relative_to(src_dir).as_posix()
        if rel in IGNORE_SOURCES:
            continue
        sources.append((f, obj_dir / (rel.replace("/", "_") + ".o")))

    # Add glue.cpp
    glue_cpp = GLUE_DIR / "glue.cpp"
    sources.append((glue_cpp, obj_dir / "glue.o"))

    t0 = time.time()

    def compile_one(pair):
        src_file, obj_file = pair
        cmd = [str(EM_BIN / "em++"), *cxx_flags, f"-I{src_dir}", f"-I{GLUE_DIR}", "-c", str(src_file), "-o", str(obj_file)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Compile failed for {src_file}:\n{r.stderr}\n{r.stdout}")
        return obj_file

    max_workers = min(os.cpu_count() or 8, len(sources))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        objs = list(pool.map(compile_one, sources))

    t1 = time.time()
    print(f"  Compiled {len(objs)} objects in {t1 - t0:.2f}s")

    link_cmd = [str(EM_BIN / "em++"), *cxx_flags, *ld_flags, *[str(o) for o in objs], "-o", str(out_js)]
    r = subprocess.run(link_cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Link failed:\n{r.stderr}\n{r.stdout}")
    if r.stderr.strip():
        print("  Linker notices:", r.stderr.strip()[:400])
    t2 = time.time()
    wasm_path = out_js.with_suffix(".wasm")
    wasm_info = f" + {wasm_path.name} ({wasm_path.stat().st_size // 1024} KB)" if wasm_path.exists() else " (pure JS / no wasm)"
    print(f"  Linked {out_js.name} ({out_js.stat().st_size // 1024} KB){wasm_info} in {t2 - t1:.2f}s")


def run_node_bench(js_path: Path, env: dict, extra_cmds: list[str] = None, single_threaded: bool = False, pgo_mode: bool = False, pgo_cmds: list[str] = None, nnue_file: Path = NNUE_FILE) -> tuple[int | None, int | None, str]:
    if pgo_mode:
        cmds = pgo_cmds if pgo_cmds else ["bench"]
        cmds_js = "\n".join(f"mod.uci({c!r});" for c in cmds)
        runner = f"""
import fs from 'node:fs';
import {{ pathToFileURL }} from 'node:url';

const modFactory = (await import(pathToFileURL({str(js_path)!r}).href)).default;
const nnue = fs.readFileSync({str(nnue_file)!r});

const mod = await modFactory({{
  onExit() {{
    setTimeout(() => process.exit(0), 100);
  }},
}});

mod.setNnueBuffer(nnue);
{cmds_js}
mod.uci('quit');
if ({str(single_threaded).lower()}) {{
  setTimeout(() => process.exit(0), 200);
}}
"""
    else:
        runner = f"""
import fs from 'node:fs';
import {{ pathToFileURL }} from 'node:url';

const modFactory = (await import(pathToFileURL({str(js_path)!r}).href)).default;
const nnue = fs.readFileSync({str(nnue_file)!r});
const extraCmds = {extra_cmds or []!r};

let ready = false;
let benchNodes = null;
let benchNps = null;
let output = '';

const mod = await modFactory({{
  listen(line) {{
    output += line + '\\n';
    if (line.includes('Nodes searched')) {{
      const m = line.match(/Nodes searched\\s*:\\s*(\\d+)/);
      if (m) benchNodes = Number(m[1]);
    }}
    if (line.includes('Nodes/second')) {{
      const m = line.match(/Nodes\\/second\\s*:\\s*(\\d+)/);
      if (m) benchNps = Number(m[1]);
    }}
    if (line.trim() === 'readyok') {{
      if (!ready) {{
        ready = true;
        for (const c of extraCmds) mod.uci(c);
        mod.uci('bench');
        mod.uci('isready');
      }} else {{
        console.log('BENCH_RESULT:' + JSON.stringify({{ benchNodes, benchNps }}));
        mod.uci('quit');
        setTimeout(() => process.exit(0), 50);
      }}
    }}
  }},
  onError(line) {{
    output += line + '\\n';
    if (line.includes('Nodes searched')) {{
      const m = line.match(/Nodes searched\\s*:\\s*(\\d+)/);
      if (m) benchNodes = Number(m[1]);
    }}
    if (line.includes('Nodes/second')) {{
      const m = line.match(/Nodes\\/second\\s*:\\s*(\\d+)/);
      if (m) benchNps = Number(m[1]);
    }}
  }},
}});

mod.setNnueBuffer(nnue);
mod.uci('uci');
mod.uci('isready');
"""
    runner_file = js_path.parent / "_bench_runner.mjs"
    runner_file.write_text(runner)
    r = subprocess.run([str(NODE_BIN), str(runner_file)], env=env, capture_output=True, text=True, timeout=180)
    out = r.stdout + "\n" + r.stderr
    nodes = None
    nps = None
    for line in out.splitlines():
        if line.startswith("BENCH_RESULT:"):
            import json
            d = json.loads(line.split("BENCH_RESULT:", 1)[1])
            return d["benchNodes"], d["benchNps"], out
        if "Nodes searched" in line:
            import re
            m = re.search(r"Nodes searched\s*:\s*(\d+)", line)
            if m:
                nodes = int(m.group(1))
        if "Nodes/second" in line:
            import re
            m = re.search(r"Nodes/second\s*:\s*(\d+)", line)
            if m:
                nps = int(m.group(1))
    return nodes, nps, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="sf19-v0")
    parser.add_argument("--lite", action="store_true", help="Build Stockfish 19 Lite (sscg13/sf19-1mb, nn-61e7af4bb97d.nnue)")
    parser.add_argument("--no-simd", action="store_true", help="Build scalar WASM MVP (no SIMD128) for older browsers/devices")
    parser.add_argument("--asmjs", action="store_true", help="Build pure JS (WASM=0) fallback for devices without WebAssembly")
    parser.add_argument("--single-threaded", action="store_true")
    parser.add_argument("--relaxed-simd", action="store_true")
    parser.add_argument("--lto", choices=["none", "full", "thin"], default="none")
    parser.add_argument("--pgo", action="store_true")
    parser.add_argument("--pgo-cmd", action="append", default=[])
    parser.add_argument("--wasm-opt", default="")
    parser.add_argument("--initial-memory", type=int, default=0, help="Initial memory in MB (default: 32 for lite, 128 for full)")
    parser.add_argument("--max-memory", type=int, default=0, help="Maximum memory in MB (default: 256/512 for ST lite/full, 1024/2048 for MT)")
    parser.add_argument("--stack-size", type=int, default=0, help="Stack size in bytes (default: 1572864 for ST, 3145728 for MT)")
    parser.add_argument("--malloc", choices=["dlmalloc", "emmalloc"], default="dlmalloc")
    parser.add_argument("--fixed-memory", type=int, default=0, help="If >0, disable ALLOW_MEMORY_GROWTH and use fixed MB")
    parser.add_argument("--extra-cxx", default="")
    parser.add_argument("--extra-ld", default="")
    parser.add_argument("--patch", action="append", default=[])
    parser.add_argument("--opt", action="append", default=[])
    parser.add_argument("--out-dir", default=str(WIN_PROJECT / "build" / "out"))
    parser.add_argument("--expected-bench", type=int, default=-1, help="Expected bench nodes (default: 2497913 for full, skip exact check if 0)")
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    if args.asmjs:
        args.no_simd = True
        args.single_threaded = True
        args.relaxed_simd = False
    if args.no_simd:
        args.relaxed_simd = False

    if args.initial_memory <= 0:
        args.initial_memory = 32 if args.lite else 128
    if args.max_memory <= 0:
        if args.single_threaded:
            args.max_memory = 256 if args.lite else 512
        else:
            args.max_memory = 1024 if args.lite else 2048
    if args.stack_size <= 0:
        args.stack_size = 1572864 if args.single_threaded else 3145728

    nnue_file = LITE_NNUE_FILE if args.lite else NNUE_FILE
    expected_bench = args.expected_bench
    if expected_bench < 0:
        expected_bench = 0 if args.lite else 2497913

    env = em_env()
    work_dir = WORK_ROOT / args.name
    if work_dir.exists():
        shutil.rmtree(work_dir)
    if args.lite:
        (work_dir / "src").mkdir(parents=True, exist_ok=True)
        # Export clean src/ tree from sscg13/sf19-1mb git ref
        tar_proc = subprocess.Popen(
            ["git", "archive", LITE_GIT_REF, "src"],
            cwd=SF_SRC,
            stdout=subprocess.PIPE,
        )
        subprocess.run(["tar", "-x", "-C", str(work_dir)], stdin=tar_proc.stdout, check=True)
        tar_proc.wait()
        assert tar_proc.returncode == 0, "git archive failed for lite ref"
    else:
        shutil.copytree(SF_SRC / "src", work_dir / "src")

    apply_base_web_patch(work_dir / "src", single_threaded=args.single_threaded)

    if args.opt:
        sys.path.insert(0, str(WIN_PROJECT / "build"))
        from apply_opts import apply_opts
        print(f"  Applying kernel opts: {', '.join(args.opt)}")
        apply_opts(work_dir / "src", args.opt)

    # Apply any custom optimization patches
    for patch_path in args.patch:
        print(f"  Applying patch: {patch_path}")
        r = subprocess.run(["git", "apply", "--unsafe-paths", f"--directory={work_dir / 'src'}", str(patch_path)], capture_output=True, text=True)
        if r.returncode != 0:
            # Try patch -p1 inside work_dir
            r2 = subprocess.run(["patch", "-p1", "-i", str(patch_path)], cwd=work_dir, capture_output=True, text=True)
            if r2.returncode != 0:
                raise RuntimeError(f"Patch failed ({patch_path}):\n{r.stderr}\n{r2.stderr}\n{r2.stdout}")

    cxx_flags = [
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-fno-exceptions",
        "-fno-rtti",
        "-DIS_64BIT",
        "-DUSE_POPCNT",
        "-DNO_PREFETCH",
        "-DUSE_SLOPPY_ATOMICS",
        "-DNNUE_EMBEDDING_OFF",
        "-DNO_TABLEBASES",
    ]
    if not args.no_simd:
        cxx_flags.extend([
            "-msimd128",
            "-msse",
            "-msse2",
            "-mssse3",
            "-msse4.1",
            "-DUSE_SSE2",
            "-DUSE_SSSE3",
            "-DUSE_SSE41",
        ])
    if args.relaxed_simd:
        cxx_flags.append("-mrelaxed-simd")
    if args.single_threaded:
        cxx_flags.append("-DFAST_SF_SINGLE_THREADED")
    else:
        cxx_flags.append("-pthread")
    if args.lto == "full":
        cxx_flags.append("-flto")
    elif args.lto == "thin":
        cxx_flags.append("-flto=thin")
    if args.extra_cxx:
        cxx_flags.extend(args.extra_cxx.split())

    ld_flags = [
        f"--pre-js={GLUE_DIR / 'pre.js'}",
        "-sEXPORT_ES6=1",
        "-sMODULARIZE=1",
        "-sEXPORT_NAME=FastStockfish",
        "-sENVIRONMENT=web,worker,node",
        "-sEXPORTED_FUNCTIONS=[_malloc,_main]",
        "-sEXPORTED_RUNTIME_METHODS=[stringToUTF8,UTF8ToString,lengthBytesUTF8,HEAPU8]",
        "-sINCOMING_MODULE_JS_API=[locateFile,print,printErr,wasmMemory,wasmBinary,instantiateWasm,mainScriptUrlOrBlob,onExit]",
        f"-sSTACK_SIZE={args.stack_size}",
        f"-sMALLOC={args.malloc}",
        "-sSTRICT=1",
    ]
    if args.asmjs:
        ld_flags.append("-sWASM=0")
    if args.fixed_memory > 0:
        mem_bytes = args.fixed_memory * 1024 * 1024
        ld_flags.extend([f"-sINITIAL_MEMORY={mem_bytes}", "-sALLOW_MEMORY_GROWTH=0"])
    else:
        init_bytes = args.initial_memory * 1024 * 1024
        max_bytes = args.max_memory * 1024 * 1024
        ld_flags.extend([
            f"-sINITIAL_MEMORY={init_bytes}",
            "-sALLOW_MEMORY_GROWTH=1",
            f"-sMAXIMUM_MEMORY={max_bytes}",
            "-Wno-pthreads-mem-growth",
        ])
        if args.single_threaded:
            ld_flags.append("-sMEMORY_GROWTH_GEOMETRIC_STEP=0")

    if args.single_threaded:
        ld_flags.append("-sEXIT_RUNTIME=0")
    else:
        ld_flags.extend([
            "-pthread",
            "-sEXIT_RUNTIME=1",
            "-sPROXY_TO_PTHREAD=1",
            "-sALLOW_BLOCKING_ON_MAIN_THREAD=0",
        ])
    if args.extra_ld:
        ld_flags.extend(args.extra_ld.split())

    out_dir = Path(args.out_dir) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_js = work_dir / f"{args.name}.mjs"

    if args.pgo and not args.asmjs:
        print(f"[{args.name}] PGO Pass 1: Instrumented build...")
        profraw = work_dir / "pgo.profraw"
        profdata = work_dir / "pgo.profdata"
        pgo_gen_cxx = [*cxx_flags, f"-fprofile-instr-generate={profraw}"]
        pgo_gen_ld = [
            f for f in ld_flags
            if not f.startswith("-sALLOW_MEMORY_GROWTH=") and not f.startswith("-sINITIAL_MEMORY=") and not f.startswith("-sMAXIMUM_MEMORY=")
        ] + ["-sINITIAL_MEMORY=134217728", "-sALLOW_MEMORY_GROWTH=1", "-sMAXIMUM_MEMORY=2147483648", "-Wno-pthreads-mem-growth", "-sNODERAWFS=1"]
        if args.single_threaded:
            pgo_gen_cxx.append("-DFAST_SF_PGO_GEN")
        compile_sources(work_dir, pgo_gen_cxx, pgo_gen_ld, out_js, env)

        print(f"[{args.name}] PGO Pass 2: Collecting profile...")
        nodes, nps, out = run_node_bench(
            out_js,
            env,
            extra_cmds=[],
            single_threaded=args.single_threaded,
            pgo_mode=True,
            pgo_cmds=args.pgo_cmd if args.pgo_cmd else None,
            nnue_file=nnue_file,
        )
        print(f"  Instrumented bench: nodes={nodes} nps={nps}")
        if not profraw.exists() or profraw.stat().st_size == 0:
            raise RuntimeError(f"PGO profile not written to {profraw}\n{out[-500:]}")
        subprocess.run([str(LLVM_BIN / "llvm-profdata"), "merge", f"-output={profdata}", str(profraw)], check=True, env=env)
        print(f"  Merged PGO profile: {profdata.stat().st_size // 1024} KB")

        shutil.rmtree(work_dir / "obj")
        cxx_flags = [*cxx_flags, f"-fprofile-instr-use={profdata}", "-Wno-profile-instr-unprofiled", "-Wno-profile-instr-out-of-date"]

    print(f"[{args.name}] Building final target...")
    compile_sources(work_dir, cxx_flags, ld_flags, out_js, env)

    wasm_path = out_js.with_suffix(".wasm")
    if args.wasm_opt and wasm_path.exists():
        print(f"[{args.name}] Running wasm-opt {args.wasm_opt}...")
        opt_wasm = work_dir / f"{args.name}.opt.wasm"
        cmd = [str(LLVM_BIN / "wasm-opt"), *args.wasm_opt.split(), str(wasm_path), "-o", str(opt_wasm)]
        t0 = time.time()
        subprocess.run(cmd, check=True, env=env)
        opt_wasm.replace(wasm_path)
        print(f"  wasm-opt done in {time.time() - t0:.2f}s -> {wasm_path.stat().st_size // 1024} KB")

    if not args.skip_bench:
        nodes, nps, out = run_node_bench(out_js, env, single_threaded=args.single_threaded, nnue_file=nnue_file)
        print(f"[{args.name}] Official bench: nodes={nodes}" + (f" (expected {expected_bench})" if expected_bench else "") + f", nps={nps}")
        if expected_bench and nodes != expected_bench:
            raise RuntimeError(f"BENCH MISMATCH! Expected {expected_bench}, got {nodes}\n{out[-1000:]}")

    # Copy outputs to Windows project directory
    shutil.copy2(out_js, out_dir / out_js.name)
    if wasm_path.exists():
        shutil.copy2(wasm_path, out_dir / wasm_path.name)
    # Also copy worker file if Emscripten generated one
    for f in work_dir.glob(f"{args.name}*.js"):
        shutil.copy2(f, out_dir / f.name)
    print(f"[{args.name}] Copied artifacts to {out_dir}")


if __name__ == "__main__":
    main()

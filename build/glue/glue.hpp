#ifndef FAST_SF_GLUE_HPP_INCLUDED
#define FAST_SF_GLUE_HPP_INCLUDED

#include <cstdlib>
#include <cstring>
#include <streambuf>
#include <string>

#ifndef FAST_SF_SINGLE_THREADED
#include <condition_variable>
#include <mutex>
#include <queue>
#endif

struct BufferStream : std::streambuf {
    char* ptr;
    size_t sz;

    BufferStream(char* p, size_t s) : ptr(p), sz(s) {
        setg(ptr, ptr, ptr + sz);
    }
    ~BufferStream() override {
        if (ptr) std::free(ptr);
    }
};

#ifndef FAST_SF_SINGLE_THREADED
struct Command {
    enum Type { UCI, NNUE } type;
    std::string uci;
    char* ptr = nullptr;
    size_t sz = 0;

    explicit Command(const char* utf8) : type(UCI), uci(utf8) {
        std::free(const_cast<char*>(utf8));
    }
    Command(char* p, size_t s) : type(NNUE), ptr(p), sz(s) {}
};

class CommandQueue {
   public:
    void push(Command cmd) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push(std::move(cmd));
        }
        cv_.notify_one();
    }

    Command pop() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !q_.empty(); });
        Command cmd = std::move(q_.front());
        q_.pop();
        return cmd;
    }

   private:
    std::queue<Command> q_;
    std::mutex mu_;
    std::condition_variable cv_;
};
#endif

std::string js_getline();

#endif

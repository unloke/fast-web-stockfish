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

#ifdef FAST_SF_SINGLE_THREADED
extern "C" size_t js_read_nnue_chunk(char* dst, size_t offset, size_t maxLen);

struct JsNnueStreamBuf : std::streambuf {
    static constexpr size_t BUF_SIZE = 4096;
    char   buf[BUF_SIZE];
    size_t offset = 0;
    size_t total;

    explicit JsNnueStreamBuf(size_t totalBytes) : total(totalBytes) {
        setg(buf, buf, buf);
    }

    int_type underflow() override {
        if (gptr() < egptr())
            return traits_type::to_int_type(*gptr());
        if (offset >= total)
            return traits_type::eof();
        size_t n = js_read_nnue_chunk(buf, offset, BUF_SIZE);
        if (n == 0)
            return traits_type::eof();
        offset += n;
        setg(buf, buf, buf + n);
        return traits_type::to_int_type(*gptr());
    }

    std::streamsize xsgetn(char* s, std::streamsize count) override {
        std::streamsize copied = 0;
        std::streamsize avail  = egptr() - gptr();
        if (avail > 0) {
            std::streamsize take = avail < count ? avail : count;
            std::memcpy(s, gptr(), static_cast<size_t>(take));
            gbump(static_cast<int>(take));
            s += take;
            count -= take;
            copied += take;
        }
        if (count >= static_cast<std::streamsize>(BUF_SIZE) && offset < total) {
            size_t rem    = total - offset;
            size_t toRead = static_cast<size_t>(count) < rem ? static_cast<size_t>(count) : rem;
            size_t n      = js_read_nnue_chunk(s, offset, toRead);
            offset += n;
            s += n;
            count -= static_cast<std::streamsize>(n);
            copied += static_cast<std::streamsize>(n);
        }
        while (count > 0) {
            if (gptr() == egptr()) {
                if (underflow() == traits_type::eof())
                    break;
            }
            std::streamsize rem  = egptr() - gptr();
            std::streamsize take = rem < count ? rem : count;
            std::memcpy(s, gptr(), static_cast<size_t>(take));
            gbump(static_cast<int>(take));
            s += take;
            count -= take;
            copied += take;
        }
        return copied;
    }
};
#endif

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

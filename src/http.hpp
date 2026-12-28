// Minimal HTTP/1.1 server for the Vic Studio UI.
//
// Blocking sockets, one thread per connection, chunked responses for streaming
// (SSE). POSIX and Winsock; no third-party code, in keeping with the rest of the
// runtime. The handler runs on the connection thread, so it may stream for as
// long as it likes without blocking other requests.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>

namespace vic::http {

struct Request {
    std::string method;
    std::string path;   // percent-decoded, without the query string
    std::string query;  // raw text after '?'
    std::unordered_map<std::string, std::string> headers;  // lower-case keys
    std::string body;

    std::string header(std::string_view name) const;
    std::string param(std::string_view name) const;  // query parameter or empty
};

// Response writer bound to one connection. `open` once, then `write` any number
// of times, then `close`.
class Response {
 public:
    Response() = default;
    Response(int fd, bool head_only) : fd_(fd), head_only_(head_only) {}

    bool open(int status, std::string content_type, long long content_length);
    bool open_stream(int status, std::string content_type);
    bool write(const std::string& data);
    bool write_event(const std::string& data);  // SSE frame
    void close();
    bool ok() const { return fd_ >= 0 && !failed_; }
    bool streaming() const { return streaming_; }

 private:
    bool send_raw(const char* data, std::size_t n);

    int fd_ = -1;
    bool head_only_ = false;
    bool streaming_ = false;
    bool failed_ = false;
    bool opened_ = false;
};

using Handler = std::function<void(const Request&, Response&)>;

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 0;  // 0 picks a free port, see Server::port()
    std::size_t max_body = 32u << 20;
    int read_timeout_ms = 30000;
};

class Server {
 public:
    explicit Server(Handler handler);
    ~Server();

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    bool start(const ServerOptions& options, std::string* error);
    int port() const { return port_; }
    void serve();  // blocking accept loop
    void stop();
    bool running() const { return running_; }

 private:
    void handle_connection(std::intptr_t fd);

    Handler handler_;
    std::intptr_t listen_fd_ = -1;
    int port_ = 0;
    std::atomic<bool> running_{false};
    // True while serve() is inside its accept loop, so stop() can wait for it.
    std::atomic<bool> serving_{false};
    ServerOptions options_;
};

}  // namespace vic::http

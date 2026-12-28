#include "http.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <thread>

#include "json.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using socket_t = SOCKET;
#define VIC_CLOSE_SOCKET closesocket
#define VIC_INVALID_SOCKET INVALID_SOCKET
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using socket_t = int;
#define VIC_CLOSE_SOCKET ::close
#define VIC_INVALID_SOCKET (-1)
#endif

namespace vic::http {
namespace {

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(std::string s) {
    const auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string percent_decode(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            const int hi = hex_digit(in[i + 1]);
            const int lo = hex_digit(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>(hi * 16 + lo));
                i += 2;
                continue;
            }
        }
        out.push_back(in[i] == '+' ? ' ' : in[i]);
    }
    return out;
}

const char* status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 201: return "Created";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default: return "OK";
    }
}

bool send_all(socket_t fd, const char* data, std::size_t n) {
    std::size_t sent = 0;
    while (sent < n) {
#ifdef _WIN32
        const int chunk = ::send(fd, data + sent, static_cast<int>(n - sent), 0);
#else
        const ssize_t chunk = ::send(fd, data + sent, n - sent, MSG_NOSIGNAL);
#endif
        if (chunk <= 0) return false;
        sent += static_cast<std::size_t>(chunk);
    }
    return true;
}

void configure_socket(socket_t fd, int read_timeout_ms) {
    const int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
#ifdef _WIN32
    DWORD ms = static_cast<DWORD>(read_timeout_ms);
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms);
#else
    timeval tv{};
    tv.tv_sec = read_timeout_ms / 1000;
    tv.tv_usec = (read_timeout_ms % 1000) * 1000;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
}

bool read_request(socket_t fd, std::size_t max_body, Request* req) {
    std::string buffer;
    char chunk[4096];
    std::size_t header_end = std::string::npos;
    while ((header_end = buffer.find("\r\n\r\n")) == std::string::npos) {
        const int n = static_cast<int>(::recv(fd, chunk, sizeof chunk, 0));
        if (n <= 0) return false;
        buffer.append(chunk, static_cast<std::size_t>(n));
        if (buffer.size() > 64 * 1024) return false;
    }

    std::size_t line_end = buffer.find("\r\n");
    const std::string request_line = buffer.substr(0, line_end);
    {
        std::size_t sp1 = request_line.find(' ');
        if (sp1 == std::string::npos) return false;
        std::size_t sp2 = request_line.find(' ', sp1 + 1);
        if (sp2 == std::string::npos) return false;
        req->method = request_line.substr(0, sp1);
        const std::string target = request_line.substr(sp1 + 1, sp2 - sp1 - 1);
        const std::size_t q = target.find('?');
        req->path = percent_decode(q == std::string::npos ? target : target.substr(0, q));
        req->query = q == std::string::npos ? std::string() : target.substr(q + 1);
    }

    std::size_t pos = line_end + 2;
    while (pos < header_end) {
        const std::size_t next = buffer.find("\r\n", pos);
        if (next == std::string::npos || next > header_end) break;
        const std::string line = buffer.substr(pos, next - pos);
        const std::size_t colon = line.find(':');
        if (colon != std::string::npos) {
            req->headers[lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
        }
        pos = next + 2;
    }

    std::size_t content_length = 0;
    if (const auto it = req->headers.find("content-length"); it != req->headers.end()) {
        content_length = static_cast<std::size_t>(std::strtoull(it->second.c_str(), nullptr, 10));
        if (content_length > max_body) return false;
    }
    req->body = buffer.substr(header_end + 4);
    while (req->body.size() < content_length) {
        const int n = static_cast<int>(::recv(fd, chunk, sizeof chunk, 0));
        if (n <= 0) return false;
        req->body.append(chunk, static_cast<std::size_t>(n));
    }
    if (req->body.size() > content_length) req->body.resize(content_length);
    return true;
}

}  // namespace

std::string Request::header(std::string_view name) const {
    const auto it = headers.find(lower(std::string(name)));
    return it == headers.end() ? std::string() : it->second;
}

std::string Request::param(std::string_view name) const {
    std::size_t pos = 0;
    while (pos < query.size()) {
        std::size_t amp = query.find('&', pos);
        if (amp == std::string::npos) amp = query.size();
        const std::string pair = query.substr(pos, amp - pos);
        const std::size_t eq = pair.find('=');
        const std::string key = percent_decode(eq == std::string::npos ? pair : pair.substr(0, eq));
        if (key == name) return percent_decode(eq == std::string::npos ? std::string() : pair.substr(eq + 1));
        pos = amp + 1;
    }
    return std::string();
}

bool Response::send_raw(const char* data, std::size_t n) {
    if (fd_ < 0 || failed_) return false;
    if (head_only_) return true;
    if (!send_all(static_cast<socket_t>(fd_), data, n)) {
        failed_ = true;
        return false;
    }
    return true;
}

bool Response::open(int status, std::string content_type, long long content_length) {
    if (opened_) return false;
    opened_ = true;
    std::string head = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\n";
    head += "Content-Type: " + content_type + "\r\n";
    head += "Content-Length: " + std::to_string(content_length) + "\r\n";
    head += "Cache-Control: no-store\r\nConnection: close\r\n\r\n";
    return send_raw(head.data(), head.size());
}

bool Response::open_stream(int status, std::string content_type) {
    if (opened_) return false;
    opened_ = true;
    streaming_ = true;
    std::string head = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\n";
    head += "Content-Type: " + content_type + "\r\n";
    head += "Transfer-Encoding: chunked\r\n";
    head += "Cache-Control: no-store\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
    return send_raw(head.data(), head.size());
}

bool Response::write(const std::string& data) {
    if (data.empty() || !opened_ || failed_) return !failed_;
    if (!streaming_) return send_raw(data.data(), data.size());
    char size[32];
    const int n = std::snprintf(size, sizeof size, "%zx\r\n", data.size());
    if (!send_raw(size, static_cast<std::size_t>(n))) return false;
    if (!send_raw(data.data(), data.size())) return false;
    return send_raw("\r\n", 2);
}

bool Response::write_event(const std::string& data) { return write("data: " + data + "\n\n"); }

void Response::close() {
    if (fd_ < 0 || failed_) return;
    if (streaming_) send_raw("0\r\n\r\n", 5);
    failed_ = true;  // nothing else may be written
}

Server::Server(Handler handler) : handler_(std::move(handler)) {}

Server::~Server() { stop(); }

bool Server::start(const ServerOptions& options, std::string* error) {
    options_ = options;
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        if (error != nullptr) *error = "WSAStartup failed";
        return false;
    }
#endif
    socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == VIC_INVALID_SOCKET) {
        if (error != nullptr) *error = "socket() failed";
        return false;
    }
    const int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof one);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<unsigned short>(options.port));
    if (options.host.empty() || options.host == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, options.host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
        if (error != nullptr) *error = "bind() failed on " + options.host + ":" + std::to_string(options.port);
        VIC_CLOSE_SOCKET(fd);
        return false;
    }
    if (::listen(fd, 64) != 0) {
        if (error != nullptr) *error = "listen() failed";
        VIC_CLOSE_SOCKET(fd);
        return false;
    }
    sockaddr_in bound{};
#ifdef _WIN32
    int len = sizeof bound;
#else
    socklen_t len = sizeof bound;
#endif
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &len) == 0) {
        port_ = ntohs(bound.sin_port);
    } else {
        port_ = options.port;
    }
    listen_fd_ = static_cast<std::intptr_t>(fd);
    running_ = true;
    return true;
}

namespace {
// A blocking accept() cannot be interrupted portably by closing the socket, so
// wait with a timeout and re-check the run flag instead.
bool wait_readable(socket_t fd, int timeout_ms) {
    fd_set set;
    FD_ZERO(&set);
    FD_SET(fd, &set);
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    const int ready = ::select(static_cast<int>(fd) + 1, &set, nullptr, nullptr, &tv);
    return ready > 0 && FD_ISSET(fd, &set) != 0;
}
}  // namespace

void Server::serve() {
    serving_ = true;
    while (running_) {
        if (!wait_readable(static_cast<socket_t>(listen_fd_), 200)) continue;
        sockaddr_in peer{};
#ifdef _WIN32
        int len = sizeof peer;
#else
        socklen_t len = sizeof peer;
#endif
        socket_t client = ::accept(static_cast<socket_t>(listen_fd_), reinterpret_cast<sockaddr*>(&peer), &len);
        if (client == VIC_INVALID_SOCKET) {
            if (!running_) break;
            continue;
        }
        std::thread(&Server::handle_connection, this, static_cast<std::intptr_t>(client)).detach();
    }
    serving_ = false;
}

namespace {
bool loopback_bind(const std::string& host) {
    return host.empty() || host == "127.0.0.1" || host == "::1" || host == "localhost";
}

// A page on any origin can point its own hostname at 127.0.0.1, so while we are
// loopback-only the Host header must name a loopback host too.
bool host_allowed(const std::string& host_header) {
    if (host_header.empty()) return true;  // HTTP/1.0
    std::string name = host_header;
    if (!name.empty() && name.front() == '[') {
        const std::size_t end = name.find(']');
        name = name.substr(1, end == std::string::npos ? std::string::npos : end - 1);
    } else {
        const std::size_t colon = name.rfind(':');
        if (colon != std::string::npos) name.erase(colon);
    }
    return name == "localhost" || name == "::1" || name.rfind("127.", 0) == 0;
}
}  // namespace

void Server::handle_connection(std::intptr_t raw_fd) {
    const socket_t fd = static_cast<socket_t>(raw_fd);
    configure_socket(fd, options_.read_timeout_ms);
    Request req;
    if (read_request(fd, options_.max_body, &req)) {
        if (loopback_bind(options_.host) && !host_allowed(req.header("host"))) {
            const std::string body = "{\"error\":\"host not allowed\"}";
            Response res(static_cast<int>(fd), false);
            res.open(403, "application/json", static_cast<long long>(body.size()));
            res.write(body);
            res.close();
            VIC_CLOSE_SOCKET(fd);
            return;
        }
        Response res(static_cast<int>(fd), lower(req.method) == "head");
        try {
            handler_(req, res);
        } catch (const std::exception& e) {
            if (!res.ok() || !res.streaming()) {
                const std::string body = "{\"error\":" + json::escape(e.what()) + "}";
                Response fallback(static_cast<int>(fd), false);
                fallback.open(500, "application/json", static_cast<long long>(body.size()));
                fallback.write(body);
            }
        }
        res.close();
    }
    VIC_CLOSE_SOCKET(fd);
}

void Server::stop() {
    running_ = false;
    // serve() runs on the caller's thread, so let it leave its loop (one select
    // poll, 200 ms) before the socket and this object can go away.
    for (int i = 0; i < 400 && serving_.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (listen_fd_ >= 0) {
        VIC_CLOSE_SOCKET(static_cast<socket_t>(listen_fd_));
        listen_fd_ = -1;
    }
}

}  // namespace vic::http

// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "include/unix_socket.hpp"

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstring>
#include <mscclpp/errors.hpp>
#include <vector>

#include "logger.hpp"

namespace mscclpp {

namespace {

constexpr size_t kUnixPathMax = sizeof(sockaddr_un::sun_path) - 1;

void sendAll(int fd, const void* buffer, size_t size) {
  const char* data = static_cast<const char*>(buffer);
  size_t written = 0;
  while (written < size) {
    ssize_t sent = send(fd, data + written, size - written, MSG_NOSIGNAL);
    if (sent < 0) {
      if (errno == EINTR) continue;
      THROW(NET, SysError, errno, "send() on unix socket failed");
    }
    written += static_cast<size_t>(sent);
  }
}

void recvAll(int fd, void* buffer, size_t size) {
  char* data = static_cast<char*>(buffer);
  size_t received = 0;
  while (received < size) {
    ssize_t n = ::recv(fd, data + received, size - received, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      THROW(NET, SysError, errno, "recv() on unix socket failed");
    }
    if (n == 0) {
      THROW(NET, Error, ErrorCode::RemoteError, "Unix socket peer closed before sending complete data");
    }
    received += static_cast<size_t>(n);
  }
}

void sendStatusAndFd(int sockFd, int status, int fdToSend) {
  struct msghdr msg;
  std::memset(&msg, 0, sizeof(msg));

  struct iovec iov;
  iov.iov_base = &status;
  iov.iov_len = sizeof(status);
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;

  char control[CMSG_SPACE(sizeof(int))];
  if (status == 0) {
    std::memset(control, 0, sizeof(control));
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);

    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(cmsg), &fdToSend, sizeof(fdToSend));
  }

  ssize_t bytes = ::sendmsg(sockFd, &msg, 0);
  if (bytes < 0) {
    THROW(NET, SysError, errno, "sendmsg() on unix socket failed");
  }
}

}  // namespace

UnixSocketServer& UnixSocketServer::instance() {
  static UnixSocketServer server;
  return server;
}

std::string UnixSocketServer::generateSocketPath(int socketId) {
  std::string path = "/tmp/mscclpp_bootstrap_" + std::to_string(socketId) + ".sock";
  if (path.size() > kUnixPathMax) {
    THROW(NET, Error, ErrorCode::InternalError, "Generated unix socket path is too long: ", path);
  }
  return path;
}

void UnixSocketServer::start() {
  *abortFlag_ = 0;
  std::lock_guard<std::mutex> lock(mutex_);
  if (listenUnixSockFd_ != -1) {
    return;
  }

  int fd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    THROW(NET, SysError, errno, "socket() failed for unix domain socket");
  }

  std::string socketPath = generateSocketPath(getpid());
  unlink(socketPath.c_str());
  sockaddr_un addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socketPath.c_str(), sizeof(addr.sun_path) - 1);

  if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    int err = errno;
    ::close(fd);
    THROW(NET, SysError, err, "bind() failed for unix socket, sock path: ", socketPath);
  }

  if (listen(fd, SOMAXCONN) < 0) {
    int err = errno;
    ::close(fd);
    unlink(socketPath.c_str());
    THROW(NET, SysError, err, "listen() failed for unix socket, sock path: ", socketPath);
  }

  listenUnixSockFd_ = fd;
  listenUnixSockPath_ = socketPath;
  mainThread_ = std::thread([this] {
    try {
      this->mainLoop(listenUnixSockFd_);
    } catch (const std::exception& e) {
      if (abortFlag_ && *abortFlag_) {
        return;
      }
      WARN(NET, "Unix socket server main loop exited with exception: ", std::string_view(e.what()));
      throw e;
    }
  });
}

void UnixSocketServer::stop() {
  *abortFlag_ = 1;
  if (mainThread_.joinable()) {
    INFO(NET, "Stopping unix socket server");
    mainThread_.join();
  }
  ::close(listenUnixSockFd_);
  listenUnixSockFd_ = -1;
  if (!listenUnixSockPath_.empty()) {
    unlink(listenUnixSockPath_.c_str());
  }
}

int UnixSocketServer::registerFd(int fd) {
  INFO(NET, "Registered fd ", fd);
  std::lock_guard<std::mutex> lock(mutex_);
  if (fdSet_.count(fd) != 0) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Fd is already registered: ", fd);
  }
  fdSet_.insert(fd);
  return fd;
}

void UnixSocketServer::unregisterFd(int fd) {
  INFO(NET, "Unregistered fd ", fd);
  std::lock_guard<std::mutex> lock(mutex_);
  fdSet_.erase(fd);
}

void UnixSocketServer::mainLoop(int listenUnixSockFd) {
  std::vector<pollfd> pollFds;
  pollFds.push_back({listenUnixSockFd, POLLIN | POLLERR | POLLHUP | POLLNVAL | POLLRDHUP, 0});
  auto removeClient = [&pollFds](size_t index) {
    if (index == 0 || index >= pollFds.size()) {
      return;
    }
    ::close(pollFds[index].fd);
    pollFds.erase(pollFds.begin() + static_cast<std::ptrdiff_t>(index));
  };

  while (true) {
    if (abortFlag_ && *abortFlag_) {
      break;
    }
    int rc = poll(pollFds.data(), pollFds.size(), 100);
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      if (abortFlag_ && *abortFlag_) {
        break;
      }
      const int err = errno;
      WARN(NET, "poll() failed on unix socket server: ", std::string_view(std::strerror(err)));
      THROW(NET, SysError, err, "poll() failed on unix socket server");
    }
    if (rc == 0) {
      continue;
    }

    pollfd& listenPfd = pollFds[0];
    if (listenPfd.revents & (POLLERR | POLLHUP | POLLNVAL | POLLRDHUP)) {
      if (abortFlag_ && *abortFlag_) {
        break;
      }
      THROW(NET, Error, ErrorCode::InternalError, "Unexpected event on unix socket listen fd: revents=0x",
            listenPfd.revents);
    }

    if (listenPfd.revents & POLLIN) {
      int connFd = accept(listenUnixSockFd, nullptr, nullptr);
      if (connFd >= 0) {
        pollFds.push_back({connFd, POLLIN | POLLERR | POLLHUP | POLLNVAL | POLLRDHUP, 0});
      } else if (errno != EINTR) {
        if (abortFlag_ && *abortFlag_) {
          break;
        }
        const int err = errno;
        WARN(NET, "accept() failed for unix socket: ", std::string_view(std::strerror(err)));
        THROW(NET, SysError, err, "accept() failed for unix socket");
      }
    }

    for (size_t idx = 1; idx < pollFds.size();) {
      pollfd& client = pollFds[idx];
      if (client.revents & (POLLERR | POLLHUP | POLLNVAL | POLLRDHUP)) {
        removeClient(idx);
        continue;
      } else if (client.revents & POLLIN) {
        int fd = 0;
        recvAll(client.fd, &fd, sizeof(fd));
        int fdToSend = -1;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          auto it = fdSet_.find(fd);
          if (it == fdSet_.end()) {
            WARN(NET, "Requested fd ", fd, " not found, size of fdSet_ is ", fdSet_.size());
            THROW(NET, Error, ErrorCode::InvalidUsage, "Requested fd not found: ", fd);
          }
          fdToSend = *it;
        }
        sendStatusAndFd(client.fd, 0, fdToSend);
      }
      ++idx;
    }
  }

  for (size_t i = 1; i < pollFds.size(); ++i) {
    ::close(pollFds[i].fd);
  }
}

UnixSocketServer::UnixSocketServer() : abortFlagStorage_(new uint32_t(0)), abortFlag_(abortFlagStorage_.get()) {}

std::string UnixSocketServer::getSocketPath() const { return listenUnixSockPath_; }

struct UnixSocketClient::Connection {
  struct Response {
    int status;
    int fd;
  };

  std::mutex mutex;
  int fd = -1;

  ~Connection() { close(); }
  void close() {
    if (fd != -1) {
      ::close(fd);
      fd = -1;
    }
  }
  void open(const std::string& socketPath);
  Response request(uint32_t fdId);
};

UnixSocketClient& UnixSocketClient::instance() {
  static UnixSocketClient client;
  return client;
}

void UnixSocketClient::reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  connections_.clear();
}

int UnixSocketClient::requestFd(const std::string& socketPath, uint32_t fdId) {
  INFO(NET, "Requesting fdId ", fdId, " from unix socket server at ", socketPath);

  std::shared_ptr<Connection> connection;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = connections_.find(socketPath);
    if (it == connections_.end()) it = connections_.emplace(socketPath, std::make_shared<Connection>()).first;
    connection = it->second;
  }

  // The reply carries an fd, not a request ID. Keep one request in flight per stream.
  std::lock_guard<std::mutex> lock(connection->mutex);
  Connection::Response response{-1, -1};
  try {
    if (connection->fd == -1) connection->open(socketPath);
    response = connection->request(fdId);
  } catch (...) {
    connection->close();
    std::lock_guard<std::mutex> cacheLock(mutex_);
    auto it = connections_.find(socketPath);
    if (it != connections_.end() && it->second == connection) connections_.erase(it);
    throw;
  }
  if (response.status < 0) THROW(NET, SysError, -response.status, "Failed to request fd from unix socket server");
  return response.fd;
}

void UnixSocketClient::Connection::open(const std::string& socketPath) {
  if (socketPath.size() > kUnixPathMax) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Unix socket path is too long: ", socketPath);
  }
  int sockFd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (sockFd < 0) THROW(NET, SysError, errno, "socket() failed for unix domain socket");

  sockaddr_un addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socketPath.c_str(), sizeof(addr.sun_path) - 1);

  INFO(NET, "Connecting to unix socket server at ", socketPath);
  if (connect(sockFd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    const int err = errno;
    ::close(sockFd);
    THROW(NET, SysError, err, "connect() failed for unix socket to ", socketPath);
  }
  fd = sockFd;
}

UnixSocketClient::Connection::Response UnixSocketClient::Connection::request(uint32_t fdId) {
  sendAll(fd, &fdId, sizeof(fdId));

  struct msghdr msg;
  std::memset(&msg, 0, sizeof(msg));

  int response = -1;
  struct iovec iov;
  iov.iov_base = &response;
  iov.iov_len = sizeof(response);
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;

  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  msg.msg_control = control;
  msg.msg_controllen = sizeof(control);

  ssize_t bytes;
  do {
    bytes = ::recvmsg(fd, &msg, MSG_WAITALL);
  } while (bytes < 0 && errno == EINTR);
  if (bytes < 0) THROW(NET, SysError, errno, "recvmsg() on unix socket failed");
  if (bytes == 0) THROW(NET, Error, ErrorCode::RemoteError, "Unix socket server closed before replying");

  struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
  int receivedFd = -1;
  if (cmsg && cmsg->cmsg_len == CMSG_LEN(sizeof(int)) && cmsg->cmsg_level == SOL_SOCKET &&
      cmsg->cmsg_type == SCM_RIGHTS) {
    std::memcpy(&receivedFd, CMSG_DATA(cmsg), sizeof(receivedFd));
  }
  if (bytes != sizeof(response) || (msg.msg_flags & MSG_CTRUNC) || response == INT_MIN ||
      (response != 0 && receivedFd != -1)) {
    if (receivedFd != -1) ::close(receivedFd);
    THROW(NET, Error, ErrorCode::RemoteError, "Invalid file descriptor response from unix socket server");
  }
  if (response < 0) return {response, -1};
  if (response != 0 || receivedFd == -1) {
    THROW(NET, Error, ErrorCode::RemoteError, "Did not receive file descriptor over unix socket");
  }
  return {0, receivedFd};
}

}  // namespace mscclpp

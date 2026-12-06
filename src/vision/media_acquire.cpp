#include "vision/media_acquire.h"

#include "qwengine/types.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>

#ifdef QWENGINE_HAVE_CURL
#include <curl/curl.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <mutex>
#include <optional>
#include <sstream>

namespace qwengine::vision {
namespace {

[[noreturn]] void bad_request(const std::string& msg) {
    throw qwengine::RequestError(qwengine::RequestErrorKind::InvalidRequest, msg);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool starts_with_icase(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

struct ParsedUrl {
    std::string scheme;  // "http" or "https"
    std::string host;    // bare host (no brackets for IPv6)
    int port = 80;
    std::string path_and_query;
};

ParsedUrl parse_http_url(std::string_view url) {
    ParsedUrl u;
    std::size_t pos = 0;
    if (starts_with_icase(url, "https://")) {
        u.scheme = "https";
        u.port   = 443;
        pos      = 8;
    } else if (starts_with_icase(url, "http://")) {
        u.scheme = "http";
        u.port   = 80;
        pos      = 7;
    } else {
        bad_request("unsupported media URL scheme (expected data:, http://, or https://)");
    }

    const std::size_t slash = url.find_first_of("/?#", pos);
    const std::string_view authority =
        (slash == std::string_view::npos) ? url.substr(pos) : url.substr(pos, slash - pos);
    u.path_and_query = (slash == std::string_view::npos) ? "/" : std::string(url.substr(slash));

    if (authority.empty()) bad_request("media URL has empty host");
    if (authority.find('@') != std::string_view::npos) {
        bad_request("media URL must not include embedded credentials");
    }

    if (authority.front() == '[') {
        const std::size_t close = authority.find(']');
        if (close == std::string_view::npos) bad_request("malformed IPv6 host in media URL");
        u.host = std::string(authority.substr(1, close - 1));
        if (close + 1 < authority.size()) {
            if (authority[close + 1] != ':') bad_request("malformed port in media URL");
            const std::string port_s(authority.substr(close + 2));
            try {
                u.port = std::stoi(port_s);
            } catch (...) {
                bad_request("invalid port in media URL");
            }
        }
    } else {
        const std::size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos) {
            u.host = std::string(authority.substr(0, colon));
            const std::string port_s(authority.substr(colon + 1));
            try {
                u.port = std::stoi(port_s);
            } catch (...) {
                bad_request("invalid port in media URL");
            }
        } else {
            u.host = std::string(authority);
        }
    }
    if (u.host.empty() || u.port <= 0 || u.port > 65535) {
        bad_request("invalid host or port in media URL");
    }
    for (char c : u.host) {
        if (static_cast<unsigned char>(c) <= 0x20 || c == '/' || c == '\\') {
            bad_request("invalid character in media URL host");
        }
    }
    return u;
}

bool is_private_ipv4(std::uint32_t host_order_ip) {
    const std::uint8_t a = static_cast<std::uint8_t>((host_order_ip >> 24) & 0xFFu);
    const std::uint8_t b = static_cast<std::uint8_t>((host_order_ip >> 16) & 0xFFu);
    if (a == 0) return true;                                  // 0.0.0.0/8
    if (a == 10) return true;                                 // 10.0.0.0/8
    if (a == 127) return true;                                // 127.0.0.0/8 loopback
    if (a == 169 && b == 254) return true;                    // 169.254.0.0/16 link-local / IMDS
    if (a == 172 && (b >= 16 && b <= 31)) return true;        // 172.16.0.0/12
    if (a == 192 && b == 168) return true;                    // 192.168.0.0/16
    if (a == 100 && (b >= 64 && b <= 127)) return true;       // 100.64.0.0/10 CGNAT
    if (a >= 224) return true;                                // multicast & reserved
    return false;
}

bool is_private_ipv6(const struct in6_addr& addr) {
    const auto* b = addr.s6_addr;
    bool all_zero = true;
    for (int i = 0; i < 15; ++i) {
        if (b[i] != 0) all_zero = false;
    }
    if (all_zero && (b[15] == 0 || b[15] == 1)) return true;  // :: and ::1
    if ((b[0] & 0xFEu) == 0xFCu) return true;                 // fc00::/7 ULA
    if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0x80u) return true;  // fe80::/10 link-local
    if (b[0] == 0xFFu) return true;                           // ff00::/8 multicast
    // IPv4-mapped IPv6 ::ffff:a.b.c.d
    bool v4_mapped = true;
    for (int i = 0; i < 10; ++i) {
        if (b[i] != 0) v4_mapped = false;
    }
    if (v4_mapped && b[10] == 0xFFu && b[11] == 0xFFu) {
        const std::uint32_t v4 = (static_cast<std::uint32_t>(b[12]) << 24) |
                                 (static_cast<std::uint32_t>(b[13]) << 16) |
                                 (static_cast<std::uint32_t>(b[14]) << 8) |
                                 static_cast<std::uint32_t>(b[15]);
        return is_private_ipv4(v4);
    }
    return false;
}

// Resolve `host` and validate all returned IPs against the SSRF policy. Returns one pinned IP.
std::string resolve_and_validate_host(const std::string& host, int port,
                                      bool allow_private) {
    struct addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family   = AF_UNSPEC;
    const std::string port_str = std::to_string(port);
    struct addrinfo* res = nullptr;
    const int gai = getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || res == nullptr) {
        bad_request("failed to resolve media host '" + host + "': " + gai_strerror(gai));
    }

    std::string chosen_ip;
    bool blocked = false;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        char buf[INET6_ADDRSTRLEN]{};
        if (p->ai_family == AF_INET) {
            const auto* sin = reinterpret_cast<const struct sockaddr_in*>(p->ai_addr);
            const std::uint32_t ip = ntohl(sin->sin_addr.s_addr);
            if (!allow_private && is_private_ipv4(ip)) {
                blocked = true;
                continue;
            }
            if (chosen_ip.empty() &&
                inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf)) != nullptr) {
                chosen_ip = buf;
            }
        } else if (p->ai_family == AF_INET6) {
            const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(p->ai_addr);
            if (!allow_private && is_private_ipv6(sin6->sin6_addr)) {
                blocked = true;
                continue;
            }
            if (chosen_ip.empty() &&
                inet_ntop(AF_INET6, &sin6->sin6_addr, buf, sizeof(buf)) != nullptr) {
                chosen_ip = std::string("[") + buf + "]";
            }
        }
    }
    freeaddrinfo(res);

    if (blocked && !allow_private) {
        bad_request("media URL resolves to a blocked private/loopback/link-local address");
    }
    if (chosen_ip.empty()) {
        bad_request("media host '" + host + "' resolved to no usable IP addresses");
    }
    return chosen_ip;
}

#ifdef QWENGINE_HAVE_CURL
struct CurlWriteState {
    std::vector<std::uint8_t> bytes;
    std::size_t max_bytes = 0;
    bool overflow         = false;
};

struct CurlHeaderState {
    std::string location;
    std::string content_type;
};

std::size_t curl_write_cb(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
    const std::size_t n = size * nmemb;
    auto* st            = static_cast<CurlWriteState*>(userdata);
    if (st->bytes.size() + n > st->max_bytes) {
        st->overflow = true;
        return 0;  // aborts transfer with CURLE_WRITE_ERROR
    }
    const auto* u = reinterpret_cast<const std::uint8_t*>(ptr);
    st->bytes.insert(st->bytes.end(), u, u + n);
    return n;
}

std::size_t curl_header_cb(char* buffer, std::size_t size, std::size_t nitems, void* userdata) {
    const std::size_t n = size * nitems;
    auto* st            = static_cast<CurlHeaderState*>(userdata);
    std::string_view line(buffer, n);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.remove_suffix(1);
    const std::size_t colon = line.find(':');
    if (colon != std::string_view::npos) {
        std::string key = to_lower_ascii(line.substr(0, colon));
        std::string_view val = line.substr(colon + 1);
        while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
        if (key == "location") st->location = std::string(val);
        else if (key == "content-type") st->content_type = std::string(val);
    }
    return n;
}

void ensure_curl_global_init() {
    static std::once_flag once;
    std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

std::string resolve_redirect_url(const ParsedUrl& base, std::string_view location) {
    if (starts_with_icase(location, "http://") || starts_with_icase(location, "https://")) {
        return std::string(location);
    }
    if (location.size() >= 2 && location[0] == '/' && location[1] == '/') {
        return base.scheme + ":" + std::string(location);
    }
    std::string origin = base.scheme + "://";
    const bool is_v6 = base.host.find(':') != std::string::npos;
    if (is_v6) origin += "[" + base.host + "]";
    else origin += base.host;
    const bool def_port =
        (base.scheme == "http" && base.port == 80) || (base.scheme == "https" && base.port == 443);
    if (!def_port) origin += ":" + std::to_string(base.port);
    if (!location.empty() && location.front() == '/') return origin + std::string(location);
    return origin + "/" + std::string(location);
}

AcquiredMedia fetch_http_media(std::string_view initial_url, const MediaAcquireConfig& cfg) {
    ensure_curl_global_init();
    std::string current_url(initial_url);

    for (int hop = 0; hop <= cfg.max_redirects; ++hop) {
        const ParsedUrl parsed = parse_http_url(current_url);
        const std::string pinned_ip =
            resolve_and_validate_host(parsed.host, parsed.port, cfg.allow_private_media_urls);

        // Strip brackets from IPv6 for CURLOPT_RESOLVE format "host:port:addr".
        std::string resolve_addr = pinned_ip;
        if (resolve_addr.size() >= 2 && resolve_addr.front() == '[' && resolve_addr.back() == ']') {
            resolve_addr = resolve_addr.substr(1, resolve_addr.size() - 2);
        }
        const std::string resolve_entry =
            parsed.host + ":" + std::to_string(parsed.port) + ":" + resolve_addr;

        CURL* curl = curl_easy_init();
        if (!curl) bad_request("failed to initialize libcurl handle");
        struct curl_slist* resolve_list = curl_slist_append(nullptr, resolve_entry.c_str());

        CurlWriteState wstate;
        wstate.max_bytes = cfg.max_media_bytes;
        CurlHeaderState hstate;

        curl_easy_setopt(curl, CURLOPT_URL, current_url.c_str());
        curl_easy_setopt(curl, CURLOPT_RESOLVE, resolve_list);
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);  // manual SSRF-validated redirects
        curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, cfg.connect_timeout_s);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, cfg.total_timeout_s);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl, CURLOPT_USERAGENT, "qwengine/1.0");
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &wstate);
        curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, curl_header_cb);
        curl_easy_setopt(curl, CURLOPT_HEADERDATA, &hstate);

        const CURLcode rc = curl_easy_perform(curl);
        long http_code = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
        curl_slist_free_all(resolve_list);
        curl_easy_cleanup(curl);

        if (wstate.overflow) {
            bad_request("remote media exceeds --vision-max-media-bytes (" +
                        std::to_string(cfg.max_media_bytes) + " bytes)");
        }
        if (rc != CURLE_OK) {
            bad_request(std::string("failed to fetch remote media: ") + curl_easy_strerror(rc));
        }

        if ((http_code == 301 || http_code == 302 || http_code == 303 || http_code == 307 ||
             http_code == 308) &&
            !hstate.location.empty()) {
            if (hop == cfg.max_redirects) {
                bad_request("remote media exceeded maximum redirect hops");
            }
            current_url = resolve_redirect_url(parsed, hstate.location);
            continue;
        }
        if (http_code < 200 || http_code >= 300) {
            bad_request("remote media returned HTTP status " + std::to_string(http_code));
        }
        if (wstate.bytes.empty()) {
            bad_request("remote media response body is empty");
        }
        AcquiredMedia out;
        out.bytes     = std::move(wstate.bytes);
        out.mime_type = hstate.content_type;
        const std::size_t semi = out.mime_type.find(';');
        if (semi != std::string::npos) out.mime_type.resize(semi);
        out.mime_type = to_lower_ascii(out.mime_type);
        return out;
    }
    bad_request("remote media fetch failed");
}
#endif

}  // namespace

bool have_curl_support() noexcept {
#ifdef QWENGINE_HAVE_CURL
    return true;
#else
    return false;
#endif
}

std::vector<std::uint8_t> decode_base64(std::string_view input, std::size_t max_bytes) {
    static constexpr std::array<int8_t, 256> kTable = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int i = 'A'; i <= 'Z'; ++i) t[std::size_t(i)] = static_cast<int8_t>(i - 'A');
        for (int i = 'a'; i <= 'z'; ++i) t[std::size_t(i)] = static_cast<int8_t>(i - 'a' + 26);
        for (int i = '0'; i <= '9'; ++i) t[std::size_t(i)] = static_cast<int8_t>(i - '0' + 52);
        t[static_cast<std::size_t>('+')] = 62;
        t[static_cast<std::size_t>('-')] = 62;  // URL-safe variant
        t[static_cast<std::size_t>('/')] = 63;
        t[static_cast<std::size_t>('_')] = 63;  // URL-safe variant
        return t;
    }();

    std::vector<std::uint8_t> out;
    out.reserve(std::min<std::size_t>((input.size() / 4 + 1) * 3, max_bytes));

    std::uint32_t acc = 0;
    int bits          = 0;
    bool saw_pad      = false;
    for (char ch : input) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (u == ' ' || u == '\n' || u == '\r' || u == '\t') continue;
        if (u == '=') {
            saw_pad = true;
            continue;
        }
        if (saw_pad) bad_request("invalid base64 data: non-padding character after '='");
        const int8_t val = kTable[u];
        if (val < 0) bad_request("invalid base64 character in media data URI");
        acc = (acc << 6) | static_cast<std::uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= max_bytes) {
                bad_request("media payload exceeds --vision-max-media-bytes (" +
                            std::to_string(max_bytes) + " bytes)");
            }
            out.push_back(static_cast<std::uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    if (out.empty()) bad_request("empty base64 media payload");
    return out;
}

AcquiredMedia acquire_media(std::string_view url, const MediaAcquireConfig& cfg) {
    if (url.empty()) bad_request("empty media URL");
    if (starts_with_icase(url, "data:")) {
        const std::size_t comma = url.find(',');
        if (comma == std::string_view::npos) {
            bad_request("malformed data URI: missing ',' separator");
        }
        const std::string_view meta = url.substr(5, comma - 5);
        const std::string_view body = url.substr(comma + 1);
        const std::string meta_low  = to_lower_ascii(meta);
        if (meta_low.find(";base64") == std::string::npos) {
            bad_request("data URI media must be base64-encoded (data:<mime>;base64,...)");
        }
        AcquiredMedia out;
        const std::size_t semi = meta_low.find(';');
        out.mime_type = (semi == std::string::npos) ? meta_low : meta_low.substr(0, semi);
        out.bytes     = decode_base64(body, cfg.max_media_bytes);
        return out;
    }

    if (starts_with_icase(url, "http://") || starts_with_icase(url, "https://")) {
        if (!cfg.allow_remote_media) {
            bad_request(
                "remote_media_disabled: remote http(s):// media URLs require --allow-remote-media "
                "(or send inline data:<mime>;base64,... URIs)");
        }
#ifdef QWENGINE_HAVE_CURL
        return fetch_http_media(url, cfg);
#else
        bad_request("remote media fetching is unavailable: qwengine was built without libcurl");
#endif
    }

    bad_request("unsupported media URL scheme (expected data:<mime>;base64,... or http(s)://)");
}

}  // namespace qwengine::vision
